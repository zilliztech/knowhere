// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

// IndexIVFTieredQ: a Faiss IVF index whose inverted lists hold TieredQ fast-scan blocks (thirdparty/tieredq).
// It supplies only the codec-specific parts of faiss::IndexIVF; the base class keeps the coarse quantizer, probing,
// the search loop, IDSelector filtering and range search.
// - Encoder: a TieredQ codec (fast target, TieredQ's default fine tiers, the IVF scan cap, automatic or fixed
//   manifolds) trained on a seeded sample of at most training_rows training rows. Codes do not depend on the list's
//   centroid (no residuals); code_size is bytes_per_vector().
// - Manifolds: each list holds rows of the manifold nearest its centroid, encoded by that manifold's sub-codec
//   (ManifoldBlocks); a single-manifold codec puts every list in its one manifold.
// - Lists: TieredQInvertedLists keeps each list in one TieredQFastBlocks block of its manifold, laid out for its
//   capacity (its rows rounded up to 16 after a bulk add, growing by half when appends fill it), so padding stays
//   below 16 rows per list. Fine-tier codecs (inner product) store the scan prefix in the block and the remaining
//   fine bits of each row in a fine array beside it.
// - Search: a list scanner scores each probed list in one call of TieredQ's fast kernels, with the query's tables of
//   the list's manifold. With fine tiers, rows entering the query's running top fine_candidates(k) prefix scores are
//   rescored exactly from their fine bits before they reach the result handler. Inner product returns
//   similarities (larger is better), L2 squared distances (smaller is better). Cosine is inner product over rows and
//   queries normalized by the caller.
// - Persistence: write_index_tieredq / read_index_tieredq through Faiss IO objects; faiss::read_index cannot know this
//   type, so the coarse quantizer is stored inside with faiss::write_index.
#pragma once

#include <faiss/IndexIVF.h>
#include <faiss/utils/AlignedTable.h>
#include <tieredq/tieredq.h>
#include <tieredq/tieredq_blocks.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "index/ivf/tieredq/manifold_blocks.h"

namespace faiss {
struct IOReader;
struct IOWriter;
struct MmappedFileMappingOwner;
}  // namespace faiss

namespace knowhere::ivf_tieredq {

using faiss::idx_t;

// Faiss's InvertedLists contract over TieredQ blocks: codes go in and come out (get_single_code) as row-major codec
// encode() rows of code_size bytes, while get_codes() hands out the list's block of its manifold, which only the
// TieredQ scanner reads.
// Ids are stored in 32 bits while every id lies in [0, 2^32) and widened to idx_t for get_ids(); the first id outside
// that range switches every list to 64-bit ids.
struct TieredQInvertedLists : faiss::InvertedLists {
    // Documents per vector of the fast kernels.
    static constexpr size_t capacity_granularity = 16;

    // list_manifolds: each list's manifold (nlist entries).
    TieredQInvertedLists(size_t nlist, std::shared_ptr<const ManifoldBlocks> blocks,
                         const std::vector<uint8_t>& list_manifolds);
    ~TieredQInvertedLists() override;

    bool
    is_mmap() const {
        return mmap_owner_ != nullptr;
    }
    void
    attach_mmap(std::shared_ptr<faiss::MmappedFileMappingOwner> owner, bool wide_ids);
    const uint8_t*
    block_data(size_t list_no) const {
        return is_mmap() ? lists[list_no].mmap_block : lists[list_no].block.data();
    }
    size_t
    block_nbytes(size_t list_no) const {
        return is_mmap() ? lists[list_no].mmap_block_nbytes : lists[list_no].block.nbytes();
    }
    const uint8_t*
    fine_data(size_t list_no) const {
        return is_mmap() ? lists[list_no].mmap_fine : lists[list_no].fine.data();
    }
    const uint32_t*
    narrow_ids_data(size_t list_no) const {
        return is_mmap() ? lists[list_no].mmap_narrow_ids : lists[list_no].narrow_ids.data();
    }
    const idx_t*
    wide_ids_data(size_t list_no) const {
        return is_mmap() ? lists[list_no].mmap_wide_ids : lists[list_no].wide_ids.data();
    }

    size_t
    list_size(size_t list_no) const override;
    const uint8_t*
    get_codes(size_t list_no) const override {
        return block_data(list_no);
    }
    // 32-bit ids: a widened copy, freed by release_ids.
    const idx_t*
    get_ids(size_t list_no) const override;
    void
    release_ids(size_t list_no, const idx_t* ids) const override;
    idx_t
    get_single_id(size_t list_no, size_t offset) const override;
    // A decoded row, freed by release_codes.
    const uint8_t*
    get_single_code(size_t list_no, size_t offset) const override;
    void
    release_codes(size_t list_no, const uint8_t* codes) const override;
    size_t
    add_entries(size_t list_no, size_t n_entry, const idx_t* ids, const uint8_t* codes) override;
    void
    update_entries(size_t list_no, size_t offset, size_t n_entry, const idx_t* ids, const uint8_t* codes) override;
    void
    resize(size_t list_no, size_t new_size) override;

    // Lays the list out for rows_wanted (>= list_size) rounded up to capacity_granularity, keeping its rows.
    void
    set_capacity(size_t list_no, size_t rows_wanted);
    size_t
    capacity(size_t list_no) const {
        return lists[list_no].capacity;
    }
    uint8_t
    manifold(size_t list_no) const {
        return lists[list_no].manifold;
    }
    std::vector<uint8_t>
    manifolds() const;
    // Switches to 64-bit ids if any of ids[0..n) does not fit 32 bits; call before writing those ids (not thread-safe).
    void
    admit_ids(const idx_t* ids, size_t n);
    // 64-bit ids from now on, so get_ids() points at the stored ids (not thread-safe).
    void
    use_wide_ids();
    bool
    wide_ids() const {
        return wide_ids_;
    }
    std::vector<idx_t>
    ids(size_t list_no) const;
    // The list's rows, row-major encode() codes.
    std::vector<uint8_t>
    rows(size_t list_no) const;
    // Stores an encode() row in slot (< capacity) of the list's block and fine array; reads slots back as encode()
    // rows.
    void
    write_row(size_t list_no, size_t slot, const uint8_t* row);
    void
    read_rows(size_t list_no, const uint32_t* slots, size_t count, uint8_t* rows) const;
    // Appends n ids (already admitted) or sets those at offset; the codes are written separately.
    void
    append_ids(size_t list_no, const idx_t* ids, size_t n);
    void
    set_ids(size_t list_no, size_t offset, const idx_t* ids, size_t n);
    void
    reserve_ids(size_t list_no, size_t n);
    size_t
    allocated_bytes() const;

    struct List {
        std::vector<uint32_t> narrow_ids;  // while !wide_ids() && !is_mmap()
        std::vector<idx_t> wide_ids;
        // block_bytes(capacity) of the manifold's blocks, zeroed past the live rows.
        faiss::AlignedTableTightAlloc<uint8_t, tq::TieredQFastBlocks::alignment> block;
        // Fine tiers: capacity rows of the manifold's fine_bytes(), then fine_read_slack bytes; empty without them.
        std::vector<uint8_t> fine;
        // Read-only mmap views populated when is_mmap() is true.
        const uint8_t* mmap_block = nullptr;
        size_t mmap_block_nbytes = 0;
        const uint8_t* mmap_fine = nullptr;
        const uint32_t* mmap_narrow_ids = nullptr;
        const idx_t* mmap_wide_ids = nullptr;
        size_t mmap_count = 0;
        size_t capacity = 0;
        uint8_t manifold = 0;
    };
    std::shared_ptr<const ManifoldBlocks> blocks;
    std::vector<List> lists;

 private:
    std::shared_ptr<faiss::MmappedFileMappingOwner> mmap_owner_;
    bool wide_ids_ = false;
};

// TieredQ scanners kept between searches, per manifold: Faiss makes a list scanner per search and thread, and a fresh
// TieredQ scanner copies the format's geometry, so list scanners borrow one here and reset it per query.
class ScannerPool {
 public:
    explicit ScannerPool(std::shared_ptr<const ManifoldBlocks> blocks)
        : blocks_(std::move(blocks)), free_(blocks_->manifolds()) {
    }
    // weights: the query's blocks(manifold).codec().query_weights().
    tq::TieredQFastBlocks::Scanner
    take(size_t manifold, const tq::TieredQQuery& weights);
    void
    give(size_t manifold, tq::TieredQFastBlocks::Scanner scanner);
    const ManifoldBlocks&
    blocks() const {
        return *blocks_;
    }

 private:
    std::shared_ptr<const ManifoldBlocks> blocks_;
    std::mutex mutex_;
    std::vector<std::vector<tq::TieredQFastBlocks::Scanner>> free_;
};

// Search parameters search_preassigned hands its list scanners for a fine-tier codec: candidates is the depth of the
// running prefix top list whose rows they rescore (TieredQFastBlocks::fine_candidates(k)). Scanners without it (range
// search) rescore every row.
struct FineSearchParameters : faiss::SearchParametersIVF {
    size_t candidates = 0;
};

struct IndexIVFTieredQ : faiss::IndexIVF {
    static constexpr size_t default_training_rows = 32768;

    // code_bits: the codec's bit budget per vector (e.g. d for 1 bit per dimension), in [1, 8 * d].
    // metric: METRIC_INNER_PRODUCT or METRIC_L2.
    IndexIVFTieredQ(faiss::Index* quantizer, size_t d, size_t nlist, uint32_t code_bits,
                    faiss::MetricType metric = faiss::METRIC_L2);
    IndexIVFTieredQ();

    uint32_t code_bits = 0;
    // TieredQ manifolds: 0 chooses automatically, 1 is one global PCA, 2..16 that many local PCAs.
    uint32_t manifolds = 0;
    // Rows of the training set the codec trains on (a seeded sample when there are more).
    size_t training_rows = default_training_rows;

    // The trained codec; throws before training.
    const tq::TieredQ&
    codec() const;
    // Installs a trained codec instead of train_encoder's; only on an empty index with a trained quantizer.
    // formats: persisted block formats per manifold, empty for this CPU's. list_manifolds: each list's manifold, empty
    // for the manifold nearest its centroid.
    void
    set_codec(const tq::TieredQ& codec, const std::vector<uint32_t>& formats = {},
              const std::vector<uint8_t>& list_manifolds = {});
    const ManifoldBlocks&
    blocks() const;
    TieredQInvertedLists&
    lists() const;
    // Bytes of the lists' blocks and ids and the codec as allocated; excludes the quantizer.
    size_t
    storage_bytes() const;

    void
    train_encoder(idx_t n, const float* x, const idx_t* assign) override;
    void
    encode_vectors(idx_t n, const float* x, const idx_t* list_nos, uint8_t* codes,
                   bool include_listno = false) const override;
    void
    decode_vectors(idx_t n, const uint8_t* codes, const idx_t* list_nos, float* x) const override;
    void
    sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;
    void
    add_with_ids(idx_t n, const float* x, const idx_t* xids) override;
    // precomputed_idx: the rows' lists.
    void
    add_core(idx_t n, const float* x, const idx_t* xids, const idx_t* precomputed_idx,
             void* inverted_list_context = nullptr) override;
    void
    merge_from(faiss::Index& other, idx_t add_id) override;
    // Each list moves its last row into a removed one's slot. With a direct map the lists switch to 64-bit ids and
    // Faiss's own removal runs.
    size_t
    remove_ids(const faiss::IDSelector& sel) override;
    void
    reconstruct_from_offset(int64_t list_no, int64_t offset, float* recons) const override;
    // Fine-tier codecs search through FineSearchParameters with k's candidate depth.
    void
    search_preassigned(idx_t n, const float* x, idx_t k, const idx_t* assign, const float* centroid_dis,
                       float* distances, idx_t* labels, bool store_pairs,
                       const faiss::IVFSearchParameters* params = nullptr,
                       faiss::IndexIVFStats* stats = nullptr) const override;
    faiss::InvertedListScanner*
    get_InvertedListScanner(bool store_pairs = false, const faiss::IDSelector* sel = nullptr,
                            const faiss::IVFSearchParameters* params = nullptr) const override;
    // Whether any manifold has fine tiers.
    bool
    fine_tiers() const;

 private:
    void
    install(std::shared_ptr<const ManifoldBlocks> blocks, std::vector<uint8_t> list_manifolds);
    // The manifold nearest each list's centroid.
    std::vector<uint8_t>
    nearest_manifolds(const ManifoldBlocks& blocks) const;
    // Appends codes (code_size each) to their lists, in input order within each list; list_nos[i] < 0 skips row i.
    // Each list grows once, to exactly its new size.
    void
    add_codes(idx_t n, const uint8_t* codes, const idx_t* list_nos, const idx_t* ids);

    std::shared_ptr<const ManifoldBlocks> blocks_;
    std::shared_ptr<ScannerPool> scanners_;
};

// The rows (of count training rows) train_encoder trains the codec on: a seeded sample of at most limit, all of them
// in order when fewer.
std::vector<uint32_t>
codec_training_sample(size_t count, size_t limit = IndexIVFTieredQ::default_training_rows);

void
write_index_tieredq(const IndexIVFTieredQ& index, faiss::IOWriter* writer);
// The returned index owns its quantizer.
std::unique_ptr<IndexIVFTieredQ>
read_index_tieredq(faiss::IOReader* reader);

}  // namespace knowhere::ivf_tieredq
