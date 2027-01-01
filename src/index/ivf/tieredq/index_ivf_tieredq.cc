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

// IndexIVFTieredQ: codec training, encoding, TieredQ block lists and their maintenance.
#include "index/ivf/tieredq/index_ivf_tieredq.h"

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/mapped_io.h>
#include <faiss/invlists/DirectMap.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "index/ivf/tieredq/list_scanner.h"

// The overrides repeat Faiss's default arguments.
// NOLINTBEGIN(google-default-arguments)
namespace knowhere::ivf_tieredq {

namespace {
// TieredQ's own builds train the codec on this seeded sample, so the same rows give the same codec.
constexpr uint64_t training_seed = 0;
constexpr uint32_t maximum_centroids = 256;
// Rows assigned per step of add(), bounding the assignment's scratch; codes of the whole add are kept so each list
// grows once.
constexpr idx_t assign_chunk_rows = static_cast<idx_t>(1) << 20;
// Lists past capacity grow by half (amortized appends); lists shrunk below half their capacity give it back.
constexpr size_t growth_divisor = 2;
constexpr size_t shrink_divisor = 2;

// TieredQ trains and encodes on its own thread pool; Knowhere limits build threads through OpenMP.
void
follow_openmp_threads() {
    tq::set_num_threads(static_cast<size_t>(omp_get_max_threads()));
}

size_t
round_up(size_t value, size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}
}  // namespace

std::vector<uint32_t>
codec_training_sample(size_t count, size_t limit) {
    std::vector<uint32_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0u);
    if (count > limit) {
        std::shuffle(ids.begin(), ids.end(), std::mt19937_64(training_seed));
    }
    ids.resize(std::min(count, limit));
    return ids;
}

TieredQInvertedLists::TieredQInvertedLists(size_t nlist_in, std::shared_ptr<const ManifoldBlocks> blocks_in,
                                           const std::vector<uint8_t>& list_manifolds)
    : InvertedLists(nlist_in, blocks_in->codec().bytes_per_vector()), blocks(std::move(blocks_in)), lists(nlist_in) {
    FAISS_THROW_IF_NOT_MSG(list_manifolds.size() == nlist_in, "one manifold per list");
    for (size_t list = 0; list < nlist_in; ++list) {
        FAISS_THROW_IF_NOT_MSG(list_manifolds[list] < blocks->manifolds(), "list manifold out of range");
        lists[list].manifold = list_manifolds[list];
    }
}

TieredQInvertedLists::~TieredQInvertedLists() = default;

void
TieredQInvertedLists::attach_mmap(std::shared_ptr<faiss::MmappedFileMappingOwner> owner, bool wide_ids) {
    FAISS_THROW_IF_NOT_MSG(owner != nullptr, "mmap owner must not be null");
    mmap_owner_ = std::move(owner);
    wide_ids_ = wide_ids;
}

std::vector<uint8_t>
TieredQInvertedLists::manifolds() const {
    std::vector<uint8_t> out;
    out.reserve(lists.size());
    for (const auto& list : lists) {
        out.push_back(list.manifold);
    }
    return out;
}

size_t
TieredQInvertedLists::list_size(size_t list_no) const {
    if (is_mmap()) {
        return lists[list_no].mmap_count;
    }
    return wide_ids_ ? lists[list_no].wide_ids.size() : lists[list_no].narrow_ids.size();
}

const idx_t*
TieredQInvertedLists::get_ids(size_t list_no) const {
    if (wide_ids_) {
        return wide_ids_data(list_no);
    }
    const size_t count = list_size(list_no);
    auto* ids = new idx_t[count];
    if (count > 0) {
        const uint32_t* src = narrow_ids_data(list_no);
        std::copy(src, src + count, ids);
    }
    return ids;
}

void
TieredQInvertedLists::release_ids(size_t, const idx_t* ids) const {
    if (!wide_ids_) {
        delete[] ids;
    }
}

idx_t
TieredQInvertedLists::get_single_id(size_t list_no, size_t offset) const {
    FAISS_THROW_IF_NOT(offset < list_size(list_no));
    return wide_ids_ ? wide_ids_data(list_no)[offset] : static_cast<idx_t>(narrow_ids_data(list_no)[offset]);
}

void
TieredQInvertedLists::admit_ids(const idx_t* ids, size_t n) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    const auto fits_narrow = [](idx_t id) { return std::in_range<uint32_t>(id); };
    if (wide_ids_ || std::all_of(ids, ids + n, fits_narrow)) {
        return;
    }
    use_wide_ids();
}

void
TieredQInvertedLists::use_wide_ids() {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    if (wide_ids_) {
        return;
    }
    for (auto& list : lists) {
        list.wide_ids.assign(list.narrow_ids.begin(), list.narrow_ids.end());
        std::vector<uint32_t>().swap(list.narrow_ids);
    }
    wide_ids_ = true;
}

std::vector<idx_t>
TieredQInvertedLists::ids(size_t list_no) const {
    const size_t count = list_size(list_no);
    if (count == 0) {
        return {};
    }
    if (wide_ids_) {
        const idx_t* src = wide_ids_data(list_no);
        return {src, src + count};
    }
    const uint32_t* src = narrow_ids_data(list_no);
    return {src, src + count};
}

void
TieredQInvertedLists::append_ids(size_t list_no, const idx_t* ids, size_t n) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    auto& list = lists[list_no];
    if (wide_ids_) {
        list.wide_ids.insert(list.wide_ids.end(), ids, ids + n);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        list.narrow_ids.push_back(static_cast<uint32_t>(ids[i]));
    }
}

void
TieredQInvertedLists::set_ids(size_t list_no, size_t offset, const idx_t* ids, size_t n) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    auto& list = lists[list_no];
    if (wide_ids_) {
        std::copy_n(ids, n, list.wide_ids.begin() + offset);
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        list.narrow_ids[offset + i] = static_cast<uint32_t>(ids[i]);
    }
}

void
TieredQInvertedLists::reserve_ids(size_t list_no, size_t n) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    if (wide_ids_) {
        lists[list_no].wide_ids.reserve(n);
    } else {
        lists[list_no].narrow_ids.reserve(n);
    }
}

const uint8_t*
TieredQInvertedLists::get_single_code(size_t list_no, size_t offset) const {
    FAISS_THROW_IF_NOT(offset < list_size(list_no));
    auto* row = new uint8_t[code_size];
    const uint32_t slot = static_cast<uint32_t>(offset);
    read_rows(list_no, &slot, 1, row);
    return row;
}

void
TieredQInvertedLists::release_codes(size_t list_no, const uint8_t* codes) const {
    if (codes != block_data(list_no)) {
        delete[] codes;
    }
}

std::vector<uint8_t>
TieredQInvertedLists::rows(size_t list_no) const {
    const size_t size = list_size(list_no);
    std::vector<uint8_t> out(size * code_size);
    if (size == 0) {
        return out;
    }
    std::vector<uint32_t> slots(size);
    std::iota(slots.begin(), slots.end(), 0u);
    read_rows(list_no, slots.data(), slots.size(), out.data());
    return out;
}

void
TieredQInvertedLists::write_row(size_t list_no, size_t slot, const uint8_t* row) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    auto& list = lists[list_no];
    blocks->write_row(list.manifold, list.block.data(), list.fine.data(), list.capacity, slot, row);
}

void
TieredQInvertedLists::read_rows(size_t list_no, const uint32_t* slots, size_t count, uint8_t* rows) const {
    const auto& list = lists[list_no];
    blocks->read_rows(list.manifold, block_data(list_no), fine_data(list_no), list.capacity, slots, count, rows);
}

void
TieredQInvertedLists::set_capacity(size_t list_no, size_t rows_wanted) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    auto& list = lists[list_no];
    const size_t capacity = round_up(rows_wanted, capacity_granularity);
    const size_t size = list_size(list_no);
    if (capacity == list.capacity) {
        return;
    }
    FAISS_THROW_IF_NOT(capacity >= size);
    // The layout depends on the capacity, so live rows move by decoding and rewriting them.
    const auto kept = rows(list_no);
    faiss::AlignedTableTightAlloc<uint8_t, ListBlocks::alignment> block(
        blocks->blocks(list.manifold).block_bytes(capacity));
    std::memset(block.data(), 0, block.nbytes());
    const size_t fine_bytes = blocks->blocks(list.manifold).fine_bytes();
    std::vector<uint8_t> fine(fine_bytes ? capacity * fine_bytes + ListBlocks::fine_read_slack : 0);
    for (size_t slot = 0; slot < size; ++slot) {
        blocks->write_row(list.manifold, block.data(), fine.data(), capacity, slot, kept.data() + slot * code_size);
    }
    std::swap(list.block.ptr, block.ptr);
    std::swap(list.block.numel, block.numel);
    list.fine.swap(fine);
    list.capacity = capacity;
}

// Faiss calls add_entries serially; update_entries runs per list in parallel (DirectMap::remove_ids) with ids
// already stored, so admitting them never switches the width there.
size_t
TieredQInvertedLists::add_entries(size_t list_no, size_t n_entry, const idx_t* ids, const uint8_t* codes) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    admit_ids(ids, n_entry);
    auto& list = lists[list_no];
    const size_t offset = list_size(list_no);
    if (offset + n_entry > list.capacity) {
        set_capacity(list_no, std::max(offset + n_entry, list.capacity + list.capacity / growth_divisor));
    }
    append_ids(list_no, ids, n_entry);
    for (size_t i = 0; i < n_entry; ++i) {
        write_row(list_no, offset + i, codes + i * code_size);
    }
    return offset;
}

void
TieredQInvertedLists::update_entries(size_t list_no, size_t offset, size_t n_entry, const idx_t* ids,
                                     const uint8_t* codes) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    FAISS_THROW_IF_NOT(offset + n_entry <= list_size(list_no));
    admit_ids(ids, n_entry);
    set_ids(list_no, offset, ids, n_entry);
    for (size_t i = 0; i < n_entry; ++i) {
        write_row(list_no, offset + i, codes + i * code_size);
    }
}

// Slots past the new size keep stale rows, which scans of the first list_size() slots skip.
void
TieredQInvertedLists::resize(size_t list_no, size_t new_size) {
    FAISS_THROW_IF_NOT_MSG(!is_mmap(), "TieredQInvertedLists is read-only (mmap)");
    auto& list = lists[list_no];
    if (new_size > list.capacity) {
        set_capacity(list_no, new_size);
    }
    if (wide_ids_) {
        list.wide_ids.resize(new_size);
    } else {
        list.narrow_ids.resize(new_size);
    }
    if (new_size < list.capacity / shrink_divisor) {
        set_capacity(list_no, new_size);
    }
}

size_t
TieredQInvertedLists::allocated_bytes() const {
    size_t bytes = 0;
    if (is_mmap()) {
        for (const auto& list : lists) {
            bytes += list.mmap_block_nbytes + list.mmap_count * blocks->blocks(list.manifold).fine_bytes() +
                     list.mmap_count * (wide_ids_ ? sizeof(idx_t) : sizeof(uint32_t));
        }
        return bytes;
    }
    for (const auto& list : lists) {
        bytes += list.block.nbytes() + list.fine.capacity() + list.narrow_ids.capacity() * sizeof(uint32_t) +
                 list.wide_ids.capacity() * sizeof(idx_t);
    }
    return bytes;
}

ListBlocks::Scanner
ScannerPool::take(size_t manifold) {
    {
        std::scoped_lock lock(mutex_);
        auto& free = free_[manifold];
        if (!free.empty()) {
            auto scanner = std::move(free.back());
            free.pop_back();
            return scanner;
        }
    }
    return ListBlocks::Scanner(blocks_->blocks(manifold));
}

void
ScannerPool::give(size_t manifold, ListBlocks::Scanner scanner) {
    std::scoped_lock lock(mutex_);
    free_[manifold].push_back(std::move(scanner));
}

IndexIVFTieredQ::IndexIVFTieredQ(faiss::Index* quantizer_in, size_t d_in, size_t nlist_in, uint32_t code_bits_in,
                                 faiss::MetricType metric)
    : IndexIVF(quantizer_in, d_in, nlist_in, 0, metric), code_bits(code_bits_in) {
    FAISS_THROW_IF_NOT_MSG(metric == faiss::METRIC_INNER_PRODUCT || metric == faiss::METRIC_L2,
                           "IndexIVFTieredQ supports inner product and L2");
    by_residual = false;
    // The codec trains in train_encoder (or comes from set_codec).
    is_trained = false;
}

IndexIVFTieredQ::IndexIVFTieredQ() {
    by_residual = false;
}

const ManifoldBlocks&
IndexIVFTieredQ::blocks() const {
    FAISS_THROW_IF_NOT_MSG(blocks_, "IndexIVFTieredQ is not trained");
    return *blocks_;
}

const tq::TieredQ&
IndexIVFTieredQ::codec() const {
    return blocks().codec();
}

TieredQInvertedLists&
IndexIVFTieredQ::lists() const {
    auto* lists = dynamic_cast<TieredQInvertedLists*>(invlists);
    FAISS_THROW_IF_NOT_MSG(lists, "IndexIVFTieredQ needs its TieredQInvertedLists");
    return *lists;
}

std::vector<uint8_t>
IndexIVFTieredQ::nearest_manifolds(const ManifoldBlocks& blocks) const {
    if (blocks.manifolds() == 1) {
        return std::vector<uint8_t>(nlist, 0);
    }
    FAISS_THROW_IF_NOT_MSG(quantizer->is_trained && std::cmp_equal(quantizer->ntotal, nlist),
                           "IndexIVFTieredQ assigns manifolds to lists of a trained quantizer");
    std::vector<float> centroids(nlist * static_cast<size_t>(d));
    quantizer->reconstruct_n(0, static_cast<idx_t>(nlist), centroids.data());
    return blocks.assign(centroids.data(), nlist);
}

void
IndexIVFTieredQ::install(std::shared_ptr<const ManifoldBlocks> blocks, std::vector<uint8_t> list_manifolds) {
    FAISS_THROW_IF_NOT_MSG(ntotal == 0, "the codec of a nonempty IndexIVFTieredQ cannot change");
    FAISS_THROW_IF_NOT_MSG(std::cmp_equal(blocks->codec().config().dimensions, d),
                           "codec dimensions differ from the index's");
    if (list_manifolds.empty()) {
        list_manifolds = nearest_manifolds(*blocks);
    }
    blocks_ = std::move(blocks);
    scanners_ = std::make_shared<ScannerPool>(blocks_);
    code_size = blocks_->codec().bytes_per_vector();
    replace_invlists(new TieredQInvertedLists(nlist, blocks_, list_manifolds), true);
}

void
IndexIVFTieredQ::set_codec(const tq::TieredQ& codec, const std::vector<uint8_t>& list_manifolds) {
    install(std::make_shared<const ManifoldBlocks>(codec), list_manifolds);
    is_trained = quantizer->is_trained && std::cmp_equal(quantizer->ntotal, nlist);
}

void
IndexIVFTieredQ::train_encoder(idx_t n, const float* x, const idx_t*) {
    follow_openmp_threads();
    auto config = tq::TieredQConfig::target_code_bits(static_cast<uint32_t>(d), code_bits);
    config.metric = metric_type == faiss::METRIC_L2 ? tq::TieredQMetric::l2 : tq::TieredQMetric::inner_product;
    config.manifolds = manifolds;
    const auto ids = codec_training_sample(static_cast<size_t>(n), training_rows);
    config.num_centroids = std::max(1u, std::min(maximum_centroids, static_cast<uint32_t>(ids.size() / 2)));
    install(std::make_shared<const ManifoldBlocks>(
                tq::TieredQ::train_sampled(config, x, static_cast<size_t>(n), ids.data(), ids.size(), training_seed)),
            {});
}

// Rows are encoded by the manifold of their list; without lists, by their nearest manifold.
void
IndexIVFTieredQ::encode_vectors(idx_t n, const float* x, const idx_t* list_nos, uint8_t* codes,
                                bool include_listno) const {
    FAISS_THROW_IF_NOT_MSG(list_nos != nullptr || !include_listno, "include_listno needs list_nos");
    std::vector<uint8_t> rows(static_cast<size_t>(n) * code_size);
    if (list_nos == nullptr) {
        codec().encode(x, static_cast<size_t>(n), rows.data());
    } else {
        const auto& lists = this->lists();
        std::vector<uint8_t> manifolds(static_cast<size_t>(n), 0);
        for (idx_t i = 0; i < n; ++i) {
            if (list_nos[i] >= 0) {
                manifolds[i] = lists.manifold(static_cast<size_t>(list_nos[i]));
            }
        }
        blocks().encode(x, static_cast<size_t>(n), manifolds.data(), rows.data());
    }
    if (!include_listno) {
        std::memcpy(codes, rows.data(), rows.size());
        return;
    }
    const size_t coarse = coarse_code_size();
    for (idx_t i = 0; i < n; ++i) {
        uint8_t* code = codes + i * (coarse + code_size);
        if (list_nos[i] < 0) {
            std::memset(code, 0, coarse + code_size);
            continue;
        }
        encode_listno(list_nos[i], code);
        std::memcpy(code + coarse, rows.data() + i * code_size, code_size);
    }
}

void
IndexIVFTieredQ::decode_vectors(idx_t n, const uint8_t* codes, const idx_t*, float* x) const {
    codec().decode(codes, static_cast<size_t>(n), x);
}

void
IndexIVFTieredQ::sa_decode(idx_t n, const uint8_t* bytes, float* x) const {
    const size_t coarse = coarse_code_size();
    std::vector<uint8_t> rows(static_cast<size_t>(n) * code_size);
    for (idx_t i = 0; i < n; ++i) {
        std::memcpy(rows.data() + i * code_size, bytes + i * (coarse + code_size) + coarse, code_size);
    }
    decode_vectors(n, rows.data(), nullptr, x);
}

void
IndexIVFTieredQ::add_codes(idx_t n, const uint8_t* codes, const idx_t* list_nos, const idx_t* ids) {
    auto& lists = this->lists();
    // Rows grouped by list, input order kept within each (a counting sort).
    std::vector<idx_t> first(nlist + 1, 0);
    for (idx_t i = 0; i < n; ++i) {
        if (list_nos[i] >= 0) {
            ++first[list_nos[i] + 1];
        }
    }
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<idx_t> order(first[nlist]);
    {
        std::vector<idx_t> next(first.begin(), first.end() - 1);
        for (idx_t i = 0; i < n; ++i) {
            if (list_nos[i] >= 0) {
                order[next[list_nos[i]]++] = i;
            }
        }
    }
    std::vector<size_t> old_size(nlist);
    lists.admit_ids(ids, static_cast<size_t>(n));
    const auto list_count = static_cast<idx_t>(nlist);
    // Lists are independent, so each thread grows and fills its own.
#pragma omp parallel for schedule(dynamic, 16)
    for (idx_t list = 0; list < list_count; ++list) {
        const idx_t begin = first[list];
        const idx_t end = first[list + 1];
        old_size[list] = lists.list_size(list);
        if (begin == end) {
            continue;
        }
        const size_t new_size = old_size[list] + static_cast<size_t>(end - begin);
        if (new_size > lists.capacity(list)) {
            lists.set_capacity(list, new_size);
        }
        lists.reserve_ids(list, new_size);
        for (idx_t r = begin; r < end; ++r) {
            const size_t slot = lists.list_size(list);
            lists.append_ids(list, &ids[order[r]], 1);
            lists.write_row(list, slot, codes + order[r] * code_size);
        }
    }
    // Hashtable maps key rows by id; array maps key them by position and reject given ids.
    faiss::DirectMapAdd map(direct_map, static_cast<size_t>(n),
                            direct_map.type == faiss::DirectMap::Hashtable ? ids : nullptr);
    for (idx_t list = 0; list < list_count; ++list) {
        for (idx_t r = first[list]; r < first[list + 1]; ++r) {
            map.add(static_cast<size_t>(order[r]), list, old_size[list] + static_cast<size_t>(r - first[list]));
        }
    }
}

void
IndexIVFTieredQ::add_core(idx_t n, const float* x, const idx_t* xids, const idx_t* precomputed_idx, void*) {
    FAISS_THROW_IF_NOT(is_trained);
    direct_map.check_can_add(xids);
    follow_openmp_threads();
    std::vector<uint8_t> codes(static_cast<size_t>(n) * code_size);
    encode_vectors(n, x, precomputed_idx, codes.data());
    std::vector<idx_t> ids(n);
    for (idx_t i = 0; i < n; ++i) {
        ids[i] = xids ? xids[i] : ntotal + i;
    }
    add_codes(n, codes.data(), precomputed_idx, ids.data());
    ntotal += n;
}

void
IndexIVFTieredQ::add_with_ids(idx_t n, const float* x, const idx_t* xids) {
    FAISS_THROW_IF_NOT(is_trained);
    std::vector<idx_t> list_nos(n);
    for (idx_t first = 0; first < n; first += assign_chunk_rows) {
        quantizer->assign(std::min(assign_chunk_rows, n - first), x + first * d, list_nos.data() + first);
    }
    add_core(n, x, xids, list_nos.data());
}

void
IndexIVFTieredQ::merge_from(faiss::Index& other_index, idx_t add_id) {
    check_compatible_for_merge(other_index);
    auto& other = static_cast<IndexIVFTieredQ&>(other_index);
    FAISS_THROW_IF_NOT_MSG(other.codec().model_id() == codec().model_id(),
                           "can only merge IndexIVFTieredQ with the same codec");
    auto& from = other.lists();
    // One add_codes call for all rows, so every list grows once.
    std::vector<uint8_t> rows;
    std::vector<idx_t> list_nos;
    std::vector<idx_t> ids;
    rows.reserve(static_cast<size_t>(other.ntotal) * code_size);
    list_nos.reserve(static_cast<size_t>(other.ntotal));
    ids.reserve(static_cast<size_t>(other.ntotal));
    for (size_t list = 0; list < nlist; ++list) {
        const size_t count = from.list_size(list);
        if (count == 0) {
            continue;
        }
        const auto list_rows = from.rows(list);
        rows.insert(rows.end(), list_rows.begin(), list_rows.end());
        list_nos.insert(list_nos.end(), count, static_cast<idx_t>(list));
        for (const idx_t id : from.ids(list)) {
            ids.push_back(id + add_id);
        }
    }
    add_codes(static_cast<idx_t>(list_nos.size()), rows.data(), list_nos.data(), ids.data());
    for (size_t list = 0; list < nlist; ++list) {
        from.resize(list, 0);
    }
    ntotal += other.ntotal;
    other.ntotal = 0;
}

size_t
IndexIVFTieredQ::remove_ids(const faiss::IDSelector& sel) {
    auto& lists = this->lists();
    if (!direct_map.no()) {
        lists.use_wide_ids();
        return IndexIVF::remove_ids(sel);
    }
    size_t removed = 0;
    const auto list_count = static_cast<idx_t>(nlist);
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : removed)
    for (idx_t list = 0; list < list_count; ++list) {
        auto ids = lists.ids(list);
        size_t live = ids.size();
        std::vector<uint8_t> row(code_size);
        for (size_t j = 0; j < live;) {
            if (!sel.is_member(ids[j])) {
                ++j;
                continue;
            }
            const uint32_t last = static_cast<uint32_t>(--live);
            ids[j] = ids[last];
            if (j == last) {
                continue;
            }
            lists.read_rows(list, &last, 1, row.data());
            lists.write_row(list, j, row.data());
        }
        if (live == ids.size()) {
            continue;
        }
        removed += ids.size() - live;
        lists.set_ids(list, 0, ids.data(), live);
        lists.resize(list, live);
    }
    ntotal -= static_cast<idx_t>(removed);
    return removed;
}

void
IndexIVFTieredQ::reconstruct_from_offset(int64_t list_no, int64_t offset, float* recons) const {
    faiss::InvertedLists::ScopedCodes row(invlists, static_cast<size_t>(list_no), static_cast<size_t>(offset));
    const idx_t list = list_no;
    decode_vectors(1, row.get(), &list, recons);
}

size_t
IndexIVFTieredQ::storage_bytes() const {
    return blocks().memory_bytes() + lists().allocated_bytes();
}

void
IndexIVFTieredQ::search_preassigned(idx_t n, const float* x, idx_t k, const idx_t* assign, const float* centroid_dis,
                                    float* distances, idx_t* labels, bool store_pairs,
                                    const faiss::IVFSearchParameters* params, faiss::IndexIVFStats* stats) const {
    const auto& manifold_blocks = blocks();
    if (!manifold_blocks.fine_tiers()) {
        IndexIVF::search_preassigned(n, x, k, assign, centroid_dis, distances, labels, store_pairs, params, stats);
        return;
    }
    FineSearchParameters fine;
    if (params != nullptr) {
        static_cast<faiss::SearchParametersIVF&>(fine) = *params;
    } else {
        fine.nprobe = nprobe;
        fine.max_codes = max_codes;
    }
    // The depth follows the rows a query is expected to scan, not the whole index.
    const double probed_share = std::min(1.0, static_cast<double>(fine.nprobe) / static_cast<double>(nlist));
    const auto scanned_rows =
        std::max(static_cast<size_t>(k), static_cast<size_t>(std::ceil(static_cast<double>(ntotal) * probed_share)));
    for (size_t m = 0; m < manifold_blocks.manifolds(); ++m) {
        fine.candidates =
            std::max(fine.candidates, manifold_blocks.blocks(m).candidate_depth(static_cast<size_t>(k), scanned_rows));
    }
    IndexIVF::search_preassigned(n, x, k, assign, centroid_dis, distances, labels, store_pairs, &fine, stats);
}

faiss::InvertedListScanner*
IndexIVFTieredQ::get_InvertedListScanner(bool store_pairs, const faiss::IDSelector* sel,
                                         const faiss::IVFSearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(scanners_, "IndexIVFTieredQ is not trained");
    const auto* fine = dynamic_cast<const FineSearchParameters*>(params);
    return new ListScanner(*this, scanners_, store_pairs, sel, fine ? fine->candidates : 0);
}

}  // namespace knowhere::ivf_tieredq
// NOLINTEND(google-default-arguments)
