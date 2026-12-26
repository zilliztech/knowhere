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

// ManifoldBlocks: a TieredQ codec with one TieredQFastBlocks per manifold.
// A multi-manifold codec (automatic local PCA) encodes each row with one manifold's sub-codec, and fast blocks scan
// rows of one sub-codec only. So each IVF list holds rows of a single manifold, the one nearest its centroid (as
// TieredQ's own IVF assigns lists), stored in that manifold's blocks as the sub-codec's encode() rows.
// Rows crossing the Faiss interface are the codec's encode() rows: their centroid id names the manifold, so the codec
// decodes and scores them without knowing their list. A single-manifold codec is its own only manifold and its rows
// pass through unchanged.
// Fine tiers (inner product): a manifold's blocks hold its sub-codec's fast-scan prefix rows, and each stored row keeps
// fine_bytes(manifold) more bytes in a fine array beside its block; reads join the two back into codec rows.
#pragma once

#include <tieredq/tieredq.h>
#include <tieredq/tieredq_blocks.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace knowhere::ivf_tieredq {

class ManifoldBlocks {
 public:
    // Rows of one manifold gathered per encode() step, bounding its scratch copies of the input.
    static constexpr size_t encode_chunk_rows = size_t(1) << 14;

    // formats: persisted block formats, one per manifold; empty for this CPU's.
    explicit ManifoldBlocks(const tq::TieredQ& codec, const std::vector<uint32_t>& formats = {});

    const tq::TieredQ&
    codec() const {
        return codec_;
    }
    size_t
    manifolds() const {
        return blocks_.size();
    }
    const tq::TieredQFastBlocks&
    blocks(size_t manifold) const {
        return *blocks_[manifold];
    }
    std::vector<uint32_t>
    formats() const;
    // The manifold nearest each of count rows (e.g. list centroids).
    std::vector<uint8_t>
    assign(const float* rows, size_t count) const;

    // Codec rows of count vectors, row i encoded by the sub-codec of manifolds[i].
    void
    encode(const float* x, size_t count, const uint8_t* manifolds, uint8_t* rows) const;
    // Bytes of a row's fine array entry in a manifold (0 without fine tiers); fine arrays keep
    // TieredQFastBlocks::fine_read_slack readable bytes past their last entry.
    size_t
    fine_bytes(size_t manifold) const {
        return blocks_[manifold]->fine_bytes();
    }
    // Stores a codec row in slot of a manifold's block laid out for capacity documents and its fine array. A row of
    // another manifold is decoded and encoded again by this one.
    void
    write_row(size_t manifold, uint8_t* block, uint8_t* fine, size_t capacity, size_t slot, const uint8_t* row) const;
    // Codec rows of slots[0..count) of a manifold's block laid out for capacity documents and its fine array.
    void
    read_rows(size_t manifold, const uint8_t* block, const uint8_t* fine, size_t capacity, const uint32_t* slots,
              size_t count, uint8_t* rows) const;

    // Resident model memory: the codec plus the copies the blocks keep of multi-manifold sub-codecs.
    size_t
    memory_bytes() const;

 private:
    bool
    multi() const {
        return blocks_.size() > 1;
    }
    uint32_t
    manifold_of(const uint8_t* row) const;
    // Codec row <-> the sub-codec's encode() row of its manifold (multi-manifold codecs only).
    void
    to_local(const uint8_t* row, uint8_t* local) const;
    void
    to_global(size_t manifold, const uint8_t* local, uint8_t* row) const;

    tq::TieredQ codec_;
    std::vector<std::unique_ptr<const tq::TieredQFastBlocks>> blocks_;
};

}  // namespace knowhere::ivf_tieredq
