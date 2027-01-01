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

// ManifoldBlocks: per-manifold fast blocks and the row conversions between the codec and its sub-codecs. The layout
// mirrors TieredQ's multi-manifold encode(): a codec row is the sub-codec's code bytes zero-padded to the codec's
// code_bytes(), then the metadata with the centroid id offset by manifold * local_centroids_stride().
#include "index/ivf/tieredq/manifold_blocks.h"

#include <faiss/impl/FaissAssert.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace knowhere::ivf_tieredq {

namespace {
// Metadata after the centroid id (scale and correction), copied unchanged between codec and sub-codec rows.
constexpr size_t trailing_metadata_bytes = tq::TieredQ::metadata_bytes - 1;
constexpr size_t max_manifolds = static_cast<size_t>(std::numeric_limits<uint8_t>::max()) + 1;

}  // namespace

ManifoldBlocks::ManifoldBlocks(const tq::TieredQ& codec) : codec_(codec) {
    const size_t count = codec_.manifolds();
    FAISS_THROW_IF_NOT_MSG(count <= max_manifolds, "IndexIVFTieredQ supports at most 256 manifolds");
    blocks_.reserve(count);
    for (size_t m = 0; m < count; ++m) {
        blocks_.push_back(std::make_unique<const ListBlocks>(codec_.manifold(m)));
    }
}

bool
ManifoldBlocks::fine_tiers() const {
    return std::any_of(blocks_.begin(), blocks_.end(), [](const auto& blocks) { return blocks->fine_bytes() != 0; });
}

std::vector<uint8_t>
ManifoldBlocks::assign(const float* rows, size_t count) const {
    std::vector<uint8_t> out(count, 0);
    if (!multi() || count == 0) {
        return out;
    }
    std::vector<uint32_t> nearest(count);
    codec_.assign_manifolds(rows, count, nearest.data());
    for (size_t i = 0; i < count; ++i) {
        out[i] = static_cast<uint8_t>(nearest[i]);
    }
    return out;
}

uint32_t
ManifoldBlocks::manifold_of(const uint8_t* row) const {
    return codec_.manifold_of_centroid(row[codec_.code_bytes()]);
}

void
ManifoldBlocks::to_local(const uint8_t* row, uint8_t* local) const {
    const size_t code_bytes = codec_.code_bytes();
    const size_t sub_code_bytes = codec_.manifold(manifold_of(row)).code_bytes();
    std::memcpy(local, row, sub_code_bytes);
    local[sub_code_bytes] = codec_.local_centroid(row[code_bytes]);
    std::memcpy(local + sub_code_bytes + 1, row + code_bytes + 1, trailing_metadata_bytes);
}

void
ManifoldBlocks::to_global(size_t manifold, const uint8_t* local, uint8_t* row) const {
    const size_t code_bytes = codec_.code_bytes();
    const size_t sub_code_bytes = codec_.manifold(manifold).code_bytes();
    std::memcpy(row, local, sub_code_bytes);
    std::memset(row + sub_code_bytes, 0, code_bytes - sub_code_bytes);
    row[code_bytes] = static_cast<uint8_t>(manifold * codec_.local_centroids_stride() + local[sub_code_bytes]);
    std::memcpy(row + code_bytes + 1, local + sub_code_bytes + 1, trailing_metadata_bytes);
}

void
ManifoldBlocks::encode(const float* x, size_t count, const uint8_t* manifolds, uint8_t* rows) const {
    if (!multi()) {
        codec_.encode(x, count, rows);
        return;
    }
    const size_t d = codec_.config().dimensions;
    const size_t stride = codec_.bytes_per_vector();
    std::vector<std::vector<size_t>> groups(blocks_.size());
    for (size_t i = 0; i < count; ++i) {
        groups[manifolds[i]].push_back(i);
    }
    for (size_t m = 0; m < groups.size(); ++m) {
        const auto& members = groups[m];
        if (members.empty()) {
            continue;
        }
        const auto& sub = codec_.manifold(m);
        const size_t sub_stride = sub.bytes_per_vector();
        const size_t chunk_capacity = std::min(members.size(), encode_chunk_rows);
        std::vector<float> gathered(chunk_capacity * d);
        std::vector<uint8_t> local(chunk_capacity * sub_stride);
        for (size_t first = 0; first < members.size(); first += encode_chunk_rows) {
            const size_t chunk_rows = std::min(encode_chunk_rows, members.size() - first);
            const size_t* chunk = members.data() + first;
            for (size_t i = 0; i < chunk_rows; ++i) {
                std::memcpy(gathered.data() + i * d, x + chunk[i] * d, d * sizeof(float));
            }
            sub.encode(gathered.data(), chunk_rows, local.data());
            for (size_t i = 0; i < chunk_rows; ++i) {
                to_global(m, local.data() + i * sub_stride, rows + chunk[i] * stride);
            }
        }
    }
}

void
ManifoldBlocks::write_row(size_t manifold, uint8_t* block, uint8_t* fine, size_t capacity, size_t slot,
                          const uint8_t* row) const {
    const auto& blocks = *blocks_[manifold];
    if (!multi()) {
        blocks.write_row(block, fine, capacity, slot, row);
        return;
    }
    const auto& sub = blocks.codec();
    // Per thread, as this runs once per stored row.
    thread_local std::vector<uint8_t> local;
    local.resize(sub.bytes_per_vector());
    if (manifold_of(row) == manifold) {
        to_local(row, local.data());
    } else {
        std::vector<float> decoded(codec_.config().dimensions);
        codec_.decode(row, 1, decoded.data());
        sub.encode(decoded.data(), 1, local.data());
    }
    blocks.write_row(block, fine, capacity, slot, local.data());
}

void
ManifoldBlocks::read_rows(size_t manifold, const uint8_t* block, const uint8_t* fine, size_t capacity,
                          const uint32_t* slots, size_t count, uint8_t* rows) const {
    const auto& blocks = *blocks_[manifold];
    if (!multi()) {
        blocks.read_rows(block, fine, capacity, slots, count, rows);
        return;
    }
    const size_t local_stride = blocks.codec().bytes_per_vector();
    const size_t stride = codec_.bytes_per_vector();
    std::vector<uint8_t> local(count * local_stride);
    blocks.read_rows(block, fine, capacity, slots, count, local.data());
    for (size_t i = 0; i < count; ++i) {
        to_global(manifold, local.data() + i * local_stride, rows + i * stride);
    }
}

size_t
ManifoldBlocks::memory_bytes() const {
    size_t bytes = codec_.memory_bytes();
    if (!multi()) {
        return bytes;
    }
    for (const auto& blocks : blocks_) {
        bytes += blocks->codec().memory_bytes();
    }
    return bytes;
}

}  // namespace knowhere::ivf_tieredq
