// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#pragma once

#include <faiss/utils/simd_levels.h>

#include <limits>
#include <span>

#include "scoring.h"

namespace knowhere::siftmax {

struct PackedSignRow {
    // First packed block in the document.
    const uint8_t* blocks = nullptr;

    // Block stride including the lane factor suffix.
    size_t stride = 0;

    // Number of sign bytes per token.
    size_t sign_bytes = 0;

    // Centroids indexed by real document token, excluding padding.
    std::span<const uint32_t> centroid_ids;

    // Multiplier for the sign error radius in the reference pair gate.
    float radius_scale = 0;
};

inline PackedSignRow
GetPackedSignRow(const TokenStore& store, size_t doc) {
    const size_t first = store.doc_token_offsets[doc];
    const size_t count = store.doc_token_offsets[doc + 1] - first;
    const size_t stride = store.BlockBytes();
    const auto* blocks = store.sign_blocks.data() + store.doc_block_offsets[doc] * stride;
    return {blocks, stride, store.SignBytes(), std::span(store.centroid_ids).subspan(first, count),
            store.PairRadiusScale()};
}

inline bool
HasPackedSignTerms(const TokenStore& store, const QueryToken& query, CentroidLookup centroids) {
    constexpr size_t lut_entries = 16;
    return centroids.row != nullptr && query.packed_lut.size() == 2 * store.SignBytes() * lut_entries &&
           query.rotated_vector.size() == static_cast<size_t>(store.rotation->d_out);
}

// Widen the reduced bounds in the generic translation unit.
ScoreBounds
MergeWidenedSignBounds(ScoreBounds bounds, ScoreBounds raw);

ScoreBounds
ScoreSignRowScalar(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
                   ScoreBounds bounds);

#if defined(__x86_64__)
inline bool
IsAvx512SignScan(faiss::SIMDLevel level) {
    return level == faiss::SIMDLevel::AVX512 || level == faiss::SIMDLevel::AVX512_VPOPCNT ||
           level == faiss::SIMDLevel::AVX512_SPR;
}

inline bool
CanGatherCentroidTerms(const TokenStore& store) {
    // Gather offsets are signed and each centroid slot holds three floats.
    return store.centroid_norms.size() <= std::numeric_limits<int32_t>::max() / 3;
}

ScoreBounds
ScoreSignRowAvx512(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
                   ScoreBounds bounds);
// Write gates for lanes strictly above the entry cutoff and return their bit mask.
uint32_t
ScoreReferenceGateMaskAvx512(PackedSignRow row, size_t first, const QueryToken& query, CentroidLookup centroids,
                             float best, std::span<float, TokenStore::kBlockSize> gates);
#elif defined(__aarch64__)
inline bool
IsNeonSignScan(faiss::SIMDLevel level) {
    return level == faiss::SIMDLevel::ARM_NEON || level == faiss::SIMDLevel::ARM_SVE;
}

ScoreBounds
ScoreSignRowNeon(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
                 ScoreBounds bounds);
// Write gates for lanes strictly above the entry cutoff and return their bit mask.
uint32_t
ScoreReferenceGateMaskNeon(PackedSignRow row, size_t first, const QueryToken& query, CentroidLookup centroids,
                           float best, std::span<float, TokenStore::kBlockSize> gates);
#endif

}  // namespace knowhere::siftmax
