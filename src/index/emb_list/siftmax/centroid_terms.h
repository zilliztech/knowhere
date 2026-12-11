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

#include <array>

#include "scoring.h"
#include "simd/hook.h"

namespace knowhere::siftmax {

struct CentroidRoundoff {
    // Relative bound for a FP32 product and accumulation per coordinate.
    float dot = 0;

    // Relative allowance for the FP32 norms and norm identity operations.
    float norm_identity = 0;

    // Absolute allowance for flushed subnormal dot-product intermediates.
    float dot_floor = 0;

    // Absolute allowance for flushed subnormal direct-distance intermediates.
    float distance_floor = 0;

    // Multiplicative bound for direct FP32 squared distance.
    float direct_inflation = 0;
};

#if defined(__aarch64__) && defined(__GNUC__)
// Allow GCC to inline the scalar helper into the ARM table traversal.
[[gnu::visibility("hidden")]]
#endif
CentroidTerms
MakeCentroidTerms(const float* query, const float* center, size_t dim, VectorNorm query_norm, VectorNorm center_norm,
                  float dot, const CentroidRoundoff& error);

inline constexpr size_t kCentroidQueryBatchSize = 4;
using CentroidQueryBatch = std::array<const float*, kCentroidQueryBatchSize>;
using CentroidDotBatch = std::array<float, kCentroidQueryBatchSize>;

template <typename ScoreBatch>
void
FillQueryCentroidTerms(const TokenStore& store, const PreparedQuery& query, std::span<const uint32_t> used,
                       std::span<const VectorNorm> query_norms, std::span<CentroidTerms> terms,
                       const CentroidRoundoff& error, ScoreBatch score_batch) {
    const size_t dim = store.rotation->d_out;
    const size_t width = used.size();
    const size_t query_count = query.tokens.size();

    // Reuse each centroid across query rows while preserving the row-major layout used by the scanner.
    for (size_t slot = 0; slot < width; ++slot) {
        const uint32_t id = used[slot];
        const float* center = store.rotated_centroids.data() + id * dim;
        const auto center_norm = store.centroid_norms[id];
        size_t q = 0;
        for (; q + kCentroidQueryBatchSize <= query_count; q += kCentroidQueryBatchSize) {
            const CentroidQueryBatch rows{
                query.tokens[q].rotated_vector.data(), query.tokens[q + 1].rotated_vector.data(),
                query.tokens[q + 2].rotated_vector.data(), query.tokens[q + 3].rotated_vector.data()};
            CentroidDotBatch dots;
            faiss::cppcontrib::knowhere::fvec_inner_product_batch_4(center, rows[0], rows[1], rows[2], rows[3], dim,
                                                                    dots[0], dots[1], dots[2], dots[3]);
            const auto batch = score_batch(rows, center, dim, query_norms.data() + q, center_norm, dots, error);
            for (size_t i = 0; i < batch.size(); ++i) {
                terms[(q + i) * width + slot] = batch[i];
            }
        }
        for (; q < query_count; ++q) {
            const float* row = query.tokens[q].rotated_vector.data();
            const float dot = faiss::cppcontrib::knowhere::fvec_inner_product(row, center, dim);
            terms[q * width + slot] = MakeCentroidTerms(row, center, dim, query_norms[q], center_norm, dot, error);
        }
    }
}

#if defined(__x86_64__)
// The four-lane arithmetic uses AVX-512VL. Keep the table traversal and scalar tails shared.
void
FillQueryCentroidTermsAvx512(const TokenStore& store, const PreparedQuery& query, std::span<const uint32_t> used,
                             std::span<const VectorNorm> query_norms, std::span<CentroidTerms> terms,
                             const CentroidRoundoff& error);
#elif defined(__aarch64__)
void
FillQueryCentroidTermsNeon(const TokenStore& store, const PreparedQuery& query, std::span<const uint32_t> used,
                           std::span<const VectorNorm> query_norms, std::span<CentroidTerms> terms,
                           const CentroidRoundoff& error);
#endif

}  // namespace knowhere::siftmax
