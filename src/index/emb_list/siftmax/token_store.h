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

#include <faiss/VectorTransform.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace knowhere::siftmax {

// Stored after the packed signs, in lane order within each block.
struct SignFactors {
    // Coefficient of the dot product between the query and the unnormalized +/-1 signs.
    float multiplier = 0;

    // Query-independent correction for the common (uncentered) query table.
    float centroid_offset = 0;

    // Multiply by the query-to-centroid distance for the sign estimate's error radius.
    float error_factor = 0;
};

struct VectorNorm {
    // Squared length accumulated once in FP32.
    float squared = 0;

    // Length used to bound FP32 inner-product error.
    float length = 0;
};

VectorNorm
ComputeVectorNorm(std::span<const float> row);

// Faiss multi-bit records contain a sign estimate, an error factor and 1–8 refinement bits.
inline constexpr int kMinRaBitQBits = 2;
inline constexpr int kMaxRaBitQBits = 9;
inline constexpr int kDefaultRaBitQBits = 4;

void
ValidateRaBitQBits(size_t bits);

// Document-major storage shared by the builder and reranker. Both offset arrays include an end sentinel.
struct TokenStore {
    // Total RaBitQ bits per coordinate, including the sign bit.
    size_t bits = kDefaultRaBitQBits;

    // Scale the coarse radius for the authors' multi-bit pair gate.
    float
    PairRadiusScale() const {
        return 1.0f / (1u << (bits - 1));
    }

    // Number of token lanes in one Faiss PQ4 block.
    static constexpr size_t kBlockSize = 32;

    // Owns the initialized rotation used for build and search. Input rows have d_in coordinates, codes use d_out.
    std::unique_ptr<faiss::VectorTransform> rotation;

    // Rotated centroids in centroid ID order, with rotation->d_out coordinates per centroid.
    std::vector<float> rotated_centroids;

    // Derived norms in centroid ID order, prepared on both build and load.
    std::vector<VectorNorm> centroid_norms;

    // Prefix sums of real token counts, used to locate each document in the refinement stream.
    std::vector<size_t> doc_token_offsets{0};

    // Prefix sums of packed block counts, including the final partial block of each document.
    std::vector<size_t> doc_block_offsets{0};

    // Centroid ID for each real token in document order.
    std::vector<uint32_t> centroid_ids;

    // Document-major FastScan blocks with packed sign bits and base factors for 32 lanes each.
    std::vector<uint8_t> sign_blocks;

    // Fixed-size extra-bit records indexed by logical token position, excluding padding lanes.
    std::vector<uint8_t> refinement_records;

    void
    PrepareCentroidNorms();

    // Byte widths for one flat sign code, a padded block including factors, and one real token's refinement.
    size_t
    SignBytes() const;

    size_t
    BlockBytes() const;

    size_t
    RefinementBytes() const;
};

}  // namespace knowhere::siftmax
