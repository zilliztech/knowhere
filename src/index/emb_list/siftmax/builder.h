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

#include <limits>

#include "token_store.h"

namespace knowhere::siftmax {

// Borrowed row-major token embeddings and document boundaries. Offsets count tokens.
struct CorpusView {
    // Flattened document embeddings with one row per token, in document order.
    std::span<const float> tokens;

    // Document i occupies token rows [offsets[i], offsets[i + 1]).
    std::span<const size_t> doc_token_offsets;

    // Number of float coordinates in each token row.
    size_t dimension = 0;

    // Validate document boundaries and the unit-vector IP contract.
    void
    Validate() const;
};

// Centroids start in input coordinates. Each token keeps its initial assignment through refinement and encoding.
struct ClusteringResult {
    // Centroid coordinates in cluster ID order, refined in place before rotation.
    std::vector<float> centroids;

    // Initial cluster assignment for each corpus token, retained through encoding.
    std::vector<uint32_t> token_centroid_ids;

    // Check the center matrix and one in-range assignment per original token.
    void
    Validate(const CorpusView& corpus) const;
};

inline constexpr double kUnitSquaredNormTolerance = 0.001;

// Outward-rounded Cauchy-Schwarz bound for the inner product of two accepted input rows.
inline constexpr float kUnitIpLimit =
    static_cast<float>(1 + kUnitSquaredNormTolerance) + std::numeric_limits<float>::epsilon();

// Accept finite FP32 rows within 0.001 of unit squared norm, including widened FP16 rows.
void
ValidateUnitRows(std::span<const float> rows, size_t dimension);

// Initialize with faiss::Clustering and IndexFlatL2, then assign each corpus token to an initial centroid.
void
ClusterTokens(const CorpusView& corpus, size_t centroid_count, ClusteringResult& clusters);

// Update the centroid positions for tighter RaBitQ bounds using statistics from the fixed assignments.
void
RefineCentroids(const CorpusView& corpus, ClusteringResult& clusters);

// Use fixed final centers and assignments in input coordinates; transfer ownership of the initialized isometry.
TokenStore
EncodeTokenStore(const CorpusView& corpus, const ClusteringResult& clusters,
                 std::unique_ptr<faiss::VectorTransform> rotation, size_t bits = kDefaultRaBitQBits);

// Train and tune the centers before encoding with the same fixed assignments.
TokenStore
BuildTokenStore(const CorpusView& corpus, size_t centroid_count, std::unique_ptr<faiss::VectorTransform> rotation,
                size_t bits = kDefaultRaBitQBits);

}  // namespace knowhere::siftmax
