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

#include "builder.h"
#include "reranker.h"

namespace knowhere::siftmax {

struct ScalarTokenScore {
    // Inner product from the sign code alone.
    float sign_ip = 0;

    // Probabilistic IP error radius of the sign estimate before any LUT rounding.
    float sign_radius = 0;

    // Inner product from the complete multi-bit code.
    float refined_ip = 0;
};

// Exhaustive unit-vector IP reference. Each row is one unpadded Faiss record in original token order.
class ScalarReference {
 public:
    // Run L2 clustering, refine its fixed assignments, and build with a seeded square rotation.
    static ScalarReference
    Train(const CorpusView& corpus, size_t centroid_count, int rotation_seed, size_t bits = kDefaultRaBitQBits);

    // Import final centers and original assignments verbatim. The row-major rotation R has NumPy's X @ R convention.
    static ScalarReference
    FromFrozen(const CorpusView& corpus, ClusteringResult clusters, std::span<const float> row_rotation,
               size_t bits = kDefaultRaBitQBits);

    // Expose one complete record by its original corpus row for arithmetic comparisons.
    std::span<const uint8_t>
    Code(size_t token_id) const;

    // Score a single unrotated query token against one original token ID.
    ScalarTokenScore
    Score(std::span<const float> query_token, size_t token_id) const;

    // Score every token pair for one query. Equal scores keep first-stage order. Skip empty documents and duplicates.
    std::vector<RankedDocument>
    Rerank(std::span<const float> query, std::span<const size_t> candidates, size_t k) const;

 private:
    ScalarReference(const CorpusView& corpus, ClusteringResult clusters,
                    std::unique_ptr<faiss::VectorTransform> rotation, size_t bits);

    ScalarTokenScore
    ScoreRotated(std::span<const float> query, size_t token_id, std::span<float> residual) const;

    // Same orthogonal map for document tokens, centroids and query tokens.
    std::unique_ptr<faiss::VectorTransform> rotation_;

    // Center coordinates in the encoded space, in original cluster order.
    std::vector<float> centers_;

    // Original token row to fixed cluster ID.
    std::vector<uint32_t> assignments_;

    // Logical token boundaries, including the end sentinel.
    std::vector<size_t> offsets_;

    // Total bits per coordinate in each Faiss record.
    size_t bits_;

    // Byte width of a multi-bit Faiss record including both sets of score factors.
    size_t code_size_ = 0;

    // Consecutive records with no document tail padding.
    std::vector<uint8_t> codes_;
};

}  // namespace knowhere::siftmax
