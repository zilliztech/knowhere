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

#include "builder.h"

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace knowhere::siftmax {

void
ValidateUnitRows(std::span<const float> rows, size_t dimension) {
    if (dimension == 0 || dimension > std::numeric_limits<int>::max() || rows.size() % dimension != 0) {
        throw std::invalid_argument("SiftMax requires complete token rows and a positive Faiss dimension");
    }

    for (size_t offset = 0; offset < rows.size(); offset += dimension) {
        const auto row = rows.subspan(offset, dimension);
        double squared_norm = 0;
        for (const double value : row) {
            squared_norm += value * value;
        }
        if (!std::isfinite(squared_norm) || std::abs(squared_norm - 1.0) > kUnitSquaredNormTolerance) {
            throw std::invalid_argument("SiftMax requires finite unit token vectors");
        }
    }
}

void
CorpusView::Validate() const {
    ValidateUnitRows(tokens, dimension);
    if (doc_token_offsets.empty() || doc_token_offsets.front() != 0 ||
        doc_token_offsets.back() != tokens.size() / dimension ||
        !std::is_sorted(doc_token_offsets.begin(), doc_token_offsets.end())) {
        throw std::invalid_argument("SiftMax document offsets must partition the token rows");
    }
}

void
ClusteringResult::Validate(const CorpusView& corpus) const {
    if (corpus.dimension == 0 || centroids.empty() || centroids.size() % corpus.dimension != 0 ||
        !std::all_of(centroids.begin(), centroids.end(), [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("Invalid SiftMax centroid matrix");
    }

    const size_t count = centroids.size() / corpus.dimension;
    if (token_centroid_ids.size() != corpus.tokens.size() / corpus.dimension ||
        std::any_of(token_centroid_ids.begin(), token_centroid_ids.end(),
                    [count](uint32_t id) { return id >= count; })) {
        throw std::invalid_argument("Invalid SiftMax token assignments");
    }
}

void
ClusterTokens(const CorpusView& corpus, size_t centroid_count, ClusteringResult& clusters) {
    corpus.Validate();
    const size_t rows = corpus.tokens.size() / corpus.dimension;
    if (centroid_count == 0 || centroid_count > rows || centroid_count > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid SiftMax cluster count");
    }

    faiss::Clustering clustering(corpus.dimension, centroid_count);
    faiss::IndexFlatL2 index(corpus.dimension);
    clustering.train(rows, corpus.tokens.data(), index);

    // Assign against the final centers, including rows outside Faiss's training sample.
    ClusteringResult result;
    result.centroids = std::move(clustering.centroids);
    result.token_centroid_ids.reserve(rows);
    std::vector<faiss::idx_t> labels(std::min<size_t>(rows, 4096));
    for (size_t begin = 0; begin < rows; begin += labels.size()) {
        const size_t count = std::min(labels.size(), rows - begin);
        index.assign(count, corpus.tokens.data() + begin * corpus.dimension, labels.data());
        for (size_t i = 0; i < count; ++i) {
            if (labels[i] < 0 || std::cmp_greater_equal(labels[i], centroid_count)) {
                throw std::runtime_error("Faiss returned an invalid SiftMax cluster assignment");
            }
            result.token_centroid_ids.push_back(static_cast<uint32_t>(labels[i]));
        }
    }
    clusters = std::move(result);
}

void
RefineCentroids(const CorpusView& corpus, ClusteringResult& clusters) {
    corpus.Validate();
    clusters.Validate(corpus);
    const size_t dim = corpus.dimension;
    const size_t count = clusters.centroids.size() / dim;
    std::vector<size_t> populations(count);
    std::vector<double> vector_sums(clusters.centroids.size());
    std::vector<double> norm_sums(count);

    for (size_t i = 0; i < clusters.token_centroid_ids.size(); ++i) {
        const size_t id = clusters.token_centroid_ids[i];
        ++populations[id];
        for (size_t j = 0; j < dim; ++j) {
            const double value = corpus.tokens[i * dim + j];
            vector_sums[id * dim + j] += value;
            norm_sums[id] += value * value;
        }
    }

    for (size_t id = 0; id < count; ++id) {
        if (populations[id] == 0) {
            continue;
        }

        auto mean = std::span(vector_sums).subspan(id * dim, dim);
        for (double& value : mean) {
            value /= populations[id];
        }
        const double m2 = std::inner_product(mean.begin(), mean.end(), mean.begin(), 0.0);
        const double second_moment = norm_sums[id] / populations[id];

        // The optimum lies at t * mean. The derivative divided by 2 * ||mean||²
        // is increasing on [0,1] for unit input rows, with opposite signs at the endpoints.
        double low = 0;
        double high = 1;
        for (int iteration = 0; iteration < 48; ++iteration) {
            const double t = std::midpoint(low, high);
            const double slope = ((2 * t - 3) * m2 * t + second_moment + 1) * t - 1;
            if (slope < 0) {
                low = t;
            } else {
                high = t;
            }
        }

        const double scale = std::midpoint(low, high);
        for (size_t j = 0; j < dim; ++j) {
            clusters.centroids[id * dim + j] = static_cast<float>(mean[j] * scale);
        }
    }
}

}  // namespace knowhere::siftmax
