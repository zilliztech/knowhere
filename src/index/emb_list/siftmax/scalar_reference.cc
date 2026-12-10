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

#include "scalar_reference.h"

#include <faiss/impl/RaBitQuantizer.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace knowhere::siftmax {

ScalarReference
ScalarReference::Train(const CorpusView& corpus, size_t centroid_count, int rotation_seed, size_t bits) {
    ValidateRaBitQBits(bits);
    ClusteringResult clusters;
    ClusterTokens(corpus, centroid_count, clusters);
    RefineCentroids(corpus, clusters);

    auto rotation = std::make_unique<faiss::RandomRotationMatrix>(corpus.dimension, corpus.dimension);
    rotation->init(rotation_seed);
    return ScalarReference(corpus, std::move(clusters), std::move(rotation), bits);
}

ScalarReference
ScalarReference::FromFrozen(const CorpusView& corpus, ClusteringResult clusters, std::span<const float> row_rotation,
                            size_t bits) {
    ValidateRaBitQBits(bits);
    corpus.Validate();
    clusters.Validate(corpus);
    const size_t dim = corpus.dimension;
    if (row_rotation.size() / dim != dim || row_rotation.size() % dim != 0 ||
        !std::all_of(row_rotation.begin(), row_rotation.end(), [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("Invalid frozen SiftMax rotation matrix");
    }

    auto rotation = std::make_unique<faiss::LinearTransform>(dim, dim);
    rotation->A.resize(row_rotation.size());
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            rotation->A[j * dim + i] = row_rotation[i * dim + j];
        }
    }
    rotation->set_is_orthonormal();
    if (!rotation->is_orthonormal) {
        throw std::invalid_argument("Frozen SiftMax rotation must preserve inner products");
    }
    rotation->is_trained = true;
    return ScalarReference(corpus, std::move(clusters), std::move(rotation), bits);
}

ScalarReference::ScalarReference(const CorpusView& corpus, ClusteringResult clusters,
                                 std::unique_ptr<faiss::VectorTransform> rotation, size_t bits)
    : rotation_(std::move(rotation)),
      centers_(clusters.centroids.size()),
      assignments_(std::move(clusters.token_centroid_ids)),
      offsets_(corpus.doc_token_offsets.begin(), corpus.doc_token_offsets.end()),
      bits_(bits) {
    const size_t dim = corpus.dimension;
    rotation_->apply_noalloc(centers_.size() / dim, clusters.centroids.data(), centers_.data());
    const faiss::RaBitQuantizer quantizer(dim, faiss::METRIC_INNER_PRODUCT, bits_);
    code_size_ = quantizer.code_size;
    if (assignments_.size() > codes_.max_size() / code_size_) {
        throw std::length_error("SiftMax codes exceed the maximum allocation size");
    }
    codes_.resize(assignments_.size() * code_size_);

    const size_t batch_size = std::min<size_t>(assignments_.size(), 256);
    std::vector<float> rotated(batch_size * dim);
    for (size_t begin = 0; begin < assignments_.size(); begin += batch_size) {
        const size_t count = std::min(batch_size, assignments_.size() - begin);
        rotation_->apply_noalloc(count, corpus.tokens.data() + begin * dim, rotated.data());
        for (size_t i = 0; i < count; ++i) {
            const size_t token = begin + i;
            const float* center = centers_.data() + assignments_[token] * dim;
            quantizer.compute_codes_core(rotated.data() + i * dim, codes_.data() + token * code_size_, 1, center);
        }
    }
}

std::span<const uint8_t>
ScalarReference::Code(size_t token_id) const {
    if (token_id >= assignments_.size()) {
        throw std::out_of_range("Invalid SiftMax token ID");
    }
    return std::span(codes_).subspan(token_id * code_size_, code_size_);
}

ScalarTokenScore
ScalarReference::ScoreRotated(std::span<const float> query, size_t token_id, std::span<float> residual) const {
    const auto code = Code(token_id);
    const size_t dim = query.size();
    const size_t sign_bytes = (dim + 7) / 8;
    const float* center = centers_.data() + assignments_[token_id] * dim;

    faiss::rabitq_utils::SignBitFactorsWithError sign;
    faiss::rabitq_utils::ExtraBitsFactors extra;
    std::memcpy(&sign, code.data() + sign_bytes, sizeof(sign));
    std::memcpy(&extra, code.data() + code.size() - sizeof(extra), sizeof(extra));
    const uint8_t* extra_code = code.data() + sign_bytes + sizeof(sign);

    float signed_dot = 0;
    float query_norm_sq = 0;
    float residual_norm_sq = 0;
    float query_center_ip = 0;
    for (size_t i = 0; i < dim; ++i) {
        residual[i] = query[i] - center[i];
        signed_dot += faiss::rabitq_utils::extract_bit_standard(code.data(), i) ? residual[i] : -residual[i];
        query_norm_sq += query[i] * query[i];
        residual_norm_sq += residual[i] * residual[i];
        query_center_ip += query[i] * center[i];
    }

    // Faiss stores ||v-c||² - ||v||² in its IP record. Undo the L2-to-IP conversion
    // before adding the dot with the unit-length sign direction.
    ScalarTokenScore result;
    result.sign_ip = 0.5f * (query_norm_sq - residual_norm_sq - sign.or_minus_c_l2sqr) +
                     sign.dp_multiplier * signed_dot / std::sqrt(static_cast<float>(dim));
    result.sign_radius = sign.f_error * std::sqrt(residual_norm_sq);
    result.refined_ip = faiss::rabitq_utils::compute_full_multibit_distance<faiss::SIMDLevel::NONE>(
        code.data(), extra_code, extra, residual.data(), query_center_ip, dim, bits_ - 1, faiss::METRIC_INNER_PRODUCT);
    return result;
}

ScalarTokenScore
ScalarReference::Score(std::span<const float> query_token, size_t token_id) const {
    const size_t dim = rotation_->d_in;
    if (query_token.size() != dim) {
        throw std::invalid_argument("SiftMax Score requires one query token");
    }
    ValidateUnitRows(query_token, dim);
    std::vector<float> rotated(dim);
    std::vector<float> residual(dim);
    rotation_->apply_noalloc(1, query_token.data(), rotated.data());
    return ScoreRotated(rotated, token_id, residual);
}

std::vector<RankedDocument>
ScalarReference::Rerank(std::span<const float> query, std::span<const size_t> candidates, size_t k) const {
    const size_t dim = rotation_->d_in;
    ValidateUnitRows(query, dim);
    if (query.empty()) {
        throw std::invalid_argument("SiftMax MaxSim requires at least one query token");
    }
    if (k == 0 || candidates.empty()) {
        return {};
    }

    std::vector<float> rotated(query.size());
    rotation_->apply_noalloc(query.size() / dim, query.data(), rotated.data());
    std::vector<float> residual(dim);
    std::vector<RankedDocument> results;
    std::unordered_set<size_t> seen;
    for (const size_t doc : candidates) {
        if (doc >= offsets_.size() - 1) {
            throw std::out_of_range("Invalid SiftMax candidate document ID");
        }
        if (offsets_[doc] == offsets_[doc + 1] || !seen.insert(doc).second) {
            continue;
        }

        float sum = 0;
        for (size_t q = 0; q < rotated.size(); q += dim) {
            float best = std::numeric_limits<float>::lowest();
            const auto row = std::span(rotated).subspan(q, dim);
            for (size_t token = offsets_[doc]; token < offsets_[doc + 1]; ++token) {
                best = std::max(best, ScoreRotated(row, token, residual).refined_ip);
            }
            sum += best;
        }
        results.push_back({doc, sum});
    }

    std::stable_sort(results.begin(), results.end(),
                     [](const RankedDocument& a, const RankedDocument& b) { return a.maxsim > b.maxsim; });
    results.resize(std::min(k, results.size()));
    return results;
}

}  // namespace knowhere::siftmax
