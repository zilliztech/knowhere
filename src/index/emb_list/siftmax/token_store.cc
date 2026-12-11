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

#include <faiss/impl/RaBitQuantizer.h>
#include <faiss/impl/fast_scan/fast_scan.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "builder.h"

namespace knowhere::siftmax {
namespace {

// Pack one block directly from Faiss records. Its sign prefix has the standard PQ4 interleave;
// its suffix stores the three base factors per lane. Extra codes and factors use logical token IDs.
void
PackBlock(TokenStore& store, size_t block_id, size_t first, size_t count, const float* rotated, const uint8_t* records,
          size_t code_size) {
    const size_t dim = store.rotation->d_out;
    const size_t sign_bytes = store.SignBytes();
    const size_t lanes = TokenStore::kBlockSize;
    const size_t refinement_bytes = store.RefinementBytes();
    uint8_t* block = store.sign_blocks.data() + block_id * store.BlockBytes();
    faiss::pq4_pack_codes(records, count, (dim + 3) / 4, lanes, lanes, 2 * sign_bytes, block, code_size);

    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
    for (size_t lane = 0; lane < count; ++lane) {
        const size_t token = first + lane;
        const uint8_t* code = records + lane * code_size;
        faiss::rabitq_utils::SignBitFactorsWithError base;
        std::memcpy(&base, code + sign_bytes, sizeof(base));
        const float* center = store.rotated_centroids.data() + store.centroid_ids[token] * dim;
        SignFactors factors;
        factors.multiplier = base.dp_multiplier * inv_sqrt_dim;
        factors.error_factor = base.f_error;
        for (size_t j = 0; j < dim; ++j) {
            const float w =
                faiss::rabitq_utils::extract_bit_standard(code, j) ? factors.multiplier : -factors.multiplier;
            factors.centroid_offset += (rotated[lane * dim + j] - center[j] - w) * center[j];
        }
        std::memcpy(block + lanes * sign_bytes + lane * sizeof(factors), &factors, sizeof(factors));
        std::memcpy(store.refinement_records.data() + token * refinement_bytes, code + sign_bytes + sizeof(base),
                    refinement_bytes);
    }
}

}  // namespace

void
ValidateRaBitQBits(size_t bits) {
    if (bits < kMinRaBitQBits || bits > kMaxRaBitQBits) {
        throw std::invalid_argument("SiftMax requires 2 through 9 total RaBitQ bits per coordinate");
    }
}

VectorNorm
ComputeVectorNorm(std::span<const float> row) {
    float squared = 0;
    for (const float value : row) {
        squared += value * value;
    }
    return {.squared = squared, .length = std::sqrt(squared)};
}

void
TokenStore::PrepareCentroidNorms() {
    const size_t dim = rotation->d_out;
    centroid_norms.resize(rotated_centroids.size() / dim);
    for (size_t i = 0; i < centroid_norms.size(); ++i) {
        centroid_norms[i] = ComputeVectorNorm(std::span(rotated_centroids).subspan(i * dim, dim));
    }
}

size_t
TokenStore::SignBytes() const {
    return (static_cast<size_t>(rotation->d_out) + 7) / 8;
}

size_t
TokenStore::BlockBytes() const {
    return kBlockSize * (SignBytes() + sizeof(SignFactors));
}

size_t
TokenStore::RefinementBytes() const {
    return (static_cast<size_t>(rotation->d_out) * (bits - 1) + 7) / 8 + sizeof(faiss::rabitq_utils::ExtraBitsFactors);
}

TokenStore
EncodeTokenStore(const CorpusView& corpus, const ClusteringResult& clusters,
                 std::unique_ptr<faiss::VectorTransform> rotation, size_t bits) {
    ValidateRaBitQBits(bits);
    corpus.Validate();
    clusters.Validate(corpus);
    if (rotation == nullptr || !rotation->is_trained || std::cmp_not_equal(rotation->d_in, corpus.dimension) ||
        rotation->d_out < rotation->d_in) {
        throw std::invalid_argument("SiftMax requires an initialized IP-preserving rotation for the input dimension");
    }
    const auto* linear = dynamic_cast<const faiss::LinearTransform*>(rotation.get());
    if (linear != nullptr && (!linear->is_orthonormal || linear->have_bias)) {
        throw std::invalid_argument("SiftMax linear rotations must be orthonormal and bias-free");
    }

    TokenStore store;
    store.bits = bits;
    store.rotation = std::move(rotation);
    const size_t dim = store.rotation->d_out;
    const size_t centers = clusters.centroids.size() / corpus.dimension;
    store.rotated_centroids.resize(centers * dim);
    store.rotation->apply_noalloc(centers, clusters.centroids.data(), store.rotated_centroids.data());
    store.PrepareCentroidNorms();
    store.centroid_ids = clusters.token_centroid_ids;
    store.doc_token_offsets.assign(corpus.doc_token_offsets.begin(), corpus.doc_token_offsets.end());
    store.doc_block_offsets.reserve(store.doc_token_offsets.size());
    for (size_t doc = 1; doc < store.doc_token_offsets.size(); ++doc) {
        const size_t size = store.doc_token_offsets[doc] - store.doc_token_offsets[doc - 1];
        store.doc_block_offsets.push_back(store.doc_block_offsets.back() +
                                          (size + TokenStore::kBlockSize - 1) / TokenStore::kBlockSize);
    }
    store.sign_blocks.resize(store.doc_block_offsets.back() * store.BlockBytes());
    store.refinement_records.resize(store.centroid_ids.size() * store.RefinementBytes());

    const faiss::RaBitQuantizer quantizer(dim, faiss::METRIC_INNER_PRODUCT, bits);
    const size_t batch = std::min(TokenStore::kBlockSize, store.centroid_ids.size());
    std::vector<float> rotated(batch * dim);
    std::vector<uint8_t> records(batch * quantizer.code_size);
    for (size_t doc = 0; doc + 1 < store.doc_token_offsets.size(); ++doc) {
        size_t block = store.doc_block_offsets[doc];
        const size_t end = store.doc_token_offsets[doc + 1];
        for (size_t first = store.doc_token_offsets[doc]; first < end; first += TokenStore::kBlockSize) {
            const size_t count = std::min(TokenStore::kBlockSize, end - first);
            store.rotation->apply_noalloc(count, corpus.tokens.data() + first * corpus.dimension, rotated.data());
            for (size_t lane = 0; lane < count; ++lane) {
                const float* center = store.rotated_centroids.data() + store.centroid_ids[first + lane] * dim;
                quantizer.compute_codes_core(rotated.data() + lane * dim, records.data() + lane * quantizer.code_size,
                                             1, center);
            }
            PackBlock(store, block++, first, count, rotated.data(), records.data(), quantizer.code_size);
        }
    }
    return store;
}

TokenStore
BuildTokenStore(const CorpusView& corpus, size_t centroid_count, std::unique_ptr<faiss::VectorTransform> rotation,
                size_t bits) {
    ValidateRaBitQBits(bits);
    ClusteringResult clusters;
    ClusterTokens(corpus, centroid_count, clusters);
    RefineCentroids(corpus, clusters);
    return EncodeTokenStore(corpus, clusters, std::move(rotation), bits);
}

}  // namespace knowhere::siftmax
