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

#include "scoring.h"

#include <faiss/impl/RaBitQUtils.h>

#include <cstring>
#include <stdexcept>

#include "builder.h"

namespace knowhere::siftmax {

void
PrepareQuery(std::span<const float> query_tokens, const TokenStore& store, PreparedQuery& query) {
    if (store.rotation == nullptr || query_tokens.empty()) {
        throw std::invalid_argument("SiftMax requires a built store and a nonempty query");
    }
    const size_t input_dim = store.rotation->d_in;
    ValidateUnitRows(query_tokens, input_dim);

    PreparedQuery prepared;
    prepared.tokens.resize(query_tokens.size() / input_dim);
    for (size_t i = 0; i < prepared.tokens.size(); ++i) {
        auto& row = prepared.tokens[i].rotated_vector;
        row.resize(store.rotation->d_out);
        store.rotation->apply_noalloc(1, query_tokens.data() + i * input_dim, row.data());
    }
    query = std::move(prepared);
}

float
ScoreRefinedToken(const TokenStore& store, size_t doc_id, size_t token_in_doc, const QueryToken& query,
                  RefinementScratch& scratch, CentroidLookup centroids) {
    if (doc_id >= store.doc_token_offsets.size() - 1 ||
        token_in_doc >= store.doc_token_offsets[doc_id + 1] - store.doc_token_offsets[doc_id]) {
        throw std::out_of_range("Invalid SiftMax document or token position");
    }
    const size_t dim = store.rotation->d_out;
    if (query.rotated_vector.size() != dim) {
        throw std::invalid_argument("SiftMax rotated query dimension mismatch");
    }

    const size_t token = store.doc_token_offsets[doc_id] + token_in_doc;
    const size_t block = store.doc_block_offsets[doc_id] + token_in_doc / TokenStore::kBlockSize;
    const size_t lane = token_in_doc % TokenStore::kBlockSize;
    scratch.signs.resize(store.SignBytes());
    faiss::rabitq_utils::unpack_sign_bits_from_packed(store.sign_blocks.data() + block * store.BlockBytes(),
                                                      TokenStore::kBlockSize, 2 * store.SignBytes(), lane,
                                                      store.BlockBytes(), scratch.signs.data());

    const uint32_t centroid = store.centroid_ids[token];
    const float* center = store.rotated_centroids.data() + centroid * dim;
    scratch.residual.resize(dim);
    float query_center_ip = 0;
    if (centroids.row != nullptr) {
        query_center_ip = centroids.row[centroids.slots[centroid]].ip;
        for (size_t j = 0; j < dim; ++j) {
            scratch.residual[j] = query.rotated_vector[j] - center[j];
        }
    } else {
        for (size_t j = 0; j < dim; ++j) {
            scratch.residual[j] = query.rotated_vector[j] - center[j];
            query_center_ip += query.rotated_vector[j] * center[j];
        }
    }

    const size_t stride = store.RefinementBytes();
    const uint8_t* record = store.refinement_records.data() + token * stride;
    faiss::rabitq_utils::ExtraBitsFactors factors;
    std::memcpy(&factors, record + stride - sizeof(factors), sizeof(factors));
    return faiss::rabitq_utils::compute_full_multibit_distance(scratch.signs.data(), record, factors,
                                                               scratch.residual.data(), query_center_ip, dim,
                                                               store.bits - 1, faiss::METRIC_INNER_PRODUCT);
}

}  // namespace knowhere::siftmax
