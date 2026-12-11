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

#include <faiss/impl/io.h>
#include <faiss/index_io.h>

#include <cstdint>
#include <stdexcept>

#include "token_store.h"

namespace knowhere::siftmax {

// Immediately after StoreHeader, version 0 stores one faiss::VectorTransform followed by the rotated centroids.
inline constexpr uint32_t kRotationVersion = 0;

inline void
WriteRotation(const faiss::VectorTransform& rotation, faiss::IOWriter& writer) {
    if (writer(&kRotationVersion, sizeof(kRotationVersion), 1) != 1) {
        throw std::runtime_error("could not write SiftMax rotation version");
    }

    faiss::write_VectorTransform(&rotation, &writer);
}

// Version 1 of the strategy payload inside EMB_LIST_META. Both native and benchmark writers use this layout.
struct StoreHeader {
    // SiftMax strategy format version.
    uint64_t version = 1;

    // Total RaBitQ bits per token coordinate.
    uint64_t bits = kDefaultRaBitQBits;

    // ColBERT token dimension.
    uint64_t dim = 0;

    // Number of rotated centroids.
    uint64_t centers = 0;

    // Number of compact documents, including empty documents.
    uint64_t docs = 0;

    // Number of unpadded document tokens.
    uint64_t tokens = 0;

    // One when a separate Faiss candidate index accompanies this store, including a zero-row index.
    uint64_t has_dense_index = 0;
};
static_assert(sizeof(StoreHeader) == 7 * sizeof(uint64_t));

inline StoreHeader
MakeStoreHeader(const TokenStore& store, bool has_dense_index) {
    const auto dim = static_cast<uint64_t>(store.rotation->d_in);
    return {.bits = store.bits,
            .dim = dim,
            .centers = store.rotated_centroids.size() / dim,
            .docs = store.doc_token_offsets.size() - 1,
            .tokens = store.centroid_ids.size(),
            .has_dense_index = has_dense_index};
}

}  // namespace knowhere::siftmax
