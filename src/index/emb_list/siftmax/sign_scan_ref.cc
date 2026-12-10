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

#include <algorithm>
#include <array>

#include "sign_scan.h"

namespace knowhere::siftmax {

ScoreBounds
ScoreSignRowScalar(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
                   ScoreBounds bounds) {
    const size_t blocks = store.doc_block_offsets[doc_id + 1] - store.doc_block_offsets[doc_id];

    std::array<SignScore, TokenStore::kBlockSize> lanes;
    for (size_t block = 0; block < blocks; ++block) {
        const size_t count = ScoreSignBlock(store, doc_id, block, query, lanes, centroids);
        for (const auto& lane : std::span(lanes).first(count)) {
            bounds.lower = std::max(bounds.lower, lane.bounds.lower);
            bounds.upper = std::max(bounds.upper, lane.bounds.upper);
        }
    }
    return bounds;
}

}  // namespace knowhere::siftmax
