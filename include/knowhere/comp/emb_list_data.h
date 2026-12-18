// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License

#pragma once

#include <cstddef>
#include <vector>

namespace knowhere {

struct EmbListCandidates {
    // Ranked compact document IDs for each query list. An empty row selects no documents.
    std::vector<std::vector<std::size_t>> rows;
};

inline constexpr const char* kEmbListCandidatesField = "emb_list_candidates";
inline constexpr const char* kEmbListDenseVectorsField = "emb_list_dense_vectors";

}  // namespace knowhere
