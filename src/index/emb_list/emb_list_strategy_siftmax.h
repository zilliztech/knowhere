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

#include <memory>

namespace faiss {
struct Index;
}  // namespace faiss

namespace knowhere {
class IndexNode;

// Attach an inner-product Flat index to a built or loaded SiftMax node. Its rows follow compact document order.
// A zero-row index supplies no candidates. Pass nullptr to detach and restore the full-document scan.
// Assign between searches and detach before modifying the Faiss index. On failure the current index stays installed.
bool
assign_external_dense_index_for_siftmax(IndexNode& node, const std::shared_ptr<faiss::Index>& external_index);
}  // namespace knowhere
