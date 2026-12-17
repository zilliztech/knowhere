// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#pragma once

#include <cstddef>
#include <memory>

#include "faiss/Index.h"
#include "index/ivf/ivf_config.h"
#include "knowhere/expected.h"

namespace faiss {
struct IOReader;
struct IOWriter;
}  // namespace faiss

namespace knowhere {

namespace ivf_tieredq {
struct IndexIVFTieredQ;
}

/// Wrapper for IVF_TIEREDQ: an ivf_tieredq::IndexIVFTieredQ (a faiss::IndexIVF over TieredQ blocks) with a flat
/// coarse quantizer it owns.
///
/// Faiss's index reader cannot know this type, so the wrapper serializes the index itself (serialize/deserialize),
/// storing the quantizer inside with core faiss::write_index. Knowhere's Faiss fork stays untouched.
struct IndexIVFTieredQWrapper : faiss::Index {
    std::unique_ptr<ivf_tieredq::IndexIVFTieredQ> index;

    explicit IndexIVFTieredQWrapper(std::unique_ptr<ivf_tieredq::IndexIVFTieredQ>&& index_in);
    ~IndexIVFTieredQWrapper() override;

    static expected<std::unique_ptr<IndexIVFTieredQWrapper>>
    create(faiss::idx_t d, size_t nlist, const IvfTieredQConfig& cfg, faiss::MetricType metric);

    void
    serialize(faiss::IOWriter* writer) const;
    static std::unique_ptr<IndexIVFTieredQWrapper>
    deserialize(faiss::IOReader* reader);

    void
    train(faiss::idx_t n, const float* x) override;
    void
    add(faiss::idx_t n, const float* x) override;
    void
    search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances, faiss::idx_t* labels,
           const faiss::SearchParameters* params) const override;
    void
    range_search(faiss::idx_t n, const float* x, float radius, faiss::RangeSearchResult* result,
                 const faiss::SearchParameters* params) const override;
    void
    reset() override;

    /// The IVF index; its cp sets the coarse clustering before training.
    ivf_tieredq::IndexIVFTieredQ*
    get_ivf_index() {
        return index.get();
    }
    const ivf_tieredq::IndexIVFTieredQ*
    get_ivf_index() const {
        return index.get();
    }
    size_t
    get_nlist() const;
    /// Bytes held in memory: lists, codec and the coarse centroids.
    size_t
    size() const;
};

}  // namespace knowhere
