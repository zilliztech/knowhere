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
#include <string>

#include "faiss/Index.h"
#include "faiss/cppcontrib/knowhere/IVFIteratorWorkspace.h"
#include "faiss/cppcontrib/knowhere/IndexRefine.h"
#include "index/ivf/ivf_config.h"
#include "knowhere/expected.h"
#include "knowhere/operands.h"

namespace faiss {
struct IOReader;
struct IOWriter;
}  // namespace faiss

namespace knowhere {

namespace ivf_tieredq {
struct IndexIVFTieredQ;
}

/// Wrapper for IVF_TIEREDQ: owns either
///   * ivf_tieredq::IndexIVFTieredQ directly, or
///   * faiss::cppcontrib::knowhere::IndexRefine wrapping ivf_tieredq::IndexIVFTieredQ.
///
/// Faiss's index reader cannot know IndexIVFTieredQ, so the wrapper serializes the base index itself
/// (write_index_tieredq / read_index_tieredq) followed by an optional knowhere IndexRefine payload.
/// Knowhere's Faiss fork stays untouched.
struct IndexIVFTieredQWrapper : faiss::Index {
    std::unique_ptr<faiss::Index> index;

    explicit IndexIVFTieredQWrapper(std::unique_ptr<faiss::Index>&& index_in);
    ~IndexIVFTieredQWrapper() override;

    static expected<std::unique_ptr<IndexIVFTieredQWrapper>>
    create(faiss::idx_t d, size_t nlist, const IvfTieredQConfig& cfg, DataFormatEnum raw_data_format,
           faiss::MetricType metric);

    void
    serialize(faiss::IOWriter* writer) const;
    static std::unique_ptr<IndexIVFTieredQWrapper>
    deserialize(faiss::IOReader* reader, int io_flags = 0);
    static std::unique_ptr<IndexIVFTieredQWrapper>
    deserialize_from_file(const std::string& filename, bool enable_mmap);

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
    void
    reconstruct(faiss::idx_t key, float* recons) const override;
    void
    merge_from(faiss::Index& otherIndex, faiss::idx_t add_id) override;
    faiss::DistanceComputer*
    get_distance_computer() const override;

    /// The underlying IndexIVFTieredQ (unwrapping optional IndexRefine).
    ivf_tieredq::IndexIVFTieredQ*
    get_ivf_index();
    const ivf_tieredq::IndexIVFTieredQ*
    get_ivf_index() const;

    /// Optional IndexRefine wrapper, or nullptr when unrefined.
    faiss::cppcontrib::knowhere::IndexRefine*
    get_refine_index();
    const faiss::cppcontrib::knowhere::IndexRefine*
    get_refine_index() const;

    /// True when a lossless flat (fp32) refine index is attached.
    bool
    has_flat_refine() const;

    size_t
    get_nlist() const;
    /// Logical storage bytes: lists, codec, coarse centroids, and optional refine storage.
    size_t
    size() const;
};

/// Iterator workspace for IndexIVFTieredQWrapper.
/// Delegates coarse probing and list scanning to IVFBaseIteratorWorkspace and optionally attaches a refine
/// DistanceComputer when IndexRefine is present.
struct IVFTieredQIteratorWorkspace : faiss::cppcontrib::knowhere::IVFIteratorWorkspace {
    const IndexIVFTieredQWrapper* wrapper;
    std::unique_ptr<faiss::cppcontrib::knowhere::IVFBaseIteratorWorkspace> inner;

    IVFTieredQIteratorWorkspace(const IndexIVFTieredQWrapper* wrapper, const float* query_data,
                                const faiss::cppcontrib::knowhere::IVFSearchParameters* params);

    void
    next_batch(size_t current_backup_count) override;
};

}  // namespace knowhere
