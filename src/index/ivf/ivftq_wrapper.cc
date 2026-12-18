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

#include "index/ivf/ivftq_wrapper.h"

#include <algorithm>
#include <cmath>

#include "faiss/IndexFlat.h"
#include "index/ivf/tieredq/index_ivf_tieredq.h"

namespace knowhere {

namespace {
// TieredQ codes take at most 8 bits per dimension.
constexpr double max_bits_per_dimension = 8.0;
}  // namespace

IndexIVFTieredQWrapper::IndexIVFTieredQWrapper(std::unique_ptr<ivf_tieredq::IndexIVFTieredQ>&& index_in)
    : Index{index_in->d, index_in->metric_type}, index{std::move(index_in)} {
    ntotal = index->ntotal;
    is_trained = index->is_trained;
}

IndexIVFTieredQWrapper::~IndexIVFTieredQWrapper() = default;

expected<std::unique_ptr<IndexIVFTieredQWrapper>>
IndexIVFTieredQWrapper::create(faiss::idx_t d, size_t nlist, const IvfTieredQConfig& cfg, faiss::MetricType metric) {
    if (metric != faiss::METRIC_L2 && metric != faiss::METRIC_INNER_PRODUCT) {
        return expected<std::unique_ptr<IndexIVFTieredQWrapper>>::Err(Status::invalid_metric_type,
                                                                      "IVF_TIEREDQ supports L2, IP and COSINE");
    }
    const double bits_per_dimension = std::min<double>(cfg.tq_bits.value(), max_bits_per_dimension);
    const auto code_bits = static_cast<uint32_t>(std::max<double>(1.0, std::round(bits_per_dimension * double(d))));

    auto quantizer = std::make_unique<faiss::IndexFlat>(d, metric);
    auto ivf = std::make_unique<ivf_tieredq::IndexIVFTieredQ>(quantizer.get(), d, nlist, code_bits, metric);
    ivf->own_fields = true;
    ivf->manifolds = static_cast<uint32_t>(cfg.tq_manifolds.value());
    quantizer.release();
    return std::make_unique<IndexIVFTieredQWrapper>(std::move(ivf));
}

void
IndexIVFTieredQWrapper::serialize(faiss::IOWriter* writer) const {
    ivf_tieredq::write_index_tieredq(*index, writer);
}

std::unique_ptr<IndexIVFTieredQWrapper>
IndexIVFTieredQWrapper::deserialize(faiss::IOReader* reader) {
    return std::make_unique<IndexIVFTieredQWrapper>(ivf_tieredq::read_index_tieredq(reader));
}

void
IndexIVFTieredQWrapper::train(faiss::idx_t n, const float* x) {
    index->train(n, x);
    is_trained = index->is_trained;
}

void
IndexIVFTieredQWrapper::add(faiss::idx_t n, const float* x) {
    index->add(n, x);
    ntotal = index->ntotal;
}

void
IndexIVFTieredQWrapper::search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances, faiss::idx_t* labels,
                               const faiss::SearchParameters* params) const {
    index->search(n, x, k, distances, labels, params);
}

void
IndexIVFTieredQWrapper::range_search(faiss::idx_t n, const float* x, float radius, faiss::RangeSearchResult* result,
                                     const faiss::SearchParameters* params) const {
    index->range_search(n, x, radius, result, params);
}

void
IndexIVFTieredQWrapper::reset() {
    index->reset();
    ntotal = 0;
}

size_t
IndexIVFTieredQWrapper::get_nlist() const {
    return index->nlist;
}

size_t
IndexIVFTieredQWrapper::size() const {
    if (!index->is_trained) {
        return 0;
    }
    const size_t centroid_bytes = size_t(index->quantizer->ntotal) * size_t(index->d) * sizeof(float);
    return index->storage_bytes() + centroid_bytes;
}

}  // namespace knowhere
