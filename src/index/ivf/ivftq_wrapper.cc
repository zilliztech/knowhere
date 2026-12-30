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
#include <cstdint>
#include <memory>

#include "faiss/IndexFlat.h"
#include "faiss/IndexFlatCodes.h"
#include "faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#include "faiss/impl/FaissAssert.h"
#include "faiss/impl/io.h"
#include "faiss/impl/mapped_io.h"
#include "index/ivf/tieredq/index_ivf_tieredq.h"
#include "index/refine/refine_utils.h"

namespace knowhere {

namespace {
// TieredQ codes take at most 8 bits per dimension.
constexpr double max_bits_per_dimension = 8.0;

template <class T>
void
write_pod(faiss::IOWriter* writer, T value) {
    FAISS_THROW_IF_NOT_MSG((*writer)(&value, sizeof(value), 1) == 1, "IndexIVFTieredQWrapper write failed");
}

template <class T>
T
read_pod(faiss::IOReader* reader) {
    T value;
    FAISS_THROW_IF_NOT_MSG((*reader)(&value, sizeof(value), 1) == 1, "truncated IndexIVFTieredQWrapper data");
    return value;
}
}  // namespace

IndexIVFTieredQWrapper::IndexIVFTieredQWrapper(std::unique_ptr<faiss::Index>&& index_in)
    : Index{index_in->d, index_in->metric_type}, index{std::move(index_in)} {
    ntotal = index->ntotal;
    is_trained = index->is_trained;
    verbose = index->verbose;
    metric_arg = index->metric_arg;
}

IndexIVFTieredQWrapper::~IndexIVFTieredQWrapper() = default;

expected<std::unique_ptr<IndexIVFTieredQWrapper>>
IndexIVFTieredQWrapper::create(faiss::idx_t d, size_t nlist, const IvfTieredQConfig& cfg,
                               DataFormatEnum raw_data_format, faiss::MetricType metric) {
    if (metric != faiss::METRIC_L2 && metric != faiss::METRIC_INNER_PRODUCT) {
        return expected<std::unique_ptr<IndexIVFTieredQWrapper>>::Err(Status::invalid_metric_type,
                                                                      "IVF_TIEREDQ supports L2, IP and COSINE");
    }
    const double bits_per_dimension = std::min<double>(cfg.tq_bits.value(), max_bits_per_dimension);
    const auto code_bits =
        static_cast<uint32_t>(std::max<double>(1.0, std::round(bits_per_dimension * static_cast<double>(d))));

    auto quantizer = std::make_unique<faiss::IndexFlat>(d, metric);
    auto ivf = std::make_unique<ivf_tieredq::IndexIVFTieredQ>(quantizer.get(), d, nlist, code_bits, metric);
    ivf->own_fields = true;
    ivf->manifolds = static_cast<uint32_t>(cfg.tq_manifolds.value());
    quantizer.release();

    std::unique_ptr<faiss::Index> idx_final;
    if (cfg.refine.value_or(false) && cfg.refine_type.has_value()) {
        auto final_index_cnd = pick_refine_index(raw_data_format, cfg.refine_type, std::move(ivf), d, metric);
        if (!final_index_cnd.has_value()) {
            return expected<std::unique_ptr<IndexIVFTieredQWrapper>>::Err(Status::invalid_args,
                                                                          "Invalid refine parameters");
        }
        idx_final = std::move(final_index_cnd.value());
    } else {
        idx_final = std::move(ivf);
    }

    return std::make_unique<IndexIVFTieredQWrapper>(std::move(idx_final));
}

void
IndexIVFTieredQWrapper::serialize(faiss::IOWriter* writer) const {
    const auto* ivf = get_ivf_index();
    FAISS_THROW_IF_NOT_MSG(ivf != nullptr, "IndexIVFTieredQWrapper missing base index");
    ivf_tieredq::write_index_tieredq(*ivf, writer);

    const auto* refine = get_refine_index();
    const uint8_t has_refine = refine != nullptr ? 1u : 0u;
    write_pod(writer, has_refine);
    if (refine != nullptr) {
        write_pod(writer, refine->k_factor);
        faiss::cppcontrib::knowhere::write_index(refine->refine_index, writer);
    }
}

std::unique_ptr<IndexIVFTieredQWrapper>
IndexIVFTieredQWrapper::deserialize(faiss::IOReader* reader, int io_flags) {
    auto ivf = ivf_tieredq::read_index_tieredq(reader);
    const uint8_t has_refine = read_pod<uint8_t>(reader);
    if (has_refine == 0) {
        return std::make_unique<IndexIVFTieredQWrapper>(std::move(ivf));
    }
    FAISS_THROW_IF_NOT_MSG(has_refine == 1, "invalid IndexIVFTieredQWrapper refine flag");
    const float k_factor = read_pod<float>(reader);
    std::unique_ptr<faiss::Index> refine_storage(faiss::cppcontrib::knowhere::read_index(reader, io_flags));
    FAISS_THROW_IF_NOT_MSG(
        refine_storage != nullptr && refine_storage->d == ivf->d && refine_storage->ntotal == ivf->ntotal,
        "refine index does not match IndexIVFTieredQ");

    std::unique_ptr<faiss::cppcontrib::knowhere::IndexRefine> refine;
    if (dynamic_cast<const ::faiss::IndexFlat*>(refine_storage.get()) != nullptr) {
        refine = std::make_unique<faiss::cppcontrib::knowhere::IndexRefineFlat>();
    } else {
        refine = std::make_unique<faiss::cppcontrib::knowhere::IndexRefine>();
    }
    refine->d = ivf->d;
    refine->metric_type = ivf->metric_type;
    refine->metric_arg = ivf->metric_arg;
    refine->ntotal = ivf->ntotal;
    refine->is_trained = ivf->is_trained && refine_storage->is_trained;
    refine->k_factor = k_factor;
    refine->base_index = ivf.release();
    refine->refine_index = refine_storage.release();
    refine->own_fields = true;
    refine->own_refine_index = true;
    return std::make_unique<IndexIVFTieredQWrapper>(std::move(refine));
}

std::unique_ptr<IndexIVFTieredQWrapper>
IndexIVFTieredQWrapper::deserialize_from_file(const std::string& filename, bool enable_mmap) {
    if (enable_mmap) {
        auto owner = std::make_shared<faiss::MmappedFileMappingOwner>(filename);
        faiss::MappedFileIOReader reader(owner);
        return deserialize(&reader, faiss::cppcontrib::knowhere::IO_FLAG_MMAP_IFC);
    }
    faiss::FileIOReader reader(filename.c_str());
    return deserialize(&reader, 0);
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

void
IndexIVFTieredQWrapper::reconstruct(faiss::idx_t key, float* recons) const {
    index->reconstruct(key, recons);
}

void
IndexIVFTieredQWrapper::merge_from(faiss::Index& otherIndex, faiss::idx_t add_id) {
    index->merge_from(otherIndex, add_id);
    ntotal = index->ntotal;
}

faiss::DistanceComputer*
IndexIVFTieredQWrapper::get_distance_computer() const {
    return index->get_distance_computer();
}

ivf_tieredq::IndexIVFTieredQ*
IndexIVFTieredQWrapper::get_ivf_index() {
    auto* refine = get_refine_index();
    faiss::Index* base = refine != nullptr ? refine->base_index : index.get();
    return dynamic_cast<ivf_tieredq::IndexIVFTieredQ*>(base);
}

const ivf_tieredq::IndexIVFTieredQ*
IndexIVFTieredQWrapper::get_ivf_index() const {
    const auto* refine = get_refine_index();
    const faiss::Index* base = refine != nullptr ? refine->base_index : index.get();
    return dynamic_cast<const ivf_tieredq::IndexIVFTieredQ*>(base);
}

faiss::cppcontrib::knowhere::IndexRefine*
IndexIVFTieredQWrapper::get_refine_index() {
    return dynamic_cast<faiss::cppcontrib::knowhere::IndexRefine*>(index.get());
}

const faiss::cppcontrib::knowhere::IndexRefine*
IndexIVFTieredQWrapper::get_refine_index() const {
    return dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(index.get());
}

bool
IndexIVFTieredQWrapper::has_flat_refine() const {
    const auto* refine = get_refine_index();
    return refine != nullptr && dynamic_cast<const ::faiss::IndexFlat*>(refine->refine_index) != nullptr;
}

size_t
IndexIVFTieredQWrapper::get_nlist() const {
    const auto* ivf = get_ivf_index();
    return ivf != nullptr ? ivf->nlist : 0;
}

size_t
IndexIVFTieredQWrapper::size() const {
    const auto* ivf = get_ivf_index();
    if (ivf == nullptr || !ivf->is_trained) {
        return 0;
    }
    const size_t centroid_bytes =
        static_cast<size_t>(ivf->quantizer->ntotal) * static_cast<size_t>(ivf->d) * sizeof(float);
    size_t total = ivf->storage_bytes() + centroid_bytes;
    if (const auto* refine = get_refine_index(); refine != nullptr && refine->refine_index != nullptr) {
        if (const auto* flat_codes = dynamic_cast<const ::faiss::IndexFlatCodes*>(refine->refine_index)) {
            total += flat_codes->codes.size();
        } else {
            faiss::cppcontrib::knowhere::CountSizeIOWriter counter;
            faiss::cppcontrib::knowhere::write_index(refine->refine_index, &counter);
            total += counter.total_size;
        }
    }
    return total;
}

IVFTieredQIteratorWorkspace::IVFTieredQIteratorWorkspace(const IndexIVFTieredQWrapper* wrapper_in,
                                                         const float* query_data_in,
                                                         const faiss::cppcontrib::knowhere::IVFSearchParameters* params)
    : wrapper(wrapper_in) {
    const auto* ivf = wrapper->get_ivf_index();
    FAISS_THROW_IF_NOT_MSG(ivf != nullptr, "IVFTieredQIteratorWorkspace: expected IndexIVFTieredQ");

    inner = std::make_unique<faiss::cppcontrib::knowhere::IVFBaseIteratorWorkspace>(ivf, query_data_in, params);

    if (const auto* index_refine = wrapper->get_refine_index();
        index_refine != nullptr && index_refine->refine_index != nullptr) {
        this->dis_refine =
            std::unique_ptr<faiss::DistanceComputer>(index_refine->refine_index->get_distance_computer());
        this->dis_refine->set_query(inner->query_data.data());
    }
    this->search_params = inner->search_params;
}

void
IVFTieredQIteratorWorkspace::next_batch(size_t current_backup_count) {
    inner->next_batch(current_backup_count);
    this->dists = std::move(inner->dists);
}

}  // namespace knowhere
