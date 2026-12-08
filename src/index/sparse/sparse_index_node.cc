// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#include <sys/mman.h>

#include <algorithm>
#include <boost/intrusive/pack_options.hpp>
#include <cctype>
#include <cmath>
#include <exception>
#include <optional>
#include <unordered_map>

#include "index/sparse/block_inverted_index.h"
#include "index/sparse/codec/adaptive.h"
#include "index/sparse/codec/maskedvbyte.h"
#include "index/sparse/codec/streamvbyte.h"
#include "index/sparse/flatten_inverted_index.h"
#include "index/sparse/growable_inverted_index.h"
#include "index/sparse/inverted_index.h"
#include "index/sparse/sindi_inverted_index.h"
#include "index/sparse/sparse_index_config.h"
#include "io/file_io.h"
#include "io/memory_io.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/config.h"
#include "knowhere/dataset.h"
#include "knowhere/expected.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node.h"
#include "knowhere/log.h"
#include "knowhere/operands.h"
#include "knowhere/sparse_utils.h"
#include "knowhere/thread_pool.h"
#include "knowhere/utils.h"

namespace knowhere {

// Peek at the encoding_type stored in serialized index data without fully parsing.
// Returns nullopt if the data is too small or the first section is not POSTING_LISTS.
//
// Binary layout:
//   [0..kInvertedIndexFileHeaderSize) File header
//   [kInvertedIndexFileHeaderSize..)  nr_sections (uint32_t)
//   Then section headers.
//   At section[0].offset: encoding_type (uint32_t)
static std::optional<sparse::inverted::InvertedIndexEncoding>
peek_encoding_type_from_index_data(const uint8_t* data, size_t size) {
    using sparse::inverted::InvertedIndexEncoding;
    using sparse::inverted::InvertedIndexSectionHeader;
    using sparse::inverted::InvertedIndexSectionType;
    using sparse::inverted::kInvertedIndexFileHeaderSize;
    using sparse::inverted::kInvertedIndexSectionCountSize;

    constexpr size_t kMinHeaderSize =
        kInvertedIndexFileHeaderSize + kInvertedIndexSectionCountSize + sizeof(InvertedIndexSectionHeader);
    if (size < kMinHeaderSize) {
        return std::nullopt;
    }

    uint32_t nr_sections = 0;
    memcpy(&nr_sections, data + kInvertedIndexFileHeaderSize, sizeof(uint32_t));
    if (nr_sections == 0) {
        return std::nullopt;
    }

    InvertedIndexSectionHeader first_section{};
    memcpy(&first_section, data + kInvertedIndexFileHeaderSize + kInvertedIndexSectionCountSize,
           sizeof(InvertedIndexSectionHeader));

    if (first_section.type != InvertedIndexSectionType::POSTING_LISTS) {
        return std::nullopt;
    }

    // encoding_type is the first uint32_t at the section's data offset
    if (first_section.offset > size || sizeof(uint32_t) > size - first_section.offset) {
        return std::nullopt;
    }

    uint32_t encoding_type_raw = 0;
    memcpy(&encoding_type_raw, data + first_section.offset, sizeof(uint32_t));

    return static_cast<InvertedIndexEncoding>(encoding_type_raw);
}

// Inverted Index impl for sparse vectors.
//
// Not overriding RangeSearch, will use the default implementation in IndexNode.
//
// Thread safety: not thread safe.
template <typename T, bool use_wand>
class SparseInvertedIndexNode : public IndexNode {
    static_assert(std::is_same_v<T, knowhere::sparse_u32_f32>, "SparseInvertedIndexNode only sparse_u32_f32");

    using value_type = typename T::ValueType;

 public:
    explicit SparseInvertedIndexNode(const int32_t& version, const Object& /*object*/)
        : search_pool_(ThreadPool::GetGlobalSearchThreadPool()),
          build_pool_(ThreadPool::GetGlobalBuildThreadPool()),
          index_version_(version) {
    }

    Status
    FinalizeIdMap() override {
        if (auto* order = dynamic_cast<sparse::inverted::SindiDocOrder*>(index_.get())) {
            RETURN_IF_ERROR(order->finalize_id_map(this->GetIdMap(), index_->nr_rows()));
            if (order->public_ids()) {
                return Status::success;
            }
        }
        return IndexNode::FinalizeIdMap();
    }

    expected<PreparedBitset>
    PrepareBitset(BitsetView bitset) const override {
        // A short public bitmap also excludes rows beyond its end when all its bits are zero.
        if (bitset.num_bits() != 0 && bitset.num_bits() < this->GetIdMap().OutCount() &&
            dynamic_cast<const sparse::inverted::SindiDocOrder*>(index_.get())) {
            bitset.set_require_id_boundary(true);
        }
        auto prepared = IndexNode::PrepareBitset(bitset);
        if (prepared.has_value() && bitset.num_bits() != 0) {
            if (const auto* ids = SindiPublicIds()) {
                prepared.value().bitset.set_id_offset(0);
                prepared.value().bitset.set_out_ids(*ids, ids->size());
            }
        }
        return prepared;
    }

    int64_t
    MapOutToIn(int64_t out_id) const override {
        const auto* ids = SindiPublicIds();
        if (!ids) {
            return IndexNode::MapOutToIn(out_id);
        }
        if (!this->GetIdMap().IsValidOutId(out_id)) {
            return -1;
        }
        const auto* end = ids->data() + ids->size();
        const auto* pos = std::find(ids->data(), end, out_id);
        return pos == end ? -1 : pos - ids->data();
    }

    Status
    CompactOutToIn(const int64_t* out_ids, size_t count, std::vector<int64_t>& compact_ids) const override {
        const auto* ids = SindiPublicIds();
        if (!ids) {
            return IndexNode::CompactOutToIn(out_ids, count, compact_ids);
        }
        if (count != 0 && out_ids == nullptr) {
            return Status::invalid_args;
        }
        // Sealed SINDI has no raw-vector retrieval path. Resolve explicit lookups in one
        // pass over the forward order without retaining a reverse table for every index.
        std::unordered_map<int64_t, int64_t> requested;
        for (size_t i = 0; i < count; ++i) {
            if (this->GetIdMap().IsValidOutId(out_ids[i])) {
                requested.emplace(out_ids[i], -1);
            }
        }
        compact_ids.clear();
        if (requested.empty()) {
            return Status::success;
        }
        for (size_t i = 0; i < ids->size(); ++i) {
            if (auto it = requested.find((*ids)[i]); it != requested.end()) {
                it->second = static_cast<int64_t>(i);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (auto it = requested.find(out_ids[i]); it != requested.end()) {
                compact_ids.push_back(it->second);
            }
        }
        return Status::success;
    }

    // Override Build() to preserve the existing index if a compact build fails.
    // The default Build() calls Train(), which replaces index_ before Add() can
    // validate the data, fit the LUT and pack postings. Build a separate candidate
    // for compact indexes and replace index_ only after construction succeeds.
    Status
    Build(const DataSetPtr dataset, std::shared_ptr<Config> config, bool use_knowhere_build_pool,
          milvus::OpContext* op_context) override {
        const auto& cfg = static_cast<const SparseInvertedIndexConfig&>(*config);
        const bool bitmap_rebuild = index_ && dataset && dataset->HasIdMapData() &&
                                    this->GetIdMap().type() == IdMap::Type::SEALED &&
                                    dataset->GetIdMapData().format != IdMapData::Format::IDS;
        if (IsBm25U4QuantType(cfg.quant_type.value_or(""))) {
            RETURN_IF_ERROR(BuildCompact(dataset, cfg));
        } else {
            RETURN_IF_ERROR(IndexNode::Build(dataset, std::move(config), use_knowhere_build_pool, op_context));
        }
        if (bitmap_rebuild) {
            this->GetIdMap().ClearIds();
        }
        return Status::success;
    }

    Status
    BuildCompact(const DataSetPtr& dataset, const SparseInvertedIndexConfig& cfg) {
        // Sealed compact builds publish only after validation, fitting and packing.
        if (Type() != IndexEnum::INDEX_SPARSE_INVERTED_INDEX || !dataset || !cfg.bm25_k1.has_value() ||
            !cfg.bm25_b.has_value() || !cfg.bm25_avgdl.has_value()) {
            return Status::invalid_args;
        }

        try {
            auto candidate = CreateIndex(cfg);
            if (!candidate.has_value()) {
                return candidate.error();
            }

            const auto status =
                candidate.value()->add(static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor()),
                                       dataset->GetRows(), dataset->GetDim());
            if (status != Status::success) {
                return status;
            }

            index_ = std::move(candidate.value());
            binary_.reset();
            mmap_guard_.reset();

            return Status::success;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "Failed compact SINDI build: " << e.what();
            return Status::sparse_inner_error;
        }
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> config, bool use_knowhere_build_pool) override {
        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);

        // metric type validation
        if (!IsMetricType(cfg.metric_type.value(), metric::IP) &&
            !IsMetricType(cfg.metric_type.value(), metric::BM25)) {
            LOG_KNOWHERE_ERROR_ << Type() << " only support metric_type IP or BM25";
            return Status::invalid_metric_type;
        }

        if (IsMetricType(cfg.metric_type.value(), metric::BM25)) {
            if (!cfg.bm25_k1.has_value() || !cfg.bm25_b.has_value() || !cfg.bm25_avgdl.has_value()) {
                return Status::invalid_args;
            }
        }

        RETURN_IF_ERROR(ResolveAutoQuantTypeForTrain(dataset, cfg));

        // create index
        auto index_or = CreateIndex(cfg);
        if (!index_or.has_value()) {
            return index_or.error();
        }

        if (index_ != nullptr) {
            LOG_KNOWHERE_WARNING_
                << Type()
                << " index has already been created, Train() will delete the old index and recreate a new one";
        }
        index_ = std::move(index_or.value());
        binary_.reset();
        mmap_guard_.reset();

        return Status::success;
    }

    Status
    ResolveAutoQuantTypeForTrain(const DataSetPtr& dataset, SparseInvertedIndexConfig& cfg,
                                 bool is_growable = false) const {
        if (cfg.quant_type.value_or("") != "auto") {
            return Status::success;
        }
        if (!IsMetricType(cfg.metric_type.value(), metric::BM25)) {
            LOG_KNOWHERE_ERROR_ << "quant_type=auto is only supported for BM25";
            return Status::invalid_args;
        }
        if (index_version_ < kBm25AutoU8MinVersion) {
            LOG_KNOWHERE_ERROR_ << "BM25 quant_type=auto requires index version >= " << kBm25AutoU8MinVersion;
            return Status::invalid_args;
        }

        const auto algo = NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(""));
        if (algo != "SINDI" || is_growable) {
            cfg.quant_type = "u16";
            LOG_KNOWHERE_INFO_ << "BM25 quant_type=auto selected u16 for " << (is_growable ? "growable" : "non-SINDI")
                               << " index";
            return Status::success;
        }
        if (dataset == nullptr || (dataset->GetRows() > 0 && dataset->GetTensor() == nullptr)) {
            LOG_KNOWHERE_ERROR_ << "SINDI BM25 quant_type=auto requires a valid training dataset";
            return Status::invalid_args;
        }

        uint64_t total_postings = 0;
        uint64_t overflow_postings = 0;
        const auto* rows = static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor());
        for (int64_t row_id = 0; row_id < dataset->GetRows(); ++row_id) {
            const auto& row = rows[row_id];
            total_postings += row.size();
            for (size_t i = 0; i < row.size(); ++i) {
                // Match the u16 baseline and restore-u8 sidecar semantics: values
                // in [255, 256) truncate to 255 and do not need restoration.
                if (row[i].val >= 256.0f) {
                    ++overflow_postings;
                }
            }
        }

        const float configured_threshold = cfg.bm25_u8_max_overflow_ratio.value();
        // The config framework stores ratios as float. Widen the inclusive
        // boundary by one float ULP so decimal boundaries such as 1/10,000 are
        // not rejected because 0.0001f is represented slightly below 0.0001.
        const double inclusive_threshold =
            static_cast<double>(std::nextafter(configured_threshold, std::numeric_limits<float>::infinity()));
        const bool use_u8 = total_postings == 0 || static_cast<double>(overflow_postings) <=
                                                       inclusive_threshold * static_cast<double>(total_postings);
        cfg.quant_type = use_u8 ? "u8" : "u16";
        const double overflow_ratio =
            total_postings == 0 ? 0.0 : static_cast<double>(overflow_postings) / total_postings;
        LOG_KNOWHERE_INFO_ << "SINDI BM25 quant_type=auto selected " << cfg.quant_type.value()
                           << ": overflow_postings=" << overflow_postings << ", total_postings=" << total_postings
                           << ", overflow_ratio=" << overflow_ratio
                           << ", u8_max_overflow_ratio=" << configured_threshold;
        return Status::success;
    }

    Status
    ResolveQuantTypeForDeserialize(const uint8_t* data, size_t size, SparseInvertedIndexConfig& cfg) const {
        if (version_use_raw_data()) {
            // The raw-data format has no posting-type header.
            return cfg.ValidateQuantType(nullptr);
        }

        using sparse::inverted::InvertedIndexQuantType;
        const auto posting_type = sparse::inverted::peek_quant_type_from_index_data(data, size);
        if (!posting_type.has_value()) {
            return Status::invalid_serialized_index_type;
        }
        if (posting_type.value() == InvertedIndexQuantType::UNSPECIFIED) {
            // Legacy indexes require the original build parameters or version defaults.
            return cfg.ValidateQuantType(nullptr);
        }

        std::string resolved_quant_type;
        bool is_ip = false;
        switch (posting_type.value()) {
            case InvertedIndexQuantType::BM25_U4_LUT_U12:
                resolved_quant_type = "u4_lut_u12";
                break;
            case InvertedIndexQuantType::BM25_U4_LUT_U16:
                resolved_quant_type = "u4_lut_u16";
                break;
            case InvertedIndexQuantType::IP_E5M7:
                resolved_quant_type = "e5m7";
                is_ip = true;
                break;
            case InvertedIndexQuantType::IP_FP16:
                resolved_quant_type = "fp16";
                is_ip = true;
                break;
            case InvertedIndexQuantType::IP_FP32:
                resolved_quant_type = "fp32";
                is_ip = true;
                break;
            case InvertedIndexQuantType::BM25_U8:
                resolved_quant_type = "u8";
                break;
            case InvertedIndexQuantType::BM25_U16:
                resolved_quant_type = "u16";
                break;
            case InvertedIndexQuantType::BM25_U32:
                resolved_quant_type = "u32";
                break;
            default:
                LOG_KNOWHERE_ERROR_ << "Unknown posting quantization type in serialized index: "
                                    << static_cast<uint32_t>(posting_type.value());
                return Status::invalid_serialized_index_type;
        }

        if (!IsMetricType(cfg.metric_type.value(), is_ip ? metric::IP : metric::BM25)) {
            return Status::invalid_serialized_index_type;
        }

        if (IsBm25U4QuantType(resolved_quant_type) && !cfg.quant_type.value_or("").empty() &&
            NormalizeBm25U4QuantType(cfg.quant_type.value()) != resolved_quant_type) {
            return Status::invalid_serialized_index_type;
        }

        if (IsBm25U4QuantType(resolved_quant_type)) {
            cfg.inverted_index_algo = "SINDI";
            cfg.sindi_window_size = 4096;
        }

        if (resolved_quant_type == "e5m7") {
            cfg.inverted_index_algo = "SINDI";
            cfg.sindi_window_size = 4096;
        }
        cfg.quant_type = resolved_quant_type;
        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> /*config*/, bool use_knowhere_build_pool) override {
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Could not add data to uninitialized " << Type() << " index";
            return Status::empty_index;
        }

        auto add = [&] {
            return index_->add(static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor()),
                               dataset->GetRows(), dataset->GetDim());
        };
        if (!use_knowhere_build_pool) {
            auto build_pool_wrapper = std::make_shared<ThreadPoolWrapper>(build_pool_, use_knowhere_build_pool);
            auto try_obj = build_pool_wrapper->push(add).getTry();
            if (!try_obj.hasValue()) {
                LOG_KNOWHERE_WARNING_ << "Failed to add data to index " << Type() << ": " << try_obj.exception().what();
                return Status::sparse_inner_error;
            }
            return try_obj.value();
        }

        // Sealed index implementations submit their parallel build tasks to the build pool inside add().
        try {
            return add();
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "Failed to add data to index " << Type() << ": " << e.what();
            return Status::sparse_inner_error;
        } catch (...) {
            LOG_KNOWHERE_WARNING_ << "Failed to add data to index " << Type() << ": unknown exception";
            return Status::sparse_inner_error;
        }
    }

    [[nodiscard]] expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> config, const BitsetView& bitset,
           milvus::OpContext* /*op_context*/
    ) const override {
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Could not search uninitialized " << Type() << " index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index is not initialized");
        }

        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);

        auto search_params_or = PrepareSearchParams(cfg);
        if (!search_params_or.has_value()) {
            return expected<DataSetPtr>::Err(search_params_or.error(), search_params_or.what());
        }
        auto search_params = search_params_or.value();

        const bool refine = index_->refinement_enabled();
        if ((!refine && (cfg.refine_query_mass_percentage.value_or(1) != 1 || cfg.refine_k.value_or(1) != 1)) ||
            (refine && (cfg.drop_ratio_search.value_or(0) != 0 || cfg.refine_factor.value_or(1) != 1))) {
            return expected<DataSetPtr>::Err(
                Status::invalid_args,
                "SINDI refinement requires a refined index, drop_ratio_search=0 and refine_factor=1; use refine_k");
        }

        search_params.refine_query_mass_percentage = cfg.refine_query_mass_percentage.value_or(1);
        search_params.refine_k = cfg.refine_k.value_or(1);

        auto queries = static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor());
        auto nq = dataset->GetRows();

        const bool require_sorted = refine || PackedStorageEnabled();
        const bool has_h2 = index_->h2_enabled();
        if (require_sorted || has_h2) {
            for (int64_t i = 0; i < nq; ++i) {
                if (!sparse::inverted::sindi::valid_pruning_row(queries[i], require_sorted)) {
                    return expected<DataSetPtr>::Err(Status::invalid_args, "Invalid SINDI pruning query");
                }
            }
            search_params.sindi_request_validated = true;
        }
        search_params.sindi_use_h2 = has_h2 && index_->has_matching_h2_bounds(search_params.scorer_config);
        auto k = cfg.k.value();
        auto p_id = std::make_unique<sparse::label_t[]>(nq * k);
        auto p_dist = std::make_unique<float[]>(nq * k);

        std::vector<folly::Future<folly::Unit>> futs;
        futs.reserve(nq);
        for (int64_t idx = 0; idx < nq; ++idx) {
            futs.emplace_back(search_pool_->push([&, idx = idx, p_id = p_id.get(), p_dist = p_dist.get()]() {
                index_->search(queries[idx], k, p_dist + idx * k, p_id + idx * k, bitset, search_params);
            }));
        }
        WaitAllSuccess(futs);

        auto res = GenResultDataSet(nq, k, p_id.release(), p_dist.release());
        this->MapSearchResultIdsToOutIds(res);
        return res;
    }

    // TODO: for now inverted index and wand use the same impl for AnnIterator.
    [[nodiscard]] expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> config, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* /*op_context*/
    ) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "creating iterator on empty index";
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::empty_index, "index not loaded");
        }

        auto nq = dataset->GetRows();

        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);

        auto search_params_or = PrepareSearchParams(cfg);
        if (!search_params_or.has_value()) {
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(search_params_or.error(),
                                                                      search_params_or.what());
        }
        auto search_params = search_params_or.value();

        const bool require_sorted = PackedStorageEnabled();
        if (require_sorted || index_->h2_enabled()) {
            const auto* queries = static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor());
            for (int64_t i = 0; i < nq; ++i) {
                if (!sparse::inverted::sindi::valid_pruning_row(queries[i], require_sorted)) {
                    return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                              "Invalid SINDI iterator query");
                }
            }
        }
        search_params.sindi_request_validated = true;
        auto vec = std::vector<std::shared_ptr<IndexNode::iterator>>(nq, nullptr);
        const auto& id_map = this->GetIdMap();
        const auto* public_ids = SindiPublicIds();
        const auto iterator_ids = public_ids ? *public_ids : IdArray{};
        const auto* result_id_map = public_ids ? nullptr : this->SearchResultIdMap(id_map);
        try {
            for (int i = 0; i < nq; ++i) {
                // Heavy computations with `compute_dist_func` will be deferred until the first call to
                // 'Iterator->Next()'.
                // The posting spans and their row order must survive a reload before the first Next().
                auto compute_dist_func = [=, index = index_, binary = binary_,
                                          mmap = mmap_guard_]() -> std::vector<DistId> {
                    auto queries = static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor());
                    std::vector<float> distances = index->get_all_distances(queries[i], bitset, search_params);
                    std::vector<DistId> distances_ids;
                    // 30% is a ratio guesstimate of non-zero distances: probability of 2 random sparse splade
                    // vectors(100 non zero dims out of 30000 total dims) sharing at least 1 common non-zero
                    // dimension.
                    distances_ids.reserve(distances.size() * 0.3);
                    for (size_t i = 0; i < distances.size(); i++) {
                        if (distances[i] != 0) {
                            distances_ids.emplace_back(iterator_ids.empty() ? static_cast<int64_t>(i) : iterator_ids[i],
                                                       distances[i]);
                        }
                    }
                    return distances_ids;
                };

                auto it =
                    std::make_shared<PrecomputedDistanceIterator>(compute_dist_func, true, use_knowhere_search_pool);
                it->SetResultIdMap(result_id_map);
                vec[i] = it;
            }
        } catch (const std::exception& e) {
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::sparse_inner_error, e.what());
        }

        return vec;
    }

    [[nodiscard]] expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetVectorByIds not implemented");
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& /*config*/, const IndexVersion& /*version*/) {
        return false;
    }

    [[nodiscard]] bool
    HasRawData(const std::string& metric_type) const override {
        return false;
    }

    [[nodiscard]] expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not supported for current index type");
    }

    Status
    Serialize(BinarySet& binset) const override {
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Could not serialize empty " << Type();
            return Status::empty_index;
        }

        MemoryIOWriter writer;
        if (this->version_use_raw_data()) {
            RETURN_IF_ERROR(index_->convert_to_raw_data(writer));
        } else {
            ConfigureSindiSerialization(index_.get());
            RETURN_IF_ERROR(index_->serialize(writer));
        }
        std::shared_ptr<uint8_t[]> data(writer.data());
        binset.Append(Type(), data, writer.tellg());

        return Status::success;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> config) override {
        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);

        // get binary data first so we can peek encoding before creating index
        auto binary = binset.GetByName(Type());
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Cannot get binary from BinarySet with name " << Type();
            return Status::invalid_binary_set;
        }

        // Detect encoding_type from the serialized data (only for non-raw-data versions)
        std::optional<sparse::inverted::InvertedIndexEncoding> encoding = std::nullopt;
        if (!this->version_use_raw_data()) {
            encoding = peek_encoding_type_from_index_data(binary->data.get(), binary->size);
            if (encoding.has_value()) {
                LOG_KNOWHERE_INFO_ << "Detected encoding_type=" << static_cast<uint32_t>(encoding.value())
                                   << " from serialized index data";
            }
        }
        RETURN_IF_ERROR(ResolveQuantTypeForDeserialize(binary->data.get(), binary->size, cfg));

        // create or recreate index
        if (index_ != nullptr) {
            LOG_KNOWHERE_WARNING_
                << Type()
                << " index has already been created, Deserialize() will delete the old index and recreate a new one";
        }
        auto index_or = CreateIndex(cfg, false, encoding);
        if (!index_or.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Failed to create index from BinarySet with name " << Type();
            return index_or.error();
        }

        MemoryIOReader reader(binary->data.get(), binary->size);
        RETURN_IF_ERROR(LoadIndex(std::move(index_or.value()), reader, *config, binary));
        binary_ = this->version_use_raw_data() ? nullptr : binary;
        mmap_guard_.reset();
        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> config) override {
        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);

        // mmap the file first so we can peek encoding before creating index
        auto file_reader = knowhere::FileReader(filename);
        size_t map_size = file_reader.size();
        int map_flags = MAP_SHARED;
#ifdef MAP_POPULATE
        if (cfg.enable_mmap_pop.has_value() && cfg.enable_mmap_pop.value()) {
            map_flags |= MAP_POPULATE;
        }
#endif
        void* mapped_memory = mmap(nullptr, map_size, PROT_READ, map_flags, file_reader.descriptor(), 0);
        if (mapped_memory == MAP_FAILED) {
            LOG_KNOWHERE_ERROR_ << "Failed to mmap file " << filename << ": " << strerror(errno);
            return Status::disk_file_error;
        }
        auto mmap_guard = std::make_shared<MmapGuard>(map_size, filename, mapped_memory);

        // Detect encoding_type from the mapped data (only for non-raw-data versions)
        std::optional<sparse::inverted::InvertedIndexEncoding> encoding = std::nullopt;
        if (!this->version_use_raw_data()) {
            encoding = peek_encoding_type_from_index_data(reinterpret_cast<const uint8_t*>(mapped_memory), map_size);
            if (encoding.has_value()) {
                LOG_KNOWHERE_INFO_ << "Detected encoding_type=" << static_cast<uint32_t>(encoding.value())
                                   << " from index file " << filename;
            }
        }
        RETURN_IF_ERROR(ResolveQuantTypeForDeserialize(reinterpret_cast<const uint8_t*>(mapped_memory), map_size, cfg));

        // create or recreate index
        if (index_ != nullptr) {
            LOG_KNOWHERE_WARNING_ << Type()
                                  << " index has already been created, DeserializeFromFile() will delete the old index "
                                     "and recreate a new one";
        }
        auto index_or = CreateIndex(cfg, false, encoding);
        if (!index_or.has_value()) {
            return index_or.error();
        }

        MemoryIOReader reader(reinterpret_cast<uint8_t*>(mapped_memory), map_size);
        RETURN_IF_ERROR(LoadIndex(std::move(index_or.value()), reader, *config, mmap_guard, filename));
        mmap_guard_ = this->version_use_raw_data() ? nullptr : std::move(mmap_guard);
        binary_.reset();
        return Status::success;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<NativeSparseIndexConfig>();
    }

    [[nodiscard]] std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    // note that the Dim of a sparse vector index may change as new vectors are added
    [[nodiscard]] int64_t
    Dim() const override {
        return index_ ? index_->nr_cols() : 0;
    }

    [[nodiscard]] int64_t
    Size() const override {
        return index_ ? index_->size() : 0;
    }

    [[nodiscard]] int64_t
    Count() const override {
        return index_ ? index_->nr_rows() : 0;
    }

    [[nodiscard]] std::string
    Type() const override {
        return use_wand ? knowhere::IndexEnum::INDEX_SPARSE_WAND : knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    }

 protected:
    std::shared_ptr<sparse::inverted::InvertedIndex<value_type>> index_;

    const IdArray*
    SindiPublicIds() const {
        const auto* order = dynamic_cast<const sparse::inverted::SindiDocOrder*>(index_.get());
        return order ? order->public_ids() : nullptr;
    }

    // Decode and validate the candidate before replacing either half of the active index.
    Status
    LoadIndex(std::shared_ptr<sparse::inverted::InvertedIndex<value_type>> candidate, MemoryIOReader& reader,
              const Config& config, std::shared_ptr<const void> backing, const std::string& filename = {}) {
        if (this->version_use_raw_data()) {
            const auto supplement = filename.empty() ? std::string{} : filename + ".knowhere_sparse_index_supplement";
            RETURN_IF_ERROR(candidate->build_from_raw_data(reader, !filename.empty(), supplement));
        } else {
            RETURN_IF_ERROR(candidate->deserialize(reader));
        }
        if (const auto* cfg = dynamic_cast<const NativeSparseIndexConfig*>(&config); cfg && cfg->load_id_map) {
            // A caller can attach an explicit map to an empty handle before its first load.
            const bool preloaded = !index_ && !cfg->load_id_map->IsEnabled() && this->GetIdMap().HasVectorMap();
            auto& map = preloaded ? this->GetIdMap() : *cfg->load_id_map;
            if (auto* order = dynamic_cast<sparse::inverted::SindiDocOrder*>(candidate.get())) {
                // A file payload is already mapped. An explicitly preattached map may have its own mmap options.
                if (preloaded && filename.empty() && cfg->load_search_ids_mmap_dir.empty()) {
                    backing.reset();
                }
                RETURN_IF_ERROR(
                    order->finalize_id_map(map, candidate->nr_rows(), std::move(backing),
                                           filename.empty() ? cfg->load_search_ids_mmap_dir : std::string{}));
            }
            if (!preloaded) {
                this->GetIdMap() = std::move(map);
            }
        }
        index_ = std::move(candidate);
        return Status::success;
    }

    Status
    ValidateInvertedIndexAlgo(const std::string& algo) const {
        if (algo.empty()) {
            return Status::success;
        }

        const auto valid_before_v10 = algo == "TAAT_NAIVE" || algo == "DAAT_WAND" || algo == "DAAT_MAXSCORE" ||
                                      algo == "BLOCK_MAX_MAXSCORE" || algo == "BLOCK_MAX_WAND";
        const auto valid = valid_before_v10 || (index_version_ >= 10 && algo == "SINDI");
        if (!valid) {
            LOG_KNOWHERE_ERROR_ << "Unsupported sparse inverted index algorithm " << algo << " for index version "
                                << index_version_;
            return Status::invalid_args;
        }
        return Status::success;
    }

    Status
    ValidateInvertedIndexCodec(const std::string& codec) const {
        if (IsSupportedSparseInvertedIndexCodec(codec)) {
            return Status::success;
        }
        LOG_KNOWHERE_ERROR_ << "Unsupported sparse inverted index codec " << codec;
        return Status::invalid_args;
    }

    template <typename DType, typename QType, sparse::inverted::IndexScorerType MetricType>
    expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>
    CreateIndexImpl(const SparseInvertedIndexConfig& cfg, bool is_growable = false,
                    std::optional<sparse::inverted::InvertedIndexEncoding> encoding = std::nullopt) const {
        using IndexPtr = std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>;

        const bool is_bm25 = IsMetricType(cfg.metric_type.value(), metric::BM25);
        const bool is_ip = IsMetricType(cfg.metric_type.value(), metric::IP);

        auto get_inverted_index_algo = [&](const std::string& default_algo) {
            return NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(default_algo));
        };

        // Factory for docid-sorted index variants
        auto create_index_before_v10 = [&](const std::string& inverted_index_algo,
                                           const std::string& inverted_index_codec) -> expected<IndexPtr> {
            IndexPtr index;
            if (is_growable) {
                // For concurrent add/search, always use growable index and do not override with codec/flatten types
                index = std::make_unique<sparse::inverted::GrowableInvertedIndex<DType, QType>>();
            } else if (encoding.has_value()) {
                // Deserialization path: create index type matching the encoding found in file
                using sparse::inverted::InvertedIndexEncoding;
                switch (encoding.value()) {
                    case InvertedIndexEncoding::FLAT:
                        LOG_KNOWHERE_INFO_ << "Detected FLAT encoding in index file, using FlattenInvertedIndex";
                        index = std::make_unique<sparse::inverted::FlattenInvertedIndex<DType, QType>>();
                        break;
                    case InvertedIndexEncoding::BLOCK_STREAMVBYTE: {
                        LOG_KNOWHERE_INFO_ << "Detected BLOCK_STREAMVBYTE encoding in index file";
                        auto codec = std::make_shared<sparse::inverted::StreamVByteBlockCodec>();
                        index = std::make_unique<sparse::inverted::BlockInvertedIndex<DType, QType, MetricType>>(codec);
                        break;
                    }
                    case InvertedIndexEncoding::BLOCK_MASKEDVBYTE: {
                        LOG_KNOWHERE_INFO_ << "Detected BLOCK_MASKEDVBYTE encoding in index file";
                        auto codec = std::make_shared<sparse::inverted::MaskedVByteBlockCodec>();
                        index = std::make_unique<sparse::inverted::BlockInvertedIndex<DType, QType, MetricType>>(codec);
                        break;
                    }
                    case InvertedIndexEncoding::BLOCK_ADAPTIVE: {
                        LOG_KNOWHERE_INFO_ << "Detected BLOCK_ADAPTIVE encoding in index file";
                        auto codec = std::make_shared<sparse::inverted::AdaptiveBlockCodec>();
                        index = std::make_unique<sparse::inverted::BlockInvertedIndex<DType, QType, MetricType>>(codec);
                        break;
                    }
                    case InvertedIndexEncoding::FIXED_DOCID_WINDOWS:
                        // SINDI encoding should not reach create_index_before_v10; fall through to default codec
                        LOG_KNOWHERE_WARNING_ << "Unexpected FIXED_DOCID_WINDOWS encoding in create_index_before_v10";
                        index = std::make_unique<sparse::inverted::FlattenInvertedIndex<DType, QType>>();
                        break;
                    default:
                        LOG_KNOWHERE_WARNING_ << "Unknown encoding type " << static_cast<uint32_t>(encoding.value())
                                              << ", falling back to config codec";
                        index = std::make_unique<sparse::inverted::FlattenInvertedIndex<DType, QType>>();
                        break;
                }
            } else {
                if (version_use_raw_data()) {
                    LOG_KNOWHERE_INFO_ << "Using FlattenInvertedIndex without codec";
                    index = std::make_unique<sparse::inverted::FlattenInvertedIndex<DType, QType>>();
                } else {
                    // use different index type based on codec
                    if (inverted_index_codec == "block_streamvbyte" || inverted_index_codec == "block_maskedvbyte" ||
                        inverted_index_codec == "block_adaptive") {
                        sparse::inverted::BlockCodecPtr codec;
                        if (inverted_index_codec == "block_streamvbyte") {
                            codec = std::make_shared<sparse::inverted::StreamVByteBlockCodec>();
                        } else if (inverted_index_codec == "block_maskedvbyte") {
                            codec = std::make_shared<sparse::inverted::MaskedVByteBlockCodec>();
                        } else {
                            codec = std::make_shared<sparse::inverted::AdaptiveBlockCodec>();
                        }
                        index = std::make_unique<sparse::inverted::BlockInvertedIndex<DType, QType, MetricType>>(codec);
                    } else if (!inverted_index_codec.empty()) {
                        return expected<IndexPtr>::Err(Status::invalid_args, "unsupported sparse inverted index codec");
                    } else {
                        index = std::make_unique<sparse::inverted::FlattenInvertedIndex<DType, QType>>();
                    }
                }
            }
            if (inverted_index_algo == "BLOCK_MAX_MAXSCORE" || inverted_index_algo == "BLOCK_MAX_WAND") {
                index->set_build_algo(inverted_index_algo, cfg.block_max_block_size.value_or(128));
            } else {
                index->set_build_algo(inverted_index_algo);
            }
            if (is_bm25) {
                index->set_build_scorer(sparse::inverted::IndexScorerConfig{
                    .scorer_type = sparse::inverted::IndexScorerType::BM25,
                    .scorer_params = {.bm25 = {.k1 = cfg.bm25_k1.value(),
                                               .b = cfg.bm25_b.value(),
                                               .avgdl = std::max(cfg.bm25_avgdl.value(), 1.0f)}}});
                return index;
            } else if (is_ip) {
                index->set_build_scorer(sparse::inverted::IndexScorerConfig{
                    .scorer_type = sparse::inverted::IndexScorerType::IP,
                });
                return index;
            } else {
                return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                    Status::invalid_metric_type, "Unsupported metric type");
            }
        };

        if (version_default_to_daat_maxscore()) {
            const std::string algo = get_inverted_index_algo("DAAT_MAXSCORE");
            const std::string codec = cfg.inverted_index_codec.value_or(default_inverted_index_codec());
            return create_index_before_v10(algo, codec);
        } else if (is_ip) {
            const std::string algo = get_inverted_index_algo("SINDI");
            const std::string codec = cfg.inverted_index_codec.value_or(default_inverted_index_codec());
            // When encoding is available and not FIXED_DOCID_WINDOWS, the file was not
            // built with SINDI, so use create_index_before_v10 to match the actual file encoding.
            bool use_sindi =
                algo == "SINDI" &&
                (!encoding.has_value() ||
                 (encoding.value() == sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS ||
                  encoding.value() == sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_E5M7));
            if (use_sindi) {
                auto window_size =
                    cfg.sindi_window_size.value_or(sparse::inverted::SindiInvertedIndexIP::max_window_size);
                IndexPtr index;
                if (is_growable) {
                    index = std::make_unique<sparse::inverted::GrowableSindiInvertedIndexIP>(
                        window_size, cfg.refine.value_or(false), cfg.quant_type.value_or("") == "e5m7");
                } else {
                    index = std::make_unique<sparse::inverted::SindiInvertedIndexIP>(
                        window_size, cfg.refine.value_or(false), cfg.quant_type.value_or("") == "e5m7", false,
                        cfg.sindi_h2.value_or(false));
                }
                ConfigureSindiSerialization(index.get());
                ConfigureSindiDocReorder(index.get(), cfg);
                index->set_build_algo(algo);
                index->set_build_scorer(sparse::inverted::IndexScorerConfig{
                    .scorer_type = sparse::inverted::IndexScorerType::IP,
                });
                return index;
            } else {
                return create_index_before_v10(algo, codec);
            }
        } else if (is_bm25) {
            const std::string algo = get_inverted_index_algo("DAAT_MAXSCORE");
            const std::string codec = cfg.inverted_index_codec.value_or(default_inverted_index_codec());
            bool use_sindi =
                algo == "SINDI" &&
                (!encoding.has_value() ||
                 (encoding.value() == sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS ||
                  encoding.value() == sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_U4_LUT ||
                  encoding.value() == sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U16_U4_LUT));
            if (use_sindi) {
                auto window_size =
                    cfg.sindi_window_size.value_or(sparse::inverted::SindiInvertedIndexBM25::max_window_size);
                IndexPtr index;
                if constexpr (std::is_same_v<QType, uint8_t>) {
                    index = std::make_unique<sparse::inverted::SindiInvertedIndexBM25U8>(
                        window_size, false, IsBm25U4QuantType(cfg.quant_type.value_or("")),
                        cfg.quant_type.value_or("") == "u4_lut_u16", cfg.sindi_h2.value_or(false));
                } else {
                    if (is_growable) {
                        index = std::make_unique<sparse::inverted::GrowableSindiInvertedIndexBM25>(window_size);
                    } else {
                        index = std::make_unique<sparse::inverted::SindiInvertedIndexBM25>(
                            window_size, false, false, false, cfg.sindi_h2.value_or(false));
                    }
                }
                ConfigureSindiSerialization(index.get());
                ConfigureSindiDocReorder(index.get(), cfg);
                index->set_build_algo(algo);
                const float avgdl = cfg.bm25_avgdl.value();
                // Preserve invalid input for the common H2 builder validation.
                const float build_avgdl = cfg.sindi_h2.value_or(false) && avgdl <= 0 ? avgdl : std::max(avgdl, 1.0f);
                index->set_build_scorer(sparse::inverted::IndexScorerConfig{
                    .scorer_type = sparse::inverted::IndexScorerType::BM25,
                    .scorer_params = {
                        .bm25 = {.k1 = cfg.bm25_k1.value(), .b = cfg.bm25_b.value(), .avgdl = build_avgdl}}});
                return index;
            } else {
                return create_index_before_v10(algo, codec);
            }
        } else {
            return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                Status::invalid_metric_type, "Unsupported metric type");
        }
    }

    expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>
    CreateIndex(const SparseInvertedIndexConfig& cfg, bool is_growable = false,
                std::optional<sparse::inverted::InvertedIndexEncoding> encoding = std::nullopt) const {
        if (IsBm25U4QuantType(cfg.quant_type.value_or(""))) {
            const bool loading = encoding.has_value();
            const auto window = cfg.sindi_window_size.value_or(4096);
            const bool u16_ids = cfg.quant_type.value_or("") == "u4_lut_u16";
            const auto expected_encoding =
                u16_ids ? sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U16_U4_LUT
                        : sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_U4_LUT;
            if (index_version_ < 11 || is_growable || cfg.refine.value_or(false) ||
                !IsMetricType(cfg.metric_type.value(), metric::BM25) ||
                (!loading && (NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or("")) != "SINDI" ||
                              window < 1024 || window > (u16_ids ? 65535 : 4096))) ||
                !cfg.inverted_index_codec.value_or("").empty() || (loading && *encoding != expected_encoding)) {
                return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                    Status::invalid_args,
                    "U4 LUT requires sealed SINDI BM25, U12 window 1024..4096/U16 1024..65535, version>=11, no "
                    "refinement/block codec");
            }
        }

        if (cfg.quant_type.value_or("") == "e5m7") {
            const bool loading = encoding.has_value();
            if (index_version_ < 11 || !IsMetricType(cfg.metric_type.value(), metric::IP) ||
                (!loading && NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or("")) != "SINDI") ||
                (!loading && cfg.sindi_window_size.value_or(4096) != 4096) ||
                !cfg.inverted_index_codec.value_or("").empty() ||
                (loading && *encoding != sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_E5M7)) {
                return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                    Status::invalid_args, "e5m7 requires SINDI IP, window=4096, version>=11, and no block codec");
            }
        }
        // Growing indexes keep insertion order and ignore the option; ConfigureSindiDocReorder
        // applies it to sealed SINDI types only.
        if (const auto reorder = cfg.sindi_doc_reorder.value_or("none"); reorder != "none") {
            const bool ip = IsMetricType(cfg.metric_type.value(), metric::IP);
            // IP defaults to SINDI from version 10; BM25 defaults to DAAT_MAXSCORE.
            if (reorder != "bp_kmeans" || index_version_ < 11 ||
                NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(ip ? "SINDI" : "DAAT_MAXSCORE")) !=
                    "SINDI") {
                return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                    Status::invalid_args,
                    "sindi_doc_reorder must be none or bp_kmeans; bp_kmeans requires SINDI "
                    "with index version >= 11");
            }
        }
        if (cfg.refine.value_or(false)) {
            const auto algo = NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(""));
            if (index_version_ < 11 || !IsMetricType(cfg.metric_type.value(), metric::IP) ||
                (!algo.empty() && algo != "SINDI") ||
                (!cfg.quant_type.value_or("").empty() && cfg.quant_type.value() != "fp16" &&
                 cfg.quant_type.value() != "e5m7")) {
                return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                    Status::invalid_args, "refine requires SINDI FP16/E5M7 IP version >= 11");
            }
        }

        const auto explicit_algo = NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(""));
        const auto status = ValidateInvertedIndexAlgo(explicit_algo);
        if (status != Status::success) {
            return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                status, "unsupported sparse inverted index algorithm");
        }
        const auto codec_status = ValidateInvertedIndexCodec(cfg.inverted_index_codec.value_or(""));
        if (codec_status != Status::success) {
            return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                codec_status, "unsupported sparse inverted index codec");
        }

        auto qt = cfg.quant_type.value_or("");
        if (cfg.sindi_h2.value_or(false)) {
            const bool ip = IsMetricType(cfg.metric_type.value(), metric::IP);
            const bool bm25 = IsMetricType(cfg.metric_type.value(), metric::BM25);
            const auto algo =
                NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(ip ? "SINDI" : "DAAT_MAXSCORE"));
            if (is_growable || index_version_ < 10 || algo != "SINDI" || (!ip && !bm25) ||
                (ip && !qt.empty() && qt != "fp16") ||
                (bm25 && !qt.empty() && qt != "u8" && qt != "u16" && qt != "auto") ||
                (encoding && *encoding != sparse::inverted::InvertedIndexEncoding::FIXED_DOCID_WINDOWS)) {
                return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                    Status::invalid_args, "sindi_h2 requires sealed SINDI IP fp16 or BM25 u8/u16/auto, version >=10");
            }
        }
        if (qt == "auto") {
            return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                Status::invalid_args, "quant_type=auto was not resolved before index creation");
        }
        const auto requested_algo = NormalizeInvertedIndexAlgo(cfg.inverted_index_algo.value_or(""));
        using sparse::inverted::IndexScorerType;
        if (IsMetricType(cfg.metric_type.value(), metric::IP)) {
            // version < threshold forces fp32; version >= threshold defaults to fp16, user can override to fp32
            bool use_fp16 = version_support_fp16_quant_for_ip() && (qt == "fp16" || qt == "e5m7" || qt.empty());
            if (use_fp16) {
                return CreateIndexImpl<value_type, fp16, IndexScorerType::IP>(cfg, is_growable, encoding);
            } else {
                return CreateIndexImpl<value_type, float, IndexScorerType::IP>(cfg, is_growable, encoding);
            }
        } else {
            if (qt == "u8" || IsBm25U4QuantType(qt)) {
                if (index_version_ < kBm25AutoU8MinVersion || requested_algo != "SINDI" || is_growable) {
                    return expected<std::unique_ptr<sparse::inverted::InvertedIndex<value_type>>>::Err(
                        Status::invalid_args, "u8 quantization requires sealed SINDI with index version >= 11");
                }
                return CreateIndexImpl<value_type, uint8_t, IndexScorerType::BM25>(cfg, is_growable, encoding);
            }
            // BM25 default: u16
            if (qt == "u32") {
                return CreateIndexImpl<value_type, uint32_t, IndexScorerType::BM25>(cfg, is_growable, encoding);
            } else {
                return CreateIndexImpl<value_type, uint16_t, IndexScorerType::BM25>(cfg, is_growable, encoding);
            }
        }
    }

    bool
    PackedStorageEnabled() const {
        if (auto* index = dynamic_cast<const sparse::inverted::SindiInvertedIndexBM25U8*>(index_.get())) {
            return index->packed_storage_enabled();
        }
        if (auto* index = dynamic_cast<const sparse::inverted::SindiInvertedIndexIP*>(index_.get())) {
            return index->packed_storage_enabled();
        }

        if (auto* index = dynamic_cast<const sparse::inverted::GrowableSindiInvertedIndexIP*>(index_.get())) {
            return index->packed_storage_enabled();
        }

        return false;
    }

    bool
    version_sindi_uses_mphf_section() const {
        return index_version_ >= kSindiMphfSectionMinVersion;
    }

    void
    ConfigureSindiSerialization(sparse::inverted::InvertedIndex<value_type>* index) const {
        if (index == nullptr) {
            return;
        }

        const bool use_legacy_trailer = !version_sindi_uses_mphf_section();
        // Legacy SINDI loaders reject section counts above 4, so v10 keeps
        // MPHF bytes in DIM_MAP_REVERSE. v11 writes DIM_MAP_MPHF separately.
        if (auto* sindi_ip = dynamic_cast<sparse::inverted::SindiInvertedIndexIP*>(index)) {
            sindi_ip->set_legacy_dim_map_mphf_trailer_workaround(use_legacy_trailer);
        } else if (auto* growable_sindi_ip = dynamic_cast<sparse::inverted::GrowableSindiInvertedIndexIP*>(index)) {
            growable_sindi_ip->set_legacy_dim_map_mphf_trailer_workaround(use_legacy_trailer);
        } else if (auto* sindi_bm25 = dynamic_cast<sparse::inverted::SindiInvertedIndexBM25*>(index)) {
            sindi_bm25->set_legacy_dim_map_mphf_trailer_workaround(use_legacy_trailer);
        } else if (auto* sindi_bm25_u8 = dynamic_cast<sparse::inverted::SindiInvertedIndexBM25U8*>(index)) {
            sindi_bm25_u8->set_legacy_dim_map_mphf_trailer_workaround(use_legacy_trailer);
        } else if (auto* growable_sindi_bm25 = dynamic_cast<sparse::inverted::GrowableSindiInvertedIndexBM25*>(index)) {
            growable_sindi_bm25->set_legacy_dim_map_mphf_trailer_workaround(use_legacy_trailer);
        }
    }

    // Applies to sealed SINDI types only; growable indexes keep insertion order. Loaded indexes
    // take the order from their SINDI_DOC_ORDER section instead.
    static void
    ConfigureSindiDocReorder(sparse::inverted::InvertedIndex<value_type>* index, const SparseInvertedIndexConfig& cfg) {
        if (index == nullptr || cfg.sindi_doc_reorder.value_or("none") != "bp_kmeans") {
            return;
        }
        if (auto* sindi_ip = dynamic_cast<sparse::inverted::SindiInvertedIndexIP*>(index)) {
            sindi_ip->set_doc_reorder(true);
        } else if (auto* sindi_bm25 = dynamic_cast<sparse::inverted::SindiInvertedIndexBM25*>(index)) {
            sindi_bm25->set_doc_reorder(true);
        } else if (auto* sindi_bm25_u8 = dynamic_cast<sparse::inverted::SindiInvertedIndexBM25U8*>(index)) {
            sindi_bm25_u8->set_doc_reorder(true);
        }
    }

 private:
    static constexpr int32_t kBm25AutoU8MinVersion = 11;
    static constexpr int32_t kBlockAdaptiveDefaultMinVersion = 11;
    static constexpr int32_t kSindiMphfSectionMinVersion = 11;

    /**
     * @brief Prepare search parameters
     *
     * @param config Search config
     * @return InvertedIndexSearchParams Search parameters
     */
    expected<sparse::inverted::InvertedIndexSearchParams>
    PrepareSearchParams(const SparseInvertedIndexConfig& config) const {
        sparse::inverted::InvertedIndexSearchParams search_params = {
            .bulk_query_nnz_threshold = static_cast<size_t>(config.bulk_query_nnz_threshold.value()),
            .approx =
                {
                    .drop_ratio_search = config.drop_ratio_search.value_or(0.0f),
                    .dim_max_score_ratio = config.dim_max_score_ratio.value_or(1.05f),
                },
        };

        auto algo_need_max_scores_per_dim = [&]() {
            return search_params.algo == sparse::inverted::InvertedIndexAlgo::DAAT_WAND ||
                   search_params.algo == sparse::inverted::InvertedIndexAlgo::DAAT_MAXSCORE ||
                   search_params.algo == sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_MAXSCORE ||
                   search_params.algo == sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_WAND;
        };

        auto algo_need_block_max_data = [&]() {
            return search_params.algo == sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_MAXSCORE ||
                   search_params.algo == sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_WAND;
        };

        // prepare and check search algo
        if (config.search_algo.value() == "INHERIT") {
            search_params.algo = index_->get_build_algo();
        } else if (config.search_algo.value() == "DAAT_MAXSCORE") {
            search_params.algo = sparse::inverted::InvertedIndexAlgo::DAAT_MAXSCORE;
        } else if (config.search_algo.value() == "DAAT_WAND") {
            search_params.algo = sparse::inverted::InvertedIndexAlgo::DAAT_WAND;
        } else if (config.search_algo.value() == "BLOCK_MAX_MAXSCORE") {
            search_params.algo = sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_MAXSCORE;
        } else if (config.search_algo.value() == "BLOCK_MAX_WAND") {
            search_params.algo = sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_WAND;
        } else if (config.search_algo.value() == "TAAT_NAIVE") {
            search_params.algo = sparse::inverted::InvertedIndexAlgo::TAAT_NAIVE;
        } else if (config.search_algo.value() == "SINDI") {
            if (index_->get_build_algo() != sparse::inverted::InvertedIndexAlgo::SINDI) {
                return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                    Status::invalid_args, "search algorithm SINDI is only supported for SINDI index");
            }
            search_params.algo = sparse::inverted::InvertedIndexAlgo::SINDI;
        } else {
            return expected<sparse::inverted::InvertedIndexSearchParams>::Err(Status::invalid_args,
                                                                              "Unsupported search algorithm");
        }
        // SINDI index can only use SINDI search algorithm
        if (index_->get_build_algo() == sparse::inverted::InvertedIndexAlgo::SINDI &&
            search_params.algo != sparse::inverted::InvertedIndexAlgo::SINDI) {
            return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                Status::invalid_args, "SINDI index can only use SINDI search algorithm");
        }
        if (index_->has_max_scores_per_dim() == false && algo_need_max_scores_per_dim()) {
            return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                Status::invalid_value_in_json, "search algorithm requires max_score_per_dim");
        }
        if (index_->has_block_max_scores() == false && algo_need_block_max_data()) {
            return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                Status::invalid_value_in_json, "search algorithm requires block_max_data");
        }

        // prepare and check search metric type
        if (IsMetricType(config.metric_type.value(), metric::BM25)) {
            if (!config.bm25_avgdl.has_value()) {
                return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                    Status::invalid_args, "BM25 parameter avgdl must be set when searching");
            }
            if (index_->get_scorer_config().scorer_type != sparse::inverted::IndexScorerType::BM25) {
                return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                    Status::invalid_metric_type, "search metric type must be same as built index");
            }
            search_params.scorer_config.scorer_type = sparse::inverted::IndexScorerType::BM25;
            search_params.sindi_filter_threshold = config.sindi_bm25_filter_threshold.value();
            auto& bm25 = search_params.scorer_config.scorer_params.bm25;
            bm25.avgdl = config.bm25_avgdl.value();
            bm25.k1 = config.bm25_k1.value_or(index_->get_scorer_config().scorer_params.bm25.k1);
            bm25.b = config.bm25_b.value_or(index_->get_scorer_config().scorer_params.bm25.b);
            if (index_->h2_enabled() && !sparse::inverted::valid_bm25_scorer(search_params.scorer_config)) {
                return expected<sparse::inverted::InvertedIndexSearchParams>::Err(Status::invalid_args,
                                                                                  "Invalid BM25 search scorer");
            }
            bm25.avgdl = std::max(bm25.avgdl, 1.0f);
            if (PackedStorageEnabled()) {
                const auto& stored = index_->get_scorer_config().scorer_params.bm25;
                const auto& requested = search_params.scorer_config.scorer_params.bm25;
                // avgdl is a query-time collection statistic, even for sealed segments.
                // Allow it to vary using the existing dim_max_score_ratio pruning policy.
                if (requested.k1 != stored.k1 || requested.b != stored.b) {
                    return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                        Status::invalid_args, "Packed BM25 search parameters k1 and b must match the built index");
                }
            }

            if (search_params.algo == sparse::inverted::InvertedIndexAlgo::DAAT_WAND ||
                search_params.algo == sparse::inverted::InvertedIndexAlgo::DAAT_MAXSCORE ||
                search_params.algo == sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_WAND ||
                search_params.algo == sparse::inverted::InvertedIndexAlgo::BLOCK_MAX_MAXSCORE) {
                if (search_params.scorer_config.scorer_params.bm25.k1 !=
                        index_->get_scorer_config().scorer_params.bm25.k1 ||
                    search_params.scorer_config.scorer_params.bm25.b !=
                        index_->get_scorer_config().scorer_params.bm25.b) {
                    return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                        Status::invalid_value_in_json,
                        "BM25 parameters k1 and b in search config must be same as built index");
                }
            }
        } else if (IsMetricType(config.metric_type.value(), metric::IP)) {
            if (index_->get_scorer_config().scorer_type != sparse::inverted::IndexScorerType::IP) {
                return expected<sparse::inverted::InvertedIndexSearchParams>::Err(
                    Status::invalid_metric_type, "search metric type must be same as built index");
            }
            search_params.scorer_config.scorer_type = sparse::inverted::IndexScorerType::IP;
            search_params.sindi_filter_threshold = config.sindi_ip_filter_threshold.value();
        } else {
            return expected<sparse::inverted::InvertedIndexSearchParams>::Err(Status::invalid_metric_type,
                                                                              "Unsupported metric type");
        }

        return search_params;
    }

    bool
    version_use_raw_data() const {
        return index_version_ < SPARSE_INDEX_VERSION_USE_RAW_DATA_THRESHOLD;
    }

    bool
    version_support_fp16_quant_for_ip() const {
        return index_version_ >= SPARSE_INDEX_VERSION_SUPPORT_FP16_QUANT_FOR_IP;
    }

    static std::string
    NormalizeInvertedIndexAlgo(std::string algo) {
        std::transform(algo.begin(), algo.end(), algo.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return algo;
    }

    bool
    version_default_to_daat_maxscore() const {
        return index_version_ < 10;
    }

    bool
    version_default_to_flat_codec() const {
#ifndef KNOWHERE_WITH_CARDINAL
        // Knowhere 2.6 writes v8/v9 sparse indexes with the legacy flat codec.
        return index_version_ >= 8 && index_version_ < 10;
#else
        return false;
#endif
    }

    std::string
    default_inverted_index_codec() const {
        if (version_default_to_flat_codec()) {
            return "";
        }
        return index_version_ >= kBlockAdaptiveDefaultMinVersion ? "block_adaptive" : "block_streamvbyte";
    }

    // used to load index
    BinaryPtr binary_;

    struct MmapGuard {
        size_t map_size;
        std::string filename;
        void* map_addr;

        MmapGuard(size_t size, const std::string& fname, void* addr) : map_size(size), filename(fname), map_addr(addr) {
        }

        ~MmapGuard() {
            if (munmap(map_addr, map_size) != 0) {
                LOG_KNOWHERE_ERROR_ << "Failed to munmap file " << filename << ": " << strerror(errno);
            }
        }
    };

    std::shared_ptr<MmapGuard> mmap_guard_;

    std::shared_ptr<knowhere::ThreadPool> search_pool_;
    std::shared_ptr<knowhere::ThreadPool> build_pool_;
    const int32_t index_version_;
};  // class SparseInvertedIndexNode

// Concurrent version of SparseInvertedIndexNode
//
// Thread safety: only the overridden methods are allowed to be called concurrently.
template <typename T, bool use_wand>
class SparseInvertedIndexNodeCC : public SparseInvertedIndexNode<T, use_wand> {
    using value_type = typename T::ValueType;

 public:
    explicit SparseInvertedIndexNodeCC(const int32_t& version, const Object& object)
        : SparseInvertedIndexNode<T, use_wand>(version, object) {
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> config, bool use_knowhere_build_pool) override {
        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);

        // metric type validation
        if (!IsMetricType(cfg.metric_type.value(), metric::IP) &&
            !IsMetricType(cfg.metric_type.value(), metric::BM25)) {
            LOG_KNOWHERE_ERROR_ << Type() << " only support metric_type IP or BM25";
            return Status::invalid_metric_type;
        }

        if (IsMetricType(cfg.metric_type.value(), metric::BM25)) {
            if (!cfg.bm25_k1.has_value() || !cfg.bm25_b.has_value() || !cfg.bm25_avgdl.has_value()) {
                return Status::invalid_args;
            }
        }

        RETURN_IF_ERROR(this->ResolveAutoQuantTypeForTrain(dataset, cfg, true));

        // create index
        auto index_or = this->CreateIndex(cfg, true);
        if (!index_or.has_value()) {
            return index_or.error();
        }

        if (this->index_ != nullptr) {
            LOG_KNOWHERE_WARNING_
                << Type()
                << " index has already been created, Train() will delete the old index and recreate a new one";
        }

        this->index_ = std::move(index_or.value());

        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> config, bool use_knowhere_build_pool) override {
        std::unique_lock<std::mutex> lock(mutex_);
        uint64_t task_id = next_task_id_++;
        add_tasks_.push(task_id);

        // add task is allowed to run only after all search tasks that come before it have finished.
        cv_.wait(lock, [this, task_id]() { return current_task_id_ == task_id && active_readers_ == 0; });

        auto res = SparseInvertedIndexNode<T, use_wand>::Add(dataset, config, use_knowhere_build_pool);

        auto cfg = static_cast<const SparseInvertedIndexConfig&>(*config);
        if (IsMetricType(cfg.metric_type.value(), metric::IP)) {
            // insert dataset to raw data if metric type is IP
            auto data = static_cast<const sparse::SparseRow<value_type>*>(dataset->GetTensor());
            auto rows = dataset->GetRows();
            raw_data_.insert(raw_data_.end(), data, data + rows);
        }

        add_tasks_.pop();
        current_task_id_++;
        lock.unlock();
        cv_.notify_all();
        return res;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        ReadPermission permission(*this);
        return SparseInvertedIndexNode<T, use_wand>::Search(dataset, std::move(cfg), bitset, op_context);
    }

    expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override {
        ReadPermission permission(*this);
        return SparseInvertedIndexNode<T, use_wand>::AnnIterator(dataset, std::move(cfg), bitset,
                                                                 use_knowhere_search_pool, op_context);
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override {
        ReadPermission permission(*this);
        return SparseInvertedIndexNode<T, use_wand>::RangeSearch(dataset, std::move(cfg), bitset, op_context);
    }

    int64_t
    Dim() const override {
        ReadPermission permission(*this);
        return SparseInvertedIndexNode<T, use_wand>::Dim();
    }

    int64_t
    Size() const override {
        ReadPermission permission(*this);
        return SparseInvertedIndexNode<T, use_wand>::Size();
    }

    int64_t
    Count() const override {
        ReadPermission permission(*this);
        return SparseInvertedIndexNode<T, use_wand>::Count();
    }

    std::string
    Type() const override {
        return use_wand ? knowhere::IndexEnum::INDEX_SPARSE_WAND_CC
                        : knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC;
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        ReadPermission permission(*this);

        if (raw_data_.empty()) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "GetVectorByIds failed: raw data is empty");
        }
        if (dataset == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "GetVectorByIds dataset is null");
        }

        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();
        std::vector<int64_t> in_ids;
        auto status = this->CompactOutToIn(ids, rows, in_ids);
        if (status != Status::success) {
            return expected<DataSetPtr>::Err(status, "GetVectorByIds failed to map ids");
        }
        ids = in_ids.data();
        rows = static_cast<int64_t>(in_ids.size());
        if (rows == 0) {
            // Public-id retrieve may compact missing nullable ids to an empty
            // storage-id set. Return an empty sparse result without touching
            // backend storage.
            auto res = GenResultDataSet(0, 0, static_cast<const sparse::SparseRow<value_type>*>(nullptr));
            res->SetIsSparse(true);
            return res;
        }
        auto data = std::make_unique<sparse::SparseRow<value_type>[]>(rows);
        int64_t dim = 0;

        try {
            for (int64_t i = 0; i < rows; ++i) {
                data[i] = raw_data_[ids[i]];
                dim = std::max(dim, data[i].dim());
            }
        } catch (std::exception& e) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "GetVectorByIds failed: " + std::string(e.what()));
        }

        auto res = GenResultDataSet(rows, dim, data.release());
        res->SetIsSparse(true);

        return res;
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& /*version*/) {
        if (!config.metric_type.has_value()) {
            return false;
        }

        return IsMetricType(config.metric_type.value(), metric::IP);
    }

    [[nodiscard]] bool
    HasRawData(const std::string& metric_type) const override {
        return IsMetricType(metric_type, metric::IP);
    }

    Status
    Serialize(BinarySet& binset) const override {
        return Status::not_implemented;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> config) override {
        return Status::not_implemented;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> config) override {
        return Status::not_implemented;
    }

 private:
    struct ReadPermission {
        ReadPermission(const SparseInvertedIndexNodeCC& node) : node_(node) {
            std::unique_lock<std::mutex> lock(node_.mutex_);
            uint64_t task_id = node_.next_task_id_++;
            // read task may execute only after all add tasks that come before it have finished.
            if (!node_.add_tasks_.empty() && task_id > node_.add_tasks_.front()) {
                node_.cv_.wait(
                    lock, [this, task_id]() { return node_.add_tasks_.empty() || task_id < node_.add_tasks_.front(); });
            }
            // read task is allowed to run, block all add tasks
            node_.active_readers_++;
        }

        ~ReadPermission() {
            std::unique_lock<std::mutex> lock(node_.mutex_);
            node_.active_readers_--;
            node_.current_task_id_++;
            node_.cv_.notify_all();
        }

        const SparseInvertedIndexNodeCC& node_;
    };

    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    mutable int64_t active_readers_ = 0;
    mutable std::queue<uint64_t> add_tasks_;
    mutable uint64_t next_task_id_ = 0;
    mutable uint64_t current_task_id_ = 0;
    mutable std::vector<sparse::SparseRow<value_type>> raw_data_ = {};
};  // class SparseInvertedIndexNodeCC

KNOWHERE_SIMPLE_REGISTER_SPARSE_FLOAT_GLOBAL(SPARSE_INVERTED_INDEX, SparseInvertedIndexNode, knowhere::feature::MMAP,
                                             /*use_wand=*/false)
KNOWHERE_SIMPLE_REGISTER_SPARSE_FLOAT_GLOBAL(SPARSE_WAND, SparseInvertedIndexNode, knowhere::feature::MMAP,
                                             /*use_wand=*/true)
KNOWHERE_SIMPLE_REGISTER_SPARSE_FLOAT_GLOBAL(SPARSE_INVERTED_INDEX_CC, SparseInvertedIndexNodeCC,
                                             knowhere::feature::MMAP,
                                             /*use_wand=*/false)
KNOWHERE_SIMPLE_REGISTER_SPARSE_FLOAT_GLOBAL(SPARSE_WAND_CC, SparseInvertedIndexNodeCC, knowhere::feature::MMAP,
                                             /*use_wand=*/true)
}  // namespace knowhere
