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
#ifndef INDEX_NODE_WITH_DATA_VIEW_REFINER_H
#define INDEX_NODE_WITH_DATA_VIEW_REFINER_H
#include <atomic>
#include <concepts>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

#include "faiss/utils/random.h"
#include "index/data_view_dense_index/data_view_dense_index.h"
#include "index/data_view_dense_index/data_view_index_config.h"
#include "knowhere/comp/rw_lock.h"
#include "knowhere/context.h"
#include "knowhere/index/index_node.h"

namespace knowhere {

class DataViewIndexFlat;

namespace detail {

template <typename BaseNode>
concept HasPreparedAdd =
    requires(BaseNode& base, const DataSetPtr& ds, std::function<void()> hook) { base.PrepareAdd(ds).Commit(hook); };

template <typename BaseNode>
concept NativeDataTypeBaseIndex = requires {
    { BaseNode::kAcceptsNativeDataType } -> std::convertible_to<bool>;
} && BaseNode::kAcceptsNativeDataType;

}  // namespace detail

/*
IndexNodeWithDataViewRefiner is a just in time index, support concurrent build and search.
This kind of index will not keep raw data anymore, so init it with a get raw data function(ViewDataOp).
And it maintain a basic index (code size < raw data size) and a refiner.
If metric == Cosine, base index will normalize all vectors, and replaced with Inner product;
refine_index will compute the IP distances, and divide by ||x|| and ||y||.
*/
template <typename DataType, typename BaseIndexNode>
class IndexNodeWithDataViewRefiner : public IndexNode {
    static_assert(KnowhereFloatTypeCheck<DataType>::value);

 public:
    IndexNodeWithDataViewRefiner(const int32_t& version, const Object& object) : IndexNode(version) {
        auto data_view_index_pack = dynamic_cast<const Pack<ViewDataOp>*>(&object);
        if (data_view_index_pack == nullptr || !data_view_index_pack->GetPack()) {
            throw StatusException(Status::invalid_args, "a data view index requires a ViewDataOp");
        }
        view_data_op_ = data_view_index_pack->GetPack();
        base_index_ = std::make_unique<BaseIndexNode>(version, nullptr);
        need_bitset_exact_count_.store(base_index_->NeedBitsetExactCount(), std::memory_order_relaxed);
        base_index_lock_ = std::make_unique<FairRWLock>();
        emb_list_lock_ = std::make_unique<FairRWLock>();
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override;

    expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override;

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "Data View Index not maintain raw data.");
    }

    Status
    AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
               bool use_knowhere_build_pool) override;

    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        if (!trained_.load(std::memory_order_acquire)) {
            return std::nullopt;
        }
        return refine_offset_index_->GetQueryCodeSize();
    }

    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override;

    expected<DataSetPtr>
    SearchEmbList(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                  milvus::OpContext* op_context = nullptr) const override;

    expected<DataSetPtr>
    GetEmbListByIds(const DataSetPtr dataset, const std::string& metric_type,
                    milvus::OpContext* op_context) const override {
        if (emb_list_offset_ != nullptr && GetIdMap().type() == IdMap::Type::GROWING) {
            FairReadLockGuard guard(*this->emb_list_lock_);
            return IndexNode::GetEmbListByIds(dataset, metric_type, op_context);
        }
        return IndexNode::GetEmbListByIds(dataset, metric_type, op_context);
    }

    expected<PreparedBitset>
    PrepareBitset(BitsetView bitset) const override {
        if (bitset.num_bits() != 0 && emb_list_offset_ != nullptr && GetIdMap().type() == IdMap::Type::GROWING) {
            FairReadLockGuard guard(*this->emb_list_lock_);
            return IndexNode::PrepareBitset(bitset);
        }
        return IndexNode::PrepareBitset(bitset);
    }

    static Status
    StaticConfigCheck(const Config& cfg, PARAM_TYPE /*paramType*/, std::string& msg) {
        auto base_cfg = static_cast<const BaseConfig&>(cfg);
        if constexpr (KnowhereFloatTypeCheck<DataType>::value) {
            // Decompose compound metrics (MAX_SIM_*, DTW_*) used by emb-list refiner variants
            // (e.g. SCANN_DVR) down to their underlying base metric. For plain L2/IP/COSINE
            // get_sub_metric_type returns nullopt and we fall back to the raw value.
            const auto& raw_metric = base_cfg.metric_type.value();
            const auto& base_metric = get_sub_metric_type(raw_metric).value_or(raw_metric);
            if (IsMetricType(base_metric, metric::L2) || IsMetricType(base_metric, metric::IP) ||
                IsMetricType(base_metric, metric::COSINE)) {
            } else {
                msg = "metric type " + raw_metric +
                      " not found or not supported, supported: [L2 IP COSINE] (or MAX_SIM_*/DTW_* "
                      "compound forms thereof)";
                return Status::invalid_metric_type;
            }
        }
        return Status::success;
    }

    static bool
    CommonHasRawData() {
        return false;
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        return false;
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        return false;
    }

    bool
    NeedBitsetExactCount() const override {
        return need_bitset_exact_count_.load(std::memory_order_acquire);
    }

    void
    SetIdMapType(IdMap::Type type) override {
        // DataView and its nested base index share one compact id domain.
        FairWriteLockGuard emb_list_guard(*this->emb_list_lock_);
        FairWriteLockGuard guard(*this->base_index_lock_);
        IndexNode::SetIdMapType(type);
        if (base_index_ != nullptr) {
            base_index_->SetIdMapType(type);
        }
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        if (!this->base_index_) {
            return expected<DataSetPtr>::Err(Status::empty_index, "Data View Index not maintain raw data.");
        }
        FairReadLockGuard guard(*this->base_index_lock_);
        auto meta = this->base_index_->GetIndexMeta(std::move(cfg));
        return meta;
    }

    Status
    Serialize(BinarySet& binset) const override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not Serialize.";
        return Status::not_implemented;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg, milvus::OpContext* op_context) override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not Deserialize";
        return Status::not_implemented;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg,
                        milvus::OpContext* op_context) override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not DeserializeFromFile";
        return Status::not_implemented;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        auto base_index_cfg = BaseIndexNode::StaticCreateConfig();
        if (dynamic_cast<ScannConfig*>(base_index_cfg.get())) {
            return std::make_unique<ScannWithDataViewRefinerConfig>();
        }
        if (dynamic_cast<IndexWithDataViewRefinerBaseConfig*>(base_index_cfg.get())) {
            return base_index_cfg;
        }
        return std::make_unique<IndexWithDataViewRefinerBaseConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        if (base_index_->Type() == IndexEnum::INDEX_FAISS_SCANN) {
            return std::make_unique<ScannWithDataViewRefinerConfig>();
        }
        auto base_index_cfg = base_index_->CreateConfig();
        if (dynamic_cast<IndexWithDataViewRefinerBaseConfig*>(base_index_cfg.get())) {
            return base_index_cfg;
        }
        return std::make_unique<IndexWithDataViewRefinerBaseConfig>();
    }

    int64_t
    Dim() const override {
        if (!trained_.load(std::memory_order_acquire)) {
            return -1;
        }
        return this->refine_offset_index_->Dim();
    }

    int64_t
    Size() const override {
        if (this->base_index_) {
            FairReadLockGuard guard(*this->base_index_lock_);
            auto size = this->base_index_->Size();
            if constexpr (detail::HasPreparedAdd<BaseIndexNode>) {
                size +=
                    this->refine_offset_index_ ? static_cast<int64_t>(this->refine_offset_index_->SizeInBytes()) : 0;
            }
            return size;
        }
        return 0;
    }

    int64_t
    Count() const override {
        if (this->base_index_) {
            FairReadLockGuard guard(*this->base_index_lock_);
            auto count = this->base_index_->Count();
            return count;
        }
        return 0;
    }

    std::string
    Type() const override;

 private:
    static expected<DataSetPtr>
    RefinementError(const std::exception& error) {
        if (detail::IsCancellationException(error)) {
            return expected<DataSetPtr>::Err(Status::cancelled, error.what());
        }
        LOG_KNOWHERE_WARNING_ << "data view index inner error: " << error.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, error.what());
    }

    class iterator : public IndexIterator {
     public:
        iterator(std::shared_ptr<DataViewIndexFlat> refine_offset_index, IndexNode::IteratorPtr base_workspace,
                 std::unique_ptr<DataType[]>&& copied_query, bool larger_is_closer, bool use_quant,
                 float refine_ratio = 0.5f, bool retain_iterator_order = false, bool convert_l2_to_cosine = false,
                 bool is_zero_query = false)
            : IndexIterator(larger_is_closer, false, refine_ratio, retain_iterator_order),
              refine_offset_index_(std::move(refine_offset_index)),
              copied_query_(std::move(copied_query)),
              base_workspace_(std::move(base_workspace)),
              convert_l2_to_cosine_(convert_l2_to_cosine),
              is_zero_query_(is_zero_query) {
            if (refine_) {
                refine_computer_ = SelectDataViewComputer(
                    refine_offset_index_->GetViewData(), refine_offset_index_->DataFormat(),
                    refine_offset_index_->Metric(), refine_offset_index_->Dim(), refine_offset_index_->IsCosine(),
                    use_quant ? refine_offset_index_->GetQuantData() : nullptr);
                refine_computer_->set_query((const float*)copied_query_.get());
            }
        }

        expected<std::pair<int64_t, float>>
        next_impl() override {
            if (!initialized_) {
                initialize();
            }
            if (!refine_) {
                auto next = base_workspace_->Next();
                if (!next.has_value()) {
                    return next;
                }
                const int64_t raw_id = next.value().first;
                float dist = next.value().second;
                if (convert_l2_to_cosine_) {
                    // SCANN_DVR adapts COSINE to L2 over unit-normalized vectors, so ||x - y||^2 = 2 - 2 * cos(x, y),
                    // except zero vectors are left unnormalized by NormalizeVec and have cosine similarity 0.0f.
                    if (is_zero_query_ || (raw_id >= 0 && refine_offset_index_->IsZeroVector(raw_id))) {
                        dist = 0.0f;
                    } else {
                        dist = 1.0f - 0.5f * dist;
                    }
                }
                return std::make_pair(MapResultId(raw_id), dist);
            } else {
                if (refined_res_.empty()) {
                    return expected<std::pair<int64_t, float>>::Err(Status::knowhere_inner_error, "No more elements");
                }
                auto ret = refined_res_.top();
                refined_res_.pop();
                UpdateNext();
                if (retain_iterator_order_) {
                    while (true) {
                        auto has_next = has_next_impl();
                        if (!has_next.has_value()) {
                            return expected<std::pair<int64_t, float>>::Err(has_next.error(), has_next.what());
                        }
                        if (!has_next.value()) {
                            break;
                        }
                        auto next_ret = refined_res_.top();
                        if (next_ret.val >= ret.val) {
                            break;
                        }
                        refined_res_.pop();
                        UpdateNext();
                    }
                }
                return std::make_pair(MapResultId(ret.id), ret.val * sign_);
            }
        }

        expected<bool>
        has_next_impl() override {
            if (!initialized_) {
                initialize();
            }
            if (!refine_) {
                return base_workspace_->HasNext();
            } else {
                if (!refined_res_.empty()) {
                    return true;
                }
                return base_workspace_->HasNext();
            }
        }

        void
        initialize() override {
            if (initialized_) {
                throw std::runtime_error("initialize should not be called twice");
            }
            UpdateNext();
            initialized_ = true;
        }

     protected:
        float
        raw_distance(int64_t id) override {
            if (refine_computer_ == nullptr) {
                throw std::runtime_error("refine computer is null in offset refine index.");
            }
            if (refine_offset_index_->Count() <= id) {
                throw std::runtime_error("the id of result larger than index rows count.");
            }
            float dis = refine_computer_->operator()(id);
            dis = refine_offset_index_->IsCosine() ? dis / refine_offset_index_->GetDataNorm(id) : dis;
            return dis;
        }

     private:
        // Called from throwing contexts (initialize/next_impl); errors from the base workspace
        //   are rethrown as StatusException so GuardedCall at the public Next()/HasNext()
        //   boundary restores the original status instead of recoding it.
        void
        UpdateNext() {
            auto base_has_next = [&]() {
                auto has_next = base_workspace_->HasNext();
                if (!has_next.has_value()) {
                    throw StatusException(has_next.error(), has_next.what());
                }
                return has_next.value();
            };
            if (!base_has_next() || refine_ == false) {
                return;
            }
            while (base_has_next() && (refined_res_.empty() || refined_res_.size() < min_refine_size())) {
                auto next = base_workspace_->Next();
                if (!next.has_value()) {
                    throw StatusException(next.error(), next.what());
                }
                refined_res_.emplace(next.value().first, raw_distance(next.value().first) * sign_);
            }
        }

     private:
        bool initialized_ = false;
        std::shared_ptr<DataViewIndexFlat> refine_offset_index_ = nullptr;
        std::unique_ptr<DataType[]> copied_query_ = nullptr;
        IndexNode::IteratorPtr base_workspace_ = nullptr;
        std::unique_ptr<faiss::DistanceComputer> refine_computer_ = nullptr;
        bool convert_l2_to_cosine_ = false;
        bool is_zero_query_ = false;
    };
    static std::tuple<DataSetPtr, std::vector<float>>
    PrepareCoarseRows(const DataSetPtr& src, bool is_cosine, std::optional<int64_t> start = std::nullopt,
                      std::optional<int64_t> count = std::nullopt, std::optional<int64_t> filling_dim = std::nullopt);

 protected:
    std::shared_ptr<DataViewIndexFlat>
        refine_offset_index_;  // a data view flat index to maintain raw data without extra memory

 private:
    // Published once via trained_ (release/acquire) at the end of Train() so hot read paths
    // can access immutable trained metadata without acquiring base_index_lock_.
    std::atomic<bool> trained_{false};
    std::atomic<bool> need_bitset_exact_count_{false};
    bool is_cosine_ = false;
    int64_t base_index_dim_ = 0;
    ViewDataOp view_data_op_;
    std::unique_ptr<BaseIndexNode> base_index_;  // base_index holds coarse quantized codes in memory
    std::unique_ptr<FairRWLock>
        base_index_lock_;  // base_index_lock_ protects all concurrent writes/reads access of base_index_
    // Protects growing emb_list metadata (emb_list_offset_, emb_list_strategy_, id_map_ emb_list domain) independently
    // from base_index_lock_ to avoid FairRWLock reader-reentrancy deadlocks during SearchEmbList.
    // Lock order: always acquire emb_list_lock_ before base_index_lock_.
    std::unique_ptr<FairRWLock> emb_list_lock_;
};

namespace {
constexpr int64_t kBatchSize = 4096;
constexpr int64_t kRandomSeed = 1234;
constexpr const char* kIndexNodeSuffixWithDataViewRefiner = "_DVR";  // short express of Data View Refine

template <typename DataType>
inline std::tuple<DataSetPtr, std::vector<float>>
ConvertToBaseIndexFp32DataSet(const DataSetPtr& src, bool is_cosine = false,
                              const std::optional<int64_t> start = std::nullopt,
                              const std::optional<int64_t> count = std::nullopt,
                              const std::optional<int64_t> filling_dim = std::nullopt) {
    auto src_dim = src->GetDim();
    auto des_dim = filling_dim.value_or(src_dim);
    auto fp32_ds = ConvertFromDataTypeIfNeeded<DataType>(src, start, count, filling_dim);
    if (is_cosine) {
        if (std::is_same_v<DataType, fp32> && src_dim == des_dim) {
            return CopyAndNormalizeDataset<fp32>(fp32_ds);
        } else {
            auto rows = fp32_ds->GetRows();
            auto norms_vec = NormalizeVecs((float*)fp32_ds->GetTensor(), rows, des_dim);
            return std::make_tuple(fp32_ds, norms_vec);
        }
    }
    return std::make_tuple(fp32_ds, std::vector<float>());
}
}  // namespace

template <typename DataType, typename BaseIndexNode>
std::tuple<DataSetPtr, std::vector<float>>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::PrepareCoarseRows(const DataSetPtr& src, bool is_cosine,
                                                                         std::optional<int64_t> start,
                                                                         std::optional<int64_t> count,
                                                                         std::optional<int64_t> filling_dim) {
    if constexpr (detail::NativeDataTypeBaseIndex<BaseIndexNode>) {
        const auto src_rows = src->GetRows();
        const auto src_dim = src->GetDim();
        const int64_t des_dim = filling_dim.value_or(src_dim);
        const int64_t off = start.value_or(0);
        const int64_t n = count.value_or(src_rows - off);
        if (des_dim == src_dim) {
            DataSetPtr slice = src;
            if (off != 0 || n != src_rows) {
                const auto* raw = static_cast<const DataType*>(src->GetTensor());
                slice = GenDataSet(n, src_dim, raw + off * src_dim);
            }
            if (is_cosine) {
                return CopyAndNormalizeDataset<DataType>(slice);
            }
            return {std::move(slice), {}};
        }
        if (des_dim <= 0) {
            throw std::length_error("padded coarse dataset dim must be positive");
        }
        const auto des_dim_u = static_cast<size_t>(des_dim);
        const auto n_u = n > 0 ? static_cast<size_t>(n) : size_t{0};
        if (n_u > std::numeric_limits<size_t>::max() / des_dim_u) {
            throw std::length_error("padded coarse dataset size overflows");
        }
        std::unique_ptr<DataType[]> padded(n > 0 ? new DataType[n_u * des_dim_u] : nullptr);
        if (n > 0) {
            const auto* raw = static_cast<const DataType*>(src->GetTensor());
            const int64_t copy_dim = std::min(src_dim, des_dim);
            for (int64_t i = 0; i < n; ++i) {
                auto* dst = padded.get() + i * des_dim;
                std::copy_n(raw + (off + i) * src_dim, copy_dim, dst);
                if (des_dim > copy_dim) {
                    std::fill_n(dst + copy_dim, des_dim - copy_dim, DataType(0.0f));
                }
            }
        }
        auto native_ds = GenDataSet(n, des_dim, padded.get());
        native_ds->SetIsOwner(padded != nullptr);
        auto* raw_padded = padded.release();
        if (is_cosine) {
            auto norms = NormalizeVecs<DataType>(raw_padded, static_cast<size_t>(n), static_cast<int32_t>(des_dim));
            return {std::move(native_ds), std::move(norms)};
        }
        return {std::move(native_ds), {}};
    }
    return ConvertToBaseIndexFp32DataSet<DataType>(src, is_cosine, start, count, filling_dim);
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                                             bool use_knowhere_build_pool) {
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() <= 0 || dataset->GetDim() <= 0 ||
        dataset->GetTensor() == nullptr) {
        return Status::invalid_args;
    }
    BaseConfig& base_cfg = static_cast<BaseConfig&>(*cfg);
    if (!base_cfg.metric_type.has_value()) {
        return Status::invalid_args;
    }
    const auto& metric_str = base_cfg.metric_type.value();
    const bool is_cosine = IsMetricType(metric_str, knowhere::metric::COSINE);
    const bool is_l2 = IsMetricType(metric_str, knowhere::metric::L2);
    const bool is_ip = IsMetricType(metric_str, knowhere::metric::IP);
    if (!is_cosine && !is_l2 && !is_ip) {
        return Status::invalid_metric_type;
    }
    auto dim = dataset->GetDim();
    auto train_rows = dataset->GetRows();
    auto data = dataset->GetTensor();
    auto refine_type_opt = GetRefineType(&base_cfg);
    if (refine_type_opt == std::nullopt) {
        LOG_KNOWHERE_WARNING_ << "fail to get refine type in config ";
        return Status::invalid_args;
    }
    auto refine_type = static_cast<RefineType>(refine_type_opt.value());
    // construct refiner
    const MetricType refine_metric = is_cosine ? metric::IP : (is_l2 ? metric::L2 : metric::IP);
    FairWriteLockGuard guard(*this->base_index_lock_);
    if (this->refine_offset_index_ != nullptr) {
        LOG_KNOWHERE_WARNING_ << "data view index is already trained; online rebuild is not supported";
        return Status::not_implemented;
    }
    // construct quant index and train:
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::TRAIN, dim);
    const bool track_zero_vectors =
        is_cosine && base_cfg.metric_type.has_value() && IsMetricType(base_cfg.metric_type.value(), metric::L2);
    auto base_index_dim = static_cast<int64_t>(base_cfg.dim.value_or(dim));
    auto build_thread_num = base_cfg.num_build_thread;

    LOG_KNOWHERE_DEBUG_ << "Generate Base Index with dim: " << base_index_dim << std::endl;
    DataSetPtr coarse_train_ds;
    std::shared_ptr<DataViewIndexFlat> new_refiner;
    try {
        // Train the refiner first so any temporary FP32 conversion inside QuantRefine::Train does not overlap
        // in memory with coarse_train_ds, and pass nullopt bounds so fp32 non-cosine avoids an extra copy.
        new_refiner = std::make_shared<DataViewIndexFlat>(dim, datatype_v<DataType>, refine_metric, this->view_data_op_,
                                                          is_cosine, refine_type, build_thread_num, track_zero_vectors);
        new_refiner->Train(train_rows, data, use_knowhere_build_pool);
        coarse_train_ds =
            std::get<0>(PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim));
        if (coarse_train_ds == nullptr) {
            return Status::invalid_args;
        }
    } catch (const std::bad_alloc&) {
        return Status::malloc_error;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
        return Status::internal_error;
    }
    Status status = base_index_->Train(coarse_train_ds, cfg, use_knowhere_build_pool);
    if (status != Status::success) {
        return status;
    }
    this->is_cosine_ = is_cosine;
    this->base_index_dim_ = base_index_->Dim() > 0 ? base_index_->Dim() : base_index_dim;
    this->refine_offset_index_ = std::move(new_refiner);
    this->need_bitset_exact_count_.store(base_index_->NeedBitsetExactCount(), std::memory_order_release);
    this->trained_.store(true, std::memory_order_release);
    return Status::success;
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                                           bool use_knowhere_build_pool) {
    if (this->base_index_ == nullptr || !trained_.load(std::memory_order_acquire)) {
        return Status::index_not_trained;
    }
    const auto& refiner = this->refine_offset_index_;
    const bool is_cosine = this->is_cosine_;
    const int64_t base_index_dim = this->base_index_dim_;
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() < 0) {
        return Status::invalid_args;
    }
    auto rows = dataset->GetRows();
    if (rows == 0) {
        return Status::success;
    }
    if (dataset->GetDim() != refiner->Dim()) {
        return Status::invalid_args;
    }
    auto dim = dataset->GetDim();
    auto data = static_cast<const DataType*>(dataset->GetTensor());
    if (data == nullptr) {
        return Status::invalid_args;
    }
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::TRAIN, dim);
    if constexpr (detail::HasPreparedAdd<BaseIndexNode>) {
        // Prepare coarse rows, base-index state, and refiner codes/norms outside the write lock
        // so the critical section performs only fast in-memory publication and rollback.
        try {
            auto [base_ds, norms] = PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim);
            auto prepared = [&] {
                FairReadLockGuard guard(*this->base_index_lock_);
                return base_index_->PrepareAdd(base_ds);
            }();
            base_ds.reset();
            const float* norms_ptr = norms.empty() ? nullptr : norms.data();
            auto refiner_batch = refiner->PrepareAdd(rows, data, norms_ptr, use_knowhere_build_pool);
            norms.clear();
            norms.shrink_to_fit();

            FairWriteLockGuard guard(*this->base_index_lock_);
            const auto old_count = refiner->Count();
            bool refiner_updated = false;
            try {
                std::move(prepared).Commit([&] {
                    refiner_updated = true;
                    refiner->CommitAdd(std::move(refiner_batch));
                });
            } catch (...) {
                if (refiner_updated) {
                    refiner->RollbackAdd(old_count);
                }
                throw;
            }
        } catch (const std::invalid_argument& e) {
            LOG_KNOWHERE_WARNING_ << "data view index invalid add args: " << e.what();
            return Status::invalid_args;
        } catch (const std::length_error& e) {
            LOG_KNOWHERE_WARNING_ << "data view index add length error: " << e.what();
            return Status::arithmetic_overflow;
        } catch (const std::bad_alloc&) {
            return Status::malloc_error;
        } catch (const std::exception& e) {
            if (detail::IsCancellationException(e)) {
                return Status::cancelled;
            }
            LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
            return Status::internal_error;
        }
        return Status::success;
    } else {
        for (int64_t blk_i = 0; blk_i < rows; blk_i += kBatchSize) {
            const int64_t blk_size = std::min<int64_t>(kBatchSize, rows - blk_i);
            DataSetPtr base_ds;
            DataViewIndexFlat::PreparedAddBatch refiner_batch;
            try {
                auto [coarse_ds, norms] = PrepareCoarseRows(dataset, is_cosine, blk_i, blk_size, base_index_dim);
                const float* norms_ptr = norms.empty() ? nullptr : norms.data();
                refiner_batch = refiner->PrepareAdd(blk_size, data + blk_i * dim, norms_ptr, use_knowhere_build_pool);
                base_ds = std::move(coarse_ds);
            } catch (const std::bad_alloc&) {
                return Status::malloc_error;
            } catch (const std::exception& e) {
                LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
                return Status::internal_error;
            }
            Status add_stat = Status::success;
            try {
                FairWriteLockGuard guard(*this->base_index_lock_);
                const auto old_count = refiner->Count();
                try {
                    refiner->CommitAdd(std::move(refiner_batch));
                    add_stat = base_index_->Add(base_ds, cfg, use_knowhere_build_pool);
                    if (add_stat != Status::success) {
                        refiner->RollbackAdd(old_count);
                    }
                } catch (...) {
                    refiner->RollbackAdd(old_count);
                    throw;
                }
            } catch (const std::bad_alloc&) {
                return Status::malloc_error;
            } catch (const std::exception& e) {
                LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
                return Status::internal_error;
            }

            if (add_stat != Status::success) {
                return add_stat;
            }
        }
        return Status::success;
    }
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                                                  const size_t* lims, size_t num_rows,
                                                                  bool use_knowhere_build_pool) {
    if (dataset == nullptr || cfg == nullptr) {
        return Status::invalid_args;
    }
    auto& config = static_cast<BaseConfig&>(*cfg);
    if (!config.metric_type.has_value()) {
        return Status::invalid_args;
    }
    auto original_metric_type = config.metric_type.value();
    auto el_metric_type_or = get_el_metric_type(original_metric_type);
    if (!el_metric_type_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Invalid metric type for emb_list: " << original_metric_type;
        return Status::emb_list_inner_error;
    }
    auto sub_metric_type_or = get_sub_metric_type(original_metric_type);
    if (!sub_metric_type_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Invalid sub metric type for emb_list: " << original_metric_type;
        return Status::emb_list_inner_error;
    }

    FairWriteLockGuard emb_list_guard(*this->emb_list_lock_);
    if (emb_list_offset_ == nullptr || emb_list_offset_->offset.empty()) {
        LOG_KNOWHERE_WARNING_ << "emb_list offset is empty, should call BuildEmbList first";
        return Status::emb_list_inner_error;
    }
    const auto append_el_count = GetEmbListCount(dataset);
    if (lims == nullptr || append_el_count == 0) {
        LOG_KNOWHERE_WARNING_ << "emb list offsets and a positive list count are required";
        return Status::invalid_args;
    }
    if (dataset->GetRows() < 0 || std::cmp_not_equal(dataset->GetRows(), num_rows)) {
        return Status::invalid_args;
    }
    const auto old_vector_count = emb_list_offset_->offset.back();
    if (num_rows > std::numeric_limits<size_t>::max() - old_vector_count) {
        return Status::arithmetic_overflow;
    }
    const auto new_vector_count = old_vector_count + num_rows;
    if (lims[0] != old_vector_count) {
        LOG_KNOWHERE_WARNING_ << "emb list offset is not continuous";
        return Status::emb_list_inner_error;
    }
    for (size_t i = 1; i <= append_el_count; ++i) {
        if (lims[i] < lims[i - 1]) {
            LOG_KNOWHERE_WARNING_ << "emb list offset is not increasing";
            return Status::emb_list_inner_error;
        }
    }
    if (lims[append_el_count] != new_vector_count) {
        LOG_KNOWHERE_WARNING_ << "emb list offset should end with the total_cnt of the whole index";
        return Status::emb_list_inner_error;
    }
    if (id_map_.type() != IdMap::Type::GROWING) {
        LOG_KNOWHERE_WARNING_ << "emb_list append requires a growing id map";
        return Status::invalid_args;
    }
    if (emb_list_strategy_ != nullptr && emb_list_strategy_->NeedsBaseIndexIDMap()) {
        const auto& ebl_ids = id_map_.InToOutIds(IdMap::Domain::EMB_LIST);
        if (ebl_ids.size() != old_vector_count && ebl_ids.size() != new_vector_count) {
            LOG_KNOWHERE_WARNING_ << "invalid emb_list external id map size: " << ebl_ids.size()
                                  << ", expected: " << old_vector_count << " or " << new_vector_count;
            return Status::invalid_args;
        }
        if (ebl_ids.size() == old_vector_count) {
            if (!ebl_ids.is_append_array()) {
                LOG_KNOWHERE_WARNING_ << "emb_list append requires a growing id map";
                return Status::invalid_args;
            }
            const auto old_el_count = emb_list_offset_->num_el();
            if (append_el_count > std::numeric_limits<size_t>::max() - old_el_count) {
                return Status::arithmetic_overflow;
            }
            const auto new_el_count = old_el_count + append_el_count;
            if (id_map_.InToOutIds().empty()) {
                if (std::cmp_greater(new_el_count - 1, std::numeric_limits<int32_t>::max())) {
                    return Status::invalid_args;
                }
            } else if (new_el_count > id_map_.InCount()) {
                return Status::invalid_args;
            }
        }
    }

    if (this->base_index_ == nullptr || !trained_.load(std::memory_order_acquire)) {
        return Status::index_not_trained;
    }
    if (num_rows > 0) {
        emb_list_offset_->offset.reserve(emb_list_offset_->offset.size() + append_el_count);
        config.metric_type = sub_metric_type_or.value();
        RETURN_IF_ERROR(Add(dataset, std::move(cfg), use_knowhere_build_pool));
    }
    return this->AppendEmbListOffsetAndIdMap(lims, num_rows, append_el_count);
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg,
                                                              const BitsetView& bitset,
                                                              milvus::OpContext* op_context) const {
    if (this->base_index_ == nullptr || !trained_.load(std::memory_order_acquire)) {
        LOG_KNOWHERE_WARNING_ << "search on empty index";
        return expected<DataSetPtr>::Err(Status::empty_index, "index not is trained.");
    }
    const auto& refiner = this->refine_offset_index_;
    const bool is_cosine = this->is_cosine_;
    const int64_t base_index_dim = this->base_index_dim_;
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() < 0 || dataset->GetDim() != refiner->Dim() ||
        (dataset->GetRows() > 0 && dataset->GetTensor() == nullptr)) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid search dataset or config.");
    }
    BaseConfig& base_cfg = static_cast<BaseConfig&>(*cfg);
    auto nq = dataset->GetRows();
    auto dim = dataset->GetDim();
    if (!base_cfg.k.has_value() || base_cfg.k.value() <= 0) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid topk in Search config.");
    }
    auto topk = base_cfg.k.value();
    auto refine_with_quant_opt = GetRefineWithQuant(&base_cfg);
    if (refine_with_quant_opt == std::nullopt) {
        LOG_KNOWHERE_WARNING_ << "fail to get refine with quant in config ";
        return expected<DataSetPtr>::Err(Status::invalid_args, "Wrong Config, GetRefineWithQuant failed in Search.");
    }
    if (nq == 0) {
        return GenResultDataSet(0, topk, std::unique_ptr<int64_t[]>{}, std::unique_ptr<float[]>{});
    }
    auto refine_with_quant = refine_with_quant_opt.value();
    // basic search
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::SEARCH, dim, std::max<int64_t>(topk, refiner->Count()));
    auto base_index_ds = std::get<0>(PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim));
    knowhere::expected<knowhere::DataSetPtr> quant_res;
    const IdMap* result_id_map = nullptr;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        quant_res = base_index_->Search(base_index_ds, std::move(cfg), bitset, op_context);
        result_id_map = this->SearchResultIdMap(this->GetIdMap());
    }
    if (!quant_res.has_value()) {
        return quant_res;
    }
    if (op_context != nullptr && op_context->cancellation_token.isCancellationRequested()) {
        return expected<DataSetPtr>::Err(Status::cancelled, "cancelled by the caller");
    }
    auto queries_lims = std::vector<idx_t>(nq + 1);
    auto reorder_k = quant_res.value()->GetDim();
    for (auto i = 0; i < nq + 1; i++) {
        queries_lims[i] = reorder_k * i;
    }
    auto refine_ids = quant_res.value()->GetIds();
    auto labels = std::make_unique<int64_t[]>(nq * topk);
    auto distances = std::make_unique<float[]>(nq * topk);
    try {
        refiner->SearchWithIds(nq, dataset->GetTensor(), queries_lims.data(), refine_ids, topk, distances.get(),
                               labels.get(), refine_with_quant, {}, op_context);
        checkCancellation(op_context);
    } catch (const std::exception& e) {
        return RefinementError(e);
    }
    auto res = GenResultDataSet(nq, topk, std::move(labels), std::move(distances));
    this->MapResultIdsToOutIds(res, result_id_map);
    return res;
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::SearchEmbList(const DataSetPtr dataset,
                                                                     std::unique_ptr<Config> cfg,
                                                                     const BitsetView& bitset,
                                                                     milvus::OpContext* op_context) const {
    if (emb_list_offset_ != nullptr && GetIdMap().type() == IdMap::Type::GROWING) {
        FairReadLockGuard guard(*this->emb_list_lock_);
        return IndexNode::SearchEmbList(dataset, std::move(cfg), bitset, op_context);
    }
    return IndexNode::SearchEmbList(dataset, std::move(cfg), bitset, op_context);
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::CalcDistByStorageIds(
    const DataSetPtr dataset, const BitsetView& /*bitset*/, const int64_t* labels, const size_t labels_len,
    const bool is_cosine, milvus::OpContext* op_context) const {
    if (dataset == nullptr || dataset->GetRows() < 0) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid CalcDistByStorageIds dataset.");
    }
    if (this->emb_list_raw_index_) {
        return CalcDistByRawIndex(dataset, labels, labels_len, is_cosine, ThreadPool::GetGlobalSearchThreadPool(),
                                  op_context);
    }
    if (!trained_.load(std::memory_order_acquire)) {
        return expected<DataSetPtr>::Err(Status::empty_index, "Data View Index not trained.");
    }
    const auto& refiner = this->refine_offset_index_;

    if (dataset->GetDim() != refiner->Dim()) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid CalcDistByStorageIds dim.");
    }
    auto num_queries = dataset->GetRows();
    if (num_queries == 0 || labels_len == 0) {
        return GenResultDataSet(num_queries, static_cast<int64_t>(labels_len), std::unique_ptr<faiss::idx_t[]>{},
                                std::unique_ptr<float[]>{});
    }
    auto query_data = dataset->GetTensor();
    if (query_data == nullptr || labels == nullptr) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid CalcDistByStorageIds input.");
    }
    const auto total_count = refiner->Count();
    for (size_t i = 0; i < labels_len; ++i) {
        if (labels[i] < 0 || labels[i] >= total_count) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "storage id out of range in CalcDistByStorageIds.");
        }
    }

    // CalcDistByStorageIds is a refine/rerank primitive: labels are already in the
    // backend compact id domain. Do not apply nullable public-id mapping here.
    const int64_t* labels_to_calc = labels;

    auto distances = std::make_unique<float[]>(num_queries * labels_len);
    try {
        bool refine_with_quant = false;
        refiner->CalcDistByIDs(num_queries, query_data, labels_len, labels_to_calc, distances.get(), refine_with_quant,
                               op_context);
        checkCancellation(op_context);
    } catch (const std::exception& e) {
        return RefinementError(e);
    }
    // ids is not used in this context, so we pass an empty unique_ptr
    return GenResultDataSet(num_queries, labels_len, std::unique_ptr<faiss::idx_t[]>{}, std::move(distances));
}

template <typename DataType, typename BaseIndexNode>
expected<std::vector<IndexNode::IteratorPtr>>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AnnIterator(const DataSetPtr dataset,
                                                                   std::unique_ptr<Config> cfg,
                                                                   const BitsetView& bitset,
                                                                   bool use_knowhere_search_pool,
                                                                   milvus::OpContext* op_context) const {
    if (this->base_index_ == nullptr || !trained_.load(std::memory_order_acquire)) {
        LOG_KNOWHERE_WARNING_ << "search on empty index";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::empty_index, "index not is trained.");
    }
    const auto& refiner = this->refine_offset_index_;
    const bool is_cosine = this->is_cosine_;
    const int64_t base_index_dim = this->base_index_dim_;
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() < 0 || dataset->GetDim() != refiner->Dim() ||
        (dataset->GetRows() > 0 && dataset->GetTensor() == nullptr)) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                  "invalid iterator dataset or config.");
    }

    auto dim = dataset->GetDim();
    auto nq = dataset->GetRows();
    auto data = dataset->GetTensor();
    const bool retain_iterator_order = static_cast<const BaseConfig&>(*cfg).retain_iterator_order.value_or(false);
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::ITERATOR, dim);
    const auto& base_cfg = static_cast<const BaseConfig&>(*cfg);
    if (!base_cfg.metric_type.has_value() || !base_cfg.iterator_refine_ratio.has_value()) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                  "invalid metric or refine ratio in AnnIterator.");
    }
    auto refine_ratio = base_cfg.iterator_refine_ratio.value();
    const bool need_refine = refine_ratio != 0.0f;
    auto larger_is_closer = IsMetricType(base_cfg.metric_type.value(), knowhere::metric::IP) || is_cosine;
    const bool convert_l2_to_cosine = is_cosine && IsMetricType(base_cfg.metric_type.value(), knowhere::metric::L2);
    auto refine_with_quant_opt = GetRefineWithQuant(&base_cfg);
    if (refine_with_quant_opt == std::nullopt) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::invalid_args, "Wrong Config, GetRefineWithQuant failed in AnnIterator.");
    }
    if (nq == 0) {
        return std::vector<IndexNode::IteratorPtr>{};
    }
    auto refine_with_quant = refine_with_quant_opt.value();

    auto base_index_ds = std::get<0>(PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim));
    knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>> base_index_init;
    const IdMap* result_id_map = nullptr;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        base_index_init =
            base_index_->AnnIterator(base_index_ds, std::move(cfg), bitset, use_knowhere_search_pool, op_context);
        result_id_map = this->SearchResultIdMap(this->GetIdMap());
    }
    if (!base_index_init.has_value()) {
        return base_index_init;
    }

    auto base_workspace_iters = std::move(base_index_init.value());
    if (std::cmp_not_equal(base_workspace_iters.size(), nq)) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::internal_error, "quant workspace is not equal to the rows count of input dataset.");
    }
    auto vec = std::vector<IndexNode::IteratorPtr>(nq, nullptr);
    for (int64_t i = 0; i < nq; ++i) {
        auto cur_query = static_cast<const DataType*>(data) + i * dim;
        std::unique_ptr<DataType[]> copied_query = nullptr;
        if (need_refine) {
            copied_query = std::make_unique<DataType[]>(dim);
            std::copy_n(cur_query, dim, copied_query.get());
        }
        const bool is_zero_query = !need_refine && convert_l2_to_cosine &&
                                   detail::IsZeroNormVector<DataType>(cur_query, static_cast<int32_t>(dim));
        auto it = std::shared_ptr<iterator>(new iterator(refiner, base_workspace_iters[i], std::move(copied_query),
                                                         larger_is_closer, refine_with_quant, refine_ratio,
                                                         retain_iterator_order, convert_l2_to_cosine, is_zero_query));
        it->SetResultIdMap(result_id_map);
        vec[i] = it;
    }
    return vec;
}

template <typename DataType, typename BaseIndexNode>
std::string
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Type() const {
    return base_index_->Type() + kIndexNodeSuffixWithDataViewRefiner;
}

}  // namespace knowhere
#endif
