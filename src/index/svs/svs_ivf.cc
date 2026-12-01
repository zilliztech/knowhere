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

#ifdef KNOWHERE_WITH_SVS

#include <optional>

#include "common/metric.h"
#include "faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h"
#include "faiss/impl/mapped_io.h"
#include "faiss/index_io.h"
#include "common/file_manager_loader.h"
#include "faiss/svs/IndexSVSIVF.h"
#include "faiss/svs/IndexSVSIVFLeanVec.h"
#include "index/svs/svs_config.h"
#include "index/svs/svs_utils.h"
#include "io/memory_io.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/task.h"
#include "knowhere/context.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"

namespace knowhere {

template <typename DataType>
class SvsIvfIndexNode : public IndexNode {
 public:
    SvsIvfIndexNode(const int32_t version, const Object& object)
        : IndexNode(version), index_(nullptr), file_manager_(ExtractFileManager(object)) {
        search_pool_ = ThreadPool::GetGlobalSearchThreadPool();
    }

    // SVS IVF clusters and ingests all rows in a single faiss train() call, so it does not fit the Train-Add
    // pattern: there is no meaningful state between the two steps. Build is overridden to do the whole job and
    // Train/Add are rejected, rather than letting Add silently drop the rows it was handed.
    Status
    Build(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool,
          milvus::OpContext* op_context = nullptr) override {
        if (index_) {
            LOG_KNOWHERE_ERROR_ << "SVS IVF index is immutable and has already been built.";
            return Status::invalid_args;
        }

        const SvsIvfConfig& i_cfg = static_cast<const SvsIvfConfig&>(*cfg);

        auto metric = Str2FaissMetricType(i_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "unsupported metric type: " << i_cfg.metric_type.value();
            return metric.error();
        }

        auto storage = str_to_svs_storage_kind(i_cfg.svs_storage_kind.value());
        if (!storage.has_value()) {
            LOG_KNOWHERE_ERROR_ << "unknown SVS storage kind: " << i_cfg.svs_storage_kind.value();
            return Status::invalid_args;
        }

        // Normalize training data for cosine metric (cosine = IP on normalized vectors)
        bool is_cosine = IsMetricType(i_cfg.metric_type.value(), knowhere::metric::COSINE);
        if (is_cosine) {
            NormalizeDataset<DataType>(dataset);
        }

        try {
            auto idx = CreateFaissIndex(dataset->GetDim(), i_cfg.svs_ivf_nlist.value(), metric.value(), storage.value(),
                                        i_cfg);
            idx->n_probes = i_cfg.svs_ivf_nprobe.value();
            // A non-positive k_reorder means "keep the faiss default"; assigning it would clobber that default,
            // since SearchParametersSVSIVF only honors positive overrides.
            if (i_cfg.svs_ivf_k_reorder.has_value() && i_cfg.svs_ivf_k_reorder.value() > 0.0f) {
                idx->k_reorder = i_cfg.svs_ivf_k_reorder.value();
            }

            TrainFaissIndex(idx.get(), dataset, i_cfg, is_cosine);

            index_ = std::move(idx);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SVS IVF build error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        LOG_KNOWHERE_ERROR_ << "SVS IVF is an immutable index; use Build instead of Train/Add.";
        return Status::not_implemented;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        LOG_KNOWHERE_ERROR_ << "SVS IVF is an immutable index; use Build instead of Train/Add.";
        return Status::not_implemented;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "search on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }

        if (!bitset.empty() && bitset.count() > 0) {
            return expected<DataSetPtr>::Err(Status::not_implemented, "SVS IVF does not support bitset filtering");
        }

        const SvsIvfConfig& i_cfg = static_cast<const SvsIvfConfig&>(*cfg);
        auto k = i_cfg.k.value();
        auto nq = dataset->GetRows();
        auto x = dataset->GetTensor();
        auto dim = dataset->GetDim();
        bool is_cosine = IsMetricType(i_cfg.metric_type.value(), knowhere::metric::COSINE);

        auto ids = std::make_unique<int64_t[]>(k * nq);
        auto distances = std::make_unique<float[]>(k * nq);

        try {
            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(nq);
            for (int i = 0; i < nq; ++i) {
                futs.emplace_back(search_pool_->push([&, index = i] {
                    knowhere::checkCancellation(op_context);
                    ThreadPool::ScopedSearchOmpSetter setter(1);

                    auto cur_ids = ids.get() + k * index;
                    auto cur_dis = distances.get() + k * index;
                    auto cur_query = (const float*)x + dim * index;
                    std::unique_ptr<float[]> copied_query;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    faiss::SearchParametersSVSIVF sp;
                    sp.n_probes = i_cfg.svs_ivf_nprobe.value();
                    if (i_cfg.svs_ivf_k_reorder.has_value()) {
                        sp.k_reorder = i_cfg.svs_ivf_k_reorder.value();
                    }

                    index_->search(1, cur_query, k, cur_dis, cur_ids, &sp);
                }));
            }
            WaitAllSuccess(futs);
        } catch (const folly::FutureCancellation& e) {
            LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        return GenResultDataSet(nq, k, std::move(ids), std::move(distances));
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "SVS IVF does not support range search");
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "SVS IVF does not support vector retrieval");
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        return false;
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        return false;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not implemented");
    }

    Status
    Serialize(BinarySet& binset) const override {
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Can not serialize empty index.";
            return Status::empty_index;
        }

        try {
            MemoryIOWriter writer;
            faiss::write_index(index_.get(), &writer);
            std::shared_ptr<uint8_t[]> data(writer.data());
            binset.Append(Type(), data, writer.tellg());
            return Status::success;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>, const LoadContext& load_ctx = {}) override {
        BinarySet loaded_binset;
        const auto& active_binset = ResolveBinarySet(binset, file_manager_, load_ctx, loaded_binset);
        auto binary = active_binset.GetByNames({Type()});
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
            return Status::invalid_binary_set;
        }

        MemoryIOReader reader(binary->data.get(), binary->size);
        try {
            auto index = std::unique_ptr<faiss::Index>(faiss::read_index(&reader));
            if (!dynamic_cast<faiss::IndexSVSIVF*>(index.get())) {
                return Status::invalid_binary_set;
            }
            index_.reset(static_cast<faiss::IndexSVSIVF*>(index.release()));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg, const LoadContext& = {}) override {
        auto base_cfg = static_cast<const knowhere::BaseConfig&>(*cfg);
        int io_flags = 0;
        if (base_cfg.enable_mmap.value()) {
            io_flags |= faiss::IO_FLAG_MMAP_IFC;
        }

        try {
            std::unique_ptr<faiss::Index> index;
            if ((io_flags & faiss::IO_FLAG_MMAP_IFC) == faiss::IO_FLAG_MMAP_IFC) {
                auto owner = std::make_shared<faiss::MmappedFileMappingOwner>(filename.data());
                faiss::MappedFileIOReader reader(owner);
                index = std::unique_ptr<faiss::Index>(faiss::read_index(&reader, io_flags));
            } else {
                index = std::unique_ptr<faiss::Index>(faiss::read_index(filename.data(), io_flags));
            }

            if (!dynamic_cast<faiss::IndexSVSIVF*>(index.get())) {
                return Status::invalid_binary_set;
            }
            index_.reset(static_cast<faiss::IndexSVSIVF*>(index.release()));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<SvsIvfConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    int64_t
    Dim() const override {
        if (!index_) {
            return -1;
        }
        return index_->d;
    }

    int64_t
    Size() const override {
        if (!index_) {
            return 0;
        }

        faiss::cppcontrib::knowhere::CountSizeIOWriter writer;
        faiss::write_index(index_.get(), &writer);
        return writer.total_size;
    }

    int64_t
    Count() const override {
        if (!index_) {
            return -1;
        }

        return index_->ntotal;
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_SVS_IVF;
    }

 protected:
    virtual std::unique_ptr<faiss::IndexSVSIVF>
    CreateFaissIndex(int64_t dim, int64_t nlist, faiss::MetricType metric, faiss::SVSStorageKind storage,
                     const SvsIvfConfig& cfg) {
        return std::make_unique<faiss::IndexSVSIVF>(dim, nlist, metric, storage, cfg.svs_is_static.value());
    }

    virtual void
    TrainFaissIndex(faiss::IndexSVSIVF* idx, const DataSetPtr dataset, const SvsIvfConfig& cfg, bool is_cosine) {
        idx->train(dataset->GetRows(), (const float*)dataset->GetTensor());
    }

    std::unique_ptr<faiss::IndexSVSIVF> index_;
    std::shared_ptr<ThreadPool> search_pool_;
    std::shared_ptr<milvus::FileManager> file_manager_;
};

template <typename DataType>
class SvsIvfLeanVecIndexNode : public SvsIvfIndexNode<DataType> {
 public:
    using SvsIvfIndexNode<DataType>::SvsIvfIndexNode;

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<SvsIvfLeanVecConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_SVS_IVF_LEANVEC;
    }

 protected:
    std::unique_ptr<faiss::IndexSVSIVF>
    CreateFaissIndex(int64_t dim, int64_t nlist, faiss::MetricType metric, faiss::SVSStorageKind storage,
                     const SvsIvfConfig& cfg) override {
        if (!faiss::IndexSVSIVF::is_lvq_leanvec_enabled()) {
            throw std::runtime_error("LVQ/LeanVec is not available in this SVS runtime build");
        }
        const auto& lv_cfg = static_cast<const SvsIvfLeanVecConfig&>(cfg);
        size_t leanvec_dim = lv_cfg.svs_leanvec_dim.value();
        return std::make_unique<faiss::IndexSVSIVFLeanVec>(dim, nlist, metric, leanvec_dim, storage,
                                                           lv_cfg.svs_is_static.value());
    }

    void
    TrainFaissIndex(faiss::IndexSVSIVF* idx, const DataSetPtr dataset, const SvsIvfConfig& cfg,
                    bool is_cosine) override {
        auto* leanvec = static_cast<faiss::IndexSVSIVFLeanVec*>(idx);
        const auto& lv_cfg = static_cast<const SvsIvfLeanVecConfig&>(cfg);

        const auto n = dataset->GetRows();
        const auto dim = dataset->GetDim();
        const auto* data = (const float*)dataset->GetTensor();
        if (lv_cfg.svs_leanvec_ood.value_or(true)) {
            // OOD: learn the projection from a representative query sample if one is attached
            // to the train dataset, otherwise fall back to the database vectors themselves.
            const auto* queries = dataset->Get<const float*>(meta::TRAIN_QUERY_TENSOR);
            const int64_t n_queries = dataset->Get<int64_t>(meta::TRAIN_QUERY_ROWS);
            std::unique_ptr<float[]> normalized_queries;
            if (queries != nullptr && n_queries > 0) {
                if (is_cosine) {
                    normalized_queries = CopyAndNormalizeVecs(queries, n_queries, dim);
                    queries = normalized_queries.get();
                }
                leanvec->train_with_queries(n, data, n_queries, queries);
            } else {
                LOG_KNOWHERE_DEBUG_ << "svs_leanvec_ood set without query vectors; "
                                    << "falling back to in-distribution training on database vectors";
                leanvec->train_with_queries(n, data, n, data);
            }
        } else {
            leanvec->train(n, data);
        }
    }
};

KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(SVS_IVF, SvsIvfIndexNode, knowhere::feature::NONE)

KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(SVS_IVF_LEANVEC, SvsIvfLeanVecIndexNode, knowhere::feature::NONE)

}  // namespace knowhere

#endif  // KNOWHERE_WITH_SVS
