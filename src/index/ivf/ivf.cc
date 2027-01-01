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

#include <faiss/cppcontrib/knowhere/IVFFastScanIteratorWorkspace.h>
#include <faiss/cppcontrib/knowhere/IVFIteratorWorkspace.h>
#include <faiss/cppcontrib/knowhere/IndexIVFScalarQuantizerCC.h>
#include <faiss/cppcontrib/knowhere/IndexScaNN.h>
#include <omp.h>

#include "common/metric.h"
#include "faiss/IndexIVFPQFastScan.h"
#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexIVFRaBitQFastScan.h"
#include "faiss/IndexRefine.h"
#include "faiss/SuperKMeans.h"
#include "faiss/VectorTransform.h"
#include "faiss/cppcontrib/knowhere/IndexBinaryFlat.h"
#include "faiss/cppcontrib/knowhere/IndexBinaryIVF.h"
#include "faiss/cppcontrib/knowhere/IndexFlat.h"
#include "faiss/cppcontrib/knowhere/IndexIVFFlat.h"
#include "faiss/cppcontrib/knowhere/IndexIVFPQ.h"
#include "faiss/cppcontrib/knowhere/IndexIVFPQFastScan.h"
#include "faiss/cppcontrib/knowhere/IndexScalarQuantizer.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#include "faiss/impl/io.h"
#include "faiss/index_io.h"
#include "index/clustering_config.h"
#include "index/data_view_dense_index/index_node_with_data_view_refiner.h"
#include "index/ivf/ivf_config.h"
#include "index/ivf/ivf_wrapper.h"
#include "index/ivf/ivfrbq_fastscan_wrapper.h"
#include "index/ivf/ivfrbq_wrapper.h"
#include "index/ivf/ivftq_wrapper.h"
#include "index/ivf/tieredq/index_ivf_tieredq.h"
#include "index/refine/refine_utils.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/context.h"
#include "knowhere/dataset.h"
#include "knowhere/expected.h"
#include "knowhere/feature.h"
#include "knowhere/feder/IVFFlat.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/log.h"
#include "knowhere/range_util.h"
#include "knowhere/thread_pool.h"
#include "knowhere/utils.h"

namespace knowhere {

struct IVFBaseTag {};
struct IVFFlatTag {};

template <class IndexType>
struct IndexDispatch {
    using Tag = IVFBaseTag;
};

template <>
struct IndexDispatch<faiss::cppcontrib::knowhere::IndexIVFFlat> {
    using Tag = IVFFlatTag;
};

template <typename DataType, typename IndexType>
class IvfIndexNode : public IndexNode {
 public:
    IvfIndexNode(const int32_t version, const Object& object) : IndexNode(version), index_(nullptr) {
        static_assert(std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat> ||
                          std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC> ||
                          std::is_same_v<IndexType, IndexIVFPQWrapper> ||
                          std::is_same_v<IndexType, IndexIVFSQWrapper> ||
                          std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF> ||
                          std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN> ||
                          std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC> ||
                          std::is_same_v<IndexType, IndexIVFRaBitQWrapper> ||
                          std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper> ||
                          std::is_same_v<IndexType, IndexIVFTieredQWrapper>,
                      "not support");
        static_assert(std::is_same_v<DataType, fp32> || std::is_same_v<DataType, bin1>,
                      "IvfIndexNode only support float/binary");
        search_pool_ = ThreadPool::GetGlobalSearchThreadPool();
        build_pool_ = ThreadPool::GetGlobalBuildThreadPool();
        base_index_lock_ = std::make_unique<FairRWLock>();
    }

    bool
    NeedBitsetExactCount() const override {
        return true;
    }

    Status
    BuildEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
                 size_t num_el, bool use_knowhere_build_pool, milvus::OpContext* op_context) override {
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat> ||
                      std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC>) {
            return IndexNode::BuildEmbList(dataset, std::move(cfg), lims, num_rows, num_el, use_knowhere_build_pool,
                                           op_context);
        }

        LOG_KNOWHERE_ERROR_ << "BuildEmbList not implemented for current index type";
        return Status::not_implemented;
    }
    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;
    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;
    Status
    AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
               bool use_knowhere_build_pool) override;
    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override;
    expected<DataSetPtr>
    SearchEmbList(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                  milvus::OpContext* op_context) const override;
    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override;
    static constexpr bool
    is_ann_iterator_supported() {
        return (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlatCC, IndexType> ||
                std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlat, IndexType> ||
                std::is_same_v<IndexIVFSQWrapper, IndexType> ||
                std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC, IndexType> ||
                std::is_same_v<faiss::cppcontrib::knowhere::IndexScaNN, IndexType> ||
                std::is_same_v<IndexIVFRaBitQWrapper, IndexType> || std::is_same_v<IndexIVFTieredQWrapper, IndexType>);
    }
    expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override;
    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override;
    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        // only support fp32
        return 4 * dataset->GetDim();
    }
    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override;
    static Status
    StaticConfigCheck(const Config& cfg, PARAM_TYPE paramType, std::string& msg) {
        auto ivf_cfg = static_cast<const IvfConfig&>(cfg);

        if (paramType == PARAM_TYPE::TRAIN) {
            // Decompose compound metrics (MAX_SIM_*, DTW_*) used by emb-list IVF variants down
            // to their underlying base metric so the float/binary classification still works.
            // For plain L2/IP/COSINE/HAMMING/JACCARD this returns nullopt and we fall back to
            // the raw value.
            const auto& raw_metric = ivf_cfg.metric_type.value();
            const auto& base_metric = get_sub_metric_type(raw_metric).value_or(raw_metric);
            // Note: int8/fp16/bf16 are mocked to fp32 at runtime via MockData<>, so they only
            // accept float metrics. The only data type that should take the binary branch is bin1.
            if constexpr (!std::is_same_v<DataType, knowhere::bin1>) {
                if (IsMetricType(base_metric, metric::L2) || IsMetricType(base_metric, metric::IP) ||
                    IsMetricType(base_metric, metric::COSINE)) {
                } else {
                    msg = "metric type " + raw_metric +
                          " not found or not supported, supported: [L2 IP COSINE] (or MAX_SIM_*/DTW_* "
                          "compound forms thereof)";
                    return Status::invalid_metric_type;
                }
            } else {
                if (IsMetricType(base_metric, metric::HAMMING) || IsMetricType(base_metric, metric::JACCARD)) {
                } else {
                    msg = "metric type " + raw_metric +
                          " not found or not supported, supported: [HAMMING JACCARD] (or MAX_SIM_*/DTW_* "
                          "compound forms thereof)";
                    return Status::invalid_metric_type;
                }
            }
        }
        return Status::success;
    }

    static bool
    CommonHasRawData() {
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlat, IndexType>) {
            return true;
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlatCC, IndexType>) {
            return true;
        }
        if constexpr (std::is_same_v<IndexIVFPQWrapper, IndexType>) {
            return false;
        }
        if constexpr (std::is_same_v<IndexIVFSQWrapper, IndexType>) {
            return false;
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexBinaryIVF, IndexType>) {
            return true;
        }
        if constexpr (std::is_same_v<IndexIVFRaBitQWrapper, IndexType> ||
                      std::is_same_v<IndexIVFRaBitQFastScanWrapper, IndexType>) {
            return false;
        }
        return false;
    }

    static constexpr bool
    ShouldMakeDirectMapAfterDeserialize() {
        return !std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN> &&
               !std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC> &&
               !std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC>;
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexScaNN, IndexType>) {
            const ScannConfig& scann_cfg = static_cast<const ScannConfig&>(config);
            return scann_cfg.with_raw_data.has_value() && scann_cfg.with_raw_data.value();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC, IndexType>) {
            const IvfSqCcConfig& ivfsqcc_cfg = static_cast<const IvfSqCcConfig&>(config);
            return ivfsqcc_cfg.raw_data_store_prefix.has_value();
        }
        if constexpr (std::is_same_v<IndexIVFTieredQWrapper, IndexType>) {
            const IvfTieredQConfig& tq_cfg = static_cast<const IvfTieredQConfig&>(config);
            if (tq_cfg.metric_type.has_value() && IsMetricType(tq_cfg.metric_type.value(), metric::COSINE)) {
                return false;
            }
            if (tq_cfg.refine.value_or(false) && tq_cfg.refine_type.has_value()) {
                auto flat = is_flat_refine(tq_cfg.refine_type);
                return flat.has_value() && flat.value();
            }
            return false;
        }
        return CommonHasRawData();
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        if (!index_) {
            return false;
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexScaNN, IndexType>) {
            return index_->with_raw_data();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC, IndexType>) {
            return index_->with_raw_data();
        }
        if constexpr (std::is_same_v<IndexIVFTieredQWrapper, IndexType>) {
            if (IsMetricType(metric_type, metric::COSINE)) {
                return false;
            }
            return index_->has_flat_refine();
        }
        return CommonHasRawData();
    }
    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        return this->GetIndexMetaImpl(std::move(cfg), typename IndexDispatch<IndexType>::Tag{});
    }
    Status
    Serialize(BinarySet& binset) const override {
        return this->SerializeImpl(binset);
    }
    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg, milvus::OpContext* op_context) override;
    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg,
                        milvus::OpContext* op_context) override;

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlat, IndexType>) {
            return std::make_unique<IvfFlatConfig>();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlatCC, IndexType>) {
            return std::make_unique<IvfFlatCcConfig>();
        }
        if constexpr (std::is_same_v<IndexIVFPQWrapper, IndexType>) {
            return std::make_unique<IvfPqConfig>();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexScaNN, IndexType>) {
            return std::make_unique<ScannConfig>();
        }
        if constexpr (std::is_same_v<IndexIVFSQWrapper, IndexType>) {
            return std::make_unique<IvfSqConfig>();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexBinaryIVF, IndexType>) {
            return std::make_unique<IvfBinConfig>();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC, IndexType>) {
            return std::make_unique<IvfSqCcConfig>();
        }
        if constexpr (std::is_same_v<IndexIVFRaBitQWrapper, IndexType>) {
            return std::make_unique<IvfRaBitQConfig>();
        }
        if constexpr (std::is_same_v<IndexIVFRaBitQFastScanWrapper, IndexType>) {
            return std::make_unique<IvfRaBitQFastScanConfig>();
        }
        if constexpr (std::is_same_v<IndexIVFTieredQWrapper, IndexType>) {
            return std::make_unique<IvfTieredQConfig>();
        }
    };

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    };

    int64_t
    Dim() const override {
        if (!index_) {
            return -1;
        }
        return index_->d;
    };
    int64_t
    Size() const override {
        if (!index_) {
            return 0;
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat>) {
            auto nb = index_->invlists->compute_ntotal();
            auto nlist = index_->nlist;
            auto code_size = index_->code_size;
            return ((nb + nlist) * (code_size + sizeof(int64_t)));
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC>) {
            auto nb = index_->invlists->compute_ntotal();
            auto nlist = index_->nlist;
            auto code_size = index_->code_size;
            return (nb * code_size + nb * sizeof(int64_t) + nlist * code_size);
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
            return index_->size();
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN>) {
            return index_->size();
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
            return index_->size();
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
            auto nb = index_->invlists->compute_ntotal();
            auto nlist = index_->nlist;
            auto code_size = index_->code_size;
            return (nb * code_size + nb * sizeof(int64_t) + nlist * code_size);
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC>) {
            auto nb = index_->invlists->compute_ntotal();
            auto code_size = index_->code_size;
            auto nlist = index_->nlist;
            return (nb * code_size + nb * sizeof(int64_t) + 2 * code_size + nlist * sizeof(float));
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
            return index_->size();
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
            return index_->size();
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
            return index_->size();
        }
    };
    int64_t
    Count() const override {
        if (!index_) {
            return 0;
        }
        return index_->ntotal;
    };
    std::string
    Type() const override {
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFFLAT;
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC;
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFPQ;
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN>) {
            return knowhere::IndexEnum::INDEX_FAISS_SCANN;
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFSQ8;
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
            return knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT;
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC;
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ;
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ_FASTSCAN;
        }
        if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
            return knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ;
        }
    };

 protected:
    expected<DataSetPtr>
    GetVectorByStorageIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override;

 private:
    expected<DataSetPtr>
    GetIndexMetaImpl(std::unique_ptr<Config> cfg, IVFBaseTag) const {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not implemented");
    }
    expected<DataSetPtr>
    GetIndexMetaImpl(std::unique_ptr<Config> cfg, IVFFlatTag) const;

    Status
    SerializeImpl(BinarySet& binset) const;

    Status
    TrainInternal(const DataSetPtr dataset, std::shared_ptr<Config> cfg);

    static constexpr bool
    IsQuantized() {
        return std::is_same_v<IndexType, IndexIVFPQWrapper> || std::is_same_v<IndexType, IndexIVFSQWrapper> ||
               std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC> ||
               std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN> ||
               std::is_same_v<IndexType, IndexIVFRaBitQWrapper> ||
               std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper> ||
               std::is_same_v<IndexType, IndexIVFTieredQWrapper>;
    }

 private:
    // only support IVFFlat,IVFFlatCC, IVFSQ, IVFSQCC and SCANN
    // iterator will own the copied_norm_query
    // TODO: iterator should copy and own query data.
    // TODO: If SCANN support Iterator, raw_distance() function should be override.
    class iterator : public IndexIterator {
     public:
        iterator(const IndexType* index, std::unique_ptr<float[]>&& copied_query, const BitsetView& bitset,
                 size_t nprobe, bool larger_is_closer, const float refine_ratio = 0.5f,
                 bool use_knowhere_search_pool = true)
            : IndexIterator(larger_is_closer, use_knowhere_search_pool, refine_ratio),
              index_(index),
              copied_query_(std::move(copied_query)) {
            if (!bitset.empty()) {
                bw_idselector_ = std::make_unique<BitsetViewIDSelector>(bitset);
                ivf_search_params_.sel = bw_idselector_.get();
            }

            ivf_search_params_.nprobe = nprobe;
            ivf_search_params_.max_codes = 0;

            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN>) {
                workspace_ = std::make_unique<faiss::cppcontrib::knowhere::ScaNNIteratorWorkspace>(
                    index_, copied_query_.get(), &ivf_search_params_);
            } else if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
                workspace_ = std::make_unique<IVFSQIteratorWorkspace>(index_, copied_query_.get(), &ivf_search_params_);
            } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
                workspace_ =
                    std::make_unique<IVFRaBitQIteratorWorkspace>(index_, copied_query_.get(), &ivf_search_params_);
            } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
                workspace_ =
                    std::make_unique<IVFTieredQIteratorWorkspace>(index_, copied_query_.get(), &ivf_search_params_);
            } else {
                workspace_ = std::make_unique<faiss::cppcontrib::knowhere::IVFBaseIteratorWorkspace>(
                    dynamic_cast<const faiss::cppcontrib::knowhere::IndexIVF*>(index_), copied_query_.get(),
                    &ivf_search_params_);
            }
        }

     protected:
        void
        next_batch(std::function<void(const std::vector<DistId>&)> batch_handler) override {
            workspace_->next_batch(this->res_.size());
            batch_handler(workspace_->dists);
            workspace_->dists.clear();
        }

        float
        raw_distance(int64_t id) override {
            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN> ||
                          std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
                if (this->refine_) {
                    return workspace_->dis_refine->operator()(id);
                } else {
                    throw std::runtime_error("raw_distance should not be called if refine == false");
                }
            }
            throw std::runtime_error("raw_distance not implemented");
        }

     private:
        const IndexType* index_ = nullptr;
        std::unique_ptr<faiss::cppcontrib::knowhere::IVFIteratorWorkspace> workspace_ = nullptr;
        std::unique_ptr<float[]> copied_query_ = nullptr;
        std::unique_ptr<BitsetViewIDSelector> bw_idselector_ = nullptr;
        faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params_;
    };

    std::unique_ptr<IndexType> index_;
    std::shared_ptr<ThreadPool> search_pool_;
    // Faiss uses OpenMP for training/building the index and we have no control
    // over those threads. build_pool_ is used to make sure the OMP threads
    // spawded during index training/building can inherit the low nice value of
    // threads in build_pool_.
    std::shared_ptr<ThreadPool> build_pool_;
    std::unique_ptr<FairRWLock> base_index_lock_;
};

}  // namespace knowhere

namespace knowhere {

inline int64_t
MatchNlist(int64_t size, int64_t nlist) {
    const int64_t MIN_POINTS_PER_CENTROID = 39;

    if (nlist * MIN_POINTS_PER_CENTROID > size) {
        // nlist is too large, adjust to a proper value
        LOG_KNOWHERE_WARNING_ << "nlist(" << nlist << ") is too large, adjust to a proper value";
        nlist = std::max(static_cast<int64_t>(1), size / MIN_POINTS_PER_CENTROID);
        LOG_KNOWHERE_WARNING_ << "Row num " << size << " match nlist " << nlist;
    }
    return nlist;
}

int64_t
MatchNbits(int64_t size, int64_t nbits) {
    if (size < (1 << nbits)) {
        // nbits is too large, adjust to a proper value
        LOG_KNOWHERE_WARNING_ << "nbits(" << nbits << ") is too large, adjust to a proper value";
        if (size >= (1 << 8)) {
            nbits = 8;
        } else if (size >= (1 << 4)) {
            nbits = 4;
        } else if (size >= (1 << 2)) {
            nbits = 2;
        } else {
            nbits = 1;
        }
        LOG_KNOWHERE_WARNING_ << "Row num " << size << " match nbits " << nbits;
    }
    return nbits;
}

namespace {

expected<faiss::ScalarQuantizer::QuantizerType>
get_ivf_sq_quantizer_type(int code_size) {
    switch (code_size) {
        case 4:
            return faiss::ScalarQuantizer::QuantizerType::QT_4bit;
        case 6:
            return faiss::ScalarQuantizer::QuantizerType::QT_6bit;
        case 8:
            return faiss::ScalarQuantizer::QuantizerType::QT_8bit;
        case 16:
            return faiss::ScalarQuantizer::QuantizerType::QT_fp16;
        default:
            return expected<faiss::ScalarQuantizer::QuantizerType>::Err(
                Status::invalid_args, fmt::format("current code size {} not in (4, 6, 8, 16)", code_size));
    }
}
}  // namespace

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                         bool use_knowhere_build_pool) {
    // use build_pool_ to make sure the OMP threads spawded by index_->train etc
    // can inherit the low nice value of threads in build_pool_.
    auto build_pool_wrapper = std::make_shared<ThreadPoolWrapper>(build_pool_, use_knowhere_build_pool);
    auto tryObj = build_pool_wrapper->push([&] { return TrainInternal(dataset, std::move(cfg)); }).getTry();
    if (tryObj.hasValue()) {
        return tryObj.value();
    }
    LOG_KNOWHERE_WARNING_ << "faiss internal error: " << tryObj.exception().what();
    return Status::faiss_inner_error;
}

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::TrainInternal(const DataSetPtr dataset, std::shared_ptr<Config> cfg) {
    const IvfConfig& base_cfg = static_cast<const IvfConfig&>(*cfg);
    std::unique_ptr<ThreadPool::ScopedBuildOmpSetter> setter;
    if (base_cfg.num_build_thread.has_value()) {
        setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>(base_cfg.num_build_thread.value());
    } else {
        setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>();
    }

    bool is_cosine = IsMetricType(base_cfg.metric_type.value(), knowhere::metric::COSINE);

    // do normalize for COSINE metric type
    if constexpr (std::is_same_v<IndexIVFPQWrapper, IndexType> || std::is_same_v<IndexIVFSQWrapper, IndexType> ||
                  std::is_same_v<IndexIVFRaBitQWrapper, IndexType> ||
                  std::is_same_v<IndexIVFRaBitQFastScanWrapper, IndexType> ||
                  std::is_same_v<IndexIVFTieredQWrapper, IndexType>) {
        if (is_cosine) {
            NormalizeDataset<DataType>(dataset);
        }
    }

    auto metric = Str2FaissMetricType(base_cfg.metric_type.value());
    if (!metric.has_value()) {
        LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << base_cfg.metric_type.value();
        return Status::invalid_metric_type;
    }

    auto rows = dataset->GetRows();
    auto dim = dataset->GetDim();
    auto data = dataset->GetTensor();

    // All numeric IVF variants share the same coarse-training selection.
    // Gate SuperKMeans on Faiss's hard minimum dimension (2 * d_prime_min),
    // the OpenMP work floor (dim * nlist * min(omp_threads, 8) >= 1M), and
    // dense-rotation amortization for non-Hadamard paths
    // (2 * nlist * niter >= 5 * dim); otherwise fall back to BLAS-backed
    // faiss::Clustering. Binary IVF has a separate training path and does not
    // consume this option.
    const int omp_threads = omp_get_max_threads();
    const bool allow_super_kmeans = !std::is_same_v<DataType, bin1> && base_cfg.use_super_kmeans.value() &&
                                    dim >= 2 * faiss::SuperKMeansParameters{}.d_prime_min;
    const auto resolve_super_kmeans = [&](size_t effective_nlist, const faiss::ClusteringParameters& cp) {
        return ShouldUseSuperKMeans(allow_super_kmeans, dim, effective_nlist, cp.spherical, cp.niter, omp_threads);
    };

    // faiss scann needs at least 16 rows since nbits=4
    constexpr int64_t SCANN_MIN_ROWS = 16;
    if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexScaNN, IndexType>) {
        if (rows < SCANN_MIN_ROWS) {
            LOG_KNOWHERE_ERROR_ << rows << " rows is not enough, scann needs at least 16 rows to build index";
            return Status::faiss_inner_error;
        }
    }

    std::unique_ptr<IndexType> index;
    if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlat, IndexType>) {
        const IvfFlatConfig& ivf_flat_cfg = static_cast<const IvfFlatConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_flat_cfg.nlist.value());

        // create quantizer for the training
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, metric.value());
        // create index. Index does not own qzr
        if (is_cosine) {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFFlatCosine>(qzr.get(), dim, nlist,
                                                                                      metric.value());
        } else {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFFlat>(qzr.get(), dim, nlist, metric.value());
        }
        // apply clustering config
        ApplyClusteringConfig(index->cp);
        index->cp.use_super_kmeans = resolve_super_kmeans(nlist, index->cp);
        // train
        index->train(rows, static_cast<const float*>(data));
        // transfer ownership of qzr to index
        index->quantizer = qzr.release();
        index->own_fields = true;
    }
    if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFFlatCC, IndexType>) {
        const IvfFlatCcConfig& ivf_flat_cc_cfg = static_cast<const IvfFlatCcConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_flat_cc_cfg.nlist.value());

        // create quantizer for the training
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, metric.value());
        // create index. Index does not own qzr
        if (is_cosine) {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFFlatCCCosine>(
                qzr.get(), dim, nlist, ivf_flat_cc_cfg.ssize.value(), metric.value());
        } else {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFFlatCC>(
                qzr.get(), dim, nlist, ivf_flat_cc_cfg.ssize.value(), metric.value());
        }
        // apply clustering config
        ApplyClusteringConfig(index->cp);
        index->cp.use_super_kmeans = resolve_super_kmeans(nlist, index->cp);
        // train
        index->train(rows, static_cast<const float*>(data));
        // transfer ownership of qzr to index
        index->quantizer = qzr.release();
        index->own_fields = true;
        // Path-D step 10.9: the former `make_direct_map(true,
        // DirectMap::ConcurrentArray)` call is gone \u2014 CC leaves now use
        // their own `cc_direct_map` (ConcurrentDirectMap) which is
        // populated directly in `add_core`. Fork `direct_map` stays at
        // NoMap for CC indexes; nothing reads from it for these types.
    }
    if constexpr (std::is_same_v<IndexIVFPQWrapper, IndexType>) {
        const IvfPqConfig& ivf_pq_cfg = static_cast<const IvfPqConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_pq_cfg.nlist.value());
        auto nbits = MatchNbits(rows, ivf_pq_cfg.nbits.value());

        // create quantizer for the training
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, metric.value());

        DataFormatEnum data_format = DataType2EnumHelper<DataType>::value;

        auto result =
            IndexIvfFactory::create_for_pq(qzr.get(), dim, nlist, nbits, ivf_pq_cfg, data_format, metric.value());
        if (!result.has_value()) {
            return result.error();
        }

        index = std::move(result.value());

        // apply clustering config
        ApplyClusteringConfig(index->get_base_ivf_index()->cp);
        index->get_base_ivf_index()->cp.use_super_kmeans = resolve_super_kmeans(nlist, index->get_base_ivf_index()->cp);
        // train
        index->train(rows, static_cast<const float*>(data));
        // transfer ownership of qzr to index
        faiss::cppcontrib::knowhere::IndexIVFPQ* uindex = index->get_base_ivf_index();
        uindex->quantizer = qzr.release();
        uindex->own_fields = true;
    }
    if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexScaNN, IndexType>) {
        const ScannConfig& scann_cfg = static_cast<const ScannConfig&>(*cfg);
        auto nlist = MatchNlist(rows, scann_cfg.nlist.value());
        bool is_cosine = base_cfg.metric_type.value() == metric::COSINE;

        const int sub_dim = scann_cfg.sub_dim.value_or(2);
        // create quantizer for the training
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, metric.value());
        // create base index. it does not own qzr
        std::unique_ptr<faiss::IndexIVF> base_index;
        if (is_cosine) {
            base_index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFPQFastScanCosine>(
                qzr.get(), dim, nlist, (dim + sub_dim - 1) / sub_dim, 4, metric.value());
        } else {
            base_index = std::make_unique<faiss::IndexIVFPQFastScan>(qzr.get(), dim, nlist,
                                                                     (dim + sub_dim - 1) / sub_dim, 4, metric.value());
        }
        // apply clustering config
        ApplyClusteringConfig(base_index->cp);
        base_index->cp.use_super_kmeans = resolve_super_kmeans(nlist, base_index->cp);
        // create scann index, which does not base_index by default,
        //    but owns the refine index by default omg
        if (scann_cfg.with_raw_data.value()) {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexScaNN>(base_index.get(),
                                                                              static_cast<const float*>(data));
        } else {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexScaNN>(base_index.get(), nullptr);
        }
        // train
        index->train(rows, static_cast<const float*>(data));
        // at this moment, we still own qzr. Transfer ownership to base_index.
        base_index->quantizer = qzr.release();
        base_index->own_fields = true;
        // transfer ownership of the base index
        base_index.release();
        index->own_fields = true;
    }
    if constexpr (std::is_same_v<IndexIVFSQWrapper, IndexType>) {
        const IvfSqConfig& ivf_sq_cfg = static_cast<const IvfSqConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_sq_cfg.nlist.value());

        // create quantizer for the training
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, metric.value());

        DataFormatEnum data_format = DataType2EnumHelper<DataType>::value;

        auto result = IndexIvfFactory::create_for_sq(qzr.get(), dim, nlist, ivf_sq_cfg, data_format, metric.value());
        if (!result.has_value()) {
            return result.error();
        }

        index = std::move(result.value());

        // apply clustering config
        ApplyClusteringConfig(index->get_base_ivf_index()->cp);
        index->get_base_ivf_index()->cp.use_super_kmeans = resolve_super_kmeans(nlist, index->get_base_ivf_index()->cp);
        // train
        index->train(rows, static_cast<const float*>(data));
        // transfer ownership of qzr to index
        faiss::cppcontrib::knowhere::IndexIVFScalarQuantizer* uindex = index->get_base_ivf_index();
        uindex->quantizer = qzr.release();
        uindex->own_fields = true;
    }
    if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexBinaryIVF, IndexType>) {
        const IvfBinConfig& ivf_bin_cfg = static_cast<const IvfBinConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_bin_cfg.nlist.value());

        // create quantizer
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexBinaryFlat>(dim, metric.value());
        // create index. Index does not own qzr
        index = std::make_unique<faiss::cppcontrib::knowhere::IndexBinaryIVF>(qzr.get(), dim, nlist, metric.value());
        // apply clustering config
        ApplyClusteringConfig(index->cp);
        // train
        index->train(rows, static_cast<const uint8_t*>(data));
        // transfer ownership of qzr to index
        qzr.release();
        index->own_fields = true;
    }
    if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC, IndexType>) {
        const IvfSqCcConfig& ivf_sq_cc_cfg = static_cast<const IvfSqCcConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_sq_cc_cfg.nlist.value());
        auto ssize = ivf_sq_cc_cfg.ssize.value();

        // create quantizer for the training
        auto qzr = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, metric.value());
        // create index. Index does not own qzr
        auto qzr_type = get_ivf_sq_quantizer_type(ivf_sq_cc_cfg.code_size.value());
        if (!qzr_type.has_value()) {
            LOG_KNOWHERE_ERROR_ << "fail to get ivf sq quantizer type, " << qzr_type.what();
            return qzr_type.error();
        }
        if (is_cosine) {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCCCosine>(
                qzr.get(), dim, nlist, ssize, qzr_type.value(), metric.value(), false,
                ivf_sq_cc_cfg.raw_data_store_prefix);
        } else {
            index = std::make_unique<faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC>(
                qzr.get(), dim, nlist, ssize, qzr_type.value(), metric.value(), false,
                ivf_sq_cc_cfg.raw_data_store_prefix);
        }
        // apply clustering config
        ApplyClusteringConfig(index->cp);
        index->cp.use_super_kmeans = resolve_super_kmeans(nlist, index->cp);
        // train
        index->train(rows, static_cast<const float*>(data));
        // transfer ownership of qzr to index
        index->quantizer = qzr.release();
        index->own_fields = true;
        // Path-D step 10.9: CC leaves use their own `cc_direct_map`
        // (ConcurrentDirectMap). Fork `direct_map` stays at NoMap.
    }
    if constexpr (std::is_same_v<IndexIVFRaBitQWrapper, IndexType>) {
        const IvfRaBitQConfig& ivf_rabitq_cfg = static_cast<const IvfRaBitQConfig&>(*cfg);
        auto nlist = MatchNlist(rows, ivf_rabitq_cfg.nlist.value());

        DataFormatEnum data_format = DataType2EnumHelper<DataType>::value;

        auto result = IndexIVFRaBitQWrapper::create(dim, nlist, ivf_rabitq_cfg, data_format, metric.value());
        if (!result.has_value()) {
            return result.error();
        }

        index = std::move(result.value());
        // apply clustering config
        ApplyClusteringConfig(index->get_ivfrabitq_index()->cp);
        index->get_ivfrabitq_index()->cp.use_super_kmeans =
            resolve_super_kmeans(nlist, index->get_ivfrabitq_index()->cp);
        // train
        index->train(rows, static_cast<const float*>(data));
    }
    if constexpr (std::is_same_v<IndexIVFRaBitQFastScanWrapper, IndexType>) {
        const IvfRaBitQFastScanConfig& fs_cfg = static_cast<const IvfRaBitQFastScanConfig&>(*cfg);
        auto nlist = MatchNlist(rows, fs_cfg.nlist.value());
        auto result = IndexIVFRaBitQFastScanWrapper::create(dim, nlist, fs_cfg, metric.value());
        if (!result.has_value()) {
            return result.error();
        }
        index = std::move(result.value());
        // Clustering parameters still belong to the underlying IVF index, so
        // reach through the wrapper before training.
        auto* fs_idx = index->get_fastscan_index();
        if (fs_idx) {
            ApplyClusteringConfig(fs_idx->cp);
            fs_idx->cp.use_super_kmeans = resolve_super_kmeans(nlist, fs_idx->cp);
        }
        index->train(rows, static_cast<const float*>(data));
    }
    if constexpr (std::is_same_v<IndexIVFTieredQWrapper, IndexType>) {
        const IvfTieredQConfig& tq_cfg = static_cast<const IvfTieredQConfig&>(*cfg);
        auto nlist = MatchNlist(rows, tq_cfg.nlist.value());
        DataFormatEnum data_format = DataType2EnumHelper<DataType>::value;
        auto result = IndexIVFTieredQWrapper::create(dim, nlist, tq_cfg, data_format, metric.value());
        if (!result.has_value()) {
            return result.error();
        }
        index = std::move(result.value());
        ApplyClusteringConfig(index->get_ivf_index()->cp);
        index->get_ivf_index()->cp.use_super_kmeans = use_super_kmeans;
        index->train(rows, static_cast<const float*>(data));
    }
    index_ = std::move(index);

    return Status::success;
}

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                       bool use_knowhere_build_pool) {
    if (!this->index_) {
        LOG_KNOWHERE_ERROR_ << "Can not add data to empty IVF index.";
        return Status::empty_index;
    }
    auto data = dataset->GetTensor();
    auto rows = dataset->GetRows();
    const BaseConfig& base_cfg = static_cast<const IvfConfig&>(*cfg);
    // use build_pool_ to make sure the OMP threads spawded by index_->add
    // can inherit the low nice value of threads in build_pool_.
    auto build_pool_wrapper = std::make_shared<ThreadPoolWrapper>(build_pool_, use_knowhere_build_pool);
    auto tryObj = build_pool_wrapper
                      ->push([&] {
                          std::unique_ptr<ThreadPool::ScopedBuildOmpSetter> setter;
                          if (base_cfg.num_build_thread.has_value()) {
                              setter =
                                  std::make_unique<ThreadPool::ScopedBuildOmpSetter>(base_cfg.num_build_thread.value());
                          } else {
                              setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>();
                          }
                          if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexBinaryIVF, IndexType>) {
                              index_->add(rows, static_cast<const uint8_t*>(data));
                          } else {
                              index_->add(rows, static_cast<const float*>(data));
                          }
                      })
                      .getTry();
    if (tryObj.hasException()) {
        LOG_KNOWHERE_WARNING_ << "faiss internal error: " << tryObj.exception().what();
        return Status::faiss_inner_error;
    }
    return Status::success;
}

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims,
                                              size_t num_rows, bool use_knowhere_build_pool) {
    if (!this->index_) {
        LOG_KNOWHERE_ERROR_ << "Can not add data to empty IVF index.";
        return Status::empty_index;
    }

    if (emb_list_offset_ == nullptr || emb_list_offset_->offset.empty()) {
        LOG_KNOWHERE_WARNING_ << "emb_list offset is empty, should call BuildEmbList first";
        return Status::emb_list_inner_error;
    }

    auto& config = static_cast<BaseConfig&>(*cfg);
    auto original_metric_type = config.metric_type.value();
    auto el_metric_type_or = get_el_metric_type(original_metric_type);
    if (!el_metric_type_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Invalid metric type for emb_list: " << original_metric_type;
        return Status::emb_list_inner_error;
    }
    auto el_metric_type = el_metric_type_or.value();
    auto sub_metric_type_or = get_sub_metric_type(original_metric_type);
    if (!sub_metric_type_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Invalid sub metric type for emb_list: " << original_metric_type;
        return Status::emb_list_inner_error;
    }
    auto sub_metric_type = sub_metric_type_or.value();
    config.metric_type = sub_metric_type;

    {
        FairWriteLockGuard guard(*this->base_index_lock_);
        RETURN_IF_ERROR(this->AppendEmbListOffsetAndIdMap(lims, num_rows, GetEmbListCount(dataset)));
    }

    if (num_rows == 0) {
        return Status::success;
    }
    return Add(dataset, std::move(cfg), use_knowhere_build_pool);
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg,
                                          const BitsetView& bitset_, milvus::OpContext* op_context) const {
    if (!this->index_) {
        LOG_KNOWHERE_WARNING_ << "search on empty index";
        return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
    }
    if (!this->index_->is_trained) {
        LOG_KNOWHERE_WARNING_ << "index not trained";
        return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
    }

    auto dim = dataset->GetDim();
    auto rows = dataset->GetRows();
    auto data = dataset->GetTensor();

    const IvfConfig& ivf_cfg = static_cast<const IvfConfig&>(*cfg);
    bool is_cosine = IsMetricType(ivf_cfg.metric_type.value(), knowhere::metric::COSINE);

    auto k = ivf_cfg.k.value();
    auto nprobe = ivf_cfg.nprobe.value();

    const auto& bitset = bitset_;

    auto ids = std::make_unique<int64_t[]>(rows * k);
    auto distances = std::make_unique<float[]>(rows * k);
    try {
        std::vector<folly::Future<folly::Unit>> futs;
        futs.reserve(rows);
        for (int i = 0; i < rows; ++i) {
            futs.emplace_back(search_pool_->push([&, index = i] {
                knowhere::checkCancellation(op_context);
                ThreadPool::ScopedSearchOmpSetter setter(1);
                auto offset = k * index;
                std::unique_ptr<float[]> copied_query = nullptr;

                BitsetViewIDSelector bw_idselector(bitset);
                faiss::IDSelector* id_selector = (bitset.empty()) ? nullptr : &bw_idselector;

                if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
                    auto cur_data = static_cast<const uint8_t*>(data) + index * ((dim + 7) / 8);

                    int32_t* i_distances = reinterpret_cast<int32_t*>(distances.get());

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = nprobe;
                    ivf_search_params.sel = id_selector;
                    index_->search(1, cur_data, k, i_distances + offset, ids.get() + offset, &ivf_search_params);

                    if (index_->metric_type == faiss::METRIC_Hamming) {
                        // this is an in-place conversion int32_t -> float
                        for (int64_t i = 0; i < k; i++) {
                            distances[i + offset] = static_cast<float>(i_distances[i + offset]);
                        }
                    }
                } else if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC> ||
                                     std::is_same_v<IndexType,
                                                    faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;

                    ivf_search_params.sel = id_selector;
                    ivf_search_params.ensure_topk_full = ivf_cfg.ensure_topk_full.value();
                    if (ivf_search_params.ensure_topk_full) {
                        ivf_search_params.nprobe = index_->nlist;
                        // use max_codes to early termination
                        ivf_search_params.max_codes =
                            (nprobe * 1.0 / index_->nlist) * (index_->ntotal - bitset.count());
                    } else {
                        ivf_search_params.nprobe = nprobe;
                        ivf_search_params.max_codes = 0;
                    }

                    index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset, &ivf_search_params);
                } else if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    const ScannConfig& scann_cfg = static_cast<const ScannConfig&>(*cfg);
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    // todo aguzhva: this is somewhat alogical. Refactor?
                    faiss::cppcontrib::knowhere::IVFSearchParameters base_search_params;
                    base_search_params.sel = id_selector;
                    base_search_params.nprobe = nprobe;
                    base_search_params.ensure_topk_full = scann_cfg.ensure_topk_full.value();
                    if (base_search_params.ensure_topk_full) {
                        if (auto base_index_ptr = dynamic_cast<const faiss::IndexIVF*>(index_->base_index)) {
                            auto nlist = base_index_ptr->nlist;
                            base_search_params.nprobe = nlist;
                            // use max_codes to early termination
                            base_search_params.max_codes = (nprobe * 1.0 / nlist) * (index_->ntotal - bitset.count());
                            base_search_params.max_lists_num = nprobe;
                        } else {
                            throw std::runtime_error("invalid base index type of scann base index");
                        }
                    } else {
                        base_search_params.nprobe = nprobe;
                        base_search_params.max_codes = 0;
                    }

                    faiss::cppcontrib::knowhere::IndexScaNNSearchParameters scann_search_params;
                    scann_search_params.base_index_params = &base_search_params;
                    scann_search_params.reorder_k = std::max<int64_t>(scann_cfg.reorder_k.value(), k);

                    index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset, &scann_search_params);
                } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfRaBitQConfig& ivf_rabitq_cfg = static_cast<const IvfRaBitQConfig&>(*cfg);

                    // use refine?
                    bool use_refine = false;

                    const bool whether_to_enable_refine = ivf_rabitq_cfg.refine_k.has_value();
                    if (const auto wrapper_index = dynamic_cast<const IndexIVFRaBitQWrapper*>(index_.get());
                        wrapper_index != nullptr) {
                        const faiss::cppcontrib::knowhere::IndexRefine* refine_index =
                            wrapper_index->get_refine_index();
                        use_refine = (refine_index != nullptr);
                    }

                    faiss::IVFRaBitQSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = nprobe;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.sel = id_selector;
                    ivf_search_params.qb = ivf_rabitq_cfg.rbq_bits_query.value_or(0);

                    if (use_refine && whether_to_enable_refine) {
                        // yes, use refine
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = ivf_rabitq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &ivf_search_params;

                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &refine_search_params);
                    } else {
                        // do not use refine
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &ivf_search_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfRaBitQFastScanConfig& fs_cfg = static_cast<const IvfRaBitQFastScanConfig&>(*cfg);

                    // FastScan uses core Faiss IVF search params. When refine
                    // is enabled, the outer IndexRefineFlat receives core
                    // IndexRefineSearchParameters and forwards the base params
                    // to IndexIVFRaBitQFastScan unchanged.
                    faiss::IVFSearchParameters fs_base_params;
                    fs_base_params.nprobe = nprobe;
                    fs_base_params.sel = id_selector;

                    if (index_->has_refine() && fs_cfg.refine_k.has_value()) {
                        faiss::IndexRefineSearchParameters fs_refine_params;
                        fs_refine_params.k_factor = fs_cfg.refine_k.value_or(1);
                        fs_refine_params.base_index_params = &fs_base_params;
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &fs_refine_params);
                    } else {
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset, &fs_base_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfTieredQConfig& tq_cfg = static_cast<const IvfTieredQConfig&>(*cfg);
                    const bool has_refine = index_->get_refine_index() != nullptr;

                    faiss::IVFSearchParameters tq_search_params;
                    tq_search_params.nprobe = nprobe;
                    tq_search_params.sel = id_selector;
                    if (has_refine && tq_cfg.refine_k.has_value()) {
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = tq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &tq_search_params;
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &refine_search_params);
                    } else if (has_refine) {
                        index_->get_ivf_index()->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                                        &tq_search_params);
                    } else {
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &tq_search_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfPqConfig& ivf_pg_cfg = static_cast<const IvfPqConfig&>(*cfg);

                    // use refine?
                    bool use_refine = false;

                    const bool whether_to_enable_refine = ivf_pg_cfg.refine_k.has_value();
                    if (const auto wrapper_index = dynamic_cast<const IndexIVFPQWrapper*>(index_.get());
                        wrapper_index != nullptr) {
                        const faiss::cppcontrib::knowhere::IndexRefine* refine_index =
                            wrapper_index->get_refine_index();
                        use_refine = (refine_index != nullptr);
                    }

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = nprobe;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.sel = id_selector;
                    if (use_refine && whether_to_enable_refine) {
                        // yes, use refine
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = ivf_pg_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &ivf_search_params;

                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &refine_search_params);
                    } else {
                        // do not use refine
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &ivf_search_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfSqConfig& ivf_sq_cfg = static_cast<const IvfSqConfig&>(*cfg);

                    // use refine?
                    bool use_refine = false;

                    const bool whether_to_enable_refine = ivf_sq_cfg.refine_k.has_value();
                    if (const auto wrapper_index = dynamic_cast<const IndexIVFSQWrapper*>(index_.get());
                        wrapper_index != nullptr) {
                        const faiss::cppcontrib::knowhere::IndexRefine* refine_index =
                            wrapper_index->get_refine_index();
                        use_refine = (refine_index != nullptr);
                    }

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = nprobe;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.sel = id_selector;
                    if (use_refine && whether_to_enable_refine) {
                        // yes, use refine
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = ivf_sq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &ivf_search_params;

                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &refine_search_params);
                    } else {
                        // do not use refine
                        index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset,
                                       &ivf_search_params);
                    }
                } else {
                    auto cur_query = static_cast<const float*>(data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = nprobe;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.sel = id_selector;

                    index_->search(1, cur_query, k, distances.get() + offset, ids.get() + offset, &ivf_search_params);
                }
            }));
        }
        // wait for the completion
        WaitAllSuccess(futs);
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<DataSetPtr>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }

    auto res = GenResultDataSet(rows, k, std::move(ids), std::move(distances));
    MapSearchResultIdsToOutIds(res);
    return res;
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::SearchEmbList(const DataSetPtr dataset, std::unique_ptr<Config> cfg,
                                                 const BitsetView& bitset, milvus::OpContext* op_context) const {
    FairReadLockGuard guard(*this->base_index_lock_);
    return IndexNode::SearchEmbList(dataset, std::move(cfg), bitset, op_context);
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset,
                                                        const int64_t* labels, const size_t labels_len,
                                                        const bool is_cosine, milvus::OpContext* op_context) const {
    // When emb_list_raw_index_ exists (MUVERA/LEMUR), base index holds encoded vectors,
    // so use the raw index for exact distance computation during reranking.
    if (emb_list_raw_index_) {
        return CalcDistByRawIndex(dataset, labels, labels_len, is_cosine, search_pool_, op_context);
    }

    if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat> ||
                  std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC>) {
        auto num_queries = dataset->GetRows();
        auto query_data = dataset->GetTensor();
        auto dim = dataset->GetDim();
        auto distances = std::make_unique<float[]>(num_queries * labels_len);
        // CalcDistByStorageIds is a refine/rerank primitive: labels are already in the
        // backend compact id domain. Do not apply nullable public-id mapping here.
        const int64_t* labels_to_calc = labels;

        try {
            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(num_queries);
            for (int i = 0; i < num_queries; ++i) {
                futs.emplace_back(search_pool_->push([&, index = i] {
                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    std::unique_ptr<float[]> copied_query = nullptr;
                    auto query = static_cast<const float*>(query_data) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(query, 1, dim);
                        query = copied_query.get();
                    }
                    auto cur_distances = distances.get() + index * labels_len;
                    index_->calc_dist_by_ids(1, query, labels_len, labels_to_calc, cur_distances);
                }));
            }
            WaitAllSuccess(futs);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
        // ids is not used in this context, so we pass an empty unique_ptr
        return GenResultDataSet(num_queries, labels_len, std::unique_ptr<int64_t[]>{}, std::move(distances));
    }

    // only support IndexIVFFlat and IndexIVFFlatCC
    return expected<DataSetPtr>::Err(Status::not_implemented,
                                     "CalcDistByStorageIds not implemented for current index type");
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg,
                                               const BitsetView& bitset, milvus::OpContext* op_context) const {
    // If the index supports iterators, use iterator-based range_search.
    // Exception: FastScan backend does not support iterators, so it falls
    // through to the direct range_search path below.
    constexpr bool use_iterator_for_range_search = is_ann_iterator_supported();
    if (use_iterator_for_range_search) {
        bool skip_iterator = false;
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
            skip_iterator = true;
        }
        if (!skip_iterator) {
            return IndexNode::RangeSearch(dataset, std::move(cfg), bitset, op_context);
        }
    }
    if (!this->index_) {
        LOG_KNOWHERE_WARNING_ << "range search on empty index";
        return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
    }
    if (!this->index_->is_trained) {
        LOG_KNOWHERE_WARNING_ << "index not trained";
        return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
    }

    auto nq = dataset->GetRows();
    auto xq = dataset->GetTensor();
    auto dim = dataset->GetDim();

    const IvfConfig& ivf_cfg = static_cast<const IvfConfig&>(*cfg);
    bool is_cosine = IsMetricType(ivf_cfg.metric_type.value(), knowhere::metric::COSINE);

    float radius = ivf_cfg.radius.value();
    float range_filter = ivf_cfg.range_filter.value();
    bool is_ip = (index_->metric_type == faiss::METRIC_INNER_PRODUCT);

    RangeSearchResult range_search_result;

    std::vector<std::vector<int64_t>> result_id_array(nq);
    std::vector<std::vector<float>> result_dist_array(nq);

    try {
        std::vector<folly::Future<folly::Unit>> futs;
        futs.reserve(nq);
        for (int i = 0; i < nq; ++i) {
            futs.emplace_back(search_pool_->push([&, index = i] {
                knowhere::checkCancellation(op_context);
                ThreadPool::ScopedSearchOmpSetter setter(1);
                faiss::RangeSearchResult res(1);
                std::unique_ptr<float[]> copied_query = nullptr;

                BitsetViewIDSelector bw_idselector(bitset);
                faiss::IDSelector* id_selector = (bitset.empty()) ? nullptr : &bw_idselector;

                if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
                    auto cur_data = static_cast<const uint8_t*>(xq) + index * ((dim + 7) / 8);

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = index_->nlist;
                    ivf_search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    ivf_search_params.sel = id_selector;

                    index_->range_search(1, cur_data, radius, &res, &ivf_search_params);
                } else if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = index_->nlist;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    ivf_search_params.sel = id_selector;

                    index_->range_search(1, cur_query, radius, &res, &ivf_search_params);
                } else if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    // todo aguzhva: this is somewhat alogical. Refactor?
                    faiss::cppcontrib::knowhere::IVFSearchParameters search_params;
                    search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    search_params.sel = id_selector;

                    index_->range_search(1, cur_query, radius, &res, &search_params);
                } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfRaBitQConfig& ivf_rabitq_cfg = static_cast<const IvfRaBitQConfig&>(*cfg);

                    const faiss::IndexIVFRaBitQ* uindex_ = index_->get_ivfrabitq_index();

                    faiss::IVFRaBitQSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = uindex_->nlist;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    ivf_search_params.sel = id_selector;
                    ivf_search_params.qb = ivf_rabitq_cfg.rbq_bits_query.value_or(0);

                    // use refine?
                    bool use_refine = false;

                    const bool whether_to_enable_refine = ivf_rabitq_cfg.refine_k.has_value();
                    if (const auto wrapper_index = dynamic_cast<const IndexIVFRaBitQWrapper*>(index_.get());
                        wrapper_index != nullptr) {
                        const faiss::cppcontrib::knowhere::IndexRefine* refine_index =
                            wrapper_index->get_refine_index();
                        use_refine = (refine_index != nullptr);
                    }

                    if (use_refine && whether_to_enable_refine) {
                        // yes, use refine
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = ivf_rabitq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &ivf_search_params;

                        index_->range_search(1, cur_query, radius, &res, &refine_search_params);
                    } else {
                        index_->range_search(1, cur_query, radius, &res, &ivf_search_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }
                    const IvfRaBitQFastScanConfig& fs_cfg = static_cast<const IvfRaBitQFastScanConfig&>(*cfg);

                    // Range search should examine every probed list, so use
                    // the wrapper's trained nlist here instead of the request's
                    // top-k search nprobe.
                    faiss::IVFSearchParameters fs_base_params;
                    fs_base_params.nprobe = index_->get_nlist();
                    fs_base_params.sel = id_selector;

                    if (index_->has_refine() && fs_cfg.refine_k.has_value()) {
                        faiss::IndexRefineSearchParameters fs_refine_params;
                        fs_refine_params.k_factor = fs_cfg.refine_k.value_or(1);
                        fs_refine_params.base_index_params = &fs_base_params;
                        index_->range_search(1, cur_query, radius, &res, &fs_refine_params);
                    } else {
                        index_->range_search(1, cur_query, radius, &res, &fs_base_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfTieredQConfig& tq_cfg = static_cast<const IvfTieredQConfig&>(*cfg);
                    const bool has_refine = index_->get_refine_index() != nullptr;

                    // Range search examines every list, as the other IVF types do.
                    faiss::IVFSearchParameters tq_search_params;
                    tq_search_params.nprobe = index_->get_nlist();
                    tq_search_params.sel = id_selector;
                    if (has_refine && tq_cfg.refine_k.has_value()) {
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = tq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &tq_search_params;
                        index_->range_search(1, cur_query, radius, &res, &refine_search_params);
                    } else if (has_refine) {
                        index_->get_ivf_index()->range_search(1, cur_query, radius, &res, &tq_search_params);
                    } else {
                        index_->range_search(1, cur_query, radius, &res, &tq_search_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfPqConfig& ivf_pq_cfg = static_cast<const IvfPqConfig&>(*cfg);

                    const faiss::cppcontrib::knowhere::IndexIVFPQ* uindex_ = index_->get_base_ivf_index();

                    faiss::cppcontrib::knowhere::IVFPQSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = uindex_->nlist;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    ivf_search_params.sel = id_selector;

                    // use refine?
                    bool use_refine = false;

                    const bool whether_to_enable_refine = ivf_pq_cfg.refine_k.has_value();
                    if (const auto wrapper_index = dynamic_cast<const IndexIVFPQWrapper*>(index_.get());
                        wrapper_index != nullptr) {
                        const faiss::cppcontrib::knowhere::IndexRefine* refine_index =
                            wrapper_index->get_refine_index();
                        use_refine = (refine_index != nullptr);
                    }

                    if (use_refine && whether_to_enable_refine) {
                        // yes, use refine
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = ivf_pq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &ivf_search_params;

                        index_->range_search(1, cur_query, radius, &res, &refine_search_params);
                    } else {
                        index_->range_search(1, cur_query, radius, &res, &ivf_search_params);
                    }
                } else if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    const IvfSqConfig& ivf_sq_cfg = static_cast<const IvfSqConfig&>(*cfg);

                    const faiss::cppcontrib::knowhere::IndexIVFScalarQuantizer* uindex_ = index_->get_base_ivf_index();

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = uindex_->nlist;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    ivf_search_params.sel = id_selector;

                    // use refine?
                    bool use_refine = false;

                    const bool whether_to_enable_refine = ivf_sq_cfg.refine_k.has_value();
                    if (const auto wrapper_index = dynamic_cast<const IndexIVFSQWrapper*>(index_.get());
                        wrapper_index != nullptr) {
                        const faiss::cppcontrib::knowhere::IndexRefine* refine_index =
                            wrapper_index->get_refine_index();
                        use_refine = (refine_index != nullptr);
                    }

                    if (use_refine && whether_to_enable_refine) {
                        // yes, use refine
                        faiss::IndexRefineSearchParameters refine_search_params;
                        refine_search_params.sel = id_selector;
                        refine_search_params.k_factor = ivf_sq_cfg.refine_k.value_or(1);
                        refine_search_params.base_index_params = &ivf_search_params;

                        index_->range_search(1, cur_query, radius, &res, &refine_search_params);
                    } else {
                        index_->range_search(1, cur_query, radius, &res, &ivf_search_params);
                    }
                } else {
                    auto cur_query = static_cast<const float*>(xq) + index * dim;
                    if (is_cosine) {
                        copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                        cur_query = copied_query.get();
                    }

                    faiss::cppcontrib::knowhere::IVFSearchParameters ivf_search_params;
                    ivf_search_params.nprobe = index_->nlist;
                    ivf_search_params.max_codes = 0;
                    ivf_search_params.max_empty_result_buckets = ivf_cfg.max_empty_result_buckets.value();
                    ivf_search_params.sel = id_selector;

                    index_->range_search(1, cur_query, radius, &res, &ivf_search_params);
                }
                auto elem_cnt = res.lims[1];
                result_dist_array[index].resize(elem_cnt);
                result_id_array[index].resize(elem_cnt);
                for (size_t j = 0; j < elem_cnt; j++) {
                    result_dist_array[index][j] = res.distances[j];
                    result_id_array[index][j] = res.labels[j];
                }
                if (range_filter != defaultRangeFilter) {
                    FilterRangeSearchResultForOneNq(result_dist_array[index], result_id_array[index], is_ip, radius,
                                                    range_filter);
                }
            }));
        }
        // wait for the completion
        WaitAllSuccess(futs);
        range_search_result = GetRangeSearchResult(result_dist_array, result_id_array, is_ip, nq, radius, range_filter);
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<DataSetPtr>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }

    auto res = GenResultDataSet(nq, std::move(range_search_result));
    MapSearchResultIdsToOutIds(res);
    return res;
}

template <typename DataType, typename IndexType>
expected<std::vector<IndexNode::IteratorPtr>>
IvfIndexNode<DataType, IndexType>::AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg,
                                               const BitsetView& bitset, bool use_knowhere_search_pool,
                                               milvus::OpContext* op_context) const {
    if (!index_) {
        LOG_KNOWHERE_WARNING_ << "creating iterator on empty index";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::empty_index, "index not loaded");
    }
    if (!index_->is_trained) {
        LOG_KNOWHERE_WARNING_ << "index not trained";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::index_not_trained, "index not trained");
    }
    if constexpr (!is_ann_iterator_supported()) {
        LOG_KNOWHERE_WARNING_ << "Current index_type: " << Type()
                              << ", only IVFFlat, IVFFlatCC, IVF_SQ8, IVF_SQ_CC, SCANN, IVFRABITQ and IVF_TIEREDQ "
                                 "support Iterator.";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::not_implemented, "index not supported");
    }

    // FastScan backend does not support iterators in this version.
    if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
        LOG_KNOWHERE_WARNING_ << "IVF_RABITQ_FASTSCAN does not support iterators";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::not_implemented,
                                                                  "IVF_RABITQ_FASTSCAN does not support iterators");
    }

    if constexpr (is_ann_iterator_supported()) {
        auto dim = dataset->GetDim();
        auto rows = dataset->GetRows();
        auto data = dataset->GetTensor();

        auto vec = std::vector<IndexNode::IteratorPtr>(rows, nullptr);

        const IvfConfig& ivf_cfg = static_cast<const IvfConfig&>(*cfg);
        bool is_cosine = IsMetricType(ivf_cfg.metric_type.value(), knowhere::metric::COSINE);
        auto larger_is_closer = IsMetricType(ivf_cfg.metric_type.value(), knowhere::metric::IP) || is_cosine;

        size_t nprobe = ivf_cfg.nprobe.value();
        // set iterator_refine_ratio = 0.0. If quantizer != flat, faiss:indexivf will not keep raw data;
        float iterator_refine_ratio = 0.0f;
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN>) {
            if (HasRawData(ivf_cfg.metric_type.value())) {
                iterator_refine_ratio = ivf_cfg.iterator_refine_ratio.value();
            }
        } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
            if (index_->get_refine_index() != nullptr) {
                iterator_refine_ratio = ivf_cfg.iterator_refine_ratio.value();
            }
        }
        try {
            for (int i = 0; i < rows; ++i) {
                auto cur_query = static_cast<const float*>(data) + i * dim;
                // if cosine, need normalize
                std::unique_ptr<float[]> copied_query = nullptr;
                if (is_cosine) {
                    copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                } else {
                    copied_query = std::make_unique<float[]>(dim);
                    std::copy_n(cur_query, dim, copied_query.get());
                }

                // iterator only own the copied_query.
                auto it = std::make_shared<iterator>(index_.get(), std::move(copied_query), bitset, nprobe,
                                                     larger_is_closer, iterator_refine_ratio, use_knowhere_search_pool);
                const auto& id_map = GetIdMap();
                it->SetResultIdMap(SearchResultIdMap(id_map));
                vec[i] = it;
            }

        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::faiss_inner_error, e.what());
        }
        return vec;
    }
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const {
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
        // storage-id set. Return an empty vector result without touching
        // backend storage.
        return GenResultDataSet(0, Dim(), nullptr);
    }
    auto storage_ds = GenIdsDataSet(rows, ids);
    return GetVectorByStorageIds(storage_ds, op_context);
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::GetVectorByStorageIds(const DataSetPtr dataset,
                                                         milvus::OpContext* op_context) const {
    if (!this->index_) {
        return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
    }
    if (!this->index_->is_trained) {
        return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
    }
    if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
        auto dim = Dim();
        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();

        try {
            auto data = std::make_unique<uint8_t[]>(rows * ((dim + 7) / 8));
            for (int64_t i = 0; i < rows; i++) {
                int64_t id = ids[i];
                assert(id >= 0 && id < index_->ntotal);
                index_->reconstruct(id, data.get() + i * ((dim + 7) / 8));
            }
            return GenResultDataSet(rows, dim, std::move(data));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    } else if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlat> ||
                         std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFFlatCC>) {
        auto dim = Dim();
        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();

        try {
            auto data = std::make_unique<float[]>(dim * rows);
            for (int64_t i = 0; i < rows; i++) {
                int64_t id = ids[i];
                assert(id >= 0 && id < index_->ntotal);
                index_->reconstruct(id, data.get() + i * dim);
            }
            return GenResultDataSet(rows, dim, std::move(data));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    } else if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexScaNN> ||
                         std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC>) {
        // we should never go here since we should call HasRawData() first
        if (!index_->with_raw_data()) {
            return expected<DataSetPtr>::Err(Status::not_implemented, "GetVectorByIds not implemented");
        }
        auto dim = Dim();
        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();

        try {
            auto data = std::make_unique<float[]>(dim * rows);
            for (int64_t i = 0; i < rows; i++) {
                int64_t id = ids[i];
                assert(id >= 0 && id < index_->ntotal);
                index_->reconstruct(id, data.get() + i * dim);
            }
            return GenResultDataSet(rows, dim, std::move(data));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
        if (!index_->has_flat_refine()) {
            return expected<DataSetPtr>::Err(Status::not_implemented, "GetVectorByIds not implemented");
        }
        auto dim = Dim();
        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();

        try {
            auto data = std::make_unique<float[]>(dim * rows);
            for (int64_t i = 0; i < rows; i++) {
                int64_t id = ids[i];
                assert(id >= 0 && id < index_->ntotal);
                index_->reconstruct(id, data.get() + i * dim);
            }
            return GenResultDataSet(rows, dim, std::move(data));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    } else {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetVectorByIds not implemented");
    }
}

template <typename DataType, typename IndexType>
expected<DataSetPtr>
IvfIndexNode<DataType, IndexType>::GetIndexMetaImpl(std::unique_ptr<Config>, IVFFlatTag) const {
    if (!index_) {
        LOG_KNOWHERE_WARNING_ << "get index meta on empty index";
        return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
    }

    auto ivf_index = dynamic_cast<faiss::cppcontrib::knowhere::IndexIVF*>(index_.get());
    // Quantizer is a baseline ::faiss::IndexFlat on the load path (see the
    // IxFI/IxF2/IxFl factory in cppcontrib/knowhere/impl/index_read.cpp);
    // dynamic_cast to the baseline type so the cast succeeds regardless of
    // whether the index is fresh-built or restored.
    auto ivf_quantizer = dynamic_cast<::faiss::IndexFlat*>(ivf_index->quantizer);

    int64_t dim = ivf_index->d;
    int64_t nlist = ivf_index->nlist;
    int64_t ntotal = ivf_index->ntotal;

    feder::ivfflat::IVFFlatMeta meta(nlist, dim, ntotal);
    std::unordered_set<int64_t> id_set;

    for (int32_t i = 0; i < nlist; i++) {
        // copy from IndexIVF::search_preassigned
        std::unique_ptr<faiss::cppcontrib::knowhere::InvertedLists::ScopedIds> sids =
            std::make_unique<faiss::cppcontrib::knowhere::InvertedLists::ScopedIds>(index_->invlists, i);

        // node ids
        auto node_num = index_->invlists->list_size(i);
        auto node_id_codes = sids->get();

        // centroid vector
        auto centroid_vec = ivf_quantizer->get_xb() + i * dim;

        meta.AddCluster(i, node_id_codes, node_num, centroid_vec, dim);
    }

    Json json_meta, json_id_set;
    nlohmann::to_json(json_meta, meta);
    nlohmann::to_json(json_id_set, id_set);
    return GenResultDataSet(json_meta.dump(), json_id_set.dump());
}

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::SerializeImpl(BinarySet& binset) const {
    try {
        if (!this->index_) {
            LOG_KNOWHERE_WARNING_ << "index can not be serialized for empty index";
            return Status::empty_index;
        }
        MemoryIOWriter writer;
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
            faiss::cppcontrib::knowhere::write_index_binary(index_.get(), &writer);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
            // Legacy IVFRaBitQ stays on knowhere cppcontrib IO.
            faiss::cppcontrib::knowhere::write_index(index_->index.get(), &writer);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
            // FastScan uses core Faiss types end-to-end, so serialize with core IO.
            faiss::write_index(index_->index.get(), &writer);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
            // Faiss's index IO cannot know this type; the wrapper writes it, quantizer included.
            index_->serialize(&writer);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
            faiss::cppcontrib::knowhere::write_index(index_->index.get(), &writer);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
            faiss::cppcontrib::knowhere::write_index(index_->index.get(), &writer);
        } else {
            faiss::cppcontrib::knowhere::write_index(index_.get(), &writer);
        }
        std::shared_ptr<uint8_t[]> data(writer.data());
        binset.Append(Type(), data, writer.tellg());
        return Status::success;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return Status::faiss_inner_error;
    }
}

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg,
                                               milvus::OpContext* op_context) {
    std::vector<std::string> names = {"IVF",        // compatible with knowhere-1.x
                                      "BinaryIVF",  // compatible with knowhere-1.x
                                      Type()};
    auto binary = binset.GetByNames(names);
    if (binary == nullptr) {
        LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
        return Status::invalid_binary_set;
    }

    MemoryIOReader reader(binary->data.get(), binary->size);
    try {
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
            // a special case for IVFRaBitQ, bcz a wrapper is involved.

            // deserialize
            auto index_raw = std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(&reader));
            auto index_wr = IndexIVFRaBitQWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVFRaBitQ";
                return Status::invalid_serialized_index_type;
            }

            // use the wrapper
            index_ = std::move(index_wr);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
            // FastScan stays on the core Faiss IO path end-to-end.
            auto index_raw = std::unique_ptr<faiss::Index>(faiss::read_index(&reader));
            auto index_wr = IndexIVFRaBitQFastScanWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVF_RABITQ_FASTSCAN";
                return Status::invalid_serialized_index_type;
            }
            index_ = std::move(index_wr);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
            index_ = IndexIVFTieredQWrapper::deserialize(&reader);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
            // deserialize
            auto index_raw = std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(&reader));
            auto index_wr = IndexIVFPQWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVFPQ";
                return Status::invalid_serialized_index_type;
            }

            // use the wrapper
            index_ = std::move(index_wr);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
            // deserialize
            auto index_raw = std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(&reader));
            auto index_wr = IndexIVFSQWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVFScalarQuantizer";
                return Status::invalid_serialized_index_type;
            }

            // use the wrapper
            index_ = std::move(index_wr);
        } else {
            // the default case for a regular index
            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
                index_.reset(static_cast<IndexType*>(faiss::cppcontrib::knowhere::read_index_binary(&reader)));
            } else {
                index_.reset(static_cast<IndexType*>(faiss::cppcontrib::knowhere::read_index(&reader)));
            }

            if constexpr (ShouldMakeDirectMapAfterDeserialize()) {
                // Path-D step 10.10: also skip IndexIVFFlatCC \u2014 after
                // step 10.9 it looks up id\u2192(list_no, offset) through
                // its own `cc_direct_map` (ConcurrentDirectMap), which
                // is populated during invlists read in index_read.cpp.
                // Calling `make_direct_map(true)` would try to build a
                // fork-DirectMap Array variant over the CC invlists,
                // which requires contiguous get_ids(list_no) \u2014 not
                // supported by ConcurrentArrayInvertedLists.
                const BaseConfig& base_cfg = static_cast<const BaseConfig&>(*cfg);
                if (HasRawData(base_cfg.metric_type.value())) {
                    index_->make_direct_map(true);
                }
            }
        }
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return Status::faiss_inner_error;
    }
    return Status::success;
}

template <typename DataType, typename IndexType>
Status
IvfIndexNode<DataType, IndexType>::DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> config,
                                                       milvus::OpContext* op_context) {
    auto cfg = static_cast<const knowhere::BaseConfig&>(*config);

    int io_flags = 0;
    if (cfg.enable_mmap.value()) {
        // Loads serialized ArrayInvertedLists ("ilar") as read-only mmap
        // OnDiskInvertedLists (with prefetch_nthread = 0 so concurrent
        // single-query search_pool_ tasks do not spawn OngoingPrefetch pthreads).
        io_flags |= faiss::cppcontrib::knowhere::IO_FLAG_MMAP;
    }
    try {
        if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQWrapper>) {
            // a special case for IVFRaBitQ, bcz a wrapper is involved.

            // deserialize into a wrapper
            auto index_raw =
                std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(filename.data(), io_flags));
            auto index_wr = IndexIVFRaBitQWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVFRaBitQ";
                return Status::invalid_serialized_index_type;
            }

            // use the wrapper
            index_ = std::move(index_wr);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFRaBitQFastScanWrapper>) {
            // File deserialization mirrors the in-memory BinarySet path above:
            // use core Faiss IO and then validate the wrapper shape.
            auto index_raw = std::unique_ptr<faiss::Index>(faiss::read_index(filename.data(), io_flags));
            auto index_wr = IndexIVFRaBitQFastScanWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVF_RABITQ_FASTSCAN";
                return Status::invalid_serialized_index_type;
            }
            index_ = std::move(index_wr);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFTieredQWrapper>) {
            index_ = IndexIVFTieredQWrapper::deserialize_from_file(filename, cfg.enable_mmap.value());
        } else if constexpr (std::is_same_v<IndexType, IndexIVFPQWrapper>) {
            // deserialize into a wrapper
            auto index_raw =
                std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(filename.data(), io_flags));
            auto index_wr = IndexIVFPQWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVFPQ";
                return Status::invalid_serialized_index_type;
            }

            // use the wrapper
            index_ = std::move(index_wr);
        } else if constexpr (std::is_same_v<IndexType, IndexIVFSQWrapper>) {
            // deserialize into a wrapper
            auto index_raw =
                std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(filename.data(), io_flags));
            auto index_wr = IndexIVFSQWrapper::from_deserialized(std::move(index_raw));
            if (index_wr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "The deserialized index does not look like an IVFScalarQuantizer";
                return Status::invalid_serialized_index_type;
            }

            // use the wrapper
            index_ = std::move(index_wr);
        } else {
            // the default case for a regular index
            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryIVF>) {
                index_.reset(
                    static_cast<IndexType*>(faiss::cppcontrib::knowhere::read_index_binary(filename.data(), io_flags)));
            } else {
                index_.reset(
                    static_cast<IndexType*>(faiss::cppcontrib::knowhere::read_index(filename.data(), io_flags)));
            }

            if constexpr (ShouldMakeDirectMapAfterDeserialize()) {
                const BaseConfig& base_cfg = static_cast<const BaseConfig&>(*config);
                if (HasRawData(base_cfg.metric_type.value())) {
                    index_->make_direct_map(true);
                }
            }
        }
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return Status::faiss_inner_error;
    }
    return Status::success;
}
// bin1
KNOWHERE_SIMPLE_REGISTER_DENSE_BIN_GLOBAL(IVFBIN, IvfIndexNode, knowhere::feature::MMAP,
                                          faiss::cppcontrib::knowhere::IndexBinaryIVF)
KNOWHERE_SIMPLE_REGISTER_DENSE_BIN_GLOBAL(BIN_IVF_FLAT, IvfIndexNode, knowhere::feature::MMAP,
                                          faiss::cppcontrib::knowhere::IndexBinaryIVF)

// float
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVFFLAT, IvfIndexNode,
                                              knowhere::feature::MMAP | knowhere::feature::EMB_LIST,
                                              faiss::cppcontrib::knowhere::IndexIVFFlat)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_FLAT, IvfIndexNode,
                                              knowhere::feature::MMAP | knowhere::feature::EMB_LIST,
                                              faiss::cppcontrib::knowhere::IndexIVFFlat)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVFFLATCC, IvfIndexNode,
                                              knowhere::feature::NONE | knowhere::feature::EMB_LIST,
                                              faiss::cppcontrib::knowhere::IndexIVFFlatCC)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_FLAT_CC, IvfIndexNode,
                                              knowhere::feature::NONE | knowhere::feature::EMB_LIST,
                                              faiss::cppcontrib::knowhere::IndexIVFFlatCC)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(SCANN, IvfIndexNode, knowhere::feature::MMAP,
                                              faiss::cppcontrib::knowhere::IndexScaNN)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVFPQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFPQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_PQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFPQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVFSQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFSQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_SQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFSQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_SQ8, IvfIndexNode, knowhere::feature::MMAP, IndexIVFSQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_SQ_CC, IvfIndexNode, knowhere::feature::NONE,
                                              faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVFRABITQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFRaBitQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_RABITQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFRaBitQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_RABITQ_FASTSCAN, IvfIndexNode, knowhere::feature::MMAP,
                                              IndexIVFRaBitQFastScanWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(IVF_TIEREDQ, IvfIndexNode, knowhere::feature::MMAP,
                                              IndexIVFTieredQWrapper)
// int
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVFFLAT, IvfIndexNode, knowhere::feature::MMAP | knowhere::feature::EMB_LIST,
                                        faiss::cppcontrib::knowhere::IndexIVFFlat)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVF_FLAT, IvfIndexNode, knowhere::feature::MMAP | knowhere::feature::EMB_LIST,
                                        faiss::cppcontrib::knowhere::IndexIVFFlat)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVFFLATCC, IvfIndexNode, knowhere::feature::NONE | knowhere::feature::EMB_LIST,
                                        faiss::cppcontrib::knowhere::IndexIVFFlatCC)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVF_FLAT_CC, IvfIndexNode,
                                        knowhere::feature::NONE | knowhere::feature::EMB_LIST,
                                        faiss::cppcontrib::knowhere::IndexIVFFlatCC)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(SCANN, IvfIndexNode, knowhere::feature::MMAP,
                                        faiss::cppcontrib::knowhere::IndexScaNN)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVFPQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFPQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVF_PQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFPQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVFSQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFSQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVF_SQ, IvfIndexNode, knowhere::feature::MMAP, IndexIVFSQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVF_SQ8, IvfIndexNode, knowhere::feature::MMAP, IndexIVFSQWrapper)
KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(IVF_SQ_CC, IvfIndexNode, knowhere::feature::NONE,
                                        faiss::cppcontrib::knowhere::IndexIVFScalarQuantizerCC)
// faiss index + data view refiner combination
KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(SCANN_DVR, IndexNodeWithDataViewRefiner,
                                                knowhere::feature::NONE | knowhere::feature::EMB_LIST,
                                                IvfIndexNode<fp32, faiss::cppcontrib::knowhere::IndexScaNN>)
}  // namespace knowhere
