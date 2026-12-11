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

#include "common/metric.h"
#include "faiss/cppcontrib/knowhere/IndexBinaryFlat.h"
#include "faiss/cppcontrib/knowhere/IndexCosine.h"
#include "faiss/cppcontrib/knowhere/IndexFlat.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#include "faiss/cppcontrib/knowhere/utils/binary_distances.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/utils/Heap.h"
#include "index/flat/flat_config.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/comp/task.h"
#include "knowhere/context.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/log.h"
#include "knowhere/range_util.h"
#include "knowhere/utils.h"
#include "simd/hook.h"

namespace knowhere {

template <typename DataType, typename IndexType>
class FlatIndexNode : public IndexNode {
 public:
    FlatIndexNode(const int32_t version, const Object& object) : IndexNode(version), index_(nullptr) {
        static_assert(std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat> ||
                          std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>,
                      "not support");
        static_assert(std::is_same_v<DataType, fp32> || std::is_same_v<DataType, bin1>,
                      "FlatIndexNode only support float/binary");
        search_pool_ = ThreadPool::GetGlobalSearchThreadPool();
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        const FlatConfig& f_cfg = static_cast<const FlatConfig&>(*cfg);

        auto metric = Str2FaissMetricType(f_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "unsupported metric type: " << f_cfg.metric_type.value();
            return metric.error();
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexBinaryFlat, IndexType>) {
            index_ = std::make_unique<faiss::cppcontrib::knowhere::IndexBinaryFlat>(dataset->GetDim(), metric.value());
        }
        if constexpr (std::is_same_v<faiss::cppcontrib::knowhere::IndexFlat, IndexType>) {
            bool is_cosine = IsMetricType(f_cfg.metric_type.value(), knowhere::metric::COSINE);
            if (is_cosine) {
                index_ = std::make_unique<faiss::cppcontrib::knowhere::IndexFlatCosine>(dataset->GetDim());
            } else {
                index_ = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dataset->GetDim(), metric.value());
            }
        }
        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        auto x = dataset->GetTensor();
        auto n = dataset->GetRows();
        index_->add(n, static_cast<const DataType*>(x));
        return Status::success;
    }

    bool
    SupportsEnumerableFilter() const override {
        return emb_list_offset_ == nullptr && id_map_.InToOutIds().empty();
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "search on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }

        DataSetPtr results = std::make_shared<DataSet>();
        const FlatConfig& f_cfg = static_cast<const FlatConfig&>(*cfg);
        bool is_cosine = IsMetricType(f_cfg.metric_type.value(), knowhere::metric::COSINE);

        auto k = f_cfg.k.value();
        auto nq = dataset->GetRows();
        auto x = dataset->GetTensor();
        auto dim = dataset->GetDim();

        BitsetView working_bitset = bitset;
        if (working_bitset.is_sorted_list()) {
            bool can_enumerate = working_bitset.enumerable();
            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
                if (index_->metric_type != faiss::METRIC_Hamming && index_->metric_type != faiss::METRIC_Jaccard) {
                    can_enumerate = false;
                }
            }
            if (!can_enumerate) {
                working_bitset.EnsureDense();
            }
        }

        auto len = k * nq;
        int64_t* ids = nullptr;
        float* distances = nullptr;
        try {
            ids = new (std::nothrow) int64_t[len];
            distances = new (std::nothrow) float[len];

            if (working_bitset.enumerable()) {
                const int32_t* all_valid = working_bitset.sorted_valid_ids();
                const size_t all_valid_cnt = working_bitset.sorted_valid_count();
                const size_t ntotal = static_cast<size_t>(index_->ntotal);
                const int32_t* valid_end = all_valid;
                if (all_valid_cnt > 0 && ntotal > 0) {
                    valid_end =
                        (ntotal > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
                            ? (all_valid + all_valid_cnt)
                            : std::lower_bound(all_valid, all_valid + all_valid_cnt, static_cast<int32_t>(ntotal));
                }
                const size_t valid_cnt = static_cast<size_t>(valid_end - all_valid);

                std::vector<folly::Future<folly::Unit>> futs;
                futs.reserve(nq);
                for (int i = 0; i < nq; ++i) {
                    futs.emplace_back(search_pool_->push([&, q_idx = i] {
                        knowhere::checkCancellation(op_context);
                        ThreadPool::ScopedSearchOmpSetter setter(1);
                        auto* cur_ids = ids + k * q_idx;
                        auto* cur_dis = distances + k * q_idx;
                        const size_t topk = static_cast<size_t>(k);

                        auto push_to_heap = []<typename C>(size_t topk_cap, size_t& filled, float* vals,
                                                           int64_t* out_ids, float dis, int64_t id) {
                            if (topk_cap == 0) {
                                return;
                            }
                            if (filled < topk_cap) {
                                faiss::heap_push<C>(++filled, vals, out_ids, dis, id);
                            } else if (C::cmp(vals[0], dis)) {
                                faiss::heap_replace_top<C>(topk_cap, vals, out_ids, dis, id);
                            }
                        };
                        auto finalize_heap = []<typename C>(size_t topk_cap, size_t filled, float* vals,
                                                            int64_t* out_ids) {
                            if (filled > 0) {
                                faiss::heap_reorder<C>(filled, vals, out_ids);
                            }
                            for (size_t j = filled; j < topk_cap; ++j) {
                                out_ids[j] = -1;
                                vals[j] = C::neutral();
                            }
                        };

                        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
                            const auto* cur_query = static_cast<const float*>(x) + dim * q_idx;
                            std::unique_ptr<float[]> copied_query;
                            const float* inv_norms = nullptr;
                            if (is_cosine) {
                                copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                                cur_query = copied_query.get();
                                if (const auto* cos_idx =
                                        dynamic_cast<const faiss::cppcontrib::knowhere::HasInverseL2Norms*>(
                                            index_.get())) {
                                    inv_norms = cos_idx->get_inverse_l2_norms();
                                }
                            }
                            const float* xb = index_->get_xb();
                            const size_t d = static_cast<size_t>(dim);
                            if (index_->metric_type == faiss::METRIC_L2) {
                                using C = faiss::CMax<float, int64_t>;
                                size_t filled = 0;
                                size_t idx = 0;
                                for (; idx + 4 <= valid_cnt; idx += 4) {
                                    const size_t i0 = static_cast<size_t>(all_valid[idx + 0]);
                                    const size_t i1 = static_cast<size_t>(all_valid[idx + 1]);
                                    const size_t i2 = static_cast<size_t>(all_valid[idx + 2]);
                                    const size_t i3 = static_cast<size_t>(all_valid[idx + 3]);
                                    float d0, d1, d2, d3;
                                    faiss::cppcontrib::knowhere::fvec_L2sqr_batch_4(cur_query, xb + i0 * d, xb + i1 * d,
                                                                                    xb + i2 * d, xb + i3 * d, d, d0, d1,
                                                                                    d2, d3);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d0, i0);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d1, i1);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d2, i2);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d3, i3);
                                }
                                for (; idx < valid_cnt; ++idx) {
                                    const size_t id = static_cast<size_t>(all_valid[idx]);
                                    const float dis =
                                        faiss::cppcontrib::knowhere::fvec_L2sqr(cur_query, xb + id * d, d);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, dis, id);
                                }
                                finalize_heap.template operator()<C>(topk, filled, cur_dis, cur_ids);
                            } else {
                                using C = faiss::CMin<float, int64_t>;
                                size_t filled = 0;
                                size_t idx = 0;
                                for (; idx + 4 <= valid_cnt; idx += 4) {
                                    const size_t i0 = static_cast<size_t>(all_valid[idx + 0]);
                                    const size_t i1 = static_cast<size_t>(all_valid[idx + 1]);
                                    const size_t i2 = static_cast<size_t>(all_valid[idx + 2]);
                                    const size_t i3 = static_cast<size_t>(all_valid[idx + 3]);
                                    float d0, d1, d2, d3;
                                    faiss::cppcontrib::knowhere::fvec_inner_product_batch_4(
                                        cur_query, xb + i0 * d, xb + i1 * d, xb + i2 * d, xb + i3 * d, d, d0, d1, d2,
                                        d3);
                                    if (inv_norms != nullptr) {
                                        d0 *= inv_norms[i0];
                                        d1 *= inv_norms[i1];
                                        d2 *= inv_norms[i2];
                                        d3 *= inv_norms[i3];
                                    }
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d0, i0);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d1, i1);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d2, i2);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, d3, i3);
                                }
                                for (; idx < valid_cnt; ++idx) {
                                    const size_t id = static_cast<size_t>(all_valid[idx]);
                                    float dis =
                                        faiss::cppcontrib::knowhere::fvec_inner_product(cur_query, xb + id * d, d);
                                    if (inv_norms != nullptr) {
                                        dis *= inv_norms[id];
                                    }
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, dis, id);
                                }
                                finalize_heap.template operator()<C>(topk, filled, cur_dis, cur_ids);
                            }
                        }
                        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
                            using C = faiss::CMax<float, int64_t>;
                            const size_t code_size = static_cast<size_t>((dim + 7) / 8);
                            const auto* cur_q = static_cast<const uint8_t*>(x) + q_idx * code_size;
                            const uint8_t* xb = index_->xb.data();
                            size_t filled = 0;
                            if (index_->metric_type == faiss::METRIC_Hamming) {
                                for (size_t idx = 0; idx < valid_cnt; ++idx) {
                                    const size_t id = static_cast<size_t>(all_valid[idx]);
                                    int32_t hd = 0;
                                    faiss::cppcontrib::knowhere::all_hamming_distances(cur_q, xb + id * code_size,
                                                                                       code_size, 1, 1, &hd, nullptr);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids,
                                                                        static_cast<float>(hd), id);
                                }
                            } else {
                                for (size_t idx = 0; idx < valid_cnt; ++idx) {
                                    const size_t id = static_cast<size_t>(all_valid[idx]);
                                    float jd = 0.0f;
                                    faiss::cppcontrib::knowhere::all_jaccard_distances(cur_q, xb + id * code_size,
                                                                                       code_size, 1, 1, &jd, nullptr);
                                    push_to_heap.template operator()<C>(topk, filled, cur_dis, cur_ids, jd, id);
                                }
                            }
                            finalize_heap.template operator()<C>(topk, filled, cur_dis, cur_ids);
                        }
                    }));
                }
                WaitAllSuccess(futs);
                auto res = GenResultDataSet(nq, k, ids, distances);
                MapSearchResultIdsToOutIds(res);
                return res;
            }

            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(nq);
            for (int i = 0; i < nq; ++i) {
                futs.emplace_back(search_pool_->push([&, index = i] {
                    knowhere::checkCancellation(op_context);

                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    auto cur_ids = ids + k * index;
                    auto cur_dis = distances + k * index;

                    BitsetViewIDSelector bw_idselector(working_bitset);
                    faiss::IDSelector* id_selector = (working_bitset.empty()) ? nullptr : &bw_idselector;

                    if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
                        auto cur_query = static_cast<const DataType*>(x) + dim * index;
                        std::unique_ptr<DataType[]> copied_query = nullptr;
                        if (is_cosine) {
                            copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                            cur_query = copied_query.get();
                        }

                        faiss::SearchParameters search_params;
                        search_params.sel = id_selector;

                        index_->search(1, cur_query, k, cur_dis, cur_ids, &search_params);
                    }
                    if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
                        auto cur_i_dis = reinterpret_cast<int32_t*>(cur_dis);

                        faiss::SearchParameters search_params;
                        search_params.sel = id_selector;

                        index_->search(1, static_cast<const uint8_t*>(x) + index * ((dim + 7) / 8), k, cur_i_dis,
                                       cur_ids, &search_params);

                        if (index_->metric_type == faiss::METRIC_Hamming) {
                            for (int64_t j = 0; j < k; j++) {
                                cur_dis[j] = static_cast<float>(cur_i_dis[j]);
                            }
                        }
                    }
                }));
            }
            // wait for the completion
            WaitAllSuccess(futs);
        } catch (const folly::FutureCancellation& e) {
            std::unique_ptr<int64_t[]> auto_delete_ids(ids);
            std::unique_ptr<float[]> auto_delete_dis(distances);
            LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            std::unique_ptr<int64_t[]> auto_delete_ids(ids);
            std::unique_ptr<float[]> auto_delete_dis(distances);
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
        auto res = GenResultDataSet(nq, k, ids, distances);
        MapSearchResultIdsToOutIds(res);
        return res;
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "range search on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }

        const FlatConfig& f_cfg = static_cast<const FlatConfig&>(*cfg);
        bool is_cosine = IsMetricType(f_cfg.metric_type.value(), knowhere::metric::COSINE);

        auto nq = dataset->GetRows();
        auto xq = dataset->GetTensor();
        auto dim = dataset->GetDim();

        float radius = f_cfg.radius.value();
        float range_filter = f_cfg.range_filter.value();
        bool is_ip = (index_->metric_type == faiss::METRIC_INNER_PRODUCT);

        RangeSearchResult range_search_result;

        BitsetView working_bitset = bitset;
        if (working_bitset.is_sorted_list()) {
            working_bitset.EnsureDense();
        }

        std::vector<std::vector<int64_t>> result_id_array(nq);
        std::vector<std::vector<float>> result_dist_array(nq);

        try {
            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(nq);
            for (int i = 0; i < nq; ++i) {
                futs.emplace_back(search_pool_->push([&, index = i] {
                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    faiss::RangeSearchResult res(1);

                    BitsetViewIDSelector bw_idselector(working_bitset);
                    faiss::IDSelector* id_selector = (working_bitset.empty()) ? nullptr : &bw_idselector;

                    if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
                        auto cur_query = static_cast<const DataType*>(xq) + dim * index;
                        std::unique_ptr<DataType[]> copied_query = nullptr;
                        if (is_cosine) {
                            copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                            cur_query = copied_query.get();
                        }

                        faiss::SearchParameters search_params;
                        search_params.sel = id_selector;

                        index_->range_search(1, cur_query, radius, &res, &search_params);
                    }
                    if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
                        faiss::SearchParameters search_params;
                        search_params.sel = id_selector;

                        index_->range_search(1, static_cast<const uint8_t*>(xq) + index * ((dim + 7) / 8), radius, &res,
                                             &search_params);
                    }
                    auto elem_cnt = res.lims[1];
                    result_dist_array[index].resize(elem_cnt);
                    result_id_array[index].resize(elem_cnt);
                    for (size_t j = 0; j < elem_cnt; j++) {
                        result_dist_array[index][j] = res.distances[j];
                        result_id_array[index][j] = res.labels[j];
                    }
                    if (f_cfg.range_filter.value() != defaultRangeFilter) {
                        FilterRangeSearchResultForOneNq(result_dist_array[index], result_id_array[index], is_ip, radius,
                                                        range_filter);
                    }
                }));
            }
            // wait for the completion
            WaitAllSuccess(futs);
            range_search_result =
                GetRangeSearchResult(result_dist_array, result_id_array, is_ip, nq, radius, range_filter);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        auto res = GenResultDataSet(nq, std::move(range_search_result));
        MapSearchResultIdsToOutIds(res);
        return res;
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        if (dataset == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "GetVectorByIds dataset is null");
        }
        auto dim = Dim();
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
            return GenResultDataSet(0, dim, nullptr);
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
            DataType* data = nullptr;
            try {
                data = new DataType[rows * dim];
                for (int64_t i = 0; i < rows; i++) {
                    index_->reconstruct(ids[i], data + i * dim);
                }
                return GenResultDataSet(rows, dim, data);
            } catch (const std::exception& e) {
                std::unique_ptr<DataType[]> auto_del(data);
                LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
                return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
            }
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
            uint8_t* data = nullptr;
            try {
                data = new uint8_t[rows * ((dim + 7) / 8)];
                for (int64_t i = 0; i < rows; i++) {
                    index_->reconstruct(ids[i], data + i * ((dim + 7) / 8));
                }
                return GenResultDataSet(rows, dim, data);
            } catch (const std::exception& e) {
                std::unique_ptr<uint8_t[]> auto_del(data);
                LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
                return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
            }
        }
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
            const FlatConfig& f_cfg = static_cast<const FlatConfig&>(config);
            if (knowhere::Version(version) <= Version::GetMinimalVersion()) {
                return !IsMetricType(f_cfg.metric_type.value(), metric::COSINE);
            } else {
                return true;
            }
        }

        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
            return true;
        }
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
            if (this->version_ <= Version::GetMinimalVersion()) {
                return !IsMetricType(metric_type, metric::COSINE);
            } else {
                return true;
            }
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
            return true;
        }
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
            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
                faiss::cppcontrib::knowhere::write_index(index_.get(), &writer);
            }
            if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
                faiss::cppcontrib::knowhere::write_index_binary(index_.get(), &writer);
            }
            std::shared_ptr<uint8_t[]> data(writer.data());
            binset.Append(Type(), data, writer.tellg());
            return Status::success;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>, milvus::OpContext* op_context) override {
        std::vector<std::string> names = {"IVF",        // compatible with knowhere-1.x
                                          "BinaryIVF",  // compatible with knowhere-1.x
                                          Type()};
        auto binary = binset.GetByNames(names);
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
            return Status::invalid_binary_set;
        }

        MemoryIOReader reader(binary->data.get(), binary->size);
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
            faiss::Index* index = faiss::cppcontrib::knowhere::read_index(&reader);
            index_.reset(static_cast<IndexType*>(index));
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
            faiss::cppcontrib::knowhere::IndexBinary* index = faiss::cppcontrib::knowhere::read_index_binary(&reader);
            index_.reset(static_cast<IndexType*>(index));
        }
        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg,
                        milvus::OpContext* op_context) override {
        auto flat_cfg = static_cast<const knowhere::BaseConfig&>(*cfg);

        int io_flags = 0;
        if (flat_cfg.enable_mmap.value()) {
            io_flags |= faiss::cppcontrib::knowhere::IO_FLAG_MMAP_IFC;
        }

        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
            faiss::Index* index = faiss::cppcontrib::knowhere::read_index(filename.data(), io_flags);
            index_.reset(static_cast<IndexType*>(index));
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
            faiss::cppcontrib::knowhere::IndexBinary* index =
                faiss::cppcontrib::knowhere::read_index_binary(filename.data(), io_flags);
            index_.reset(static_cast<IndexType*>(index));
        }
        return Status::success;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FlatConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    int64_t
    Dim() const override {
        return index_->d;
    }

    int64_t
    Size() const override {
        return index_->ntotal * index_->d * sizeof(DataType);
    }

    int64_t
    Count() const override {
        return index_->ntotal;
    }

    std::string
    Type() const override {
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexFlat>) {
            return knowhere::IndexEnum::INDEX_FAISS_IDMAP;
        }
        if constexpr (std::is_same_v<IndexType, faiss::cppcontrib::knowhere::IndexBinaryFlat>) {
            return knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP;
        }
    }

 private:
    std::unique_ptr<IndexType> index_;
    std::shared_ptr<ThreadPool> search_pool_;
};

KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(FLAT, FlatIndexNode,
                                              knowhere::feature::NO_TRAIN | knowhere::feature::KNN |
                                                  knowhere::feature::MMAP,
                                              faiss::cppcontrib::knowhere::IndexFlat);

KNOWHERE_MOCK_REGISTER_DENSE_INT_GLOBAL(FLAT, FlatIndexNode,
                                        knowhere::feature::NO_TRAIN | knowhere::feature::KNN | knowhere::feature::MMAP,
                                        faiss::cppcontrib::knowhere::IndexFlat);

KNOWHERE_SIMPLE_REGISTER_DENSE_BIN_GLOBAL(BINFLAT, FlatIndexNode,
                                          knowhere::feature::NO_TRAIN | knowhere::feature::KNN |
                                              knowhere::feature::MMAP,
                                          faiss::cppcontrib::knowhere::IndexBinaryFlat);
KNOWHERE_SIMPLE_REGISTER_DENSE_BIN_GLOBAL(BIN_FLAT, FlatIndexNode,
                                          knowhere::feature::NO_TRAIN | knowhere::feature::KNN |
                                              knowhere::feature::MMAP,
                                          faiss::cppcontrib::knowhere::IndexBinaryFlat);
}  // namespace knowhere
