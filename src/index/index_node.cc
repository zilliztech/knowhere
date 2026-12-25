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

#include "knowhere/index/index_node.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <queue>
#include <unordered_set>
#include <utility>

#include "faiss/cppcontrib/knowhere/IndexCosine.h"
#include "faiss/cppcontrib/knowhere/IndexFlat.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#include "io/memory_io.h"
#include "knowhere/comp/rw_lock.h"
#include "knowhere/context.h"
#include "knowhere/log.h"
#include "knowhere/range_util.h"
#include "knowhere/utils.h"

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
#include "knowhere/comp/task.h"
#include "knowhere/comp/time_recorder.h"
#include "knowhere/prometheus_client.h"
#endif

namespace knowhere {

// NOLINTBEGIN(google-default-arguments)
expected<DataSetPtr>
IndexNode::RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                       milvus::OpContext* op_context) const {
    const auto base_cfg = static_cast<const BaseConfig&>(*cfg);
    const float closer_bound = base_cfg.range_filter.value();
    const bool has_closer_bound = closer_bound != defaultRangeFilter;
    float further_bound = base_cfg.radius.value();

    const bool the_larger_the_closer = IsMetricType(base_cfg.metric_type.value(), metric::IP) ||
                                       IsMetricType(base_cfg.metric_type.value(), metric::COSINE) ||
                                       IsMetricType(base_cfg.metric_type.value(), metric::BM25);
    auto is_first_closer = [&the_larger_the_closer](const float dist_1, const float dist_2) {
        return the_larger_the_closer ? dist_1 > dist_2 : dist_1 < dist_2;
    };
    auto too_close = [&is_first_closer, &closer_bound](float dist) { return is_first_closer(dist, closer_bound); };
    auto same_or_too_far = [&is_first_closer, &further_bound](float dist) {
        return !is_first_closer(dist, further_bound);
    };

    /** The `range_search_k` is used to early terminate the iterator-search.
     * - `range_search_k < 0` means no early termination.
     * - `range_search_k == 0` will return empty results.
     * - Note that the number of results is not guaranteed to be exactly range_search_k, it may be more or less.
     * */
    const int32_t range_search_k = base_cfg.range_search_k.value();
    LOG_KNOWHERE_DEBUG_ << "range_search_k: " << range_search_k;
    if (range_search_k == 0) {
        auto nq = dataset->GetRows();
        std::vector<std::vector<int64_t>> result_id_array(nq);
        std::vector<std::vector<float>> result_dist_array(nq);
        auto range_search_result = GetRangeSearchResult(result_dist_array, result_id_array, the_larger_the_closer, nq,
                                                        further_bound, closer_bound);
        return GenResultDataSet(nq, std::move(range_search_result));
    }

    // The range_search function has utilized the search_pool to concurrently handle various queries.
    // To prevent potential deadlocks, the iterator for a single query no longer requires additional thread
    //   control over the next() call.
    auto its_or = AnnIterator(dataset, std::move(cfg), bitset, false);
    if (!its_or.has_value()) {
        return expected<DataSetPtr>::Err(its_or.error(),
                                         "RangeSearch failed due to AnnIterator failure: " + its_or.what());
    }

    const auto its = its_or.value();
    const auto nq = its.size();
    std::vector<std::vector<int64_t>> result_id_array(nq);
    std::vector<std::vector<float>> result_dist_array(nq);
    std::vector<Status> task_status(nq, Status::success);
    std::vector<std::string> task_msg(nq);

    const bool retain_iterator_order = base_cfg.retain_iterator_order.value();
    LOG_KNOWHERE_DEBUG_ << "retain_iterator_order: " << retain_iterator_order;

    /**
     * use ordered iterator (retain_iterator_order == true)
     * - terminate iterator if next distance exceeds `further_bound`.
     * - terminate iterator if get enough results. (`range_search_k`)
     * */
    auto task_with_ordered_iterator = [&](size_t idx) {
#if defined(NOT_COMPILE_FOR_SWIG)
        checkCancellation(op_context);
#endif
        auto it = its[idx];
        while (true) {
#if defined(NOT_COMPILE_FOR_SWIG)
            checkCancellation(op_context);
#endif
            auto has_next = it->HasNext();
            if (!has_next.has_value()) {
                task_status[idx] = has_next.error();
                task_msg[idx] = has_next.what();
                return;
            }
            if (!has_next.value()) {
                break;
            }
            auto next = it->Next();
            if (!next.has_value()) {
                task_status[idx] = next.error();
                task_msg[idx] = next.what();
                return;
            }
            auto [id, dist] = next.value();
            if (has_closer_bound && too_close(dist)) {
                continue;
            }
            if (same_or_too_far(dist)) {
                break;
            }
            result_id_array[idx].push_back(id);
            result_dist_array[idx].push_back(dist);

            if (range_search_k >= 0 && result_id_array[idx].size() >= static_cast<size_t>(range_search_k)) {
                break;
            }
        }
    };

    /**
     * use default unordered iterator (retain_iterator_order == false)
     * - terminate iterator if next distance [consecutively] exceeds `further_bound` several times.
     * - if get enough results (`range_search_k`), update a `tighter_further_bound`, to early terminate iterator.
     * */
    const auto range_search_level = base_cfg.range_search_level.value();  // from 0 to 0.5
    LOG_KNOWHERE_DEBUG_ << "range_search_level: " << range_search_level;
    auto task_with_unordered_iterator = [&](size_t idx) {
#if defined(NOT_COMPILE_FOR_SWIG)
        checkCancellation(op_context);
#endif
        // max-heap, use top (the current kth-furthest dist) as the further_bound if size == range_search_k
        std::priority_queue<float, std::vector<float>, decltype(is_first_closer)> early_stop_further_bounds(
            is_first_closer);
        auto it = its[idx];
        size_t num_next = 0;
        size_t num_consecutive_over_further_bound = 0;
        float tighter_further_bound = base_cfg.radius.value();
        auto same_or_too_far = [&is_first_closer, &tighter_further_bound](float dist) {
            return !is_first_closer(dist, tighter_further_bound);
        };
        while (true) {
#if defined(NOT_COMPILE_FOR_SWIG)
            checkCancellation(op_context);
#endif
            auto has_next = it->HasNext();
            if (!has_next.has_value()) {
                task_status[idx] = has_next.error();
                task_msg[idx] = has_next.what();
                return;
            }
            if (!has_next.value()) {
                break;
            }
            auto next = it->Next();
            if (!next.has_value()) {
                task_status[idx] = next.error();
                task_msg[idx] = next.what();
                return;
            }
            auto [id, dist] = next.value();
            num_next++;
            if (has_closer_bound && too_close(dist)) {
                continue;
            }
            if (same_or_too_far(dist)) {
                num_consecutive_over_further_bound++;
                if (num_consecutive_over_further_bound >
                    static_cast<size_t>(std::ceil(num_next * range_search_level))) {
                    break;
                }
                continue;
            }
            if (range_search_k > 0) {
                if (early_stop_further_bounds.size() < static_cast<size_t>(range_search_k)) {
                    early_stop_further_bounds.emplace(dist);
                } else {
                    early_stop_further_bounds.pop();
                    early_stop_further_bounds.emplace(dist);
                    tighter_further_bound = early_stop_further_bounds.top();
                }
            }
            num_consecutive_over_further_bound = 0;
            result_id_array[idx].push_back(id);
            result_dist_array[idx].push_back(dist);
        }
    };
#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    try {
        std::vector<folly::Future<folly::Unit>> futs;
        futs.reserve(nq);
        if (retain_iterator_order) {
            for (size_t i = 0; i < nq; i++) {
                futs.emplace_back(ThreadPool::GetGlobalSearchThreadPool()->push([&, idx = i]() {
                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    task_with_ordered_iterator(idx);
                }));
            }
        } else {
            for (size_t i = 0; i < nq; i++) {
                futs.emplace_back(ThreadPool::GetGlobalSearchThreadPool()->push([&, idx = i]() {
                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    task_with_unordered_iterator(idx);
                }));
            }
        }
        WaitAllSuccess(futs);
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<DataSetPtr>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "range search error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }
#else
    if (retain_iterator_order) {
        for (size_t i = 0; i < nq; i++) {
            task_with_ordered_iterator(i);
        }
    } else {
        for (size_t i = 0; i < nq; i++) {
            task_with_unordered_iterator(i);
        }
    }
#endif

    for (size_t i = 0; i < nq; i++) {
        if (task_status[i] != Status::success) {
            LOG_KNOWHERE_WARNING_ << "range search iterator error: " << task_msg[i];
            return expected<DataSetPtr>::Err(task_status[i], task_msg[i]);
        }
    }

    auto range_search_result = GetRangeSearchResult(result_dist_array, result_id_array, the_larger_the_closer, nq,
                                                    further_bound, closer_bound);
    return GenResultDataSet(nq, std::move(range_search_result));
}

expected<DataSetPtr>
IndexNode::SearchEmbList(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                         milvus::OpContext* op_context) const {
    if (!emb_list_strategy_) {
        LOG_KNOWHERE_ERROR_ << "EmbList strategy not initialized";
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "strategy not initialized");
    }

    const size_t* lims = dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    if (lims == nullptr) {
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "missing emb_list offset, could not search");
    }
    auto num_q_vecs = static_cast<size_t>(dataset->GetRows());
    EmbListOffset query_offset(lims, num_q_vecs, GetEmbListCount(dataset));

    auto result = emb_list_strategy_->Search(dataset, query_offset, this, std::move(cfg), bitset, op_context);
    if (result.has_value()) {
        // Compact list ids -> public list ids.
        MapEmbListResultIdsToOutIds(result.value());
    }
    return result;
}

expected<DataSetPtr>
IndexNode::SearchEmbListIfNeed(const DataSetPtr dataset, std::unique_ptr<Config> config, const BitsetView& bitset,
                               milvus::OpContext* op_context) const {
    auto cfg = static_cast<const knowhere::BaseConfig&>(*config);
    auto el_metric_type_or = get_el_metric_type(cfg.metric_type.value());
    auto metric_is_emb_list = el_metric_type_or.has_value();
    bool query_is_emb_list = dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET) != nullptr;
    if (metric_is_emb_list && !query_is_emb_list) {
        LOG_KNOWHERE_WARNING_ << "Not found emb_list offset in query dataset, but metric type is of emb_list";
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error,
                                         "Not found emb_list offset in query dataset, but metric type is of emb_list");
    }
    if (!metric_is_emb_list && query_is_emb_list) {
        LOG_KNOWHERE_WARNING_ << "Invalid emb_list metric type, but found emb_list offset in query dataset: "
                              << cfg.metric_type.value();
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error,
                                         "Invalid emb_list metric type, but found emb_list offset in query dataset.");
    }
    if (!metric_is_emb_list && !query_is_emb_list) {
        // if both metric and query dataset are not emb_list, use the default search method
        return Search(dataset, std::move(config), bitset, op_context);
    }

    return SearchEmbList(dataset, std::move(config), bitset, op_context);
}

expected<DataSetPtr>
IndexNode::RangeSearchEmbListIfNeed(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                                    milvus::OpContext* op_context) const {
    auto config = static_cast<const knowhere::BaseConfig&>(*cfg);
    auto el_metric_type_or = get_el_metric_type(config.metric_type.value());
    auto metric_is_emb_list = el_metric_type_or.has_value();
    if (metric_is_emb_list) {
        LOG_KNOWHERE_WARNING_ << "Range search is not supported for emb_list";
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "range search is not supported for emb_list");
    }
    return RangeSearch(dataset, std::move(cfg), bitset, op_context);
}

expected<std::vector<IndexNode::IteratorPtr>>
IndexNode::AnnIteratorEmbListIfNeed(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                                    bool use_knowhere_search_pool, milvus::OpContext* op_context) const {
    auto config = static_cast<const knowhere::BaseConfig&>(*cfg);
    auto el_metric_type_or = get_el_metric_type(config.metric_type.value());
    auto metric_is_emb_list = el_metric_type_or.has_value();
    if (metric_is_emb_list) {
        LOG_KNOWHERE_WARNING_ << "Ann iterator is not supported for emb_list";
        return expected<std::vector<IteratorPtr>>::Err(Status::emb_list_inner_error,
                                                       "ann iterator is not supported for emb_list");
    }
    return AnnIterator(dataset, std::move(cfg), bitset, use_knowhere_search_pool, op_context);
}
expected<DataSetPtr>
IndexNode::GetEmbListByIds(const DataSetPtr dataset, const std::string& metric_type,
                           milvus::OpContext* op_context) const {
    if (dataset == nullptr) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "GetEmbListByIds dataset is null");
    }
    if (emb_list_offset_ == nullptr) {
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error,
                                         "GetEmbListByIds requires emb_list_offset, but it is not available");
    }

    std::vector<int64_t> storage_ids;
    auto status = CompactOutToIn(dataset->GetIds(), dataset->GetRows(), storage_ids);
    if (status != Status::success) {
        return expected<DataSetPtr>::Err(status, "GetEmbListByIds failed to map ids");
    }
    storage_ids.erase(
        std::remove_if(storage_ids.begin(), storage_ids.end(),
                       [this](int64_t id) { return id < 0 || static_cast<size_t>(id) >= emb_list_offset_->num_el(); }),
        storage_ids.end());

    auto storage_dataset = GenIdsDataSet(storage_ids.size(), storage_ids.data());
    return GetEmbListByStorageIds(storage_dataset, metric_type, op_context);
}

expected<DataSetPtr>
IndexNode::GetEmbListByStorageIds(const DataSetPtr dataset, const std::string& metric_type,
                                  milvus::OpContext* op_context) const {
    if (emb_list_offset_ == nullptr) {
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error,
                                         "GetEmbListByStorageIds requires emb_list_offset, but it is not available");
    }
    auto sub_metric = get_sub_metric_type(metric_type);
    if (!sub_metric.has_value()) {
        return expected<DataSetPtr>::Err(Status::not_implemented,
                                         "GetEmbListByStorageIds: invalid metric type " + metric_type);
    }

    // Raw vectors come from strategy-owned storage or the base index.
    bool use_raw_index = (emb_list_raw_index_ != nullptr);
    if (!use_raw_index && !HasRawData(sub_metric.value())) {
        return expected<DataSetPtr>::Err(
            Status::not_implemented,
            "GetEmbListByStorageIds requires raw data support, but the index does not store raw vectors");
    }

    if (dataset == nullptr) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "GetEmbListByStorageIds dataset is null");
    }
    auto num_el_ids = dataset->GetRows();
    const auto* ids_to_retrieve = dataset->GetIds();
    if (num_el_ids != 0 && ids_to_retrieve == nullptr) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "GetEmbListByStorageIds ids are null");
    }
    for (int64_t i = 0; i < num_el_ids; ++i) {
        if (ids_to_retrieve[i] < 0 || static_cast<size_t>(ids_to_retrieve[i]) >= emb_list_offset_->num_el()) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "GetEmbListByStorageIds id is out of range");
        }
    }
    auto dim = use_raw_index ? emb_list_raw_index_->d : Dim();

    std::vector<size_t> out_offsets(num_el_ids + 1);
    out_offsets[0] = 0;
    for (int64_t i = 0; i < num_el_ids; i++) {
        auto el_id = ids_to_retrieve[i];
        out_offsets[i + 1] = out_offsets[i] + emb_list_offset_->get_el_len(el_id);
    }

    auto total_vecs = out_offsets[num_el_ids];

    if (total_vecs == 0) {
        // all emblist are empty list
        auto result = GenResultDataSet(num_el_ids, dim, nullptr);
        auto* offsets_ptr = new size_t[out_offsets.size()];
        std::memcpy(offsets_ptr, out_offsets.data(), out_offsets.size() * sizeof(size_t));
        result->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(offsets_ptr));
        result->Set(meta::EMB_LIST_COUNT, num_el_ids);
        return result;
    }

    const void* tensor = nullptr;

    if (use_raw_index) {
        // Strategy-owned raw storage is contiguous per compact list id.
        auto data = std::make_unique<float[]>(total_vecs * dim);
        float* ptr = data.get();
        for (int64_t i = 0; i < num_el_ids; i++) {
            auto start = static_cast<int64_t>(emb_list_offset_->offset[ids_to_retrieve[i]]);
            auto len = static_cast<int64_t>(out_offsets[i + 1] - out_offsets[i]);
            if (len > 0) {
                emb_list_raw_index_->reconstruct_n(start, len, ptr);
                ptr += len * dim;
            }
        }
        tensor = data.release();
    } else {
        // Base indexes retrieve by explicit base-vector storage ids.
        std::vector<int64_t> vec_ids;
        vec_ids.reserve(total_vecs);
        for (int64_t i = 0; i < num_el_ids; i++) {
            size_t start = emb_list_offset_->offset[ids_to_retrieve[i]];
            size_t len = out_offsets[i + 1] - out_offsets[i];
            for (size_t j = 0; j < len; j++) {
                vec_ids.push_back(static_cast<int64_t>(start + j));
            }
        }

        auto vec_dataset = GenIdsDataSet(vec_ids.size(), vec_ids.data());
        auto res = GetVectorByStorageIds(vec_dataset, op_context);
        if (!res.has_value()) {
            return res;
        }

        auto vec_result = res.value();
        tensor = vec_result->GetTensor();
        vec_result->SetIsOwner(false);
    }

    auto result = GenResultDataSet(num_el_ids, dim, tensor);
    auto* offsets_ptr = new size_t[out_offsets.size()];
    std::memcpy(offsets_ptr, out_offsets.data(), out_offsets.size() * sizeof(size_t));
    result->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(offsets_ptr));
    result->Set(meta::EMB_LIST_COUNT, num_el_ids);
    return result;
}

// NOLINTEND(google-default-arguments)

namespace {

// Validates incoming nullable IdMapData without mutating IdMap, returning the
// valid entry count or Status::invalid_args on malformed data.
expected<size_t>
TryValidateIncomingIdMap(const IdMapData& data, size_t base_out_count) {
    try {
        return IdMap::ValidateIncomingData(data, base_out_count);
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "invalid emb_list id map data: " << e.what();
        return expected<size_t>::Err(Status::invalid_args, e.what());
    }
}

Status
TryAddIdMapData(IdMap& id_map, const IdMapData& data) {
    try {
        id_map.AddFromData(data);
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "invalid emb_list id map data: " << e.what();
        return Status::invalid_args;
    }
    return Status::success;
}

Status
ValidateEmbListOffsets(const std::shared_ptr<EmbListOffset>& emb_list_offset, const size_t* lims,
                       size_t append_row_count, size_t append_el_count) {
    if (emb_list_offset == nullptr || emb_list_offset->offset.empty()) {
        LOG_KNOWHERE_WARNING_ << "emb_list offset is empty, should call BuildEmbList first";
        return Status::emb_list_inner_error;
    }
    if (lims == nullptr) {
        LOG_KNOWHERE_WARNING_ << "Could not find emb list offset from dataset, but metric type is emb_list";
        return Status::emb_list_inner_error;
    }
    if (append_el_count == 0) {
        LOG_KNOWHERE_WARNING_ << "emb list offsets and a positive list count are required";
        return Status::invalid_args;
    }
    const auto old_vector_count = emb_list_offset->offset.back();
    if (append_row_count > std::numeric_limits<size_t>::max() - old_vector_count) {
        LOG_KNOWHERE_WARNING_ << "emb list vector count overflow";
        return Status::invalid_args;
    }
    const auto new_vector_count = old_vector_count + append_row_count;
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
    return Status::success;
}

}  // namespace

Status
IndexNode::ValidateEmbListAppend(const DataSetPtr& dataset, const size_t* lims, size_t append_row_count,
                                 size_t append_el_count) const {
    RETURN_IF_ERROR(ValidateEmbListOffsets(emb_list_offset_, lims, append_row_count, append_el_count));
    const auto old_el_count = emb_list_offset_->num_el();
    const auto old_vector_count = emb_list_offset_->offset.back();

    const auto& id_map = GetIdMap();
    const auto has_id_map_data = dataset != nullptr && dataset->HasIdMapData();
    if (!has_id_map_data) {
        if (id_map.IsEnabled()) {
            LOG_KNOWHERE_WARNING_ << "mapped id map requires id map data for every build/add batch";
            return Status::invalid_args;
        }
    } else {
        if (id_map.IsEnabled()) {
            if (id_map.type() != IdMap::Type::GROWING) {
                LOG_KNOWHERE_WARNING_ << "emb_list append requires growing id map storage";
                return Status::invalid_args;
            }
            if (old_vector_count > 0 && !id_map.HasVectorMap()) {
                LOG_KNOWHERE_WARNING_ << "cannot append id map data to a plain index";
                return Status::invalid_args;
            }
            if (id_map.InCount() != old_el_count) {
                LOG_KNOWHERE_WARNING_ << "emb_list id map valid count (" << id_map.InCount()
                                      << ") does not match existing list count (" << old_el_count << ")";
                return Status::invalid_args;
            }
        } else if (old_vector_count > 0 || old_el_count > 0) {
            LOG_KNOWHERE_WARNING_ << "cannot append id map data to a plain index";
            return Status::invalid_args;
        }
        const auto base_out_count = id_map.IsEnabled() ? id_map.OutCount() : 0;
        auto valid_or = TryValidateIncomingIdMap(dataset->GetIdMapData(), base_out_count);
        if (!valid_or.has_value()) {
            return valid_or.error();
        }
        if (valid_or.value() != append_el_count) {
            LOG_KNOWHERE_WARNING_ << "emb_list id map valid count (" << valid_or.value()
                                  << ") does not match EMB_LIST_COUNT (" << append_el_count << ")";
            return Status::invalid_args;
        }
    }

    if (emb_list_strategy_ != nullptr && emb_list_strategy_->NeedsBaseIndexIDMap()) {
        const auto& ebl_ids = id_map.InToOutIds(IdMap::Domain::EMB_LIST);
        if (ebl_ids.size() != old_vector_count) {
            LOG_KNOWHERE_WARNING_ << "invalid emb_list external id map size: " << ebl_ids.size()
                                  << ", expected: " << old_vector_count;
            return Status::invalid_args;
        }
        if (append_row_count > 0 && id_map.type() != IdMap::Type::GROWING &&
            !(has_id_map_data && !id_map.IsEnabled() && old_vector_count == 0)) {
            LOG_KNOWHERE_WARNING_ << "emb_list append requires growing id map storage";
            return Status::invalid_args;
        }
    }
    return Status::success;
}

Status
IndexNode::AppendEmbListOffsetAndIdMap(const size_t* lims, size_t append_row_count, size_t append_el_count) {
    RETURN_IF_ERROR(ValidateEmbListOffsets(emb_list_offset_, lims, append_row_count, append_el_count));
    const auto old_el_count = emb_list_offset_->num_el();
    const auto old_vector_count = emb_list_offset_->offset.back();
    const auto new_vector_count = old_vector_count + append_row_count;

    auto& offsets = emb_list_offset_->offset;
    if (offsets.size() + append_el_count > offsets.capacity()) {
        offsets.reserve(offsets.size() + std::max(offsets.size(), append_el_count));
    }

    auto& id_map = GetIdMap();
    if (emb_list_strategy_ != nullptr && emb_list_strategy_->NeedsBaseIndexIDMap()) {
        const auto& ebl_ids = id_map.InToOutIds(IdMap::Domain::EMB_LIST);
        if (ebl_ids.size() != old_vector_count && ebl_ids.size() != new_vector_count) {
            LOG_KNOWHERE_WARNING_ << "invalid emb_list external id map size: " << ebl_ids.size()
                                  << ", expected: " << old_vector_count << " or " << new_vector_count;
            return Status::invalid_args;
        }
        if (append_row_count > 0 && ebl_ids.size() == old_vector_count) {
            try {
                // Extend the vector -> public-list map for this append batch.
                id_map.AppendEmbListIds(static_cast<int64_t>(old_el_count), lims,
                                        static_cast<int64_t>(append_el_count));
            } catch (const std::exception& e) {
                LOG_KNOWHERE_WARNING_ << "invalid emb_list external id map: " << e.what();
                return Status::invalid_args;
            }
        }
    }
    offsets.insert(offsets.end(), lims + 1, lims + append_el_count + 1);
    return Status::success;
}

Status
IndexNode::AddEmbListIfNeed(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) {
    if (cfg == nullptr) {
        return Status::invalid_args;
    }
    auto& config = static_cast<BaseConfig&>(*cfg);
    if (!config.metric_type.has_value() || !get_el_metric_type(config.metric_type.value()).has_value()) {
        if (emb_list_offset_ != nullptr) {
            return Status::invalid_args;
        }
        return Add(dataset, std::move(cfg), use_knowhere_build_pool);
    }
    if (dataset == nullptr) {
        LOG_KNOWHERE_WARNING_ << "Dataset is nullptr, but metric type is emb_list, need emb_list_offset from dataset";
        return Status::emb_list_inner_error;
    }
    if (dataset->GetRows() < 0) {
        return Status::invalid_args;
    }
    const size_t* lims = dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    if (lims == nullptr) {
        // All-null growing EmbList batch (rows == 0, no EMB_LIST_OFFSET, 0 valid
        // lists in IdMapData) advances nullable IdMap without touching vectors,
        // symmetric with all-null Build.
        if (dataset->GetRows() == 0 && dataset->HasIdMapData()) {
            auto& id_map = GetIdMap();
            const auto base_out_count = id_map.IsEnabled() ? id_map.OutCount() : 0;
            auto valid_or = TryValidateIncomingIdMap(dataset->GetIdMapData(), base_out_count);
            if (!valid_or.has_value()) {
                return valid_or.error();
            }
            if (valid_or.value() == 0) {
                if (id_map.IsEnabled() && id_map.type() != IdMap::Type::GROWING) {
                    return Status::invalid_args;
                }
                if (!id_map.IsEnabled() && Count() == 0) {
                    SetIdMapType(IdMap::Type::GROWING);
                }
                if (!id_map.IsEnabled() || (Count() > 0 && !id_map.HasVectorMap())) {
                    return Status::invalid_args;
                }
                return TryAddIdMapData(id_map, dataset->GetIdMapData());
            }
        }
        LOG_KNOWHERE_WARNING_ << "Could not find emb list offset from dataset, but metric type is emb_list";
        return Status::emb_list_inner_error;
    }
    return AddEmbList(dataset, std::move(cfg), lims, static_cast<size_t>(dataset->GetRows()), use_knowhere_build_pool);
}

Status
IndexNode::AddEmbListWithLock(FairRWLock& lock, const DataSetPtr& dataset, std::shared_ptr<Config> cfg,
                              const size_t* lims, size_t num_rows, bool use_knowhere_build_pool) {
    if (dataset == nullptr || cfg == nullptr || std::cmp_not_equal(dataset->GetRows(), num_rows)) {
        return Status::invalid_args;
    }
    if (num_rows > 0 && (dataset->GetDim() != Dim() || dataset->GetTensor() == nullptr)) {
        return Status::invalid_args;
    }

    auto& config = static_cast<BaseConfig&>(*cfg);
    if (!config.metric_type.has_value()) {
        return Status::emb_list_inner_error;
    }
    auto metric_info_or = ParseEmbListMetric(config);
    if (!metric_info_or.has_value()) {
        return metric_info_or.error();
    }
    const auto num_el = dataset->Get<int64_t>(meta::EMB_LIST_COUNT);
    if (num_el <= 0) {
        LOG_KNOWHERE_WARNING_ << "emb_list dataset must provide a positive EMB_LIST_COUNT";
        return Status::invalid_args;
    }
    const auto append_el_count = static_cast<size_t>(num_el);
    config.metric_type = metric_info_or.value().sub_metric_type;

    // Hold the node's EmbList write lock across validate -> Add -> metadata commit
    // so concurrent SearchEmbList() never observes vectors without matching offsets
    // or IdMap entries, and a failed Add() leaves both untouched for retry.
    FairWriteLockGuard guard(lock);
    RETURN_IF_ERROR(ValidateEmbListAppend(dataset, lims, num_rows, append_el_count));
    // Reserve offset capacity before backend Add() so AppendEmbListOffsetAndIdMap
    // cannot throw while appending offsets.
    auto& offsets = emb_list_offset_->offset;
    if (offsets.size() + append_el_count > offsets.capacity()) {
        offsets.reserve(offsets.size() + std::max(offsets.size(), append_el_count));
    }
    const auto old_vector_count = offsets.back();
    if (num_rows > 0) {
        RETURN_IF_ERROR(Add(dataset, std::move(cfg), use_knowhere_build_pool));
    }
    auto& id_map = GetIdMap();
    if (dataset->HasIdMapData()) {
        if (!id_map.IsEnabled() && old_vector_count == 0) {
            SetIdMapType(IdMap::Type::GROWING);
        }
        RETURN_IF_ERROR(TryAddIdMapData(id_map, dataset->GetIdMapData()));
    }
    return AppendEmbListOffsetAndIdMap(lims, num_rows, append_el_count);
}

Status
IndexNode::BuildEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
                        size_t num_el, bool use_knowhere_build_pool, milvus::OpContext* op_context) {
    auto& config = static_cast<BaseConfig&>(*cfg);

    auto metric_info_or = ParseEmbListMetric(config);
    if (!metric_info_or.has_value()) {
        return metric_info_or.error();
    }
    auto el_metric_type = metric_info_or.value().el_metric_type;
    auto sub_metric_type = metric_info_or.value().sub_metric_type;

    // For nullable EmbList builds, verify valid list count matches EMB_LIST_COUNT
    // before running expensive backend Build().
    if (dataset != nullptr && dataset->HasIdMapData()) {
        const auto& id_map = GetIdMap();
        const auto base_out_count = id_map.type() == IdMap::Type::GROWING ? id_map.OutCount() : 0;
        auto valid_or = TryValidateIncomingIdMap(dataset->GetIdMapData(), base_out_count);
        if (!valid_or.has_value()) {
            return valid_or.error();
        }
        if (valid_or.value() != num_el) {
            LOG_KNOWHERE_WARNING_ << "emb_list id map valid count (" << valid_or.value()
                                  << ") does not match EMB_LIST_COUNT (" << num_el << ")";
            return Status::invalid_args;
        }
    }

    EmbListOffset doc_offset(lims, num_rows, num_el);

    auto strategy_type = config.emb_list_strategy.value_or(meta::EMB_LIST_STRATEGY_TOKENANN);
    auto strategy_or = CreateEmbListStrategy(strategy_type, config);
    if (!strategy_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Failed to create emb_list strategy: " << strategy_type;
        return strategy_or.error();
    }
    auto strategy = std::move(strategy_or.value());

    auto build_data_or = strategy->PrepareDataForBuild(dataset, doc_offset, config);
    if (!build_data_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Failed to prepare data for build";
        return build_data_or.error();
    }

    config.metric_type = sub_metric_type;

    LOG_KNOWHERE_INFO_ << "Build EmbList-Index with strategy: " << strategy_type << ", metric type: " << el_metric_type
                       << ", sub metric type: " << sub_metric_type;
    if (build_data_or.value().has_value()) {
        RETURN_IF_ERROR(Build(build_data_or.value().value(), cfg, use_knowhere_build_pool, op_context));
    }

    std::shared_ptr<::faiss::IndexFlat> prepared_raw_index;
    if (strategy->NeedsRawVectorStorage()) {
        auto original_dim = dataset->GetDim();
        auto total_vectors = dataset->GetRows();
        const float* raw_data = static_cast<const float*>(dataset->GetTensor());

        faiss::MetricType faiss_metric = faiss::METRIC_INNER_PRODUCT;
        if (sub_metric_type == metric::L2) {
            faiss_metric = faiss::METRIC_L2;
        }

        auto raw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(original_dim, faiss_metric);
        raw_index->add(total_vectors, raw_data);
        prepared_raw_index = strategy->PrepareRawIndex(std::move(raw_index), sub_metric_type);

        LOG_KNOWHERE_INFO_ << "Created raw vector storage: " << total_vectors << " vectors, dim=" << original_dim;
    }

    RETURN_IF_ERROR(strategy->OnBuildComplete(dataset, doc_offset, config));

    // Publish EmbList metadata atomically only after Build() and OnBuildComplete()
    // succeed so a failed or rejected rebuild never clobbers an existing index.
    el_metric_type_ = std::move(el_metric_type);
    emb_list_raw_index_ = std::move(prepared_raw_index);
    emb_list_offset_ = strategy->GetEmbListOffset();
    emb_list_strategy_ = std::move(strategy);
    return Status::success;
}

IndexNode::EmbListMetaHeader
IndexNode::ParseEmbListMetaHeader(const uint8_t* data, int64_t size) {
    if (data == nullptr || std::cmp_less(size, sizeof(int64_t))) {
        throw std::invalid_argument("short EmbList header");
    }

    MemoryIOReader reader(const_cast<uint8_t*>(data), size);
    int64_t magic = 0;
    readBinaryPOD(reader, magic);
    if (magic == kEmbListMetaMagic) {
        size_t type_len = 0;
        if (reader.remaining() < sizeof(type_len)) {
            throw std::invalid_argument("missing EmbList strategy length");
        }
        readBinaryPOD(reader, type_len);
        if (type_len > reader.remaining()) {
            throw std::invalid_argument("truncated EmbList strategy name");
        }

        std::string strategy_type(reinterpret_cast<const char*>(data + reader.tellg()), type_len);
        reader.advance(type_len);
        return {.strategy_type = std::move(strategy_type),
                .strategy_blob = data + reader.tellg(),
                .strategy_blob_size = static_cast<int64_t>(reader.remaining())};
    }
    return {.strategy_type = meta::EMB_LIST_STRATEGY_TOKENANN, .strategy_blob = data, .strategy_blob_size = size};
}

Status
IndexNode::SerializeEmbListMeta(std::shared_ptr<uint8_t[]>& data, int64_t& size) const {
    if (!emb_list_strategy_) {
        return Status::emb_list_inner_error;
    }

    if (version_.VersionNumber() < kEmbListMetaV2MinVersion) {
        if (emb_list_strategy_->Type() != meta::EMB_LIST_STRATEGY_TOKENANN) {
            LOG_KNOWHERE_WARNING_ << "Legacy emb_list meta only supports TokenANN, got: " << emb_list_strategy_->Type()
                                  << ", index version: " << version_.VersionNumber();
            return Status::not_implemented;
        }

        auto emb_list_offset = emb_list_strategy_->GetEmbListOffset();
        if (!emb_list_offset) {
            return Status::emb_list_inner_error;
        }

        size = static_cast<int64_t>(EmbListOffsetByteSize(emb_list_offset));
        data = std::shared_ptr<uint8_t[]>(new uint8_t[size]);
        SerializeEmbListOffsetToBytes(emb_list_offset, data.get());
        return Status::success;
    }

    try {
        std::shared_ptr<uint8_t[]> strategy_data;
        int64_t strategy_size = 0;
        RETURN_IF_ERROR(emb_list_strategy_->Serialize(strategy_data, strategy_size));

        auto strategy_type = emb_list_strategy_->Type();
        size_t type_len = strategy_type.size();

        MemoryIOWriter writer;
        int64_t magic = kEmbListMetaMagic;
        writeBinaryPOD(writer, magic);
        writeBinaryPOD(writer, type_len);
        writer(strategy_type.data(), type_len, 1);
        writer(strategy_data.get(), strategy_size, 1);

        data = std::shared_ptr<uint8_t[]>(writer.data());
        size = writer.tellg();
        return Status::success;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "serialize emb_list meta error: " << e.what();
        return Status::emb_list_inner_error;
    }
}

Status
IndexNode::SerializeEmbList(BinarySet& binset) const {
    LOG_KNOWHERE_INFO_ << "Serialize emb_list with strategy: " << emb_list_strategy_->Type()
                       << ", index version: " << version_.VersionNumber();
    try {
        std::shared_ptr<uint8_t[]> meta_data;
        int64_t meta_size = 0;
        RETURN_IF_ERROR(SerializeEmbListMeta(meta_data, meta_size));
        binset.Append(meta::EMB_LIST_META, meta_data, meta_size);

        if (emb_list_raw_index_) {
            MemoryIOWriter writer;
            faiss::cppcontrib::knowhere::write_index(emb_list_raw_index_.get(), &writer);
            std::shared_ptr<uint8_t[]> raw_bin(writer.data());
            binset.Append(meta::EMB_LIST_RAW_INDEX, raw_bin, writer.tellg());
        }
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "serialize emb_list error: " << e.what();
        return Status::emb_list_inner_error;
    }

    return Serialize(binset);
}

Status
IndexNode::DeserializeEmbListFromBinarySet(const BinarySet& binset, std::shared_ptr<Config> config,
                                           milvus::OpContext* op_context) {
    auto& cfg = static_cast<knowhere::BaseConfig&>(*config);

    auto metric_info_or = ParseEmbListMetric(cfg);
    if (!metric_info_or.has_value()) {
        return metric_info_or.error();
    }
    el_metric_type_ = metric_info_or.value().el_metric_type;

    cfg.metric_type = metric_info_or.value().sub_metric_type;
    RETURN_IF_ERROR(Deserialize(binset, config, op_context));

    try {
        auto meta_bin = binset.GetByName(meta::EMB_LIST_META);
        if (!meta_bin) {
            LOG_KNOWHERE_WARNING_ << "EMB_LIST_META not found in binary set";
            return Status::emb_list_inner_error;
        }

        auto [strategy_type, strategy_blob, strategy_blob_size] =
            ParseEmbListMetaHeader(meta_bin->data.get(), meta_bin->size);

        auto strategy_or = CreateEmbListStrategy(strategy_type, cfg);
        if (!strategy_or.has_value()) {
            LOG_KNOWHERE_WARNING_ << "Failed to create emb_list strategy: " << strategy_type;
            return strategy_or.error();
        }
        auto strategy = std::move(strategy_or.value());

        LOG_KNOWHERE_INFO_ << "Deserialize emb_list with strategy: " << strategy_type;
        RETURN_IF_ERROR(strategy->Deserialize(strategy_blob, strategy_blob_size, cfg));

        auto raw_index_bin = binset.GetByName(meta::EMB_LIST_RAW_INDEX);
        if (raw_index_bin) {
            MemoryIOReader reader(raw_index_bin->data.get(), raw_index_bin->size);
            auto* index = faiss::cppcontrib::knowhere::read_index(&reader);
            auto* flat_index = dynamic_cast<::faiss::IndexFlat*>(index);
            if (flat_index == nullptr) {
                delete index;
                LOG_KNOWHERE_WARNING_ << "EMB_LIST_RAW_INDEX is not an IndexFlat";
                return Status::emb_list_inner_error;
            }
            emb_list_raw_index_ = strategy->PrepareRawIndex(std::unique_ptr<faiss::IndexFlat>(flat_index),
                                                            metric_info_or.value().sub_metric_type);
            LOG_KNOWHERE_INFO_ << "Loaded raw vector index: " << emb_list_raw_index_->ntotal << " vectors";
        } else if (strategy->NeedsRawVectorStorage()) {
            LOG_KNOWHERE_WARNING_ << "Strategy requires raw vector storage but EMB_LIST_RAW_INDEX not found";
            return Status::emb_list_inner_error;
        }

        emb_list_offset_ = strategy->GetEmbListOffset();
        emb_list_strategy_ = std::move(strategy);
        return Status::success;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "deserialize emb_list error: " << e.what();
        return Status::emb_list_inner_error;
    }

    return Status::success;
}

Status
IndexNode::DeserializeEmbListFromFile(const std::string& filename, std::shared_ptr<Config> config,
                                      milvus::OpContext* op_context) {
    auto& cfg = static_cast<knowhere::BaseConfig&>(*config);

    auto metric_info_or = ParseEmbListMetric(cfg);
    if (!metric_info_or.has_value()) {
        return metric_info_or.error();
    }
    el_metric_type_ = metric_info_or.value().el_metric_type;

    cfg.metric_type = metric_info_or.value().sub_metric_type;
    RETURN_IF_ERROR(DeserializeFromFile(filename, config, op_context));

    if (!cfg.emb_list_meta_file_path.has_value() || cfg.emb_list_meta_file_path.value().empty()) {
        LOG_KNOWHERE_WARNING_ << "emb_list_meta_file is empty, but metric type is emb_list";
        return Status::emb_list_inner_error;
    }
    auto emb_list_meta_file_path = cfg.emb_list_meta_file_path.value();

    std::shared_ptr<uint8_t[]> file_data;
    int64_t file_size = 0;
    {
        std::ifstream in(emb_list_meta_file_path, std::ios::binary | std::ios::ate);
        if (!in) {
            LOG_KNOWHERE_WARNING_ << "Failed to open emb_list meta file: " << emb_list_meta_file_path;
            return Status::emb_list_inner_error;
        }
        file_size = static_cast<int64_t>(in.tellg());
        if (file_size < 0) {
            return Status::emb_list_inner_error;
        }
        in.seekg(0);
        file_data = std::shared_ptr<uint8_t[]>(new uint8_t[file_size]);
        in.read(reinterpret_cast<char*>(file_data.get()), file_size);
        if (!in) {
            LOG_KNOWHERE_WARNING_ << "Failed to read emb_list meta file: " << emb_list_meta_file_path;
            return Status::emb_list_inner_error;
        }
    }

    if (file_size < sizeof(int32_t)) {
        LOG_KNOWHERE_WARNING_ << "emb_list meta file too small: " << file_size;
        return Status::emb_list_inner_error;
    }

    try {
        auto [strategy_type, strategy_blob, strategy_blob_size] = ParseEmbListMetaHeader(file_data.get(), file_size);
        auto strategy_or = CreateEmbListStrategy(strategy_type, cfg);
        if (!strategy_or.has_value()) {
            LOG_KNOWHERE_WARNING_ << "Failed to create emb_list strategy: " << strategy_type;
            return strategy_or.error();
        }
        auto strategy = std::move(strategy_or.value());

        LOG_KNOWHERE_INFO_ << "Deserialize emb_list from file with strategy: " << strategy_type;
        RETURN_IF_ERROR(strategy->Deserialize(strategy_blob, strategy_blob_size, cfg));

        if (strategy->NeedsRawVectorStorage()) {
            if (!cfg.emb_list_raw_index_file_path.has_value() || cfg.emb_list_raw_index_file_path.value().empty()) {
                LOG_KNOWHERE_WARNING_ << "Strategy requires raw vector storage but "
                                      << "emb_list_raw_index_file_path is empty";
                return Status::emb_list_inner_error;
            }

            int io_flags = 0;
            if (cfg.enable_mmap.value()) {
                io_flags |= faiss::cppcontrib::knowhere::IO_FLAG_MMAP_IFC;
            }

            auto raw_index_file = cfg.emb_list_raw_index_file_path.value();
            auto* index = faiss::cppcontrib::knowhere::read_index(raw_index_file.data(), io_flags);
            auto* flat_index = dynamic_cast<::faiss::IndexFlat*>(index);
            if (flat_index == nullptr) {
                delete index;
                LOG_KNOWHERE_WARNING_ << "EMB_LIST_RAW_INDEX file is not an IndexFlat";
                return Status::emb_list_inner_error;
            }
            emb_list_raw_index_ = strategy->PrepareRawIndex(std::unique_ptr<faiss::IndexFlat>(flat_index),
                                                            metric_info_or.value().sub_metric_type);
            LOG_KNOWHERE_INFO_ << "Loaded raw vector index from file: " << emb_list_raw_index_->ntotal
                               << " vectors, mmap=" << cfg.enable_mmap.value();
        }

        emb_list_offset_ = strategy->GetEmbListOffset();
        emb_list_strategy_ = std::move(strategy);
        return Status::success;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "deserialize emb_list from file error: " << e.what();
        return Status::emb_list_inner_error;
    }

    return Status::success;
}

expected<DataSetPtr>
IndexNode::CalcDistByRawIndex(const DataSetPtr dataset, const int64_t* labels, size_t labels_len, bool is_cosine,
                              std::shared_ptr<ThreadPool> pool, milvus::OpContext* op_context) const {
    if (!emb_list_raw_index_) {
        return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "emb_list_raw_index not initialized");
    }

    auto num_queries = dataset->GetRows();
    auto dim = dataset->GetDim();
    auto query_data = dataset->GetTensor();
    auto distances = std::make_unique<float[]>(num_queries * labels_len);
    const bool normalize_query = is_cosine && !faiss::cppcontrib::knowhere::is_cosine_index(emb_list_raw_index_.get());

    try {
        std::vector<folly::Future<folly::Unit>> futs;
        futs.reserve(num_queries);
        for (int64_t i = 0; i < num_queries; ++i) {
            futs.emplace_back(pool->push([&, idx = i]() {
                knowhere::checkCancellation(op_context);
                std::unique_ptr<faiss::DistanceComputer> dist_computer(emb_list_raw_index_->get_distance_computer());

                const float* cur_query = static_cast<const float*>(query_data) + idx * dim;
                std::unique_ptr<float[]> copied_query = nullptr;
                if (normalize_query) {
                    copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                    cur_query = copied_query.get();
                }

                dist_computer->set_query(cur_query);
                auto cur_distances = distances.get() + idx * labels_len;
                for (size_t j = 0; j < labels_len; ++j) {
                    cur_distances[j] = (*dist_computer)(labels[j]);
                }
            }));
        }
        WaitAllSuccess(futs);
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<DataSetPtr>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "CalcDistByRawIndex error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }

    return GenResultDataSet(num_queries, labels_len, std::unique_ptr<int64_t[]>{}, std::move(distances));
}

}  // namespace knowhere
