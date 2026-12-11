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

#include "knowhere/comp/brute_force.h"

#include <faiss/cppcontrib/knowhere/utils/binary_distances.h>
#include <faiss/utils/Heap.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <utility>
#include <vector>

#include "common/metric.h"
#include "faiss/MetricType.h"
#include "faiss/cppcontrib/knowhere/utils/distances.h"
#include "faiss/cppcontrib/knowhere/utils/distances_typed.h"
#include "index/minhash/minhash_util.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/comp/task.h"
#include "knowhere/config.h"
#include "knowhere/context.h"
#include "knowhere/emb_list_utils.h"
#include "knowhere/expected.h"
#include "knowhere/heap.h"
#include "knowhere/index/index_node.h"
#include "knowhere/log.h"
#include "knowhere/range_util.h"
#include "knowhere/sparse_utils.h"
#include "knowhere/utils.h"
#include "simd/hook.h"

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
#include "common/Tracer.h"
#include "knowhere/tracer.h"
#endif

namespace knowhere {

/* knowhere wrapper API to call faiss brute force search for all metric types */
/* If the ids of base_dataset does not start from 0, the BF functions will filter based on the real ids and return the
 * real ids.*/

class BruteForceConfig : public BaseConfig {};

namespace {

template <typename T>
expected<sparse::DocValueComputer<T>>
GetDocValueComputer(const BruteForceConfig& cfg) {
    if (IsMetricType(cfg.metric_type.value(), metric::IP)) {
        return sparse::GetDocValueOriginalComputer<T>();
    } else if (IsMetricType(cfg.metric_type.value(), metric::BM25)) {
        if (!cfg.bm25_k1.has_value() || !cfg.bm25_b.has_value() || !cfg.bm25_avgdl.has_value()) {
            return expected<sparse::DocValueComputer<T>>::Err(
                Status::invalid_args, "bm25_k1, bm25_b, bm25_avgdl must be set when searching for bm25 metric");
        }
        auto k1 = cfg.bm25_k1.value();
        auto b = cfg.bm25_b.value();
        auto avgdl = cfg.bm25_avgdl.value();
        avgdl = std::max(avgdl, 1.0f);
        return sparse::GetDocValueBM25Computer<T>(k1, b, avgdl);
    } else {
        return expected<sparse::DocValueComputer<T>>::Err(Status::invalid_metric_type,
                                                          "metric type not supported for sparse vector");
    }
}

// Compute inverse L2 norms (1/||x||) for each vector in the dataset.
template <typename DataType>
std::unique_ptr<float[]>
GetInverseVecNorms(const DataSetPtr& base) {
    using NormComputer = float (*)(const DataType*, size_t);
    NormComputer norm_computer;
    if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
        norm_computer = faiss::cppcontrib::knowhere::fvec_norm_L2sqr;
    } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
        norm_computer = faiss::cppcontrib::knowhere::fp16_vec_norm_L2sqr;
    } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
        norm_computer = faiss::cppcontrib::knowhere::bf16_vec_norm_L2sqr;
    } else {
        return nullptr;
    }

    auto compute_inv_norm = [&norm_computer](const DataType* vec, size_t dim) -> float {
        float l2sqr = norm_computer(vec, dim);
        return (l2sqr == 0.0f) ? 1.0f : 1.0f / std::sqrt(l2sqr);
    };

    bool is_chunk = base->GetIsChunk();
    if (is_chunk) {
        auto dim = base->GetDim();
        auto num_chunk_dataset = base->GetNumChunk();
        auto chunk_lims = base->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
        auto nb = base->GetRows();
        auto inv_norms = std::make_unique<float[]>(nb);
        auto base_tensor = static_cast<const DataType* const*>(base->GetTensor());

        // use search thread pool to compute inverse norms
        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        std::vector<folly::Future<folly::Unit>> futs;
        futs.reserve(num_chunk_dataset);
        for (auto i = 0; i < num_chunk_dataset; i++) {
            futs.emplace_back(pool->push([&, chunk_idx = i] {
                const size_t num_vectors = chunk_lims[chunk_idx + 1] - chunk_lims[chunk_idx];
                auto xb = base_tensor[chunk_idx];

                for (size_t j = 0; j < num_vectors; j++) {
                    inv_norms[chunk_lims[chunk_idx] + j] = compute_inv_norm(xb + j * dim, dim);
                }
            }));
        }
        WaitAllSuccess(futs);
        return inv_norms;
    } else {
        auto xb = static_cast<const DataType*>(base->GetTensor());
        auto nb = base->GetRows();
        auto dim = base->GetDim();
        auto inv_norms = std::make_unique<float[]>(nb);

        // use search thread pool to compute inverse norms
        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        std::vector<folly::Future<folly::Unit>> futs;
        constexpr int64_t chunk_size = 8192;
        auto chunk_num = (nb + chunk_size - 1) / chunk_size;
        futs.reserve(chunk_num);

        for (int64_t i = 0; i < nb; i += chunk_size) {
            int64_t last = std::min(i + chunk_size, nb);
            futs.emplace_back(pool->push([&, beg_id = i, end_id = last] {
                for (int64_t j = beg_id; j < end_id; j++) {
                    inv_norms[j] = compute_inv_norm(xb + j * dim, dim);
                }
            }));
        }
        WaitAllSuccess(futs);
        return inv_norms;
    }
}

template <typename DataType>
float
ComputeSingleInvNorm(const DataType* vec, size_t dim) {
    if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
        const float l2sqr = faiss::cppcontrib::knowhere::fvec_norm_L2sqr(vec, dim);
        return (l2sqr == 0.0f) ? 1.0f : 1.0f / std::sqrt(l2sqr);
    } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
        const float l2sqr = faiss::cppcontrib::knowhere::fp16_vec_norm_L2sqr(vec, dim);
        return (l2sqr == 0.0f) ? 1.0f : 1.0f / std::sqrt(l2sqr);
    } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
        const float l2sqr = faiss::cppcontrib::knowhere::bf16_vec_norm_L2sqr(vec, dim);
        return (l2sqr == 0.0f) ? 1.0f : 1.0f / std::sqrt(l2sqr);
    } else if constexpr (std::is_same_v<DataType, knowhere::int8>) {
        const float norm =
            std::sqrt(faiss::cppcontrib::knowhere::int8_vec_norm_L2sqr(reinterpret_cast<const int8_t*>(vec), dim));
        return 1.0f / std::max(norm, FLT_MIN);
    } else {
        return 1.0f;
    }
}

inline bool
CanEnumerateSortedBruteForceMetric(faiss::MetricType faiss_metric_type) {
    return faiss_metric_type == faiss::METRIC_L2 || faiss_metric_type == faiss::METRIC_INNER_PRODUCT ||
           faiss_metric_type == faiss::METRIC_Jaccard || faiss_metric_type == faiss::METRIC_Hamming;
}

template <typename HeapC>
struct SortedBruteForceTopK {
    size_t k;
    size_t filled = 0;
    float* vals;
    int64_t* ids;

    SortedBruteForceTopK(size_t topk, float* out_dis, int64_t* out_ids) : k(topk), vals(out_dis), ids(out_ids) {
    }

    inline void
    Add(float dis, int64_t id) {
        if (k == 0) {
            return;
        }
        if (filled < k) {
            faiss::heap_push<HeapC>(++filled, vals, ids, dis, id);
        } else if (HeapC::cmp(vals[0], dis)) {
            faiss::heap_replace_top<HeapC>(k, vals, ids, dis, id);
        }
    }

    inline void
    Finalize(float empty_dis_pad) {
        if (filled > 0) {
            faiss::heap_reorder<HeapC>(filled, vals, ids);
        }
        for (size_t j = filled; j < k; ++j) {
            ids[j] = -1;
            vals[j] = empty_dis_pad;
        }
    }
};

// Enumerates `valid_public_ids[0..valid_count)` within a contiguous chunk `[chunk_public_begin, ...)`
// and pushes computed distances directly into `heap` without scanning filtered rows.
template <typename DataType, typename HeapC>
Status
AccumulateSortedValidIdsForChunk(const void* xq, size_t query_idx, const DataType* xb_normed_q, float q_inv_norm,
                                 const void* xb, const float* valid_inv_norms, size_t dim,
                                 faiss::MetricType faiss_metric_type, bool is_cosine, const int32_t* valid_public_ids,
                                 size_t valid_count, size_t chunk_public_begin, SortedBruteForceTopK<HeapC>& heap) {
    if (valid_count == 0) {
        return Status::success;
    }
    switch (faiss_metric_type) {
        case faiss::METRIC_L2: {
            if constexpr (std::is_same_v<DataType, knowhere::fp32> || KnowhereLowPrecisionTypeCheck<DataType>::value) {
                const auto* cur_q = static_cast<const DataType*>(xq) + dim * query_idx;
                const auto* base = static_cast<const DataType*>(xb);
                size_t i = 0;
                for (; i + 4 <= valid_count; i += 4) {
                    const size_t l0 = static_cast<size_t>(valid_public_ids[i + 0]) - chunk_public_begin;
                    const size_t l1 = static_cast<size_t>(valid_public_ids[i + 1]) - chunk_public_begin;
                    const size_t l2 = static_cast<size_t>(valid_public_ids[i + 2]) - chunk_public_begin;
                    const size_t l3 = static_cast<size_t>(valid_public_ids[i + 3]) - chunk_public_begin;
                    float d0, d1, d2, d3;
                    if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                        faiss::cppcontrib::knowhere::fvec_L2sqr_batch_4(cur_q, base + l0 * dim, base + l1 * dim,
                                                                        base + l2 * dim, base + l3 * dim, dim, d0, d1,
                                                                        d2, d3);
                    } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
                        faiss::cppcontrib::knowhere::fp16_vec_L2sqr_batch_4(cur_q, base + l0 * dim, base + l1 * dim,
                                                                            base + l2 * dim, base + l3 * dim, dim, d0,
                                                                            d1, d2, d3);
                    } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
                        faiss::cppcontrib::knowhere::bf16_vec_L2sqr_batch_4(cur_q, base + l0 * dim, base + l1 * dim,
                                                                            base + l2 * dim, base + l3 * dim, dim, d0,
                                                                            d1, d2, d3);
                    } else if constexpr (std::is_same_v<DataType, knowhere::int8>) {
                        const auto* q8 = reinterpret_cast<const int8_t*>(cur_q);
                        const auto* b8 = reinterpret_cast<const int8_t*>(base);
                        faiss::cppcontrib::knowhere::int8_vec_L2sqr_batch_4(
                            q8, b8 + l0 * dim, b8 + l1 * dim, b8 + l2 * dim, b8 + l3 * dim, dim, d0, d1, d2, d3);
                    }
                    heap.Add(d0, valid_public_ids[i + 0]);
                    heap.Add(d1, valid_public_ids[i + 1]);
                    heap.Add(d2, valid_public_ids[i + 2]);
                    heap.Add(d3, valid_public_ids[i + 3]);
                }
                for (; i < valid_count; ++i) {
                    const size_t loc = static_cast<size_t>(valid_public_ids[i]) - chunk_public_begin;
                    float d = 0.0f;
                    if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                        d = faiss::cppcontrib::knowhere::fvec_L2sqr(cur_q, base + loc * dim, dim);
                    } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
                        d = faiss::cppcontrib::knowhere::fp16_vec_L2sqr(cur_q, base + loc * dim, dim);
                    } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
                        d = faiss::cppcontrib::knowhere::bf16_vec_L2sqr(cur_q, base + loc * dim, dim);
                    } else if constexpr (std::is_same_v<DataType, knowhere::int8>) {
                        d = faiss::cppcontrib::knowhere::int8_vec_L2sqr(
                            reinterpret_cast<const int8_t*>(cur_q), reinterpret_cast<const int8_t*>(base + loc * dim),
                            dim);
                    }
                    heap.Add(d, valid_public_ids[i]);
                }
            } else {
                LOG_KNOWHERE_ERROR_ << "Metric L2 not supported for current vector type";
                return Status::faiss_inner_error;
            }
            break;
        }
        case faiss::METRIC_INNER_PRODUCT: {
            if constexpr (std::is_same_v<DataType, knowhere::fp32> || KnowhereLowPrecisionTypeCheck<DataType>::value) {
                const auto* cur_q = (is_cosine && xb_normed_q != nullptr)
                                        ? xb_normed_q
                                        : (static_cast<const DataType*>(xq) + dim * query_idx);
                const auto* base = static_cast<const DataType*>(xb);
                size_t i = 0;
                for (; i + 4 <= valid_count; i += 4) {
                    const size_t l0 = static_cast<size_t>(valid_public_ids[i + 0]) - chunk_public_begin;
                    const size_t l1 = static_cast<size_t>(valid_public_ids[i + 1]) - chunk_public_begin;
                    const size_t l2 = static_cast<size_t>(valid_public_ids[i + 2]) - chunk_public_begin;
                    const size_t l3 = static_cast<size_t>(valid_public_ids[i + 3]) - chunk_public_begin;
                    float d0, d1, d2, d3;
                    if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                        faiss::cppcontrib::knowhere::fvec_inner_product_batch_4(cur_q, base + l0 * dim, base + l1 * dim,
                                                                                base + l2 * dim, base + l3 * dim, dim,
                                                                                d0, d1, d2, d3);
                    } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
                        faiss::cppcontrib::knowhere::fp16_vec_inner_product_batch_4(
                            cur_q, base + l0 * dim, base + l1 * dim, base + l2 * dim, base + l3 * dim, dim, d0, d1, d2,
                            d3);
                    } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
                        faiss::cppcontrib::knowhere::bf16_vec_inner_product_batch_4(
                            cur_q, base + l0 * dim, base + l1 * dim, base + l2 * dim, base + l3 * dim, dim, d0, d1, d2,
                            d3);
                    } else if constexpr (std::is_same_v<DataType, knowhere::int8>) {
                        const auto* q8 = reinterpret_cast<const int8_t*>(cur_q);
                        const auto* b8 = reinterpret_cast<const int8_t*>(base);
                        faiss::cppcontrib::knowhere::int8_vec_inner_product_batch_4(
                            q8, b8 + l0 * dim, b8 + l1 * dim, b8 + l2 * dim, b8 + l3 * dim, dim, d0, d1, d2, d3);
                    }
                    if (is_cosine) {
                        if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                            d0 *= valid_inv_norms[i + 0];
                            d1 *= valid_inv_norms[i + 1];
                            d2 *= valid_inv_norms[i + 2];
                            d3 *= valid_inv_norms[i + 3];
                        } else {
                            d0 *= (q_inv_norm * valid_inv_norms[i + 0]);
                            d1 *= (q_inv_norm * valid_inv_norms[i + 1]);
                            d2 *= (q_inv_norm * valid_inv_norms[i + 2]);
                            d3 *= (q_inv_norm * valid_inv_norms[i + 3]);
                        }
                    }
                    heap.Add(d0, valid_public_ids[i + 0]);
                    heap.Add(d1, valid_public_ids[i + 1]);
                    heap.Add(d2, valid_public_ids[i + 2]);
                    heap.Add(d3, valid_public_ids[i + 3]);
                }
                for (; i < valid_count; ++i) {
                    const size_t loc = static_cast<size_t>(valid_public_ids[i]) - chunk_public_begin;
                    float d = 0.0f;
                    if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                        d = faiss::cppcontrib::knowhere::fvec_inner_product(cur_q, base + loc * dim, dim);
                        if (is_cosine) {
                            d *= valid_inv_norms[i];
                        }
                    } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
                        d = faiss::cppcontrib::knowhere::fp16_vec_inner_product(cur_q, base + loc * dim, dim);
                        if (is_cosine) {
                            d *= (q_inv_norm * valid_inv_norms[i]);
                        }
                    } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
                        d = faiss::cppcontrib::knowhere::bf16_vec_inner_product(cur_q, base + loc * dim, dim);
                        if (is_cosine) {
                            d *= (q_inv_norm * valid_inv_norms[i]);
                        }
                    } else if constexpr (std::is_same_v<DataType, knowhere::int8>) {
                        d = faiss::cppcontrib::knowhere::int8_vec_inner_product(
                            reinterpret_cast<const int8_t*>(cur_q), reinterpret_cast<const int8_t*>(base + loc * dim),
                            dim);
                        if (is_cosine) {
                            d *= (q_inv_norm * valid_inv_norms[i]);
                        }
                    }
                    heap.Add(d, valid_public_ids[i]);
                }
            } else {
                LOG_KNOWHERE_ERROR_ << (is_cosine ? "Metric COSINE" : "Metric IP")
                                    << " not supported for current vector type";
                return Status::faiss_inner_error;
            }
            break;
        }
        case faiss::METRIC_Jaccard: {
            const size_t code_size = dim / 8;
            const auto* cur_q = static_cast<const uint8_t*>(xq) + code_size * query_idx;
            const auto* base = static_cast<const uint8_t*>(xb);
            for (size_t i = 0; i < valid_count; ++i) {
                const size_t loc = static_cast<size_t>(valid_public_ids[i]) - chunk_public_begin;
                float d = 0.0f;
                faiss::cppcontrib::knowhere::all_jaccard_distances(cur_q, base + loc * code_size, code_size, 1, 1, &d,
                                                                   nullptr);
                heap.Add(d, valid_public_ids[i]);
            }
            break;
        }
        case faiss::METRIC_Hamming: {
            const size_t code_size = dim / 8;
            const auto* cur_q = static_cast<const uint8_t*>(xq) + code_size * query_idx;
            const auto* base = static_cast<const uint8_t*>(xb);
            for (size_t i = 0; i < valid_count; ++i) {
                const size_t loc = static_cast<size_t>(valid_public_ids[i]) - chunk_public_begin;
                int32_t hd = 0;
                faiss::cppcontrib::knowhere::all_hamming_distances(cur_q, base + loc * code_size, code_size, 1, 1, &hd,
                                                                   nullptr);
                heap.Add(static_cast<float>(hd), valid_public_ids[i]);
            }
            break;
        }
        default:
            return Status::invalid_metric_type;
    }
    return Status::success;
}

void
PrepareBitsetForInternalRange(BitsetView& bitset, size_t num_internal_ids, size_t internal_id_offset) {
    if (bitset.is_sorted_list()) {
        bitset.EnsureDense();
    }
    if (bitset.has_out_ids()) {
        return;
    }
    if (bitset.empty() || bitset.data() == nullptr) {
        return;
    }

    // Local chunk ids use a contiguous public-id offset when no map is present.
    bitset.set_id_offset(internal_id_offset);
    bitset.count_filtered_bits(internal_id_offset, num_internal_ids);
}

Status
UseOutIdsWindow(BitsetView& bitset, size_t internal_id_offset, size_t num_internal_ids) {
    if (!bitset.has_out_ids()) {
        return Status::success;
    }
    const auto total_out_ids = bitset.out_ids_count();
    if (internal_id_offset > total_out_ids || num_internal_ids > total_out_ids - internal_id_offset) {
        LOG_KNOWHERE_WARNING_ << "brute-force out id map is smaller than the internal id range";
        return Status::invalid_args;
    }
    // Filtering and result mapping use the same local physical-id window.
    bitset.set_id_offset(internal_id_offset);
    bitset.set_vector_count(num_internal_ids);
    return Status::success;
}

Status
MapOneResultId(int64_t& id, const BitsetView& bitset, int64_t id_offset) {
    if (id < 0) {
        return Status::success;
    }
    if (bitset.has_out_ids()) {
        const auto internal_id = static_cast<size_t>(id);
        const auto& out_ids = bitset.get_out_ids();
        id = out_ids[bitset.id_offset() + internal_id];
        return Status::success;
    }
    id += id_offset;
    return Status::success;
}

template <typename IdType>
Status
MapResultIds(IdType* ids, size_t count, const BitsetView& bitset, int64_t id_offset) {
    for (size_t i = 0; i < count; ++i) {
        int64_t id = static_cast<int64_t>(ids[i]);
        RETURN_IF_ERROR(MapOneResultId(id, bitset, id_offset));
        ids[i] = static_cast<IdType>(id);
    }
    return Status::success;
}

Status
MapResultIdArray(std::vector<std::vector<int64_t>>& result_id_array, const BitsetView& bitset, int64_t id_offset) {
    for (auto& ids : result_id_array) {
        RETURN_IF_ERROR(MapResultIds(ids.data(), ids.size(), bitset, id_offset));
    }
    return Status::success;
}

void
MapOneResultIdOrThrow(int64_t& id, const BitsetView& bitset, int64_t id_offset) {
    auto status = MapOneResultId(id, bitset, id_offset);
    if (status != Status::success) {
        KNOWHERE_THROW_MSG("failed to map brute-force result id");
    }
}

void
MapDistIdsOrThrow(std::vector<DistId>& distances_ids, const BitsetView& bitset, int64_t id_offset) {
    for (auto& distances_id : distances_ids) {
        MapOneResultIdOrThrow(distances_id.id, bitset, id_offset);
    }
}

void
CopyMappedChunkDistIds(std::vector<DistId>& dst, size_t dst_begin, const std::vector<DistId>& src,
                       const BitsetView& bitset, int64_t id_offset) {
    for (size_t i = 0; i < src.size(); ++i) {
        auto id = src[i].id;
        MapOneResultIdOrThrow(id, bitset, id_offset);
        dst[dst_begin + i] = {id, src[i].val};
    }
}

struct PreparedBitsetState {
    // Owns bitset windows used by lazy brute-force iterators.
    BitsetView bitset;
    std::vector<BitsetView> chunk_bitsets;
};
}  // namespace

template <typename DataType>
Status
BruteForceSearchWithBufImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, int64_t* ids, float* dis,
                            const Json& config, const BitsetView& bitset, milvus::OpContext* op_context);

template <typename DataType>
Status
BruteForceSearchOnChunkWithBufImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, int64_t* ids,
                                   float* dis, const Json& config, const BitsetView& bitset,
                                   milvus::OpContext* op_context);

template <typename DataType>
expected<std::vector<IndexNode::IteratorPtr>>
BruteForceAnnIteratorOnChunkImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                                 const BitsetView& bitset, bool use_knowhere_search_pool,
                                 milvus::OpContext* op_context);

template <typename DataType>
expected<DataSetPtr>
BruteForceSearchImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                     const BitsetView& bitset_, milvus::OpContext* op_context) {
    BruteForceConfig cfg;
    std::string msg;
    auto status = Config::Load(cfg, config, knowhere::SEARCH, &msg);
    if (status != Status::success) {
        return expected<DataSetPtr>::Err(status, msg);
    }
    auto metric_is_emb_list = get_el_metric_type(cfg.metric_type.value()).has_value();
    auto base_is_emb_list = base_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET) != nullptr;
    auto query_emb_list_offset = query_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    auto query_is_emb_list = query_emb_list_offset != nullptr;
    if (metric_is_emb_list) {
        if (!query_is_emb_list || !base_is_emb_list) {
            return expected<DataSetPtr>::Err(Status::invalid_args,
                                             "metric type is emb_list, but missing emb_list offset in query dataset");
        }
    }
    // if emb_list, nq = num of emb_list; if not, nq = num of query vectors
    auto nq = metric_is_emb_list ? GetEmbListCount(query_dataset) : static_cast<size_t>(query_dataset->GetRows());
    int topk = cfg.k.value();
    auto labels = std::make_unique<int64_t[]>(nq * topk);
    auto distances = std::make_unique<float[]>(nq * topk);

    Status search_status;
    bool base_is_chunk = base_dataset->GetIsChunk();
    if (base_is_chunk) {
        search_status = BruteForceSearchOnChunkWithBufImpl<DataType>(base_dataset, query_dataset, labels.get(),
                                                                     distances.get(), config, bitset_, op_context);
    } else {
        search_status = BruteForceSearchWithBufImpl<DataType>(base_dataset, query_dataset, labels.get(),
                                                              distances.get(), config, bitset_, op_context);
    }
    if (search_status != Status::success) {
        return expected<DataSetPtr>::Err(search_status, "search failed");
    }
    auto res = GenResultDataSet(nq, cfg.k.value(), std::move(labels), std::move(distances));

    return res;
}

template <typename DataType>
Status
brute_force_dense_impl(const void* xq, size_t query_idx, const void* xb, const float* inv_norms, int64_t* cur_labels,
                       float* cur_distances, size_t dim, size_t nb, size_t topk, faiss::MetricType faiss_metric_type,
                       const BitsetView& bitset, bool is_cosine) {
    BitsetViewIDSelector bw_idselector(bitset);
    faiss::IDSelector* id_selector = (bitset.empty()) ? nullptr : &bw_idselector;
    switch (faiss_metric_type) {
        case faiss::METRIC_L2: {
            auto cur_query = static_cast<const DataType*>(xq) + dim * query_idx;
            if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                faiss::cppcontrib::knowhere::knn_L2sqr(cur_query, static_cast<const float*>(xb), dim, 1, nb, topk,
                                                       cur_distances, cur_labels, nullptr, id_selector);
            } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                faiss::cppcontrib::knowhere::knn_L2sqr_typed(cur_query, static_cast<const DataType*>(xb), dim, 1, nb,
                                                             topk, cur_distances, cur_labels, nullptr, id_selector);
            } else {
                LOG_KNOWHERE_ERROR_ << "Metric L2 not supported for current vector type";
                return Status::faiss_inner_error;
            }
            break;
        }
        case faiss::METRIC_INNER_PRODUCT: {
            auto cur_query = static_cast<const DataType*>(xq) + dim * query_idx;
            if (is_cosine) {
                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                    auto copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                    faiss::cppcontrib::knowhere::knn_cosine(copied_query.get(), static_cast<const float*>(xb),
                                                            inv_norms, dim, 1, nb, topk, cur_distances, cur_labels,
                                                            id_selector);
                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                    // normalize query vector may cause precision loss, so div query norms in apply
                    // function
                    faiss::cppcontrib::knowhere::knn_cosine_typed(cur_query, static_cast<const DataType*>(xb),
                                                                  inv_norms, dim, 1, nb, topk, cur_distances,
                                                                  cur_labels, id_selector);
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric COSINE not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            } else {
                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                    faiss::cppcontrib::knowhere::knn_inner_product(cur_query, static_cast<const float*>(xb), dim, 1, nb,
                                                                   topk, cur_distances, cur_labels, id_selector);
                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                    faiss::cppcontrib::knowhere::knn_inner_product_typed(cur_query, static_cast<const DataType*>(xb),
                                                                         dim, 1, nb, topk, cur_distances, cur_labels,
                                                                         id_selector);
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric IP not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            }
            break;
        }
        case faiss::METRIC_Jaccard: {
            auto cur_query = static_cast<const uint8_t*>(xq) + (dim / 8) * query_idx;
            faiss::float_maxheap_array_t res = {
                .nh = static_cast<size_t>(1), .k = (topk), .ids = cur_labels, .val = cur_distances};
            faiss::cppcontrib::knowhere::binary_knn_hc(faiss::METRIC_Jaccard, &res, cur_query,
                                                       static_cast<const uint8_t*>(xb), nb, dim / 8, id_selector);
            break;
        }
        case faiss::METRIC_Hamming: {
            auto cur_query = static_cast<const uint8_t*>(xq) + (dim / 8) * query_idx;
            std::vector<int32_t> int_distances(topk);
            faiss::int_maxheap_array_t res = {
                .nh = static_cast<size_t>(1), .k = (topk), .ids = cur_labels, .val = int_distances.data()};
            faiss::cppcontrib::knowhere::binary_knn_hc(faiss::METRIC_Hamming, &res,
                                                       static_cast<const uint8_t*>(cur_query),
                                                       static_cast<const uint8_t*>(xb), nb, dim / 8, id_selector);
            for (size_t i = 0; i < topk; ++i) {
                cur_distances[i] = static_cast<float>(int_distances[i]);
            }
            break;
        }
        case faiss::METRIC_Substructure:
        case faiss::METRIC_Superstructure: {
            // only matched ids will be chosen, not to use heap
            auto cur_query = static_cast<const uint8_t*>(xq) + (dim / 8) * query_idx;
            faiss::cppcontrib::knowhere::binary_knn_mc(faiss_metric_type, cur_query, static_cast<const uint8_t*>(xb), 1,
                                                       nb, topk, dim / 8, cur_distances, cur_labels, id_selector);
            break;
        }
        default: {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << faiss_metric_type;
            return Status::invalid_metric_type;
        }
    }
    return Status::success;
}

template <typename DataType>
Status
brute_force_minhash_impl(const void* xq, const void* xb, int64_t* labels, float* distances, size_t dim, size_t nb,
                         size_t nq, size_t topk, const BitsetView& bitset, const BaseConfig& cfg) {
    size_t mh_vec_size_in_bytes = dim / 8;
    size_t mh_vec_element_size_in_bytes = cfg.mh_element_bit_width.value() / 8;
    size_t mh_vec_dim = mh_vec_size_in_bytes / mh_vec_element_size_in_bytes;
    size_t mh_lsh_band = cfg.mh_lsh_band.value();
    auto [b, r] = minhash::OptimizeMinHashLSHParams(mh_vec_dim, mh_lsh_band);
    mh_lsh_band = b;
    size_t mh_lsh_r = r;
    LOG_KNOWHERE_DEBUG_ << "Search with minhash vector with band_num, band_size = [" << mh_lsh_band << " " << mh_lsh_r
                        << "]" << std::endl;
    bool mh_search_with_jaccard = cfg.mh_search_with_jaccard.value();
    auto mh_valid_stat =
        minhash::MinhashConfigCheck(dim, datatype_v<DataType>, PARAM_TYPE::SEARCH | PARAM_TYPE::TRAIN, &cfg, &bitset);
    if (mh_valid_stat != Status::success) {
        return mh_valid_stat;
    }
    auto search_status = minhash::MinHashVecSearch(
        static_cast<const char*>(xq), static_cast<const char*>(xb), mh_vec_size_in_bytes, mh_vec_element_size_in_bytes,
        mh_lsh_band, mh_lsh_r, nq, nb, topk, mh_search_with_jaccard, bitset, distances, labels);
    if (search_status != Status::success) {
        return search_status;
    }
    return Status::success;
}

template <typename DataType>
Status
brute_force_emb_list_impl(const void* xq, size_t query_el_idx, size_t result_el_idx, const void* xb, int64_t* ids,
                          float* dis, size_t topk, size_t dim, const EmbListOffset& base_el_offset,
                          const EmbListOffset& query_el_offset, const std::string& el_metric_type,
                          const std::string& el_sub_metric_type, const BitsetView& bitset, const BaseConfig& cfg,
                          size_t xb_id_offset) {
    auto num_base_el = base_el_offset.num_el();

    auto el_agg_func_or = get_emb_list_agg_func(el_metric_type);
    if (!el_agg_func_or.has_value()) {
        LOG_KNOWHERE_ERROR_ << "Invalid emb list aggeration function for metric type: " << el_metric_type;
        return Status::brute_force_inner_error;
    }
    auto el_agg_func = el_agg_func_or.value();

    bool larger_is_closer = true;
    if (el_sub_metric_type == metric::L2 || el_sub_metric_type == metric::HAMMING ||
        el_sub_metric_type == metric::JACCARD) {
        larger_is_closer = false;
    }

    std::priority_queue<DistId, std::vector<DistId>, std::greater<>> minheap;
    std::priority_queue<DistId, std::vector<DistId>, std::less<>> maxheap;
    for (size_t base_el_idx = 0; base_el_idx < num_base_el; base_el_idx++) {
        if (bitset.empty() || !bitset.test(base_el_idx)) {
            auto num_base_vectors = base_el_offset.get_el_len(base_el_idx);
            if (num_base_vectors == 0) {
                continue;
            }
            auto num_query_vectors = query_el_offset.get_el_len(query_el_idx);
            auto distances = std::make_unique<float[]>(num_query_vectors * num_base_vectors);

            auto code_size = dim;
            if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                code_size = (dim + 7) / 8;
            }
            auto cur_query = static_cast<const DataType*>(xq) + query_el_offset.offset[query_el_idx] * code_size;
            auto cur_base = static_cast<const DataType*>(xb) + base_el_offset.offset[base_el_idx] * code_size;

            if (IsMetricType(el_sub_metric_type, metric::COSINE)) {
                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                    auto copied_query = CopyAndNormalizeVecs(cur_query, num_query_vectors, dim);
                    faiss::cppcontrib::knowhere::all_cosine_distances(copied_query.get(), cur_base, nullptr, dim,
                                                                      num_query_vectors, num_base_vectors,
                                                                      distances.get(), nullptr);
                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                    faiss::cppcontrib::knowhere::all_cosine_distances_typed(cur_query, cur_base, nullptr, dim,
                                                                            num_query_vectors, num_base_vectors,
                                                                            distances.get(), nullptr);
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric COSINE not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            } else if (IsMetricType(el_sub_metric_type, metric::IP)) {
                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                    faiss::cppcontrib::knowhere::all_inner_product_distances(
                        cur_query, cur_base, dim, num_query_vectors, num_base_vectors, distances.get(), nullptr);
                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                    faiss::cppcontrib::knowhere::all_inner_product_distances_typed(
                        cur_query, cur_base, dim, num_query_vectors, num_base_vectors, distances.get(), nullptr);
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric IP not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            } else if (IsMetricType(el_sub_metric_type, metric::L2)) {
                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                    faiss::cppcontrib::knowhere::all_L2sqr_distances(cur_query, cur_base, dim, num_query_vectors,
                                                                     num_base_vectors, distances.get(), nullptr,
                                                                     nullptr);
                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                    faiss::cppcontrib::knowhere::all_L2sqr_distances_typed(cur_query, cur_base, dim, num_query_vectors,
                                                                           num_base_vectors, distances.get(), nullptr,
                                                                           nullptr);
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric L2 not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            } else if (IsMetricType(el_sub_metric_type, metric::JACCARD)) {
                if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                    faiss::cppcontrib::knowhere::all_jaccard_distances(
                        cur_query, cur_base, code_size, num_query_vectors, num_base_vectors, distances.get(), nullptr);
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric JACCARD not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            } else if (IsMetricType(el_sub_metric_type, metric::HAMMING)) {
                if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                    std::vector<int32_t> int_distances(num_query_vectors * num_base_vectors);
                    faiss::cppcontrib::knowhere::all_hamming_distances(cur_query, cur_base, code_size,
                                                                       num_query_vectors, num_base_vectors,
                                                                       int_distances.data(), nullptr);
                    for (int i = 0; i < num_query_vectors * num_base_vectors; ++i) {
                        distances[i] = static_cast<float>(int_distances[i]);
                    }
                } else {
                    LOG_KNOWHERE_ERROR_ << "Metric HAMMING not supported for current vector type";
                    return Status::faiss_inner_error;
                }
            } else {
                LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << el_sub_metric_type;
                return Status::invalid_metric_type;
            }

            auto score_or = el_agg_func(distances.get(), num_query_vectors, num_base_vectors, larger_is_closer);
            if (!score_or.has_value()) {
                LOG_KNOWHERE_WARNING_ << "get_sum_max_sim failed, num_query_vectors: " << num_query_vectors
                                      << ", num_base_vectors: " << num_base_vectors;
                return Status::brute_force_inner_error;
            }
            auto score = score_or.value();
            auto out_id = static_cast<int64_t>(base_el_idx);
            RETURN_IF_ERROR(MapOneResultId(out_id, bitset, xb_id_offset));
            if (larger_is_closer) {
                if (minheap.size() < topk) {
                    minheap.emplace(out_id, score);
                } else {
                    if (score > minheap.top().val) {
                        minheap.pop();
                        minheap.emplace(out_id, score);
                    }
                }
            } else {
                if (maxheap.size() < topk) {
                    maxheap.emplace(out_id, score);
                } else {
                    if (score < maxheap.top().val) {
                        maxheap.pop();
                        maxheap.emplace(out_id, score);
                    }
                }
            }
        }
    }
    size_t real_el_k = 0;
    const auto result_offset = result_el_idx * topk;
    if (larger_is_closer) {
        real_el_k = minheap.size();
        for (size_t j = 0; j < real_el_k; j++) {
            auto& a = minheap.top();
            ids[result_offset + real_el_k - j - 1] = a.id;
            dis[result_offset + real_el_k - j - 1] = a.val;
            minheap.pop();
        }
        for (size_t j = real_el_k; j < topk; j++) {
            ids[result_offset + j] = -1;
            dis[result_offset + j] = std::numeric_limits<float>::min();
        }
    } else {
        real_el_k = maxheap.size();
        for (size_t j = 0; j < real_el_k; j++) {
            auto& a = maxheap.top();
            ids[result_offset + real_el_k - j - 1] = a.id;
            dis[result_offset + real_el_k - j - 1] = a.val;
            maxheap.pop();
        }
        for (size_t j = real_el_k; j < topk; j++) {
            ids[result_offset + j] = -1;
            dis[result_offset + j] = std::numeric_limits<float>::max();
        }
    }
    return Status::success;
}

template <typename DataType>
Status
BruteForceSearchWithBufImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, int64_t* ids, float* dis,
                            const Json& config, const BitsetView& bitset_, milvus::OpContext* op_context) {
    auto base_is_chunk = base_dataset->GetIsChunk();
    if (base_is_chunk) {
        return BruteForceSearchOnChunkWithBufImpl<DataType>(base_dataset, query_dataset, ids, dis, config, bitset_,
                                                            op_context);
    }
    auto xb = base_dataset->GetTensor();
    auto nb = base_dataset->GetRows();
    auto dim = base_dataset->GetDim();
    bool base_data_is_emb_list = base_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET) != nullptr;
    auto xb_id_offset = base_dataset->GetTensorBeginId();
    BitsetView bitset = bitset_;

    auto xq = query_dataset->GetTensor();
    auto nq = query_dataset->GetRows();
    bool query_is_emb_list = query_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET) != nullptr;

    BruteForceConfig cfg;
    RETURN_IF_ERROR(Config::Load(cfg, config, knowhere::SEARCH));

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto span = knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf search with buf", op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, cfg.metric_type.value());
        span_ptr->SetAttribute(meta::TOPK, cfg.k.value());
        span_ptr->SetAttribute(meta::ROWS, nb);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif

    std::string metric_str = cfg.metric_type.value();
    auto topk = cfg.k.value();
    auto el_metric_type_or = get_el_metric_type(metric_str);
    bool metric_is_emb_list = el_metric_type_or.has_value();

    if (metric_is_emb_list) {
        if (!base_data_is_emb_list || !query_is_emb_list) {
            LOG_KNOWHERE_ERROR_ << "both base dataset and query dataset must be emb_list if metric is for emb_list";
            return Status::invalid_metric_type;
        }
        auto el_metric_type = el_metric_type_or.value();

        auto el_sub_metric_type_or = get_sub_metric_type(metric_str);
        if (!el_sub_metric_type_or.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid emb list sub metric type for metric type: " << el_metric_type;
            return Status::brute_force_inner_error;
        }
        auto el_sub_metric_type = el_sub_metric_type_or.value();

        auto base_el_offset = EmbListOffset(base_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET), nb,
                                            GetEmbListCount(base_dataset));
        auto query_el_offset = EmbListOffset(query_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET), nq,
                                             GetEmbListCount(query_dataset));
        PrepareBitsetForInternalRange(bitset, base_el_offset.num_el(), static_cast<size_t>(xb_id_offset));
        auto num_query_el = query_el_offset.num_el();

        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        std::vector<folly::Future<Status>> futs;
        futs.reserve(num_query_el);

        for (size_t query_el_i = 0; query_el_i < num_query_el; query_el_i++) {
            auto num_query_vectors = query_el_offset.get_el_len(query_el_i);
            if (num_query_vectors == 0) {
                continue;
            }
            futs.emplace_back(pool->push([&, query_el_idx = query_el_i] {
                knowhere::checkCancellation(op_context);
                ThreadPool::ScopedSearchOmpSetter setter(1);
                RETURN_IF_ERROR(brute_force_emb_list_impl<DataType>(
                    xq, query_el_idx, query_el_idx, xb, ids, dis, topk, dim, base_el_offset, query_el_offset,
                    el_metric_type, el_sub_metric_type, bitset, cfg, xb_id_offset));
                return Status::success;
            }));
        }

        RETURN_IF_ERROR(WaitAllSuccess(futs));
    } else if (IsMetricType(metric_str, metric::MHJACCARD)) {
        PrepareBitsetForInternalRange(bitset, nb, static_cast<size_t>(xb_id_offset));
        auto labels = ids;
        auto distances = dis;
        RETURN_IF_ERROR(brute_force_minhash_impl<DataType>(xq, xb, labels, distances, dim, nb, nq, topk, bitset, cfg));
        RETURN_IF_ERROR(MapResultIds(labels, nq * topk, bitset, xb_id_offset));
    } else {
        if (query_is_emb_list) {
            LOG_KNOWHERE_ERROR_ << "query dataset is emb_list, but metric is not for emb_list";
            return Status::invalid_metric_type;
        }
        auto result = Str2FaissMetricType(cfg.metric_type.value());
        if (result.error() != Status::success) {
            return result.error();
        }
        faiss::MetricType faiss_metric_type = result.value();
        bool is_cosine = IsMetricType(metric_str, metric::COSINE);

        if (bitset.enumerable() && CanEnumerateSortedBruteForceMetric(faiss_metric_type) && xb_id_offset >= 0) {
            const int32_t* all_valid = bitset.sorted_valid_ids();
            const size_t all_valid_cnt = bitset.sorted_valid_count();
            const size_t pub_begin = static_cast<size_t>(xb_id_offset);
            const size_t pub_end = pub_begin + static_cast<size_t>(nb);
            const int32_t* begin_it = all_valid;
            const int32_t* end_it = all_valid;
            if (all_valid_cnt > 0 && pub_begin <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                begin_it = std::lower_bound(all_valid, all_valid + all_valid_cnt, static_cast<int32_t>(pub_begin));
                const int32_t clamp_end = pub_end > static_cast<size_t>(std::numeric_limits<int32_t>::max())
                                              ? std::numeric_limits<int32_t>::max()
                                              : static_cast<int32_t>(pub_end);
                end_it = (pub_end > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
                             ? (all_valid + all_valid_cnt)
                             : std::lower_bound(begin_it, all_valid + all_valid_cnt, clamp_end);
            }
            const size_t slice_cnt = static_cast<size_t>(end_it - begin_it);

            std::vector<float> valid_inv_norms;
            if (is_cosine && slice_cnt > 0) {
                valid_inv_norms.resize(slice_cnt);
                const auto* base_ptr = static_cast<const DataType*>(xb);
                for (size_t idx = 0; idx < slice_cnt; ++idx) {
                    const size_t loc = static_cast<size_t>(begin_it[idx]) - pub_begin;
                    valid_inv_norms[idx] = ComputeSingleInvNorm<DataType>(base_ptr + loc * dim, dim);
                }
            }

            const bool larger_is_closer = (faiss_metric_type == faiss::METRIC_INNER_PRODUCT);
            auto pool = ThreadPool::GetGlobalSearchThreadPool();
            std::vector<folly::Future<Status>> futs;
            futs.reserve(nq);
            for (int i = 0; i < nq; ++i) {
                futs.emplace_back(pool->push([&, q_idx = i] {
                    knowhere::checkCancellation(op_context);
                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    auto* cur_labels = ids + topk * q_idx;
                    auto* cur_distances = dis + topk * q_idx;

                    std::unique_ptr<DataType[]> normed_q;
                    float q_inv_norm = 1.0f;
                    if (is_cosine) {
                        const auto* raw_q = static_cast<const DataType*>(xq) + dim * q_idx;
                        if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                            normed_q = CopyAndNormalizeVecs(raw_q, 1, dim);
                        } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                            q_inv_norm = ComputeSingleInvNorm<DataType>(raw_q, dim);
                            if constexpr (std::is_same_v<DataType, knowhere::int8>) {
                                const float q_norm = std::sqrt(faiss::cppcontrib::knowhere::int8_vec_norm_L2sqr(
                                    reinterpret_cast<const int8_t*>(raw_q), dim));
                                q_inv_norm = (q_norm == 0.0f) ? 1.0f : 1.0f / q_norm;
                            }
                        }
                    }

                    if (larger_is_closer) {
                        using C = faiss::CMin<float, int64_t>;
                        SortedBruteForceTopK<C> heap(topk, cur_distances, cur_labels);
                        RETURN_IF_ERROR((AccumulateSortedValidIdsForChunk<DataType, C>(
                            xq, q_idx, normed_q.get(), q_inv_norm, xb, valid_inv_norms.data(), dim, faiss_metric_type,
                            is_cosine, begin_it, slice_cnt, pub_begin, heap)));
                        heap.Finalize(C::neutral());
                    } else {
                        using C = faiss::CMax<float, int64_t>;
                        SortedBruteForceTopK<C> heap(topk, cur_distances, cur_labels);
                        RETURN_IF_ERROR((AccumulateSortedValidIdsForChunk<DataType, C>(
                            xq, q_idx, nullptr, 1.0f, xb, nullptr, dim, faiss_metric_type, false, begin_it, slice_cnt,
                            pub_begin, heap)));
                        heap.Finalize(C::neutral());
                    }
                    return Status::success;
                }));
            }
            return WaitAllSuccess(futs);
        }

        PrepareBitsetForInternalRange(bitset, nb, static_cast<size_t>(xb_id_offset));

        auto labels = ids;
        auto distances = dis;

        std::unique_ptr<float[]> inv_norms = is_cosine ? GetInverseVecNorms<DataType>(base_dataset) : nullptr;
        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        std::vector<folly::Future<Status>> futs;
        futs.reserve(nq);
        for (int i = 0; i < nq; ++i) {
            futs.emplace_back(pool->push([&, index = i] {
                knowhere::checkCancellation(op_context);
                ThreadPool::ScopedSearchOmpSetter setter(1);
                auto cur_labels = labels + topk * index;
                auto cur_distances = distances + topk * index;
                RETURN_IF_ERROR(brute_force_dense_impl<DataType>(xq, index, xb, inv_norms.get(), cur_labels,
                                                                 cur_distances, dim, nb, topk, faiss_metric_type,
                                                                 bitset, is_cosine));

                return Status::success;
            }));
        }
        RETURN_IF_ERROR(WaitAllSuccess(futs));

        RETURN_IF_ERROR(MapResultIds(labels, nq * topk, bitset, xb_id_offset));
    }

    return Status::success;
}

template <typename DataType>
Status
BruteForceSearchOnChunkWithBufImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, int64_t* ids,
                                   float* dis, const Json& config, const BitsetView& bitset_,
                                   milvus::OpContext* op_context) {
    auto base_is_chunk = base_dataset->GetIsChunk();
    if (!base_is_chunk) {
        LOG_KNOWHERE_ERROR_ << "Base dataset is not chunk, should NOT use it.";
        return Status::invalid_args;
    }
    // check base is emb_list (has lims)
    auto chunk_lims = base_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    auto base_is_emb_list = chunk_lims != nullptr;
    if (!base_is_emb_list) {
        LOG_KNOWHERE_ERROR_ << "chunk dataset should have lims.";
        return Status::invalid_args;
    }

    auto xb_id_offset = base_dataset->GetTensorBeginId();
    BitsetView bitset = bitset_;

    BruteForceConfig cfg;
    RETURN_IF_ERROR(Config::Load(cfg, config, knowhere::SEARCH));

    std::string metric_str = cfg.metric_type.value();
    auto el_metric_type_or = get_el_metric_type(metric_str);
    bool metric_is_emb_list = el_metric_type_or.has_value();

    auto k = cfg.k.value();
    auto xq = query_dataset->GetTensor();
    auto nq = query_dataset->GetRows();
    auto query_is_emb_list = query_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET) != nullptr;

    auto base_tensor = base_dataset->GetTensor();
    auto num_chunk = base_dataset->GetNumChunk();
    auto num_total_vectors = base_dataset->GetRows();
    if (std::cmp_not_equal(num_total_vectors, chunk_lims[num_chunk])) {
        LOG_KNOWHERE_ERROR_ << "the num_rows should be equal to the last element of chunk_lims";
        return Status::invalid_args;
    }
    auto dim = base_dataset->GetDim();

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto span = knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf search [on chunk] with buf",
                                                                       op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, cfg.metric_type.value());
        span_ptr->SetAttribute(meta::TOPK, cfg.k.value());
        span_ptr->SetAttribute(meta::ROWS, num_total_vectors);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif

    if (!metric_is_emb_list) {
        if (query_is_emb_list) {
            LOG_KNOWHERE_ERROR_ << "query dataset is emb_list, but metric is not for emb_list";
            return Status::invalid_metric_type;
        }
        auto faiss_metric_type_or = Str2FaissMetricType(cfg.metric_type.value());
        if (faiss_metric_type_or.error() != Status::success) {
            return faiss_metric_type_or.error();
        }
        faiss::MetricType faiss_metric_type = faiss_metric_type_or.value();
        bool is_cosine = IsMetricType(metric_str, metric::COSINE);

        bool larger_is_closer = true;
        if (IsMetricType(metric_str, metric::L2) || IsMetricType(metric_str, metric::HAMMING) ||
            IsMetricType(metric_str, metric::JACCARD)) {
            larger_is_closer = false;
        }

        if (bitset.enumerable() && CanEnumerateSortedBruteForceMetric(faiss_metric_type) && xb_id_offset >= 0) {
            const int32_t* all_valid = bitset.sorted_valid_ids();
            const size_t all_valid_cnt = bitset.sorted_valid_count();
            const size_t base_pub_begin = static_cast<size_t>(xb_id_offset);

            struct ChunkSlice {
                int chunk_idx;
                size_t chunk_pub_begin;
                const int32_t* ids;
                size_t count;
                size_t norm_offset;
            };
            std::vector<ChunkSlice> active_chunks;
            size_t total_active_valid = 0;
            if (all_valid_cnt > 0 && base_pub_begin <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                const int32_t* cur =
                    std::lower_bound(all_valid, all_valid + all_valid_cnt, static_cast<int32_t>(base_pub_begin));
                const int32_t* const valid_end = all_valid + all_valid_cnt;
                for (int chunk_idx = 0; chunk_idx < num_chunk && cur < valid_end; ++chunk_idx) {
                    const size_t c_begin = base_pub_begin + chunk_lims[chunk_idx];
                    const size_t c_end = base_pub_begin + chunk_lims[chunk_idx + 1];
                    if (c_begin > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                        break;
                    }
                    const int32_t* c_it_begin = (static_cast<size_t>(*cur) < c_begin)
                                                    ? std::lower_bound(cur, valid_end, static_cast<int32_t>(c_begin))
                                                    : cur;
                    const int32_t* c_it_end =
                        (c_end > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
                            ? valid_end
                            : std::lower_bound(c_it_begin, valid_end, static_cast<int32_t>(c_end));
                    const size_t cnt = static_cast<size_t>(c_it_end - c_it_begin);
                    if (cnt > 0) {
                        active_chunks.push_back({chunk_idx, c_begin, c_it_begin, cnt, total_active_valid});
                        total_active_valid += cnt;
                    }
                    cur = c_it_end;
                }
            }

            std::vector<float> valid_inv_norms;
            if (is_cosine && total_active_valid > 0) {
                valid_inv_norms.resize(total_active_valid);
                const auto* chunks_ptr = static_cast<const DataType* const*>(base_tensor);
                for (const auto& cs : active_chunks) {
                    const DataType* chunk_xb = chunks_ptr[cs.chunk_idx];
                    for (size_t idx = 0; idx < cs.count; ++idx) {
                        const size_t loc = static_cast<size_t>(cs.ids[idx]) - cs.chunk_pub_begin;
                        valid_inv_norms[cs.norm_offset + idx] =
                            ComputeSingleInvNorm<DataType>(chunk_xb + loc * dim, dim);
                    }
                }
            }

            auto pool = ThreadPool::GetGlobalSearchThreadPool();
            std::vector<folly::Future<Status>> futs;
            futs.reserve(nq);
            for (int i = 0; i < nq; ++i) {
                futs.emplace_back(pool->push([&, query_idx = i] {
                    knowhere::checkCancellation(op_context);
                    ThreadPool::ScopedSearchOmpSetter setter(1);
                    auto* cur_labels = ids + k * query_idx;
                    auto* cur_distances = dis + k * query_idx;

                    std::unique_ptr<DataType[]> normed_q;
                    float q_inv_norm = 1.0f;
                    if (is_cosine) {
                        const auto* raw_q = static_cast<const DataType*>(xq) + dim * query_idx;
                        if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                            normed_q = CopyAndNormalizeVecs(raw_q, 1, dim);
                        } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                            q_inv_norm = ComputeSingleInvNorm<DataType>(raw_q, dim);
                            if constexpr (std::is_same_v<DataType, knowhere::int8>) {
                                const float q_norm = std::sqrt(faiss::cppcontrib::knowhere::int8_vec_norm_L2sqr(
                                    reinterpret_cast<const int8_t*>(raw_q), dim));
                                q_inv_norm = (q_norm == 0.0f) ? 1.0f : 1.0f / q_norm;
                            }
                        }
                    }

                    const auto* chunks_ptr = static_cast<const DataType* const*>(base_tensor);
                    if (larger_is_closer) {
                        using C = faiss::CMin<float, int64_t>;
                        SortedBruteForceTopK<C> heap(k, cur_distances, cur_labels);
                        for (const auto& cs : active_chunks) {
                            const float* cs_norms = is_cosine ? (valid_inv_norms.data() + cs.norm_offset) : nullptr;
                            RETURN_IF_ERROR((AccumulateSortedValidIdsForChunk<DataType, C>(
                                xq, query_idx, normed_q.get(), q_inv_norm, chunks_ptr[cs.chunk_idx], cs_norms, dim,
                                faiss_metric_type, is_cosine, cs.ids, cs.count, cs.chunk_pub_begin, heap)));
                        }
                        heap.Finalize(std::numeric_limits<float>::min());
                    } else {
                        using C = faiss::CMax<float, int64_t>;
                        SortedBruteForceTopK<C> heap(k, cur_distances, cur_labels);
                        for (const auto& cs : active_chunks) {
                            RETURN_IF_ERROR((AccumulateSortedValidIdsForChunk<DataType, C>(
                                xq, query_idx, nullptr, 1.0f, chunks_ptr[cs.chunk_idx], nullptr, dim, faiss_metric_type,
                                false, cs.ids, cs.count, cs.chunk_pub_begin, heap)));
                        }
                        heap.Finalize(std::numeric_limits<float>::max());
                    }
                    return Status::success;
                }));
            }
            return WaitAllSuccess(futs);
        }

        std::unique_ptr<float[]> inv_norms = is_cosine ? GetInverseVecNorms<DataType>(base_dataset) : nullptr;
        if (bitset.is_sorted_list()) {
            bitset.EnsureDense();
        }
        std::vector<BitsetView> chunk_bitsets(num_chunk);
        for (int chunk_idx = 0; chunk_idx < num_chunk; ++chunk_idx) {
            auto num_base_vectors = chunk_lims[chunk_idx + 1] - chunk_lims[chunk_idx];
            chunk_bitsets[chunk_idx] = bitset;
            RETURN_IF_ERROR(UseOutIdsWindow(chunk_bitsets[chunk_idx], chunk_lims[chunk_idx], num_base_vectors));
            PrepareBitsetForInternalRange(chunk_bitsets[chunk_idx], num_base_vectors,
                                          xb_id_offset + chunk_lims[chunk_idx]);
        }

        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        std::vector<folly::Future<Status>> futs;
        futs.reserve(nq);
        for (int i = 0; i < nq; ++i) {
            futs.emplace_back(pool->push([&, query_idx = i] {
                knowhere::checkCancellation(op_context);
                ThreadPool::ScopedSearchOmpSetter setter(1);
                std::vector<int64_t> tmp_labels(k);
                std::vector<float> tmp_distances(k);
                std::priority_queue<DistId, std::vector<DistId>, std::greater<>> minheap;
                std::priority_queue<DistId, std::vector<DistId>, std::less<>> maxheap;

                for (int chunk_idx = 0; chunk_idx < num_chunk; chunk_idx++) {
                    const DataType* xb = (static_cast<const DataType* const*>(base_tensor))[chunk_idx];
                    auto num_base_vectors = chunk_lims[chunk_idx + 1] - chunk_lims[chunk_idx];
                    // reset tmp buffers for this chunk (faiss may not fully overwrite when nb < k)
                    std::fill(tmp_labels.begin(), tmp_labels.end(), -1);
                    std::fill(tmp_distances.begin(), tmp_distances.end(),
                              larger_is_closer ? std::numeric_limits<float>::min() : std::numeric_limits<float>::max());

                    const auto& chunk_bitset = chunk_bitsets[chunk_idx];
                    auto chunk_inv_norms = inv_norms == nullptr ? nullptr : inv_norms.get() + chunk_lims[chunk_idx];

                    RETURN_IF_ERROR(brute_force_dense_impl<DataType>(
                        xq, query_idx, xb, chunk_inv_norms, tmp_labels.data(), tmp_distances.data(), dim,
                        num_base_vectors, k, faiss_metric_type, chunk_bitset, is_cosine));

                    // merge chunk-topk results to heap
                    for (int j = 0; j < k; j++) {
                        auto id = tmp_labels[j];
                        if (id < 0) {
                            continue;
                        }
                        auto global_id = id;
                        RETURN_IF_ERROR(MapOneResultId(global_id, chunk_bitset,
                                                       xb_id_offset + static_cast<int64_t>(chunk_lims[chunk_idx])));
                        auto distance = tmp_distances[j];
                        if (larger_is_closer) {
                            if (minheap.size() < static_cast<size_t>(k)) {
                                minheap.emplace(global_id, distance);
                            } else {
                                if (distance > minheap.top().val) {
                                    minheap.pop();
                                    minheap.emplace(global_id, distance);
                                }
                            }
                        } else {
                            if (maxheap.size() < static_cast<size_t>(k)) {
                                maxheap.emplace(global_id, distance);
                            } else {
                                if (distance < maxheap.top().val) {
                                    maxheap.pop();
                                    maxheap.emplace(global_id, distance);
                                }
                            }
                        }
                    }
                }

                if (larger_is_closer) {
                    size_t real_el_k = minheap.size();
                    for (size_t j = 0; j < real_el_k; j++) {
                        auto& a = minheap.top();
                        ids[k * query_idx + real_el_k - j - 1] = a.id;
                        dis[k * query_idx + real_el_k - j - 1] = a.val;
                        minheap.pop();
                    }
                    for (size_t j = real_el_k; std::cmp_less(j, k); j++) {
                        ids[k * query_idx + j] = -1;
                        dis[k * query_idx + j] = std::numeric_limits<float>::min();
                    }
                } else {
                    size_t real_el_k = maxheap.size();
                    for (size_t j = 0; j < real_el_k; j++) {
                        auto& a = maxheap.top();
                        ids[k * query_idx + real_el_k - j - 1] = a.id;
                        dis[k * query_idx + real_el_k - j - 1] = a.val;
                        maxheap.pop();
                    }
                    for (size_t j = real_el_k; std::cmp_less(j, k); j++) {
                        ids[k * query_idx + j] = -1;
                        dis[k * query_idx + j] = std::numeric_limits<float>::max();
                    }
                }
                return Status::success;
            }));
        }
        RETURN_IF_ERROR(WaitAllSuccess(futs));

    } else {
        if (!base_is_emb_list || !query_is_emb_list) {
            LOG_KNOWHERE_ERROR_ << "both base dataset and query dataset must be emb_list if metric is for emb_list";
            return Status::invalid_metric_type;
        }
        auto el_metric_type = el_metric_type_or.value();

        auto el_sub_metric_type_or = get_sub_metric_type(metric_str);
        if (!el_sub_metric_type_or.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid emb list sub metric type for metric type: " << el_metric_type;
            return Status::brute_force_inner_error;
        }
        auto el_sub_metric_type = el_sub_metric_type_or.value();

        bool larger_is_closer = true;
        if (IsMetricType(el_sub_metric_type, metric::L2) || IsMetricType(el_sub_metric_type, metric::HAMMING) ||
            IsMetricType(el_sub_metric_type, metric::JACCARD)) {
            larger_is_closer = false;
        }

        auto query_el_offset = EmbListOffset(query_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET), nq,
                                             GetEmbListCount(query_dataset));
        auto num_query_el = query_el_offset.num_el();

        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        std::vector<folly::Future<Status>> futs;
        futs.reserve(num_query_el);
        std::vector<BitsetView> chunk_bitsets(num_chunk);
        for (int chunk_idx = 0; chunk_idx < num_chunk; ++chunk_idx) {
            chunk_bitsets[chunk_idx] = bitset;
            RETURN_IF_ERROR(UseOutIdsWindow(chunk_bitsets[chunk_idx], chunk_idx, 1));
            PrepareBitsetForInternalRange(chunk_bitsets[chunk_idx], 1, xb_id_offset + chunk_idx);
        }
        for (auto query_el_i = 0; std::cmp_less(query_el_i, num_query_el); query_el_i++) {
            auto num_query_vectors = query_el_offset.get_el_len(query_el_i);
            if (num_query_vectors == 0) {
                continue;
            }

            futs.emplace_back(pool->push([&, query_el_idx = query_el_i] {
                knowhere::checkCancellation(op_context);
                ThreadPool::ScopedSearchOmpSetter setter(1);

                std::vector<int64_t> tmp_labels(k);
                std::vector<float> tmp_distances(k);
                std::priority_queue<DistId, std::vector<DistId>, std::greater<>> minheap;
                std::priority_queue<DistId, std::vector<DistId>, std::less<>> maxheap;

                for (int chunk_idx = 0; chunk_idx < num_chunk; chunk_idx++) {
                    auto num_base_vectors = chunk_lims[chunk_idx + 1] - chunk_lims[chunk_idx];
                    // reset tmp buffers for this chunk (faiss may not fully overwrite when nb < k)
                    std::fill(tmp_labels.begin(), tmp_labels.end(), -1);
                    std::fill(tmp_distances.begin(), tmp_distances.end(),
                              larger_is_closer ? std::numeric_limits<float>::min() : std::numeric_limits<float>::max());

                    const auto& chunk_bitset = chunk_bitsets[chunk_idx];

                    std::vector<size_t> tmp_base_lims = {0, num_base_vectors};
                    auto tmp_base_el_offset = EmbListOffset(tmp_base_lims);

                    auto cur_base = (static_cast<const DataType* const*>(base_tensor))[chunk_idx];

                    RETURN_IF_ERROR(brute_force_emb_list_impl<DataType>(
                        xq, query_el_idx, 0, cur_base, tmp_labels.data(), tmp_distances.data(), k, dim,
                        tmp_base_el_offset, query_el_offset, el_metric_type, el_sub_metric_type, chunk_bitset, cfg,
                        xb_id_offset + chunk_idx));

                    // merge chunk-topk results to heap
                    for (int j = 0; j < k; j++) {
                        auto id = tmp_labels[j];
                        if (id < 0) {
                            continue;
                        }
                        auto distance = tmp_distances[j];
                        if (larger_is_closer) {
                            if (minheap.size() < static_cast<size_t>(k)) {
                                minheap.emplace(id, distance);
                            } else {
                                if (distance > minheap.top().val) {
                                    minheap.pop();
                                    minheap.emplace(id, distance);
                                }
                            }
                        } else {
                            if (maxheap.size() < static_cast<size_t>(k)) {
                                maxheap.emplace(id, distance);
                            } else {
                                if (distance < maxheap.top().val) {
                                    maxheap.pop();
                                    maxheap.emplace(id, distance);
                                }
                            }
                        }
                    }
                }

                if (larger_is_closer) {
                    size_t real_el_k = minheap.size();
                    for (size_t j = 0; j < real_el_k; j++) {
                        auto& a = minheap.top();
                        ids[k * query_el_idx + real_el_k - j - 1] = a.id;
                        dis[k * query_el_idx + real_el_k - j - 1] = a.val;
                        minheap.pop();
                    }
                    for (size_t j = real_el_k; std::cmp_less(j, k); j++) {
                        ids[k * query_el_idx + j] = -1;
                        dis[k * query_el_idx + j] = std::numeric_limits<float>::min();
                    }
                } else {
                    size_t real_el_k = maxheap.size();
                    for (size_t j = 0; j < real_el_k; j++) {
                        auto& a = maxheap.top();
                        ids[k * query_el_idx + real_el_k - j - 1] = a.id;
                        dis[k * query_el_idx + real_el_k - j - 1] = a.val;
                        maxheap.pop();
                    }
                    for (size_t j = real_el_k; std::cmp_less(j, k); j++) {
                        ids[k * query_el_idx + j] = -1;
                        dis[k * query_el_idx + j] = std::numeric_limits<float>::max();
                    }
                }

                return Status::success;
            }));
        }
        RETURN_IF_ERROR(WaitAllSuccess(futs));
    }
    return Status::success;
}

/** knowhere wrapper API to call faiss brute force range search for all metric types
 */
template <typename DataType>
expected<DataSetPtr>
BruteForceRangeSearchImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                          const BitsetView& bitset_, milvus::OpContext* op_context) {
    DataSetPtr query(query_dataset);
    auto xb = base_dataset->GetTensor();
    auto nb = base_dataset->GetRows();
    auto dim = base_dataset->GetDim();
    auto xb_id_offset = base_dataset->GetTensorBeginId();
    BitsetView bitset = bitset_;
    PrepareBitsetForInternalRange(bitset, nb, static_cast<size_t>(xb_id_offset));
    auto xq = query_dataset->GetTensor();
    auto nq = query_dataset->GetRows();

    BruteForceConfig cfg;
    std::string msg;
    auto status = Config::Load(cfg, config, knowhere::RANGE_SEARCH, &msg);
    if (status != Status::success) {
        return expected<DataSetPtr>::Err(status, std::move(msg));
    }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto span = knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf range search", op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, cfg.metric_type.value());
        span_ptr->SetAttribute(meta::RADIUS, cfg.radius.value());
        if (cfg.range_filter.value() != defaultRangeFilter) {
            span_ptr->SetAttribute(meta::RANGE_FILTER, cfg.range_filter.value());
        }
        span_ptr->SetAttribute(meta::ROWS, nb);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif

    std::string metric_str = cfg.metric_type.value();
    const bool is_bm25 = IsMetricType(metric_str, metric::BM25);

    faiss::MetricType faiss_metric_type;
    sparse::DocValueComputer<float> sparse_computer;
    if constexpr (!std::is_same_v<DataType, knowhere::sparse::SparseRow<float>>) {
        auto result = Str2FaissMetricType(metric_str);
        if (result.error() != Status::success) {
            return expected<DataSetPtr>::Err(result.error(), result.what());
        }
        faiss_metric_type = result.value();
    } else {
        auto computer_or = GetDocValueComputer<float>(cfg);
        if (!computer_or.has_value()) {
            return expected<DataSetPtr>::Err(computer_or.error(), computer_or.what());
        }
        sparse_computer = computer_or.value();
    }

    bool is_cosine = IsMetricType(metric_str, metric::COSINE);

    const bool the_larger_the_closer = IsMetricType(metric_str, metric::IP) ||
                                       IsMetricType(metric_str, metric::COSINE) ||
                                       IsMetricType(metric_str, metric::BM25);
    auto radius = cfg.radius.value();
    float range_filter = cfg.range_filter.value();

    auto pool = ThreadPool::GetGlobalSearchThreadPool();
    // some check for minhash metric
    if (metric_str == metric::MHJACCARD) {
        return expected<DataSetPtr>::Err(Status::not_implemented, "minhash not support range search.");
    }

    std::vector<std::vector<int64_t>> result_id_array(nq);
    std::vector<std::vector<float>> result_dist_array(nq);

    std::unique_ptr<float[]> inv_norms = is_cosine ? GetInverseVecNorms<DataType>(base_dataset) : nullptr;
    std::vector<folly::Future<Status>> futs;
    futs.reserve(nq);
    for (int i = 0; i < nq; ++i) {
        futs.emplace_back(pool->push([&, index = i] {
            knowhere::checkCancellation(op_context);
            if constexpr (std::is_same_v<DataType, knowhere::sparse::SparseRow<float>>) {
                auto cur_query = static_cast<const sparse::SparseRow<float>*>(xq) + index;
                auto xb_sparse = static_cast<const sparse::SparseRow<float>*>(xb);
                std::set<std::pair<float, int64_t>, std::greater<>> result;
                for (int j = 0; j < nb; ++j) {
                    // j is the chunk-local backend id tested by BitsetView.
                    if (!bitset.empty() && bitset.test(j)) {
                        continue;
                    }
                    float row_sum = 0;
                    if (is_bm25) {
                        for (size_t k = 0; k < xb_sparse[j].size(); ++k) {
                            auto [d, v] = xb_sparse[j][k];
                            row_sum += v;
                        }
                    }
                    auto dist = cur_query->dot(xb_sparse[j], sparse_computer, row_sum);
                    if (dist > radius && dist <= range_filter) {
                        result.insert({dist, j});
                    }
                }
                result_id_array[index].reserve(result.size());
                result_dist_array[index].reserve(result.size());
                for (auto& [dist, id] : result) {
                    result_id_array[index].push_back(id);
                    result_dist_array[index].push_back(dist);
                }
                return Status::success;
            } else {
                // else not sparse:
                ThreadPool::ScopedSearchOmpSetter setter(1);
                faiss::RangeSearchResult res(1);

                BitsetViewIDSelector bw_idselector(bitset);
                faiss::IDSelector* id_selector = (bitset.empty()) ? nullptr : &bw_idselector;
                switch (faiss_metric_type) {
                    case faiss::METRIC_L2: {
                        [[maybe_unused]] auto cur_query = static_cast<const DataType*>(xq) + dim * index;
                        if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                            faiss::cppcontrib::knowhere::range_search_L2sqr(cur_query, static_cast<const float*>(xb),
                                                                            dim, 1, nb, radius, &res, id_selector);
                        } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                            faiss::cppcontrib::knowhere::range_search_L2sqr_typed(
                                cur_query, static_cast<const DataType*>(xb), dim, 1, nb, radius, &res, id_selector);
                        } else {
                            LOG_KNOWHERE_ERROR_ << "Metric L2 not supported for current vector type";
                            return Status::faiss_inner_error;
                        }
                        break;
                    }
                    case faiss::METRIC_INNER_PRODUCT: {
                        [[maybe_unused]] auto cur_query = static_cast<const DataType*>(xq) + dim * index;
                        if (is_cosine) {
                            if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                auto copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                                faiss::cppcontrib::knowhere::range_search_cosine(
                                    copied_query.get(), static_cast<const float*>(xb), inv_norms.get(), dim, 1, nb,
                                    radius, &res, id_selector);
                            } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                // normalize query vector may cause precision loss, so div query norms in apply function
                                faiss::cppcontrib::knowhere::range_search_cosine_typed(
                                    cur_query, static_cast<const DataType*>(xb), inv_norms.get(), dim, 1, nb, radius,
                                    &res, id_selector);
                            } else {
                                LOG_KNOWHERE_ERROR_ << "Metric COSINE not supported for current vector type";
                                return Status::faiss_inner_error;
                            }
                        } else {
                            if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                faiss::cppcontrib::knowhere::range_search_inner_product(
                                    cur_query, static_cast<const DataType*>(xb), dim, 1, nb, radius, &res, id_selector);
                            } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                faiss::cppcontrib::knowhere::range_search_inner_product_typed(
                                    cur_query, static_cast<const DataType*>(xb), dim, 1, nb, radius, &res, id_selector);
                            } else {
                                LOG_KNOWHERE_ERROR_ << "Metric IP not supported for current vector type";
                                return Status::faiss_inner_error;
                            }
                        }
                        break;
                    }
                    case faiss::METRIC_Jaccard: {
                        auto cur_query = static_cast<const uint8_t*>(xq) + (dim / 8) * index;
                        faiss::cppcontrib::knowhere::binary_range_search<faiss::CMin<float, int64_t>, float>(
                            faiss::METRIC_Jaccard, cur_query, static_cast<const uint8_t*>(xb), 1, nb, radius, dim / 8,
                            &res, id_selector);
                        break;
                    }
                    case faiss::METRIC_Hamming: {
                        auto cur_query = static_cast<const uint8_t*>(xq) + (dim / 8) * index;
                        faiss::cppcontrib::knowhere::binary_range_search<faiss::CMin<int, int64_t>, int>(
                            faiss::METRIC_Hamming, cur_query, static_cast<const uint8_t*>(xb), 1, nb,
                            static_cast<int>(radius), dim / 8, &res, id_selector);
                        break;
                    }
                    default: {
                        LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << cfg.metric_type.value();
                        return Status::invalid_metric_type;
                    }
                }
                auto elem_cnt = res.lims[1];
                result_dist_array[index].resize(elem_cnt);
                result_id_array[index].resize(elem_cnt);
                for (size_t j = 0; j < elem_cnt; j++) {
                    result_dist_array[index][j] = res.distances[j];
                    result_id_array[index][j] = res.labels[j];
                }
                if (cfg.range_filter.value() != defaultRangeFilter) {
                    FilterRangeSearchResultForOneNq(result_dist_array[index], result_id_array[index],
                                                    faiss_metric_type == faiss::METRIC_INNER_PRODUCT, radius,
                                                    range_filter);
                }
                return Status::success;
            }
        }));
    }
    auto ret = WaitAllSuccess(futs);
    if (ret != Status::success) {
        return expected<DataSetPtr>::Err(ret, "failed to brute force search");
    }

    auto map_status = MapResultIdArray(result_id_array, bitset, xb_id_offset);
    if (map_status != Status::success) {
        return expected<DataSetPtr>::Err(map_status, "failed to map brute force range search result ids");
    }
    auto range_search_result =
        GetRangeSearchResult(result_dist_array, result_id_array, the_larger_the_closer, nq, radius, range_filter);
    auto res = GenResultDataSet(nq, std::move(range_search_result));

    return res;
}

Status
SearchSparseWithBufImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, sparse::label_t* labels,
                        float* distances, const Json& config, BitsetView bitset, milvus::OpContext* op_context) {
    auto base = static_cast<const sparse::SparseRow<float>*>(base_dataset->GetTensor());
    auto rows = base_dataset->GetRows();
    auto xb_id_offset = base_dataset->GetTensorBeginId();
    const bool enumerate_sorted = bitset.enumerable() && xb_id_offset >= 0;
    const int32_t* sorted_begin = nullptr;
    const int32_t* sorted_end = nullptr;
    if (enumerate_sorted) {
        const int32_t* all_valid = bitset.sorted_valid_ids();
        const size_t all_valid_cnt = bitset.sorted_valid_count();
        const size_t pub_begin = static_cast<size_t>(xb_id_offset);
        const size_t pub_end = pub_begin + static_cast<size_t>(rows);
        sorted_begin = all_valid;
        sorted_end = all_valid;
        if (all_valid_cnt > 0 && pub_begin <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            sorted_begin = std::lower_bound(all_valid, all_valid + all_valid_cnt, static_cast<int32_t>(pub_begin));
            const int32_t clamp_end = pub_end > static_cast<size_t>(std::numeric_limits<int32_t>::max())
                                          ? std::numeric_limits<int32_t>::max()
                                          : static_cast<int32_t>(pub_end);
            sorted_end = (pub_end > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
                             ? (all_valid + all_valid_cnt)
                             : std::lower_bound(sorted_begin, all_valid + all_valid_cnt, clamp_end);
        }
    } else {
        PrepareBitsetForInternalRange(bitset, rows, static_cast<size_t>(xb_id_offset));
    }

    auto xq = static_cast<const sparse::SparseRow<float>*>(query_dataset->GetTensor());
    auto nq = query_dataset->GetRows();

    BruteForceConfig cfg;
    std::string msg;
    auto status = Config::Load(cfg, config, knowhere::SEARCH, &msg);
    if (status != Status::success) {
        LOG_KNOWHERE_ERROR_ << "Failed to load config, msg is: " << msg;
        return status;
    }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto dim = base_dataset->GetDim();
    auto span =
        knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf search sparse with buf", op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, cfg.metric_type.value());
        span_ptr->SetAttribute(meta::TOPK, cfg.k.value());
        span_ptr->SetAttribute(meta::ROWS, rows);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif

    std::string metric_str = cfg.metric_type.value();
    const bool is_bm25 = IsMetricType(metric_str, metric::BM25);

    auto computer_or = GetDocValueComputer<float>(cfg);
    if (!computer_or.has_value()) {
        return computer_or.error();
    }
    auto computer = computer_or.value();

    int topk = cfg.k.value();
    std::fill(distances, distances + nq * topk, std::numeric_limits<float>::quiet_NaN());
    std::fill(labels, labels + nq * topk, -1);

    auto pool = ThreadPool::GetGlobalSearchThreadPool();
    std::vector<folly::Future<folly::Unit>> futs;
    futs.reserve(nq);
    for (int64_t i = 0; i < nq; ++i) {
        futs.emplace_back(pool->push([&, index = i] {
            knowhere::checkCancellation(op_context);
            auto cur_labels = labels + topk * index;
            auto cur_distances = distances + topk * index;

            const auto& row = xq[index];
            if (row.size() == 0) {
                return;
            }
            ResultMinHeap<float, int64_t> heap(topk);
            if (enumerate_sorted) {
                for (const int32_t* it = sorted_begin; it != sorted_end; ++it) {
                    const int64_t pub_id = static_cast<int64_t>(*it);
                    const int64_t j = pub_id - xb_id_offset;
                    float row_sum = 0;
                    if (is_bm25) {
                        for (size_t k = 0; k < base[j].size(); ++k) {
                            auto [d, v] = base[j][k];
                            row_sum += v;
                        }
                    }
                    float dist = row.dot(base[j], computer, row_sum);
                    if (dist > 0) {
                        heap.Push(dist, pub_id);
                    }
                }
            } else {
                for (int64_t j = 0; j < rows; ++j) {
                    if (!bitset.empty() && bitset.test(j)) {
                        continue;
                    }
                    float row_sum = 0;
                    if (is_bm25) {
                        for (size_t k = 0; k < base[j].size(); ++k) {
                            auto [d, v] = base[j][k];
                            row_sum += v;
                        }
                    }
                    float dist = row.dot(base[j], computer, row_sum);
                    if (dist > 0) {
                        heap.Push(dist, j);
                    }
                }
            }
            heap.Finalize();
            const auto& results = heap.Results();
            for (size_t j = 0; j < results.size(); ++j) {
                cur_distances[j] = results[j].first;
                cur_labels[j] = results[j].second;
            }
        }));
    }
    WaitAllSuccess(futs);
    if (!enumerate_sorted) {
        RETURN_IF_ERROR(MapResultIds(labels, nq * topk, bitset, xb_id_offset));
    }

    return Status::success;
}

expected<DataSetPtr>
BruteForceSearchSparseImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                           const BitsetView& bitset, milvus::OpContext* op_context) {
    auto nq = query_dataset->GetRows();
    BruteForceConfig cfg;
    std::string msg;
    auto status = Config::Load(cfg, config, knowhere::SEARCH, &msg);
    if (status != Status::success) {
        return expected<DataSetPtr>::Err(status, msg);
    }

    int topk = cfg.k.value();
    auto labels = std::make_unique<sparse::label_t[]>(nq * topk);
    auto distances = std::make_unique<float[]>(nq * topk);

    auto search_status =
        SearchSparseWithBufImpl(base_dataset, query_dataset, labels.get(), distances.get(), config, bitset, op_context);
    if (search_status != Status::success) {
        return expected<DataSetPtr>::Err(search_status, "sparse search failed");
    }
    return GenResultDataSet(nq, topk, std::move(labels), std::move(distances));
}

template <typename DataType>
expected<std::vector<IndexNode::IteratorPtr>>
BruteForceAnnIteratorImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                          const BitsetView& bitset_, bool use_knowhere_search_pool, milvus::OpContext* op_context) {
    auto base_is_chunk = base_dataset->GetIsChunk();
    if (base_is_chunk) {
        return BruteForceAnnIteratorOnChunkImpl<DataType>(base_dataset, query_dataset, config, bitset_,
                                                          use_knowhere_search_pool, op_context);
    }
    auto nb = base_dataset->GetRows();
    auto dim = base_dataset->GetDim();
    auto nq = query_dataset->GetRows();
    BruteForceConfig cfg;
    std::string msg;
    auto status = Config::Load(cfg, config, knowhere::ITERATOR, &msg);
    if (status != Status::success) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(status, msg);
    }
    std::string metric_str = cfg.metric_type.value();
    auto result = Str2FaissMetricType(metric_str);
    if (result.error() != Status::success) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(result.error(), result.what());
    }

    // some check for minhash metric
    if (metric_str == metric::MHJACCARD) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::not_implemented,
                                                                  "minhash does not support iterator.");
    }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto span = knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf ann iterator initialization",
                                                                       op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, cfg.metric_type.value());
        span_ptr->SetAttribute(meta::ROWS, nb);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif
    faiss::MetricType faiss_metric_type = result.value();
    bool is_cosine = IsMetricType(metric_str, metric::COSINE);
    bool larger_is_closer = true;
    if (IsMetricType(metric_str, metric::L2) || IsMetricType(metric_str, metric::HAMMING) ||
        IsMetricType(metric_str, metric::JACCARD)) {
        larger_is_closer = false;
    }
    auto vec = std::vector<IndexNode::IteratorPtr>(nq, nullptr);
    std::shared_ptr<float[]> inv_norms = GetInverseVecNorms<DataType>(base_dataset);
    auto bitset_state = std::make_shared<PreparedBitsetState>();
    auto xb_id_offset = base_dataset->GetTensorBeginId();
    bitset_state->bitset = bitset_;
    PrepareBitsetForInternalRange(bitset_state->bitset, nb, static_cast<size_t>(xb_id_offset));

    try {
        for (int i = 0; i < nq; ++i) {
            // Heavy computations with `compute_dist_func` will be deferred until the first call to 'Iterator->Next()'.
            auto compute_dist_func = [=]() -> std::vector<DistId> {
                auto xb = base_dataset->GetTensor();
                auto xq = query_dataset->GetTensor();
                BitsetViewIDSelector bw_idselector(bitset_state->bitset);
                [[maybe_unused]] faiss::IDSelector* id_selector =
                    !bitset_state->bitset.empty() ? &bw_idselector : nullptr;
                auto max_dis =
                    larger_is_closer ? std::numeric_limits<float>::lowest() : std::numeric_limits<float>::max();
                std::vector<DistId> distances_ids(nb, {-1, max_dis});
                auto code_size = dim;
                if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                    code_size = (dim + 7) / 8;
                }
                [[maybe_unused]] auto cur_query = static_cast<const DataType*>(xq) + code_size * i;
                switch (faiss_metric_type) {
                    case faiss::METRIC_L2: {
                        if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                            faiss::cppcontrib::knowhere::all_L2sqr(cur_query, static_cast<const float*>(xb), dim, 1, nb,
                                                                   distances_ids, nullptr, id_selector);
                        } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                            faiss::cppcontrib::knowhere::all_L2sqr_typed(cur_query, static_cast<const DataType*>(xb),
                                                                         dim, 1, nb, distances_ids, nullptr,
                                                                         id_selector);
                        } else {
                            std::string err_msg = "Metric L2 not supported for current vector type";
                            LOG_KNOWHERE_ERROR_ << err_msg;
                            KNOWHERE_THROW_MSG(err_msg);
                        }
                        break;
                    }
                    case faiss::METRIC_INNER_PRODUCT: {
                        if (is_cosine) {
                            if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                auto copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                                faiss::cppcontrib::knowhere::all_cosine(copied_query.get(),
                                                                        static_cast<const float*>(xb), inv_norms.get(),
                                                                        dim, 1, nb, distances_ids, id_selector);
                            } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                // normalize query vector may cause precision loss, so div query norms in apply function
                                faiss::cppcontrib::knowhere::all_cosine_typed(
                                    cur_query, static_cast<const DataType*>(xb), inv_norms.get(), dim, 1, nb,
                                    distances_ids, id_selector);
                            } else {
                                std::string err_msg = "Metric COSINE not supported for current vector type";
                                LOG_KNOWHERE_ERROR_ << err_msg;
                                KNOWHERE_THROW_MSG(err_msg);
                            }
                        } else {
                            if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                faiss::cppcontrib::knowhere::all_inner_product(cur_query, static_cast<const float*>(xb),
                                                                               dim, 1, nb, distances_ids, id_selector);
                            } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                faiss::cppcontrib::knowhere::all_inner_product_typed(
                                    cur_query, static_cast<const DataType*>(xb), dim, 1, nb, distances_ids,
                                    id_selector);
                            } else {
                                std::string err_msg = "Metric IP not supported for current vector type";
                                LOG_KNOWHERE_ERROR_ << err_msg;
                                KNOWHERE_THROW_MSG(err_msg);
                            }
                        }
                        break;
                    }
                    case faiss::METRIC_Hamming: {
                        if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                            std::vector<int32_t> distances(nb, std::numeric_limits<int32_t>::max());
                            faiss::cppcontrib::knowhere::all_hamming_distances(
                                cur_query, static_cast<const DataType*>(xb), code_size, 1, nb, distances.data(),
                                id_selector);
                            for (int j = 0; j < nb; ++j) {
                                if (distances[j] == std::numeric_limits<int32_t>::max()) {
                                    distances_ids[j] = {-1, max_dis};
                                } else {
                                    distances_ids[j] = {j, static_cast<float>(distances[j])};
                                }
                            }
                        } else {
                            std::string err_msg = "Metric HAMMING not supported for current vector type";
                            LOG_KNOWHERE_ERROR_ << err_msg;
                            KNOWHERE_THROW_MSG(err_msg);
                        }
                        break;
                    }
                    case faiss::METRIC_Jaccard: {
                        if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                            std::vector<float> distances(nb, max_dis);
                            faiss::cppcontrib::knowhere::all_jaccard_distances(
                                cur_query, static_cast<const DataType*>(xb), code_size, 1, nb, distances.data(),
                                id_selector);
                            for (int j = 0; j < nb; ++j) {
                                if (distances[j] == std::numeric_limits<float>::infinity()) {
                                    distances_ids[j] = {-1, max_dis};
                                } else {
                                    distances_ids[j] = {j, distances[j]};
                                }
                            }
                        } else {
                            std::string err_msg = "Metric JACCARD not supported for current vector type";
                            LOG_KNOWHERE_ERROR_ << err_msg;
                            KNOWHERE_THROW_MSG(err_msg);
                        }
                        break;
                    }
                    default: {
                        std::string err_msg = "Invalid metric type: " + cfg.metric_type.value();
                        LOG_KNOWHERE_ERROR_ << err_msg;
                        KNOWHERE_THROW_MSG(err_msg);
                    }
                }
                MapDistIdsOrThrow(distances_ids, bitset_state->bitset, xb_id_offset);
                return distances_ids;
            };
            vec[i] = std::make_shared<PrecomputedDistanceIterator>(compute_dist_func, larger_is_closer,
                                                                   use_knowhere_search_pool);
        }
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::brute_force_inner_error, e.what());
    }

    return vec;
}

template <typename DataType>
expected<std::vector<IndexNode::IteratorPtr>>
BruteForceAnnIteratorOnChunkImpl(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                                 const BitsetView& bitset_, bool use_knowhere_search_pool,
                                 milvus::OpContext* op_context) {
    auto base_is_chunk = base_dataset->GetIsChunk();
    if (!base_is_chunk) {
        LOG_KNOWHERE_ERROR_ << "Base dataset is not chunk, should NOT use it.";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args, "Base dataset is not chunk");
    }
    // check base is emb_list (has lims)
    auto chunk_lims = base_dataset->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    auto base_is_emb_list = chunk_lims != nullptr;
    if (!base_is_emb_list) {
        LOG_KNOWHERE_ERROR_ << "chunk dataset should have lims.";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                  "chunk dataset should have lims");
    }

    BruteForceConfig cfg;
    std::string msg;
    auto load_config_status = Config::Load(cfg, config, knowhere::ITERATOR, &msg);
    if (load_config_status != Status::success) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(load_config_status, msg);
    }

    std::string metric_str = cfg.metric_type.value();
    auto el_metric_type_or = get_el_metric_type(metric_str);
    bool metric_is_emb_list = el_metric_type_or.has_value();

    if (metric_is_emb_list) {
        LOG_KNOWHERE_ERROR_ << "Current ann_iterator is not support emb_list";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                  "query dataset should have lims");
    }

    if (metric_str == metric::MHJACCARD) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::not_implemented,
                                                                  "minhash does not support iterator.");
    }

    bool larger_is_closer = true;
    if (IsMetricType(metric_str, metric::L2) || IsMetricType(metric_str, metric::HAMMING) ||
        IsMetricType(metric_str, metric::JACCARD)) {
        larger_is_closer = false;
    }

    auto num_chunk = base_dataset->GetNumChunk();
    auto num_total_vectors = base_dataset->GetRows();
    if (std::cmp_not_equal(num_total_vectors, chunk_lims[num_chunk])) {
        LOG_KNOWHERE_ERROR_ << "the num_rows should be equal to the last element of chunk_lims";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::invalid_args, "the num_rows should be equal to the last element of chunk_lims");
    }

    auto dim = base_dataset->GetDim();
    auto nq = query_dataset->GetRows();

    auto faiss_metric_type_or = Str2FaissMetricType(metric_str);
    if (faiss_metric_type_or.error() != Status::success) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(faiss_metric_type_or.error(),
                                                                  faiss_metric_type_or.what());
    }
    faiss::MetricType faiss_metric_type = faiss_metric_type_or.value();
    bool is_cosine = IsMetricType(metric_str, metric::COSINE);
    auto vec = std::vector<IndexNode::IteratorPtr>(nq, nullptr);
    std::shared_ptr<float[]> inv_norms = GetInverseVecNorms<DataType>(base_dataset);
    auto bitset_state = std::make_shared<PreparedBitsetState>();
    auto xb_id_offset = base_dataset->GetTensorBeginId();
    bitset_state->bitset = bitset_;
    if (bitset_state->bitset.is_sorted_list()) {
        bitset_state->bitset.EnsureDense();
    }
    bitset_state->chunk_bitsets.resize(num_chunk);
    for (int chunk_idx = 0; chunk_idx < num_chunk; ++chunk_idx) {
        const size_t num_base_vectors = chunk_lims[chunk_idx + 1] - chunk_lims[chunk_idx];
        bitset_state->chunk_bitsets[chunk_idx] = bitset_state->bitset;
        auto window_status =
            UseOutIdsWindow(bitset_state->chunk_bitsets[chunk_idx], chunk_lims[chunk_idx], num_base_vectors);
        if (window_status != Status::success) {
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(window_status,
                                                                      "failed to prepare brute-force out id map");
        }
        PrepareBitsetForInternalRange(bitset_state->chunk_bitsets[chunk_idx], num_base_vectors,
                                      static_cast<size_t>(xb_id_offset) + chunk_lims[chunk_idx]);
    }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto span = knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf ann iterator initialization",
                                                                       op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, cfg.metric_type.value());
        span_ptr->SetAttribute(meta::ROWS, num_total_vectors);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif

    try {
        for (int i = 0; i < nq; ++i) {
            // Heavy computations with `compute_dist_func` will be deferred until the first call to 'Iterator->Next()'.
            auto compute_dist_func = [=]() -> std::vector<DistId> {
                auto chunk_tensor = static_cast<const DataType* const*>(base_dataset->GetTensor());
                auto xq = query_dataset->GetTensor();

                auto max_dis =
                    larger_is_closer ? std::numeric_limits<float>::lowest() : std::numeric_limits<float>::max();
                std::vector<DistId> distances_ids(num_total_vectors, {-1, max_dis});
                auto code_size = dim;
                if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                    code_size = (dim + 7) / 8;
                }
                [[maybe_unused]] auto cur_query = static_cast<const DataType*>(xq) + code_size * i;

                for (int chunk_idx = 0; chunk_idx < num_chunk; chunk_idx++) {
                    const size_t num_base_vectors = chunk_lims[chunk_idx + 1] - chunk_lims[chunk_idx];
                    auto xb = chunk_tensor[chunk_idx];

                    const auto& chunk_bitset = bitset_state->chunk_bitsets[chunk_idx];
                    BitsetViewIDSelector bw_idselector(chunk_bitset);
                    [[maybe_unused]] faiss::IDSelector* id_selector = !chunk_bitset.empty() ? &bw_idselector : nullptr;
                    std::vector<DistId> chunk_distances_ids(num_base_vectors, {-1, max_dis});

                    switch (faiss_metric_type) {
                        case faiss::METRIC_L2: {
                            if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                faiss::cppcontrib::knowhere::all_L2sqr(cur_query, static_cast<const float*>(xb), dim, 1,
                                                                       num_base_vectors, chunk_distances_ids, nullptr,
                                                                       id_selector);
                            } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                faiss::cppcontrib::knowhere::all_L2sqr_typed(
                                    cur_query, static_cast<const DataType*>(xb), dim, 1, num_base_vectors,
                                    chunk_distances_ids, nullptr, id_selector);
                            } else {
                                std::string err_msg = "Metric L2 not supported for current vector type";
                                LOG_KNOWHERE_ERROR_ << err_msg;
                                KNOWHERE_THROW_MSG(err_msg);
                            }
                            CopyMappedChunkDistIds(distances_ids, chunk_lims[chunk_idx], chunk_distances_ids,
                                                   chunk_bitset,
                                                   xb_id_offset + static_cast<int64_t>(chunk_lims[chunk_idx]));
                            break;
                        }
                        case faiss::METRIC_INNER_PRODUCT: {
                            if (is_cosine) {
                                auto chunk_inv_norms = inv_norms ? inv_norms.get() + chunk_lims[chunk_idx] : nullptr;
                                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                    auto copied_query = CopyAndNormalizeVecs(cur_query, 1, dim);
                                    faiss::cppcontrib::knowhere::all_cosine(
                                        copied_query.get(), static_cast<const float*>(xb), chunk_inv_norms, dim, 1,
                                        num_base_vectors, chunk_distances_ids, id_selector);
                                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                    // normalize query vector may cause precision loss, so div query norms in apply
                                    // function
                                    faiss::cppcontrib::knowhere::all_cosine_typed(
                                        cur_query, static_cast<const DataType*>(xb), chunk_inv_norms, dim, 1,
                                        num_base_vectors, chunk_distances_ids, id_selector);
                                } else {
                                    std::string err_msg = "Metric COSINE not supported for current vector type";
                                    LOG_KNOWHERE_ERROR_ << err_msg;
                                    KNOWHERE_THROW_MSG(err_msg);
                                }
                                CopyMappedChunkDistIds(distances_ids, chunk_lims[chunk_idx], chunk_distances_ids,
                                                       chunk_bitset,
                                                       xb_id_offset + static_cast<int64_t>(chunk_lims[chunk_idx]));
                            } else {
                                if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
                                    faiss::cppcontrib::knowhere::all_inner_product(
                                        cur_query, static_cast<const float*>(xb), dim, 1, num_base_vectors,
                                        chunk_distances_ids, id_selector);
                                } else if constexpr (KnowhereLowPrecisionTypeCheck<DataType>::value) {
                                    faiss::cppcontrib::knowhere::all_inner_product_typed(
                                        cur_query, static_cast<const DataType*>(xb), dim, 1, num_base_vectors,
                                        chunk_distances_ids, id_selector);
                                } else {
                                    std::string err_msg = "Metric IP not supported for current vector type";
                                    LOG_KNOWHERE_ERROR_ << err_msg;
                                    KNOWHERE_THROW_MSG(err_msg);
                                }
                                CopyMappedChunkDistIds(distances_ids, chunk_lims[chunk_idx], chunk_distances_ids,
                                                       chunk_bitset,
                                                       xb_id_offset + static_cast<int64_t>(chunk_lims[chunk_idx]));
                            }
                            break;
                        }
                        case faiss::METRIC_Hamming: {
                            if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                                std::vector<int32_t> distances(num_base_vectors, max_dis);
                                faiss::cppcontrib::knowhere::all_hamming_distances(
                                    cur_query, static_cast<const DataType*>(xb), code_size, 1, num_base_vectors,
                                    distances.data(), id_selector);
                                for (size_t j = 0; j < num_base_vectors; ++j) {
                                    if (distances[j] == std::numeric_limits<int32_t>::max()) {
                                        distances_ids[chunk_lims[chunk_idx] + j].id = -1;
                                        distances_ids[chunk_lims[chunk_idx] + j].val = max_dis;
                                    } else {
                                        auto global_id = static_cast<int64_t>(j);
                                        MapOneResultIdOrThrow(
                                            global_id, chunk_bitset,
                                            xb_id_offset + static_cast<int64_t>(chunk_lims[chunk_idx]));
                                        distances_ids[chunk_lims[chunk_idx] + j].id = global_id;
                                        distances_ids[chunk_lims[chunk_idx] + j].val = static_cast<float>(distances[j]);
                                    }
                                }
                            } else {
                                std::string err_msg = "Metric HAMMING not supported for current vector type";
                                LOG_KNOWHERE_ERROR_ << err_msg;
                                KNOWHERE_THROW_MSG(err_msg);
                            }
                            break;
                        }
                        case faiss::METRIC_Jaccard: {
                            if constexpr (std::is_same_v<DataType, knowhere::bin1>) {
                                std::vector<float> distances(num_base_vectors, max_dis);
                                faiss::cppcontrib::knowhere::all_jaccard_distances(
                                    cur_query, static_cast<const DataType*>(xb), code_size, 1, num_base_vectors,
                                    distances.data(), id_selector);
                                for (size_t j = 0; j < num_base_vectors; ++j) {
                                    if (distances[j] == std::numeric_limits<float>::infinity()) {
                                        distances_ids[chunk_lims[chunk_idx] + j].id = -1;
                                        distances_ids[chunk_lims[chunk_idx] + j].val = max_dis;
                                    } else {
                                        auto global_id = static_cast<int64_t>(j);
                                        MapOneResultIdOrThrow(
                                            global_id, chunk_bitset,
                                            xb_id_offset + static_cast<int64_t>(chunk_lims[chunk_idx]));
                                        distances_ids[chunk_lims[chunk_idx] + j].id = global_id;
                                        distances_ids[chunk_lims[chunk_idx] + j].val = distances[j];
                                    }
                                }
                            } else {
                                std::string err_msg = "Metric JACCARD not supported for current vector type";
                                LOG_KNOWHERE_ERROR_ << err_msg;
                                KNOWHERE_THROW_MSG(err_msg);
                            }
                            break;
                        }
                        default: {
                            std::string err_msg = "Invalid metric type: " + cfg.metric_type.value();
                            LOG_KNOWHERE_ERROR_ << err_msg;
                            KNOWHERE_THROW_MSG(err_msg);
                        }
                    }
                }
                return distances_ids;
            };
            vec[i] = std::make_shared<PrecomputedDistanceIterator>(compute_dist_func, larger_is_closer,
                                                                   use_knowhere_search_pool);
        }
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::brute_force_inner_error, e.what());
    }

    return vec;
}

template <>
expected<std::vector<IndexNode::IteratorPtr>>
BruteForceAnnIteratorImpl<knowhere::sparse::SparseRow<float>>(const DataSetPtr base_dataset,
                                                              const DataSetPtr query_dataset, const Json& config,
                                                              const BitsetView& bitset, bool use_knowhere_search_pool,
                                                              milvus::OpContext* op_context) {
    auto rows = base_dataset->GetRows();
    auto nq = query_dataset->GetRows();

    BruteForceConfig cfg;
    std::string msg;
    auto status = Config::Load(cfg, config, knowhere::ITERATOR, &msg);
    if (status != Status::success) {
        LOG_KNOWHERE_ERROR_ << "Failed to load config: " << msg;
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            status, "Failed to brute force search sparse for iterator: failed to load config: " + msg);
    }

    std::string metric_str = cfg.metric_type.value();

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    // LCOV_EXCL_START
    auto dim = base_dataset->GetDim();
    auto span = knowhere::tracer::StartMilvusSpanFromOpContextOrConfig("knowhere bf iterator sparse", op_context, cfg);
    auto span_ptr = span != nullptr ? span->GetSpan() : milvus::tracer::SpanPtr{};
    if (span_ptr != nullptr) {
        span_ptr->SetAttribute(meta::METRIC_TYPE, metric_str);
        span_ptr->SetAttribute(meta::ROWS, rows);
        span_ptr->SetAttribute(meta::DIM, dim);
        span_ptr->SetAttribute(meta::NQ, nq);
    }
    // LCOV_EXCL_STOP
#endif

    const bool is_bm25 = IsMetricType(metric_str, metric::BM25);

    auto computer_or = GetDocValueComputer<float>(cfg);
    if (!computer_or.has_value()) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(computer_or.error(), computer_or.what());
    }
    auto computer = computer_or.value();

    auto vec = std::vector<IndexNode::IteratorPtr>(nq, nullptr);
    auto bitset_state = std::make_shared<PreparedBitsetState>();
    auto xb_id_offset = base_dataset->GetTensorBeginId();
    bitset_state->bitset = bitset;
    PrepareBitsetForInternalRange(bitset_state->bitset, rows, static_cast<size_t>(xb_id_offset));
    try {
        for (int64_t i = 0; i < nq; ++i) {
            // Heavy computations with `compute_dist_func` will be deferred until the first call to 'Iterator->Next()'.
            auto compute_dist_func = [=]() -> std::vector<DistId> {
                auto xq = static_cast<const sparse::SparseRow<float>*>(query_dataset->GetTensor());
                auto base = static_cast<const sparse::SparseRow<float>*>(base_dataset->GetTensor());
                const auto& row = xq[i];
                std::vector<DistId> distances_ids;
                if (row.size() > 0) {
                    for (int64_t j = 0; j < rows; ++j) {
                        if (!bitset_state->bitset.empty() && bitset_state->bitset.test(j)) {
                            continue;
                        }
                        float row_sum = 0;
                        if (is_bm25) {
                            for (size_t k = 0; k < base[j].size(); ++k) {
                                auto [d, v] = base[j][k];
                                row_sum += v;
                            }
                        }
                        auto dist = row.dot(base[j], computer, row_sum);
                        if (dist > 0) {
                            auto id = j;
                            MapOneResultIdOrThrow(id, bitset_state->bitset, xb_id_offset);
                            distances_ids.emplace_back(id, dist);
                        }
                    }
                }
                return distances_ids;
            };

            vec[i] = std::make_shared<PrecomputedDistanceIterator>(compute_dist_func, true, use_knowhere_search_pool);
        }
    } catch (const folly::FutureCancellation& e) {
        LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::cancelled, e.what());
    } catch (const std::exception& e) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::brute_force_inner_error, e.what());
    }

    return vec;
}

template <typename DataType>
expected<DataSetPtr>
BruteForce::Search(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                   const BitsetView& bitset, milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        if (!bitset.is_bitmap()) {
            return expected<DataSetPtr>::Err(Status::not_implemented,
                                             "BruteForce consumers are not yet adapted for deferred filters");
        }
        return BruteForceSearchImpl<DataType>(base_dataset, query_dataset, config, bitset, op_context);
    });
}

template <typename DataType>
Status
BruteForce::SearchWithBuf(const DataSetPtr base_dataset, const DataSetPtr query_dataset, int64_t* ids, float* dis,
                          const Json& config, const BitsetView& bitset, milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> Status {
        if (!bitset.is_bitmap()) {
            LOG_KNOWHERE_WARNING_ << "BruteForce buffer search is not yet adapted for deferred filters";
            return Status::not_implemented;
        }
        return BruteForceSearchWithBufImpl<DataType>(base_dataset, query_dataset, ids, dis, config, bitset, op_context);
    });
}

template <typename DataType>
Status
BruteForce::SearchOnChunkWithBuf(const DataSetPtr base_dataset, const DataSetPtr query_dataset, int64_t* ids,
                                 float* dis, const Json& config, const BitsetView& bitset,
                                 milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> Status {
        if (!bitset.is_bitmap()) {
            LOG_KNOWHERE_WARNING_ << "BruteForce chunk buffer search is not yet adapted for deferred filters";
            return Status::not_implemented;
        }
        return BruteForceSearchOnChunkWithBufImpl<DataType>(base_dataset, query_dataset, ids, dis, config, bitset,
                                                            op_context);
    });
}

template <typename DataType>
expected<DataSetPtr>
BruteForce::RangeSearch(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                        const BitsetView& bitset, milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        if (!bitset.is_bitmap()) {
            return expected<DataSetPtr>::Err(Status::not_implemented,
                                             "BruteForce consumers are not yet adapted for deferred filters");
        }
        return BruteForceRangeSearchImpl<DataType>(base_dataset, query_dataset, config, bitset, op_context);
    });
}

Status
BruteForce::SearchSparseWithBuf(const DataSetPtr base_dataset, const DataSetPtr query_dataset, sparse::label_t* labels,
                                float* distances, const Json& config, const BitsetView& bitset,
                                milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> Status {
        if (!bitset.is_bitmap()) {
            LOG_KNOWHERE_WARNING_ << "BruteForce sparse buffer search is not yet adapted for deferred filters";
            return Status::not_implemented;
        }
        return SearchSparseWithBufImpl(base_dataset, query_dataset, labels, distances, config, bitset, op_context);
    });
}

expected<DataSetPtr>
BruteForce::SearchSparse(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                         const BitsetView& bitset, milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        if (!bitset.is_bitmap()) {
            return expected<DataSetPtr>::Err(Status::not_implemented,
                                             "BruteForce consumers are not yet adapted for deferred filters");
        }
        return BruteForceSearchSparseImpl(base_dataset, query_dataset, config, bitset, op_context);
    });
}

template <typename DataType>
expected<std::vector<IndexNode::IteratorPtr>>
BruteForce::AnnIterator(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                        const BitsetView& bitset, bool use_knowhere_search_pool,
                        milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> expected<std::vector<IndexNode::IteratorPtr>> {
        if (!bitset.is_bitmap()) {
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(
                Status::not_implemented, "BruteForce iterator is not yet adapted for deferred filters");
        }
        return BruteForceAnnIteratorImpl<DataType>(base_dataset, query_dataset, config, bitset,
                                                   use_knowhere_search_pool, op_context);
    });
}

template <typename DataType>
expected<std::vector<IndexNode::IteratorPtr>>
BruteForce::AnnIteratorOnChunk(const DataSetPtr base_dataset, const DataSetPtr query_dataset, const Json& config,
                               const BitsetView& bitset, bool use_knowhere_search_pool,
                               milvus::OpContext* op_context) noexcept {
    return GuardedCall([&]() -> expected<std::vector<IndexNode::IteratorPtr>> {
        if (!bitset.is_bitmap()) {
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(
                Status::not_implemented, "BruteForce iterator is not yet adapted for deferred filters");
        }
        return BruteForceAnnIteratorOnChunkImpl<DataType>(base_dataset, query_dataset, config, bitset,
                                                          use_knowhere_search_pool, op_context);
    });
}

template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::Search<knowhere::fp32>(const knowhere::DataSetPtr base_dataset,
                                             const knowhere::DataSetPtr query_dataset, const knowhere::Json& config,
                                             const knowhere::BitsetView& bitset, milvus::OpContext* op_context);

// The chunk wrappers are publicly declared too. Export the fp32 entries so
// their staged deferred-filter guards can be exercised without bypassing the
// public API or including this implementation file in a unit test.
template knowhere::Status
knowhere::BruteForce::SearchOnChunkWithBuf<knowhere::fp32>(const knowhere::DataSetPtr base_dataset,
                                                           const knowhere::DataSetPtr query_dataset, int64_t* ids,
                                                           float* dis, const knowhere::Json& config,
                                                           const knowhere::BitsetView& bitset,
                                                           milvus::OpContext* op_context);

template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIteratorOnChunk<knowhere::fp32>(const knowhere::DataSetPtr base_dataset,
                                                         const knowhere::DataSetPtr query_dataset,
                                                         const knowhere::Json& config,
                                                         const knowhere::BitsetView& bitset,
                                                         bool use_knowhere_search_pool, milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::Search<knowhere::fp16>(const knowhere::DataSetPtr base_dataset,
                                             const knowhere::DataSetPtr query_dataset, const knowhere::Json& config,
                                             const knowhere::BitsetView& bitset, milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::Search<knowhere::bf16>(const knowhere::DataSetPtr base_dataset,
                                             const knowhere::DataSetPtr query_dataset, const knowhere::Json& config,
                                             const knowhere::BitsetView& bitset, milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::Search<knowhere::int8>(const knowhere::DataSetPtr base_dataset,
                                             const knowhere::DataSetPtr query_dataset, const knowhere::Json& config,
                                             const knowhere::BitsetView& bitset, milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::Search<knowhere::bin1>(const knowhere::DataSetPtr base_dataset,
                                             const knowhere::DataSetPtr query_dataset, const knowhere::Json& config,
                                             const knowhere::BitsetView& bitset, milvus::OpContext* op_context);

template knowhere::Status
knowhere::BruteForce::SearchWithBuf<knowhere::fp32>(const knowhere::DataSetPtr base_dataset,
                                                    const knowhere::DataSetPtr query_dataset, int64_t* ids, float* dis,
                                                    const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                    milvus::OpContext* op_context);
template knowhere::Status
knowhere::BruteForce::SearchWithBuf<knowhere::fp16>(const knowhere::DataSetPtr base_dataset,
                                                    const knowhere::DataSetPtr query_dataset, int64_t* ids, float* dis,
                                                    const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                    milvus::OpContext* op_context);
template knowhere::Status
knowhere::BruteForce::SearchWithBuf<knowhere::bf16>(const knowhere::DataSetPtr base_dataset,
                                                    const knowhere::DataSetPtr query_dataset, int64_t* ids, float* dis,
                                                    const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                    milvus::OpContext* op_context);
template knowhere::Status
knowhere::BruteForce::SearchWithBuf<knowhere::int8>(const knowhere::DataSetPtr base_dataset,
                                                    const knowhere::DataSetPtr query_dataset, int64_t* ids, float* dis,
                                                    const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                    milvus::OpContext* op_context);
template knowhere::Status
knowhere::BruteForce::SearchWithBuf<knowhere::bin1>(const knowhere::DataSetPtr base_dataset,
                                                    const knowhere::DataSetPtr query_dataset, int64_t* ids, float* dis,
                                                    const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                    milvus::OpContext* op_context);

template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::RangeSearch<knowhere::fp32>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::RangeSearch<knowhere::fp16>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::RangeSearch<knowhere::bf16>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::RangeSearch<knowhere::int8>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::RangeSearch<knowhere::bin1>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  milvus::OpContext* op_context);
template knowhere::expected<knowhere::DataSetPtr>
knowhere::BruteForce::RangeSearch<knowhere::sparse::SparseRow<float>>(const knowhere::DataSetPtr base_dataset,
                                                                      const knowhere::DataSetPtr query_dataset,
                                                                      const knowhere::Json& config,
                                                                      const knowhere::BitsetView& bitset,
                                                                      milvus::OpContext* op_context);

template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIterator<knowhere::fp32>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  bool use_knowhere_search_pool, milvus::OpContext* op_context);
template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIterator<knowhere::fp16>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  bool use_knowhere_search_pool, milvus::OpContext* op_context);
template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIterator<knowhere::bf16>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  bool use_knowhere_search_pool, milvus::OpContext* op_context);
template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIterator<knowhere::int8>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  bool use_knowhere_search_pool, milvus::OpContext* op_context);
template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIterator<knowhere::bin1>(const knowhere::DataSetPtr base_dataset,
                                                  const knowhere::DataSetPtr query_dataset,
                                                  const knowhere::Json& config, const knowhere::BitsetView& bitset,
                                                  bool use_knowhere_search_pool, milvus::OpContext* op_context);
template knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
knowhere::BruteForce::AnnIterator<knowhere::sparse::SparseRow<float>>(
    const knowhere::DataSetPtr base_dataset, const knowhere::DataSetPtr query_dataset, const knowhere::Json& config,
    const knowhere::BitsetView& bitset, bool use_knowhere_search_pool, milvus::OpContext* op_context);

}  // namespace knowhere
