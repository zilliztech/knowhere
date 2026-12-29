// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#include <faiss/IndexFlat.h>
#include <faiss/utils/distances.h>
#include <folly/ScopeGuard.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cluster/kmeans/compaction.h"
#include "cluster/kmeans/kmeans_config.h"
#include "common/metric.h"
#include "faiss/Clustering.h"
#include "knowhere/cluster/cluster_factory.h"
#include "knowhere/cluster/cluster_node.h"
#include "knowhere/comp/task.h"
#include "knowhere/log.h"
#include "knowhere/operands.h"
#include "knowhere/thread_pool.h"
#include "knowhere/utils.h"
#include "simd/hook.h"

namespace knowhere {

namespace {

int64_t
NonBlasBatchRows(int64_t dim) {
    // Keep the direct distance kernel used by single-row search so Train() and
    // Assign() never diverge on borderline BLAS rounding.
    return std::max<int64_t>(
        1, (static_cast<int64_t>(faiss::distance_compute_blas_threshold) - 1) / std::max<int64_t>(1, dim));
}

void
ValidateFiniteBuffer(const float* values, size_t count, const char* msg) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            throw StatusException(Status::arithmetic_overflow, msg);
        }
    }
}

void
ValidateClusterDataSetShape(const DataSet& dataset, bool allow_empty) {
    if (dataset.GetIsChunk() || dataset.GetIsSparse()) {
        throw StatusException(Status::invalid_args, "chunked or sparse datasets are not supported");
    }
    const auto rows = dataset.GetRows();
    const auto dim = dataset.GetDim();
    if (rows < 0 || (!allow_empty && rows == 0) || dim <= 0 || dim > std::numeric_limits<int32_t>::max() ||
        static_cast<uint64_t>(dim) >
            std::numeric_limits<size_t>::max() / sizeof(float) / static_cast<uint64_t>(std::max<int64_t>(rows, 1)) ||
        (rows > 0 && dataset.GetTensor() == nullptr)) {
        throw StatusException(Status::invalid_args, "invalid cluster vector shape");
    }
}

template <typename DataType>
float
VecNormL2Sqr(const DataType* row, size_t dim) {
    if constexpr (std::is_same_v<DataType, fp32>) {
        return faiss::cppcontrib::knowhere::fvec_norm_L2sqr(row, dim);
    } else if constexpr (std::is_same_v<DataType, fp16>) {
        return faiss::cppcontrib::knowhere::fp16_vec_norm_L2sqr(row, dim);
    } else {
        static_assert(std::is_same_v<DataType, bf16>, "unsupported cluster vector type");
        return faiss::cppcontrib::knowhere::bf16_vec_norm_L2sqr(row, dim);
    }
}

template <typename DataType>
void
NormalizeRowsInPlace(DataType* values, size_t rows, int32_t dim, bool fallback_zero_to_unit_axis) {
    constexpr float kUnitNormTolerance = 1e-5f;
    for (size_t r = 0; r < rows; ++r) {
        DataType* row = values + r * static_cast<size_t>(dim);
        if (!fallback_zero_to_unit_axis) {
            NormalizeVec<DataType>(row, dim);
            continue;
        }
        const float squared_norm = VecNormL2Sqr<DataType>(row, static_cast<size_t>(dim));
        if (squared_norm == 0.0f) {
            // Opposing samples can cancel. Pick a deterministic unit axis for cosine routing.
            row[r % static_cast<size_t>(dim)] = DataType((r / static_cast<size_t>(dim)) % 2 == 0 ? 1.0f : -1.0f);
            continue;
        }
        if (std::abs(1.0f - squared_norm) > kUnitNormTolerance) {
            const float inv_norm = 1.0f / std::sqrt(squared_norm);
            for (int32_t d = 0; d < dim; ++d) {
                row[d] = DataType(static_cast<float>(row[d]) * inv_norm);
            }
        }
    }
}

template <typename DataType>
void
ValidateFiniteInput(const DataType* values, size_t count, const char* msg) {
    if constexpr (std::is_same_v<DataType, fp32>) {
        ValidateFiniteBuffer(values, count, msg);
    } else {
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(static_cast<float>(values[i]))) {
                throw StatusException(Status::arithmetic_overflow, msg);
            }
        }
    }
}

template <typename DataType>
std::vector<float>
PrepareWorkingVectors(const DataSet& dataset, bool allow_empty, bool normalize_in_place) {
    ValidateClusterDataSetShape(dataset, allow_empty);
    const auto rows = dataset.GetRows();
    const auto dim = dataset.GetDim();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    auto* mutable_src = const_cast<DataType*>(static_cast<const DataType*>(dataset.GetTensor()));
    ValidateFiniteInput<DataType>(mutable_src, total, "nonfinite cluster vector value");
    if (normalize_in_place && rows > 0) {
        NormalizeRowsInPlace<DataType>(mutable_src, static_cast<size_t>(rows), static_cast<int32_t>(dim),
                                       /*fallback_zero_to_unit_axis=*/false);
    }
    std::vector<float> out(total);
    for (size_t i = 0; i < total; ++i) {
        out[i] = static_cast<float>(mutable_src[i]);
    }
    return out;
}

template <typename DataType>
const float*
BorrowOrPrepareVectors(const DataSet& dataset, bool normalize_in_place, std::vector<float>& scratch) {
    if constexpr (std::is_same_v<DataType, fp32>) {
        ValidateClusterDataSetShape(dataset, true);
        const auto rows = dataset.GetRows();
        const auto dim = dataset.GetDim();
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
        auto* mutable_raw = const_cast<float*>(static_cast<const float*>(dataset.GetTensor()));
        ValidateFiniteBuffer(mutable_raw, total, "nonfinite cluster vector value");
        if (normalize_in_place && rows > 0) {
            NormalizeRowsInPlace<fp32>(mutable_raw, static_cast<size_t>(rows), static_cast<int32_t>(dim),
                                       /*fallback_zero_to_unit_axis=*/false);
        }
        return mutable_raw;
    } else {
        scratch = PrepareWorkingVectors<DataType>(dataset, true, normalize_in_place);
        return scratch.data();
    }
}

}  // namespace

template <typename DataType>
class FaissKmeansClusterNode : public ClusterNode {
 public:
    explicit FaissKmeansClusterNode(const Object&) {
        search_pool = ThreadPool::GetGlobalSearchThreadPool();
        build_pool = ThreadPool::GetGlobalBuildThreadPool();
    }

    expected<DataSetPtr>
    Train(const DataSet& dataset, const Config& cfg) override;

    expected<DataSetPtr>
    Assign(const DataSet& dataset) override {
        auto state = LoadState();
        if (!state) {
            LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
            return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
        }
        return AssignBatch(dataset, state);
    }

    expected<DataSetPtr>
    Assign(const DataSet& dataset, const Config& cfg) override {
        const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
        auto state = LoadState();
        if (!state) {
            LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
            return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
        }
        ValidateMetric(kmeans_conf, *state);
        return AssignBatch(dataset, state);
    }

    expected<CompactionResult>
    BuildCompactionPlan(const std::vector<uint64_t>& centroid_counts, const Config& cfg) override;

    expected<DataSetPtr>
    GetCentroids() const override;

    std::unique_ptr<Config>
    CreateConfig() const override {
        return std::make_unique<KmeansConfig>();
    }

    std::string
    Type() const override {
        return knowhere::ClusterEnum::CLUSTER_KMEANS;
    }

    ~FaissKmeansClusterNode() override = default;

    static bool
    CheckMetric(const std::string& metric_name) {
        if (metric_name == metric::L2 || metric_name == metric::COSINE || metric_name == metric::IP) {
            return true;
        }
        LOG_KNOWHERE_ERROR_ << "FaissKmeans unsupported metric type: " << metric_name;
        return false;
    }

 private:
    struct State {
        size_t k = 0;
        size_t dim = 0;
        std::string metric = metric::L2;
        std::vector<DataType> raw_centroids;
        std::vector<float> float_centroids;
    };

    std::shared_ptr<const State>
    LoadState() const {
        std::scoped_lock lock(mutex_);
        return state_;
    }

    static void
    ValidateMetric(const KmeansConfig& cfg, const State& state) {
        const std::string m = cfg.metric_type.has_value() ? cfg.metric_type.value() : state.metric;
        if (!CheckMetric(m)) {
            throw StatusException(Status::invalid_metric_type, "FaissKmeans does not support metric " + m);
        }
        if (cfg.metric_type.has_value() && m != state.metric) {
            throw StatusException(Status::invalid_args, "requested metric differs from training metric");
        }
    }

    expected<DataSetPtr>
    AssignBatch(const DataSet& dataset, const std::shared_ptr<const State>& state) const;

    mutable std::mutex train_mutex_;
    mutable std::mutex mutex_;
    std::shared_ptr<const State> state_;
    std::shared_ptr<ThreadPool> search_pool;
    std::shared_ptr<ThreadPool> build_pool;
};

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::Train(const DataSet& dataset, const Config& cfg) {
    const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
    const auto dim = dataset.GetDim();
    const auto num_rows = dataset.GetRows();
    const std::string metric_name = kmeans_conf.metric_type.value_or(std::string(metric::L2));
    if (!CheckMetric(metric_name)) {
        return expected<DataSetPtr>::Err(Status::invalid_metric_type, "Invalid metric type");
    }
    if (!kmeans_conf.num_clusters.has_value() || kmeans_conf.num_clusters.value() <= 0) {
        LOG_KNOWHERE_ERROR_ << "kmeans num_clusters must be positive.";
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "kmeans num_clusters must be positive");
    }
    const auto num_clusters = static_cast<size_t>(kmeans_conf.num_clusters.value());
    if (num_rows <= 0 || dim <= 0 || std::cmp_greater(num_clusters, num_rows) ||
        num_clusters > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid cluster count, rows, or dimension");
    }

    const bool is_cosine = (metric_name == metric::COSINE);
    std::vector<float> train_vectors = PrepareWorkingVectors<DataType>(dataset, false, is_cosine);

    // Serialize writers so concurrent Train() calls publish a complete immutable snapshot atomically,
    // while Assign/GetCentroids/BuildCompactionPlan remain lock-free snapshot readers.
    std::unique_lock<std::mutex> train_lock(train_mutex_);

    const int niter = kmeans_conf.max_iter.has_value() ? kmeans_conf.max_iter.value() : kmeans_conf.num_iter.value();
    const int outer_trials = kmeans_conf.random_state.has_value() ? 1 : std::min(niter, 3);
    const int base_seed = kmeans_conf.random_state.has_value() ? kmeans_conf.random_state.value() : -1;

    size_t best_score = std::numeric_limits<size_t>::max();
    std::vector<float> best_centroids;
    std::unique_ptr<uint32_t[]> best_ids;

    const int64_t assign_batch_rows = NonBlasBatchRows(dim);
    const uint64_t raw_max_ppc = (static_cast<uint64_t>(num_rows) / num_clusters) * 11ULL / 10ULL;
    const int clamped_max_ppc = static_cast<int>(
        std::clamp<uint64_t>(raw_max_ppc, 1ULL, static_cast<uint64_t>(std::numeric_limits<int>::max())));

    for (int trial = 0; trial < outer_trials; ++trial) {
        faiss::Clustering clustering(dim, num_clusters);
        clustering.seed = (base_seed >= 0) ? (base_seed + trial) : -1;
        clustering.max_points_per_centroid = clamped_max_ppc;
        clustering.verbose = false;
        clustering.niter = niter;

        {
            int num_threads = kmeans_conf.num_build_thread.has_value() ? kmeans_conf.num_build_thread.value() : 0;
            ThreadPool::ScopedBuildOmpSetter setter(num_threads);
            // COSINE inputs are normalized in place above; L2 partitioning on unit vectors matches COSINE.
            faiss::IndexFlatL2 index(dim);
            clustering.train(num_rows, train_vectors.data(), index);
        }

        for (float& v : clustering.centroids) {
            v = static_cast<float>(DataType(v));
        }
        ValidateFiniteBuffer(clustering.centroids.data(), clustering.centroids.size(),
                             "nonfinite trained centroid coordinate");

        // Keep the same L2 kernel and non-BLAS batch size as Assign.
        faiss::IndexFlatL2 assign_index(dim);
        assign_index.add(num_clusters, clustering.centroids.data());

        std::vector<size_t> counts(num_clusters, 0);
        auto ids = std::make_unique<uint32_t[]>(num_rows);
        {
            int num_threads = kmeans_conf.num_build_thread.has_value() ? kmeans_conf.num_build_thread.value() : 0;
            ThreadPool::ScopedBuildOmpSetter setter(num_threads);
            const int64_t buf_rows = std::min<int64_t>(num_rows, assign_batch_rows);
            std::vector<float> dis(buf_rows);
            std::vector<faiss::idx_t> idx(buf_rows);
            for (int64_t start = 0; start < num_rows; start += assign_batch_rows) {
                const int64_t take = std::min<int64_t>(assign_batch_rows, num_rows - start);
                assign_index.search(take, train_vectors.data() + start * dim, 1, dis.data(), idx.data());
                for (int64_t r = 0; r < take; ++r) {
                    if (idx[r] < 0 || std::cmp_greater_equal(idx[r], num_clusters)) {
                        throw StatusException(Status::cluster_inner_error, "cluster training assignment out of range");
                    }
                    const auto cid = static_cast<uint32_t>(idx[r]);
                    ids[start + r] = cid;
                    ++counts[cid];
                }
            }
        }
        const auto [min_it, max_it] = std::minmax_element(counts.begin(), counts.end());
        const size_t score = *max_it - *min_it;
        if (score < best_score || best_centroids.empty()) {
            best_score = score;
            best_centroids = std::move(clustering.centroids);
            best_ids = std::move(ids);
        }
    }

    auto next = std::make_shared<State>();
    next->k = num_clusters;
    next->dim = static_cast<size_t>(dim);
    next->metric = metric_name;
    next->float_centroids = std::move(best_centroids);

    next->raw_centroids.resize(num_clusters * next->dim);
    for (size_t i = 0; i < next->raw_centroids.size(); ++i) {
        next->raw_centroids[i] = DataType(next->float_centroids[i]);
        next->float_centroids[i] = static_cast<float>(next->raw_centroids[i]);
    }
    ValidateFiniteBuffer(next->float_centroids.data(), next->float_centroids.size(),
                         "nonfinite finalized centroid coordinate");

    {
        std::scoped_lock lock(mutex_);
        state_ = std::move(next);
    }
    return GenResultDataSet(num_rows, 1, std::move(best_ids));
}

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::AssignBatch(const DataSet& dataset, const std::shared_ptr<const State>& state) const {
    if (dataset.GetDim() != static_cast<int64_t>(state->dim)) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "cluster assignment dimension mismatch");
    }
    const int64_t num_rows = dataset.GetRows();
    const bool is_cosine = (state->metric == metric::COSINE);
    std::vector<float> scratch_queries;
    const float* query_ptr = BorrowOrPrepareVectors<DataType>(dataset, is_cosine, scratch_queries);
    if (num_rows == 0) {
        return GenResultDataSet(0, 1, std::make_unique<uint32_t[]>(0));
    }

    faiss::IndexFlatL2 index(state->dim);
    index.add(state->k, state->float_centroids.data());

    auto legacy_ids = std::make_unique<uint32_t[]>(num_rows);

    try {
        const auto workers = std::max<int64_t>(1, search_pool->size());
        std::deque<folly::Future<folly::Unit>> in_flight;
        folly::exception_wrapper first_error;
        auto consume_one = [&] {
            auto fut = std::move(in_flight.front());
            in_flight.pop_front();
            auto res = std::move(fut).getTry();
            if (res.hasException() && !first_error) {
                first_error = std::move(res.exception());
            }
        };
        auto drain = folly::makeGuard([&] {
            while (!in_flight.empty()) {
                auto fut = std::move(in_flight.front());
                in_flight.pop_front();
                (void)std::move(fut).getTry();
            }
        });

        const auto batch_rows = NonBlasBatchRows(static_cast<int64_t>(state->dim));
        for (int64_t row = 0; row < num_rows;) {
            if (in_flight.size() >= static_cast<size_t>(workers)) {
                consume_one();
                if (first_error) {
                    break;
                }
            }
            const auto take = std::min(batch_rows, num_rows - row);
            in_flight.emplace_back(search_pool->push([&, start = row, take] {
                ThreadPool::ScopedSearchOmpSetter setter(1);
                std::vector<float> batch_dis(take);
                std::vector<faiss::idx_t> batch_idx(take);
                index.search(take, query_ptr + start * state->dim, 1, batch_dis.data(), batch_idx.data());
                for (int64_t r = 0; r < take; ++r) {
                    const auto cid = batch_idx[r];
                    if (cid < 0 || std::cmp_greater_equal(cid, state->k)) {
                        throw StatusException(Status::cluster_inner_error, "cluster assignment ID out of range");
                    }
                    legacy_ids[start + r] = static_cast<uint32_t>(cid);
                }
            }));
            row += take;
        }
        while (!in_flight.empty()) {
            consume_one();
        }
        drain.dismiss();
        if (first_error) {
            first_error.throw_exception();
        }
    } catch (const StatusException&) {
        throw;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }

    return GenResultDataSet(num_rows, 1, std::move(legacy_ids));
}

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::GetCentroids() const {
    auto state = LoadState();
    if (!state) {
        LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
        return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
    }
    auto copy = std::make_unique<DataType[]>(state->raw_centroids.size());
    std::copy(state->raw_centroids.begin(), state->raw_centroids.end(), copy.get());
    // Assign and compaction must continue to see the unnormalized L2 means.
    if (state->metric == metric::COSINE) {
        NormalizeRowsInPlace<DataType>(copy.get(), state->k, static_cast<int32_t>(state->dim),
                                       /*fallback_zero_to_unit_axis=*/true);
    }
    return GenResultDataSet(state->k, state->dim, std::move(copy));
}

template <typename DataType>
expected<CompactionResult>
FaissKmeansClusterNode<DataType>::BuildCompactionPlan(const std::vector<uint64_t>& centroid_counts, const Config& cfg) {
    auto state = LoadState();
    if (!state) {
        return expected<CompactionResult>::Err(Status::empty_index, "kmeans not loaded");
    }
    const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
    if (kmeans_conf.metric_type.has_value() && !CheckMetric(kmeans_conf.metric_type.value())) {
        return expected<CompactionResult>::Err(
            Status::invalid_metric_type, "FaissKmeans does not support metric " + kmeans_conf.metric_type.value());
    }
    if (centroid_counts.size() != state->k || state->k > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        kmeans_conf.compaction_max_rows.value() <= 0) {
        return expected<CompactionResult>::Err(Status::invalid_args, "invalid compaction counts or max rows");
    }
    const uint64_t max_rows = static_cast<uint64_t>(kmeans_conf.compaction_max_rows.value());
    const uint64_t min_rows = static_cast<uint64_t>(
        std::floor(static_cast<double>(max_rows) * kmeans_conf.compaction_min_rows_ratio.value()));

    uint64_t total_rows = 0;
    std::vector<uint32_t> oversized;
    std::vector<uint32_t> packable;
    for (size_t c = 0; c < centroid_counts.size(); ++c) {
        const uint64_t cnt = centroid_counts[c];
        if (cnt == 0) {
            continue;
        }
        if (cnt > std::numeric_limits<uint64_t>::max() - total_rows) {
            return expected<CompactionResult>::Err(Status::arithmetic_overflow, "compaction row count overflow");
        }
        total_rows += cnt;
        if (cnt >= max_rows) {
            oversized.push_back(static_cast<uint32_t>(c));
        } else {
            packable.push_back(static_cast<uint32_t>(c));
        }
    }

    using kmeans_detail::GroupBin;
    std::vector<GroupBin> bins;

    if (!packable.empty()) {
        const size_t m = packable.size();
        std::vector<float> sub_centroids(m * state->dim);
        for (size_t i = 0; i < m; ++i) {
            std::copy_n(state->float_centroids.data() + static_cast<size_t>(packable[i]) * state->dim, state->dim,
                        sub_centroids.data() + i * state->dim);
        }

        // Grouping centroids by Euclidean proximity is intentional across all supported metrics:
        // COSINE vectors are L2-normalized in place so L2 is equivalent, and IP clusters are also
        // compacted by Euclidean centroid proximity rather than inner product.
        faiss::IndexFlatL2 sub_index(state->dim);
        sub_index.add(m, sub_centroids.data());

        // Process larger buckets first for stable bin packing, tie-breaking by centroid offset.
        std::vector<size_t> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (centroid_counts[packable[a]] != centroid_counts[packable[b]]) {
                return centroid_counts[packable[a]] > centroid_counts[packable[b]];
            }
            return packable[a] < packable[b];
        });

        std::vector<uint8_t> used(m, 0);
        const size_t probe_k = std::min<size_t>(m, 256);
        std::vector<float> knn_dis(probe_k);
        std::vector<faiss::idx_t> knn_idx(probe_k);

        for (size_t seed_local : order) {
            if (used[seed_local] != 0) {
                continue;
            }

            used[seed_local] = 1;
            const uint32_t seed_c = packable[seed_local];
            GroupBin bin{.rows = centroid_counts[seed_c], .anchor = seed_c, .members = {seed_c}};

            sub_index.search(1, sub_centroids.data() + seed_local * state->dim, probe_k, knn_dis.data(),
                             knn_idx.data());

            for (size_t j = 0; j < probe_k; ++j) {
                const auto cand = knn_idx[j];
                if (cand < 0 || std::cmp_greater_equal(cand, m) || used[cand] != 0) {
                    continue;
                }

                const uint64_t cnt = centroid_counts[packable[cand]];
                if (bin.rows + cnt <= max_rows) {
                    used[cand] = 1;
                    bin.rows += cnt;
                    bin.members.push_back(packable[cand]);
                    if (bin.rows == max_rows) {
                        break;
                    }
                }
            }

            if (probe_k < m && bin.rows < max_rows) {
                std::vector<std::pair<float, size_t>> rest;
                for (size_t j = 0; j < m; ++j) {
                    if (used[j] == 0 && bin.rows + centroid_counts[packable[j]] <= max_rows) {
                        const float d =
                            faiss::cppcontrib::knowhere::fvec_L2sqr(sub_centroids.data() + seed_local * state->dim,
                                                                    sub_centroids.data() + j * state->dim, state->dim);
                        rest.emplace_back(d, j);
                    }
                }

                std::sort(rest.begin(), rest.end());

                for (const auto& [_, cand] : rest) {
                    const uint64_t cnt = centroid_counts[packable[cand]];
                    if (bin.rows + cnt <= max_rows) {
                        used[cand] = 1;
                        bin.rows += cnt;
                        bin.members.push_back(packable[cand]);
                        if (bin.rows == max_rows) {
                            break;
                        }
                    }
                }
            }

            bins.push_back(std::move(bin));
        }

        kmeans_detail::AbsorbUnderfilledBins(bins, min_rows, max_rows, [&](uint32_t a, uint32_t b) {
            return faiss::cppcontrib::knowhere::fvec_L2sqr(
                state->float_centroids.data() + static_cast<size_t>(a) * state->dim,
                state->float_centroids.data() + static_cast<size_t>(b) * state->dim, state->dim);
        });
    }

    for (uint32_t c : oversized) {
        bins.push_back(GroupBin{.rows = centroid_counts[c], .anchor = c, .members = {c}});
    }

    for (auto& bin : bins) {
        std::sort(bin.members.begin(), bin.members.end());
    }
    std::sort(bins.begin(), bins.end(),
              [](const GroupBin& a, const GroupBin& b) { return a.members.front() < b.members.front(); });

    CompactionResult result;
    result.row_count = total_rows;
    result.centroid_count = static_cast<uint32_t>(centroid_counts.size());
    result.centroid_counts = centroid_counts;
    result.centroid_groups.reserve(bins.size());
    for (size_t i = 0; i < bins.size(); ++i) {
        result.centroid_groups.push_back(CentroidGroup{.centroid_group_id = static_cast<uint32_t>(i),
                                                       .rows = bins[i].rows,
                                                       .centroids = std::move(bins[i].members)});
    }
    return result;
}

KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp32);
KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp16);
KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, bf16);

}  // namespace knowhere
