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
#include <unordered_map>
#include <utility>
#include <vector>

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

namespace knowhere {

namespace {

constexpr int64_t kSearchBatchRows = 4096;

template <typename DataType>
void
NormalizeTypedRows(std::vector<float>& values, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; ++r) {
        float* row = values.data() + r * dim;
        double sq_sum = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            sq_sum += static_cast<double>(row[d]) * static_cast<double>(row[d]);
        }
        if (sq_sum > 0.0) {
            const double norm = std::sqrt(sq_sum);
            for (size_t d = 0; d < dim; ++d) {
                const DataType rounded(static_cast<float>(static_cast<double>(row[d]) / norm));
                row[d] = static_cast<float>(rounded);
            }
        }
    }
}

template <typename DataType>
std::vector<float>
DecodeWorkingVectors(const DataSet& dataset, bool allow_empty, const std::string& metric_name) {
    const auto rows = dataset.GetRows();
    const auto dim = dataset.GetDim();
    if (rows < 0 || (!allow_empty && rows == 0) || dim <= 0 ||
        static_cast<uint64_t>(dim) >
            std::numeric_limits<size_t>::max() / sizeof(float) / static_cast<uint64_t>(std::max<int64_t>(rows, 1)) ||
        (rows > 0 && dataset.GetTensor() == nullptr)) {
        throw StatusException(Status::invalid_args, "invalid cluster vector shape");
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    std::vector<float> out(total);
    const auto* src = static_cast<const DataType*>(dataset.GetTensor());
    for (size_t i = 0; i < total; ++i) {
        const float v = static_cast<float>(src[i]);
        if (!std::isfinite(v)) {
            throw StatusException(Status::arithmetic_overflow, "nonfinite cluster vector value");
        }
        out[i] = v;
    }
    if (metric_name == metric::COSINE && rows > 0) {
        NormalizeTypedRows<DataType>(out, static_cast<size_t>(rows), static_cast<size_t>(dim));
    }
    return out;
}

double
ExactSquaredDistance(const float* lhs, const float* rhs, size_t dim) {
    double sum = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double diff = static_cast<double>(lhs[d]) - static_cast<double>(rhs[d]);
        sum += diff * diff;
    }
    return sum;
}

float
CheckedSquaredDistance(const float* lhs, const float* rhs, size_t dim) {
    const double d = ExactSquaredDistance(lhs, rhs, dim);
    if (!std::isfinite(d) || d > static_cast<double>(std::numeric_limits<float>::max())) {
        throw StatusException(Status::arithmetic_overflow, "nonfinite cluster assignment distance");
    }
    return static_cast<float>(std::max(0.0, d));
}

}  // namespace

struct VariantProgressiveDimIndexFactory : public faiss::ProgressiveDimIndexFactory {
    explicit VariantProgressiveDimIndexFactory(const std::string& metric_name) : metric(metric_name) {
    }
    faiss::Index*
    operator()(int dim) override {
        if (metric == metric::L2) {
            return new faiss::IndexFlatL2(dim);
        }
        return new faiss::IndexFlatIP(dim);
    }

    ~VariantProgressiveDimIndexFactory() override = default;

 private:
    std::string metric;
};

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
        return AssignBatch(dataset, state, state->metric.empty() ? std::string(metric::L2) : state->metric, false);
    }

    expected<DataSetPtr>
    Assign(const DataSet& dataset, const Config& cfg) override {
        const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
        auto state = LoadState();
        if (!state) {
            LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
            return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
        }
        const std::string metric_name = ResolveAssignMetric(kmeans_conf, *state, true);
        return AssignBatch(dataset, state, metric_name, false);
    }

    expected<DataSetPtr>
    AssignWithDistance(const DataSet& dataset, const Config& cfg) override {
        const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
        auto state = LoadState();
        if (!state) {
            return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
        }
        const std::string metric_name = ResolveAssignMetric(kmeans_conf, *state, false);
        return AssignBatch(dataset, state, metric_name, true);
    }

    expected<CompactionResult>
    BuildCompactionPlan(const std::vector<uint64_t>& centroid_counts, const Config& cfg) override;

    expected<DataSetPtr>
    GetCentroids() const override;

    Status
    SetCentroids(const DataSet& centroids) override;

    expected<CentroidPartial>
    AccumulateCentroidRows(const DataSet& rows, const std::vector<uint32_t>& offsets,
                           const CentroidDriftSpec& spec) const override;

    expected<DataSetPtr>
    FinalizeCentroidCandidate(uint32_t first_offset, const std::vector<uint64_t>& historical_counts,
                              const CentroidPartial& partial) const override;

    expected<std::vector<uint8_t>>
    MeasureCentroidOwnership(const DataSet& rows, const std::vector<uint32_t>& offsets,
                             const CentroidDriftSpec& spec) const override;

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
    CheckMetric(const std::string& metric_name, bool allow_ip) {
        if (metric_name == metric::L2 || metric_name == metric::COSINE || (allow_ip && metric_name == metric::IP)) {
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
        bool metric_bound = false;
        bool streaming_capable = false;
        std::vector<DataType> raw_centroids;
        std::vector<float> float_centroids;
        std::vector<size_t> points_per_cluster;
    };

    std::shared_ptr<const State>
    LoadState() const {
        std::scoped_lock lock(mutex_);
        return state_;
    }

    std::shared_ptr<const State>
    ValidateDriftState(const CentroidDriftSpec& spec) const {
        auto state = LoadState();
        if (!state) {
            throw StatusException(Status::empty_index, "kmeans not loaded");
        }
        if (spec.format != datatype_v<DataType> || spec.dim <= 0 || std::cmp_not_equal(spec.dim, state->dim) ||
            spec.centroid_count != state->k) {
            throw StatusException(Status::invalid_args, "centroid drift spec does not match frozen centroids");
        }
        if (spec.metric != metric::L2 && spec.metric != metric::COSINE) {
            throw StatusException(Status::invalid_metric_type, "unsupported centroid drift metric");
        }
        if (state->metric_bound && spec.metric != state->metric) {
            throw StatusException(Status::invalid_args, "centroid drift metric differs from training metric");
        }
        return state;
    }

    static std::string
    ResolveAssignMetric(const KmeansConfig& cfg, const State& state, bool allow_ip) {
        const std::string m = cfg.metric_type.has_value() ? cfg.metric_type.value() : state.metric;
        if (!CheckMetric(m, allow_ip)) {
            throw StatusException(Status::invalid_metric_type, "FaissKmeans does not support metric " + m);
        }
        if (state.metric_bound && cfg.metric_type.has_value() && m != state.metric) {
            throw StatusException(Status::invalid_args, "assignment metric differs from training metric");
        }
        return m;
    }

    expected<DataSetPtr>
    AssignBatch(const DataSet& dataset, const std::shared_ptr<const State>& state, const std::string& metric_name,
                bool with_distance) const;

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
    if (!CheckMetric(metric_name, true)) {
        return expected<DataSetPtr>::Err(Status::invalid_metric_type, "Invalid metric type");
    }
    if (!kmeans_conf.num_clusters.has_value() || kmeans_conf.num_clusters.value() <= 0) {
        LOG_KNOWHERE_ERROR_ << "kmeans num_clusters must be positive.";
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "kmeans num_clusters must be positive");
    }
    const auto num_clusters = static_cast<size_t>(kmeans_conf.num_clusters.value());
    if (num_rows <= 0 || dim <= 0 || std::cmp_greater(num_clusters, num_rows)) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid cluster count, rows, or dimension");
    }

    auto prev = LoadState();
    const bool streaming = prev && prev->streaming_capable && prev->metric == metric_name &&
                           metric_name != metric::COSINE && !kmeans_conf.random_state.has_value();
    if (prev && prev->streaming_capable && (prev->k != num_clusters || std::cmp_not_equal(prev->dim, dim))) {
        LOG_KNOWHERE_ERROR_ << "train called again with different params: " << num_clusters << " , " << dim;
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "train called again with different params");
    }

    std::vector<float> train_vectors = DecodeWorkingVectors<DataType>(dataset, false, metric_name);
    VariantProgressiveDimIndexFactory factory(metric_name);

    const int niter = kmeans_conf.max_iter.has_value() ? kmeans_conf.max_iter.value() : kmeans_conf.num_iter.value();
    const int outer_trials = (streaming || kmeans_conf.random_state.has_value()) ? 1 : std::min(niter, 3);
    const int base_seed = kmeans_conf.random_state.has_value() ? kmeans_conf.random_state.value() : -1;

    size_t best_score = std::numeric_limits<size_t>::max();
    std::vector<float> best_centroids;
    std::vector<size_t> best_counts;
    std::unique_ptr<uint32_t[]> best_ids;

    for (int trial = 0; trial < outer_trials; ++trial) {
        faiss::Clustering clustering(dim, num_clusters);
        if (streaming) {
            clustering.centroids = prev->float_centroids;
        }
        clustering.seed = (base_seed >= 0) ? (base_seed + trial) : -1;
        clustering.spherical = (metric_name == metric::COSINE);
        clustering.max_points_per_centroid =
            std::max<int>(1, static_cast<int>((static_cast<size_t>(num_rows) / num_clusters) * 11 / 10));
        clustering.verbose = false;
        clustering.niter = niter;

        {
            int num_threads = kmeans_conf.num_build_thread.has_value() ? kmeans_conf.num_build_thread.value() : 0;
            ThreadPool::ScopedBuildOmpSetter setter(num_threads);
            std::unique_ptr<faiss::Index> the_index(factory(static_cast<int>(dim)));
            clustering.train(num_rows, train_vectors.data(), *the_index);
        }

        if (metric_name == metric::COSINE) {
            NormalizeTypedRows<DataType>(clustering.centroids, num_clusters, static_cast<size_t>(dim));
        } else {
            for (float& v : clustering.centroids) {
                v = static_cast<float>(DataType(v));
            }
        }

        // Assign training set in batches to score balance and produce uint32 assignment IDs.
        std::unique_ptr<faiss::Index> assign_index;
        if (metric_name == metric::IP) {
            assign_index = std::make_unique<faiss::IndexFlatIP>(dim);
        } else {
            assign_index = std::make_unique<faiss::IndexFlatL2>(dim);
        }
        assign_index->add(num_clusters, clustering.centroids.data());

        std::vector<size_t> counts(num_clusters, 0);
        auto ids = std::make_unique<uint32_t[]>(num_rows);
        {
            int num_threads = kmeans_conf.num_build_thread.has_value() ? kmeans_conf.num_build_thread.value() : 0;
            ThreadPool::ScopedBuildOmpSetter setter(num_threads);
            std::vector<float> dis(std::min<int64_t>(num_rows, kSearchBatchRows));
            std::vector<faiss::idx_t> idx(std::min<int64_t>(num_rows, kSearchBatchRows));
            for (int64_t start = 0; start < num_rows; start += kSearchBatchRows) {
                const int64_t take = std::min<int64_t>(kSearchBatchRows, num_rows - start);
                assign_index->search(take, train_vectors.data() + start * dim, 1, dis.data(), idx.data());
                for (int64_t r = 0; r < take; ++r) {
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
            best_counts = std::move(counts);
            best_ids = std::move(ids);
        }
    }

    auto next = std::make_shared<State>();
    next->k = num_clusters;
    next->dim = static_cast<size_t>(dim);
    next->metric = metric_name;
    next->metric_bound = true;
    next->streaming_capable = (metric_name != metric::COSINE);

    if (streaming) {
        next->float_centroids = prev->float_centroids;
        next->points_per_cluster = prev->points_per_cluster;
        for (size_t i = 0; i < num_clusters; ++i) {
            if (best_counts[i] > 0) {
                const double old_n = static_cast<double>(next->points_per_cluster[i]);
                const double new_n = static_cast<double>(best_counts[i]);
                for (size_t j = 0; j < next->dim; ++j) {
                    const size_t pos = i * next->dim + j;
                    const float merged = static_cast<float>((static_cast<double>(next->float_centroids[pos]) * old_n +
                                                             static_cast<double>(best_centroids[pos]) * new_n) /
                                                            (old_n + new_n));
                    next->float_centroids[pos] = static_cast<float>(DataType(merged));
                }
                next->points_per_cluster[i] += best_counts[i];
            }
        }
    } else {
        next->float_centroids = std::move(best_centroids);
        next->points_per_cluster = std::move(best_counts);
    }

    next->raw_centroids.resize(num_clusters * next->dim);
    for (size_t i = 0; i < next->raw_centroids.size(); ++i) {
        next->raw_centroids[i] = DataType(next->float_centroids[i]);
        next->float_centroids[i] = static_cast<float>(next->raw_centroids[i]);
    }

    {
        std::scoped_lock lock(mutex_);
        state_ = std::move(next);
    }
    return GenResultDataSet(num_rows, 1, std::move(best_ids));
}

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::AssignBatch(const DataSet& dataset, const std::shared_ptr<const State>& state,
                                              const std::string& metric_name, bool with_distance) const {
    if (dataset.GetDim() != static_cast<int64_t>(state->dim)) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "cluster assignment dimension mismatch");
    }
    const int64_t num_rows = dataset.GetRows();
    std::vector<float> queries = DecodeWorkingVectors<DataType>(dataset, true, metric_name);
    if (num_rows == 0) {
        if (!with_distance) {
            return GenResultDataSet(0, 1, std::make_unique<uint32_t[]>(0));
        }
        return GenResultDataSet(0, 1, std::make_unique<int64_t[]>(0), std::make_unique<float[]>(0));
    }

    const float* centroid_ptr = state->float_centroids.data();

    std::unique_ptr<faiss::Index> index;
    if (metric_name == metric::IP) {
        index = std::make_unique<faiss::IndexFlatIP>(state->dim);
    } else {
        index = std::make_unique<faiss::IndexFlatL2>(state->dim);
    }
    index->add(state->k, centroid_ptr);

    auto legacy_ids = with_distance ? nullptr : std::make_unique<uint32_t[]>(num_rows);
    auto wide_ids = with_distance ? std::make_unique<int64_t[]>(num_rows) : nullptr;
    auto distances = with_distance ? std::make_unique<float[]>(num_rows) : nullptr;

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

        const auto dim = static_cast<int64_t>(state->dim);
        // Keep the direct distance kernel used by single-row search. BLAS can round borderline distances differently.
        const auto batch_rows = std::max<int64_t>(
            1, (static_cast<int64_t>(faiss::distance_compute_blas_threshold) - 1) / std::max<int64_t>(1, dim));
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
                index->search(take, queries.data() + start * state->dim, 1, batch_dis.data(), batch_idx.data());
                for (int64_t r = 0; r < take; ++r) {
                    const auto cid = batch_idx[r];
                    if (cid < 0 || std::cmp_greater_equal(cid, state->k)) {
                        throw StatusException(Status::cluster_inner_error, "cluster assignment ID out of range");
                    }
                    if (!with_distance) {
                        legacy_ids[start + r] = static_cast<uint32_t>(cid);
                    } else {
                        wide_ids[start + r] = static_cast<int64_t>(cid);
                        distances[start + r] =
                            CheckedSquaredDistance(queries.data() + (start + r) * state->dim,
                                                   centroid_ptr + static_cast<size_t>(cid) * state->dim, state->dim);
                    }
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

    if (!with_distance) {
        return GenResultDataSet(num_rows, 1, std::move(legacy_ids));
    }
    return GenResultDataSet(num_rows, 1, std::move(wide_ids), std::move(distances));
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
    return GenResultDataSet(state->k, state->dim, std::move(copy));
}

template <typename DataType>
Status
FaissKmeansClusterNode<DataType>::SetCentroids(const DataSet& centroids) {
    std::vector<float> decoded = DecodeWorkingVectors<DataType>(centroids, false, metric::L2);
    auto next = std::make_shared<State>();
    next->k = static_cast<size_t>(centroids.GetRows());
    next->dim = static_cast<size_t>(centroids.GetDim());
    next->metric = metric::L2;
    next->metric_bound = false;
    next->streaming_capable = false;
    const auto* raw = static_cast<const DataType*>(centroids.GetTensor());
    next->raw_centroids.assign(raw, raw + next->k * next->dim);
    next->float_centroids = std::move(decoded);
    std::scoped_lock lock(mutex_);
    state_ = std::move(next);
    return Status::success;
}

template <typename DataType>
expected<CompactionResult>
FaissKmeansClusterNode<DataType>::BuildCompactionPlan(const std::vector<uint64_t>& centroid_counts, const Config& cfg) {
    auto state = LoadState();
    if (!state) {
        return expected<CompactionResult>::Err(Status::empty_index, "kmeans not loaded");
    }
    const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
    if (centroid_counts.size() != state->k || kmeans_conf.compaction_max_rows.value() <= 0) {
        return expected<CompactionResult>::Err(Status::invalid_args, "invalid compaction counts or max rows");
    }
    const uint64_t max_rows = static_cast<uint64_t>(kmeans_conf.compaction_max_rows.value());
    const uint64_t min_rows = static_cast<uint64_t>(
        std::floor(static_cast<double>(max_rows) * kmeans_conf.compaction_min_rows_ratio.value()));

    uint64_t total_rows = 0;
    std::vector<uint32_t> oversized;
    std::vector<uint32_t> packable;
    for (uint32_t c = 0; c < centroid_counts.size(); ++c) {
        const uint64_t cnt = centroid_counts[c];
        if (cnt == 0) {
            continue;
        }
        if (cnt > std::numeric_limits<uint64_t>::max() - total_rows) {
            return expected<CompactionResult>::Err(Status::arithmetic_overflow, "compaction row count overflow");
        }
        total_rows += cnt;
        if (cnt >= max_rows) {
            oversized.push_back(c);
        } else {
            packable.push_back(c);
        }
    }

    struct GroupBin {
        uint64_t rows = 0;
        uint32_t anchor = 0;
        std::vector<uint32_t> members;
    };
    std::vector<GroupBin> bins;

    if (!packable.empty()) {
        const size_t m = packable.size();
        std::vector<float> sub_centroids(m * state->dim);
        for (size_t i = 0; i < m; ++i) {
            std::copy_n(state->float_centroids.data() + static_cast<size_t>(packable[i]) * state->dim, state->dim,
                        sub_centroids.data() + i * state->dim);
        }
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
            if (used[seed_local]) {
                continue;
            }
            used[seed_local] = 1;
            const uint32_t seed_c = packable[seed_local];
            GroupBin bin{.rows = centroid_counts[seed_c], .anchor = seed_c, .members = {seed_c}};

            sub_index.search(1, sub_centroids.data() + seed_local * state->dim, probe_k, knn_dis.data(),
                             knn_idx.data());
            bool exhausted_window = true;
            for (size_t j = 0; j < probe_k; ++j) {
                const auto cand = knn_idx[j];
                if (cand < 0 || std::cmp_greater_equal(cand, m) || used[cand]) {
                    continue;
                }
                const uint64_t cnt = centroid_counts[packable[cand]];
                if (bin.rows + cnt <= max_rows) {
                    used[cand] = 1;
                    bin.rows += cnt;
                    bin.members.push_back(packable[cand]);
                    if (bin.rows == max_rows) {
                        exhausted_window = false;
                        break;
                    }
                } else {
                    exhausted_window = false;
                }
            }

            if (exhausted_window && probe_k < m && bin.rows < max_rows) {
                std::vector<std::pair<double, size_t>> rest;
                for (size_t j = 0; j < m; ++j) {
                    if (!used[j] && bin.rows + centroid_counts[packable[j]] <= max_rows) {
                        const double d = ExactSquaredDistance(sub_centroids.data() + seed_local * state->dim,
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

        // Absorb underfilled tail bins into their nearest compatible neighbor bin when possible.
        if (min_rows > 0 && bins.size() > 1) {
            bool merged_any = true;
            while (merged_any && bins.size() > 1) {
                merged_any = false;
                for (size_t i = 0; i < bins.size(); ++i) {
                    if (bins[i].rows == 0 || bins[i].rows >= min_rows) {
                        continue;
                    }
                    size_t best_target = bins.size();
                    double best_dist = std::numeric_limits<double>::infinity();
                    for (size_t j = 0; j < bins.size(); ++j) {
                        if (i == j || bins[j].rows == 0 || bins[j].rows + bins[i].rows > max_rows) {
                            continue;
                        }
                        const double d = ExactSquaredDistance(
                            state->float_centroids.data() + static_cast<size_t>(bins[i].anchor) * state->dim,
                            state->float_centroids.data() + static_cast<size_t>(bins[j].anchor) * state->dim,
                            state->dim);
                        if (d < best_dist) {
                            best_dist = d;
                            best_target = j;
                        }
                    }
                    if (best_target < bins.size()) {
                        bins[best_target].rows += bins[i].rows;
                        bins[best_target].members.insert(bins[best_target].members.end(), bins[i].members.begin(),
                                                         bins[i].members.end());
                        bins[i].rows = 0;
                        bins[i].members.clear();
                        merged_any = true;
                    }
                }
                bins.erase(std::remove_if(bins.begin(), bins.end(), [](const GroupBin& b) { return b.rows == 0; }),
                           bins.end());
            }
        }
    }

    for (uint32_t c : oversized) {
        bins.push_back(GroupBin{centroid_counts[c], c, {c}});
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
        result.centroid_groups.push_back(
            CentroidGroup{static_cast<uint32_t>(i), bins[i].rows, std::move(bins[i].members)});
    }
    return result;
}

template <typename DataType>
expected<CentroidPartial>
FaissKmeansClusterNode<DataType>::AccumulateCentroidRows(const DataSet& rows, const std::vector<uint32_t>& offsets,
                                                         const CentroidDriftSpec& spec) const {
    const auto state = ValidateDriftState(spec);
    if (rows.GetDim() != spec.dim || rows.GetRows() < 0 || std::cmp_not_equal(rows.GetRows(), offsets.size()) ||
        std::any_of(offsets.begin(), offsets.end(), [&](uint32_t off) { return off >= spec.centroid_count; })) {
        return expected<CentroidPartial>::Err(Status::invalid_args, "rows and offsets do not match drift spec");
    }
    std::vector<float> vectors = DecodeWorkingVectors<DataType>(rows, true, spec.metric);
    std::unordered_map<uint32_t, size_t> slots;
    for (uint32_t off : offsets) {
        slots.try_emplace(off, 0);
    }
    CentroidPartial result{.spec = spec, .offsets = {}, .counts = {}, .sums = {}};
    result.offsets.reserve(slots.size());
    for (const auto& [off, _] : slots) {
        result.offsets.push_back(off);
    }
    std::sort(result.offsets.begin(), result.offsets.end());
    for (size_t b = 0; b < result.offsets.size(); ++b) {
        slots[result.offsets[b]] = b;
    }
    if (result.offsets.size() > result.sums.max_size() / state->dim) {
        return expected<CentroidPartial>::Err(Status::arithmetic_overflow, "cluster partial is too large");
    }
    result.counts.assign(result.offsets.size(), 0);
    result.sums.assign(result.offsets.size() * state->dim, 0.0);
    for (size_t r = 0; r < offsets.size(); ++r) {
        const size_t bucket = slots.at(offsets[r]);
        ++result.counts[bucket];
        for (size_t d = 0; d < state->dim; ++d) {
            result.sums[bucket * state->dim + d] += static_cast<double>(vectors[r * state->dim + d]);
        }
    }
    return result;
}

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::FinalizeCentroidCandidate(uint32_t first_offset,
                                                            const std::vector<uint64_t>& historical_counts,
                                                            const CentroidPartial& partial) const {
    const auto state = ValidateDriftState(partial.spec);
    const size_t dim = state->dim;
    const size_t k = partial.spec.centroid_count;
    if (first_offset > k || historical_counts.size() > k - first_offset ||
        partial.offsets.size() != partial.counts.size() || partial.offsets.size() > partial.sums.max_size() / dim ||
        partial.sums.size() != partial.offsets.size() * dim) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid centroid candidate range or partial");
    }
    auto output = std::make_unique<DataType[]>(historical_counts.size() * dim);
    std::copy_n(state->raw_centroids.data() + static_cast<size_t>(first_offset) * dim, historical_counts.size() * dim,
                output.get());

    std::vector<double> mean(dim);
    for (size_t b = 0; b < partial.offsets.size(); ++b) {
        const uint32_t offset = partial.offsets[b];
        if (offset < first_offset || offset - first_offset >= historical_counts.size() ||
            (b && offset <= partial.offsets[b - 1]) || partial.counts[b] == 0) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "invalid centroid partial offset or count");
        }
        const size_t local = offset - first_offset;
        const uint64_t n = historical_counts[local];
        const uint64_t m = partial.counts[b];
        if (m > std::numeric_limits<uint64_t>::max() - n) {
            return expected<DataSetPtr>::Err(Status::arithmetic_overflow, "centroid row count overflow");
        }
        double scale = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            const double old_coord = static_cast<double>(static_cast<float>(output[local * dim + d]));
            mean[d] = (static_cast<double>(n) * old_coord + partial.sums[b * dim + d]) / static_cast<double>(n + m);
            if (!std::isfinite(mean[d])) {
                return expected<DataSetPtr>::Err(Status::arithmetic_overflow, "nonfinite centroid mean");
            }
            scale = std::max(scale, std::abs(mean[d]));
        }
        if (partial.spec.metric == metric::COSINE) {
            if (scale == 0.0) {
                continue;
            }
            double sq = 0.0;
            for (double& comp : mean) {
                comp /= scale;
                sq += comp * comp;
            }
            const double norm = std::sqrt(sq);
            for (double& comp : mean) {
                comp /= norm;
            }
        }
        for (size_t d = 0; d < dim; ++d) {
            const DataType val(static_cast<float>(mean[d]));
            if (!std::isfinite(static_cast<float>(val))) {
                return expected<DataSetPtr>::Err(Status::arithmetic_overflow, "centroid coordinate outside dtype");
            }
            output[local * dim + d] = val;
        }
    }
    return GenResultDataSet(historical_counts.size(), dim, std::move(output));
}

template <typename DataType>
expected<std::vector<uint8_t>>
FaissKmeansClusterNode<DataType>::MeasureCentroidOwnership(const DataSet& rows, const std::vector<uint32_t>& offsets,
                                                           const CentroidDriftSpec& spec) const {
    const auto state = ValidateDriftState(spec);
    if (rows.GetDim() != spec.dim || rows.GetRows() < 0 || std::cmp_not_equal(rows.GetRows(), offsets.size()) ||
        std::any_of(offsets.begin(), offsets.end(), [&](uint32_t off) { return off >= spec.centroid_count; })) {
        return expected<std::vector<uint8_t>>::Err(Status::invalid_args, "rows and offsets do not match drift spec");
    }
    if (offsets.empty()) {
        return std::vector<uint8_t>{};
    }
    std::vector<float> vectors = DecodeWorkingVectors<DataType>(rows, true, spec.metric);
    const float* centroids = state->float_centroids.data();

    std::vector<uint8_t> hits(offsets.size(), 1);
    std::vector<double> assigned_dist(offsets.size());
    for (size_t r = 0; r < offsets.size(); ++r) {
        assigned_dist[r] = ExactSquaredDistance(vectors.data() + r * state->dim,
                                                centroids + static_cast<size_t>(offsets[r]) * state->dim, state->dim);
    }

    constexpr size_t kBlockSize = 64;
    for (size_t start = 0; start < spec.centroid_count; start += kBlockSize) {
        const size_t end = std::min<size_t>(start + kBlockSize, spec.centroid_count);
        for (size_t r = 0; r < offsets.size(); ++r) {
            if (!hits[r]) {
                continue;
            }
            for (size_t j = start; j < end; ++j) {
                if (j != offsets[r] && ExactSquaredDistance(vectors.data() + r * state->dim, centroids + j * state->dim,
                                                            state->dim) < assigned_dist[r]) {
                    hits[r] = 0;
                    break;
                }
            }
        }
    }
    return hits;
}

KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp32);
KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp16);
KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, bf16);

}  // namespace knowhere
