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
    if (rows < 0 || (!allow_empty && rows == 0) || dim <= 0 ||
        static_cast<uint64_t>(dim) >
            std::numeric_limits<size_t>::max() / sizeof(float) / static_cast<uint64_t>(std::max<int64_t>(rows, 1)) ||
        (rows > 0 && dataset.GetTensor() == nullptr)) {
        throw StatusException(Status::invalid_args, "invalid cluster vector shape");
    }
}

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
    ValidateClusterDataSetShape(dataset, allow_empty);
    const auto rows = dataset.GetRows();
    const auto dim = dataset.GetDim();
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
        ValidateFiniteBuffer(out.data(), out.size(), "nonfinite normalized cluster vector");
    }
    return out;
}

template <typename DataType>
const float*
BorrowOrDecodeVectors(const DataSet& dataset, bool allow_empty, const std::string& metric_name,
                      std::vector<float>& scratch) {
    ValidateClusterDataSetShape(dataset, allow_empty);
    const auto rows = dataset.GetRows();
    if (rows == 0) {
        return nullptr;
    }
    if constexpr (std::is_same_v<DataType, fp32>) {
        if (metric_name != metric::COSINE) {
            const auto* raw = static_cast<const float*>(dataset.GetTensor());
            const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dataset.GetDim());
            ValidateFiniteBuffer(raw, total, "nonfinite cluster vector value");
            return raw;
        }
    }
    scratch = DecodeWorkingVectors<DataType>(dataset, allow_empty, metric_name);
    return scratch.data();
}

double
CentroidDissimilarity(const float* lhs, const float* rhs, size_t dim, const std::string& metric_name) {
    double acc = 0.0;
    if (metric_name == metric::L2) {
        for (size_t d = 0; d < dim; ++d) {
            const double diff = static_cast<double>(lhs[d]) - static_cast<double>(rhs[d]);
            acc += diff * diff;
        }
        return acc;
    }
    for (size_t d = 0; d < dim; ++d) {
        acc += static_cast<double>(lhs[d]) * static_cast<double>(rhs[d]);
    }
    return -acc;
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
        return AssignBatch(dataset, state, state->metric.empty() ? std::string(metric::L2) : state->metric);
    }

    expected<DataSetPtr>
    Assign(const DataSet& dataset, const Config& cfg) override {
        const auto& kmeans_conf = static_cast<const KmeansConfig&>(cfg);
        auto state = LoadState();
        if (!state) {
            LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
            return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
        }
        const std::string metric_name = ResolveAssignMetric(kmeans_conf, *state);
        return AssignBatch(dataset, state, metric_name);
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

    static std::string
    ResolveAssignMetric(const KmeansConfig& cfg, const State& state) {
        const std::string m = cfg.metric_type.has_value() ? cfg.metric_type.value() : state.metric;
        if (!CheckMetric(m)) {
            throw StatusException(Status::invalid_metric_type, "FaissKmeans does not support metric " + m);
        }
        if (cfg.metric_type.has_value() && m != state.metric) {
            throw StatusException(Status::invalid_args, "assignment metric differs from training metric");
        }
        return m;
    }

    expected<DataSetPtr>
    AssignBatch(const DataSet& dataset, const std::shared_ptr<const State>& state,
                const std::string& metric_name) const;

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

    std::vector<float> train_vectors = DecodeWorkingVectors<DataType>(dataset, false, metric_name);

    // Serialize writers so concurrent streaming Train() calls evolve the snapshot atomically,
    // while Assign/GetCentroids/BuildCompactionPlan remain lock-free snapshot readers.
    std::unique_lock<std::mutex> train_lock(train_mutex_);
    auto prev = LoadState();
    const bool wants_streaming = (metric_name != metric::COSINE) && !kmeans_conf.random_state.has_value();
    const bool streaming = prev && prev->streaming_capable && wants_streaming;
    if (streaming && (prev->k != num_clusters || std::cmp_not_equal(prev->dim, dim) || prev->metric != metric_name)) {
        LOG_KNOWHERE_ERROR_ << "train called again with different params: " << num_clusters << " , " << dim << " , "
                            << metric_name;
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "train called again with different params");
    }

    VariantProgressiveDimIndexFactory factory(metric_name);

    const int niter = kmeans_conf.max_iter.has_value() ? kmeans_conf.max_iter.value() : kmeans_conf.num_iter.value();
    const int outer_trials = (streaming || kmeans_conf.random_state.has_value()) ? 1 : std::min(niter, 3);
    const int base_seed = kmeans_conf.random_state.has_value() ? kmeans_conf.random_state.value() : -1;

    size_t best_score = std::numeric_limits<size_t>::max();
    std::vector<float> best_centroids;
    std::vector<size_t> best_counts;
    std::unique_ptr<uint32_t[]> best_ids;

    const int64_t assign_batch_rows = NonBlasBatchRows(dim);
    const uint64_t raw_max_ppc = (static_cast<uint64_t>(num_rows) / num_clusters) * 11ULL / 10ULL;
    const int clamped_max_ppc = static_cast<int>(
        std::clamp<uint64_t>(raw_max_ppc, 1ULL, static_cast<uint64_t>(std::numeric_limits<int>::max())));

    for (int trial = 0; trial < outer_trials; ++trial) {
        faiss::Clustering clustering(dim, num_clusters);
        if (streaming) {
            clustering.centroids = prev->float_centroids;
        }
        clustering.seed = (base_seed >= 0) ? (base_seed + trial) : -1;
        clustering.spherical = (metric_name == metric::COSINE);
        clustering.max_points_per_centroid = clamped_max_ppc;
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
        ValidateFiniteBuffer(clustering.centroids.data(), clustering.centroids.size(),
                             "nonfinite trained centroid coordinate");

        // Assign training set using the non-BLAS batch size and the same flat metric index
        // as VariantProgressiveDimIndexFactory (L2 vs IP for both IP and normalized COSINE).
        std::unique_ptr<faiss::Index> assign_index;
        if (metric_name == metric::L2) {
            assign_index = std::make_unique<faiss::IndexFlatL2>(dim);
        } else {
            assign_index = std::make_unique<faiss::IndexFlatIP>(dim);
        }
        assign_index->add(num_clusters, clustering.centroids.data());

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
                assign_index->search(take, train_vectors.data() + start * dim, 1, dis.data(), idx.data());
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
            best_counts = std::move(counts);
            best_ids = std::move(ids);
        }
    }

    auto next = std::make_shared<State>();
    next->k = num_clusters;
    next->dim = static_cast<size_t>(dim);
    next->metric = metric_name;
    next->streaming_capable = wants_streaming;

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
FaissKmeansClusterNode<DataType>::AssignBatch(const DataSet& dataset, const std::shared_ptr<const State>& state,
                                              const std::string& metric_name) const {
    if (dataset.GetDim() != static_cast<int64_t>(state->dim)) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "cluster assignment dimension mismatch");
    }
    const int64_t num_rows = dataset.GetRows();
    std::vector<float> scratch_queries;
    const float* query_ptr = BorrowOrDecodeVectors<DataType>(dataset, true, metric_name, scratch_queries);
    if (num_rows == 0) {
        return GenResultDataSet(0, 1, std::make_unique<uint32_t[]>(0));
    }

    std::unique_ptr<faiss::Index> index;
    if (metric_name == metric::L2) {
        index = std::make_unique<faiss::IndexFlatL2>(state->dim);
    } else {
        index = std::make_unique<faiss::IndexFlatIP>(state->dim);
    }
    index->add(state->k, state->float_centroids.data());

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
                index->search(take, query_ptr + start * state->dim, 1, batch_dis.data(), batch_idx.data());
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
        std::unique_ptr<faiss::Index> sub_index;
        if (state->metric == metric::L2) {
            sub_index = std::make_unique<faiss::IndexFlatL2>(state->dim);
        } else {
            sub_index = std::make_unique<faiss::IndexFlatIP>(state->dim);
        }
        sub_index->add(m, sub_centroids.data());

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

            sub_index->search(1, sub_centroids.data() + seed_local * state->dim, probe_k, knn_dis.data(),
                              knn_idx.data());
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
                        break;
                    }
                }
            }

            if (probe_k < m && bin.rows < max_rows) {
                std::vector<std::pair<double, size_t>> rest;
                for (size_t j = 0; j < m; ++j) {
                    if (!used[j] && bin.rows + centroid_counts[packable[j]] <= max_rows) {
                        const double d =
                            CentroidDissimilarity(sub_centroids.data() + seed_local * state->dim,
                                                  sub_centroids.data() + j * state->dim, state->dim, state->metric);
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
                        const double d = CentroidDissimilarity(
                            state->float_centroids.data() + static_cast<size_t>(bins[i].anchor) * state->dim,
                            state->float_centroids.data() + static_cast<size_t>(bins[j].anchor) * state->dim,
                            state->dim, state->metric);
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

KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp32);
KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp16);
KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, bf16);

}  // namespace knowhere
