// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#include <faiss/IndexFlat.h>
#include <faiss/utils/distances.h>
#include <folly/ScopeGuard.h>
#include <omp.h>

#include <deque>

#include "cluster/kmeans/kmeans_config.h"
#include "common/metric.h"
#include "faiss/Clustering.h"
#include "knowhere/cluster/cluster_factory.h"
#include "knowhere/cluster/cluster_node.h"
#include "knowhere/comp/task.h"
#include "knowhere/thread_pool.h"

namespace knowhere {

struct VariantProgressiveDimIndexFactory : public faiss::ProgressiveDimIndexFactory {
    VariantProgressiveDimIndexFactory(const std::string& metric) {
        this->metric = metric;
    }
    /// ownership transferred to caller
    faiss::Index*
    operator()(int dim) override {
        if (metric == metric::L2) {
            return new faiss::IndexFlatL2(dim);
        } else {
            return new faiss::IndexFlatIP(dim);
        }
    }

    ~VariantProgressiveDimIndexFactory() override {
    }

 private:
    std::string metric;
};

template <typename DataType>
class FaissKmeansClusterNode : public ClusterNode {
 public:
    FaissKmeansClusterNode(const Object& object) {
        search_pool = ThreadPool::GetGlobalSearchThreadPool();
        build_pool = ThreadPool::GetGlobalBuildThreadPool();
    }

    // kmeans train, return id_mapping
    // (rows, uint32_t* id_mapping)
    expected<DataSetPtr>
    Train(const DataSet& dataset, const Config& cfg) override;

    // cluster assign, return id_mapping
    // (rows, uint32_t* id_mapping)
    expected<DataSetPtr>
    Assign(const DataSet& dataset) override {
        size_t score;
        // The trained centroids are read-only during Assign.
        // Keep per-cluster counts per invocation so independent callers can assign concurrently.
        std::vector<size_t> out_points_per_cluster;
        return AssignInternal(dataset, false, score, out_points_per_cluster);
    }

    // return centroids, must be called after trained
    // (rows, dim, centroid_vector_list)
    expected<DataSetPtr>
    GetCentroids() const override;

    std::unique_ptr<Config>
    CreateConfig() const override;

    std::string
    Type() const override;

    ~FaissKmeansClusterNode() override {
    }

    inline bool
    CheckMetric(const std::string& metric) {
        if (metric != metric::L2 && metric != metric::IP) {
            LOG_KNOWHERE_ERROR_ << "FaissKmeans currently only supports L2 and IP metric type" << std::endl;
            return false;
        } else {
            return true;
        }
    }

 private:
    expected<DataSetPtr>
    AssignInternal(const DataSet& dataset, bool balance, size_t& score, std::vector<size_t>& out_points_per_cluster);
    std::shared_ptr<faiss::Clustering> clustering;
    std::unique_ptr<faiss::ProgressiveDimIndexFactory> index_factory;
    std::shared_ptr<ThreadPool> search_pool;
    std::shared_ptr<ThreadPool> build_pool;
    std::vector<size_t> points_per_cluster;
};

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::Train(const DataSet& dataset, const Config& cfg) {
    auto kmeans_conf = static_cast<const KmeansConfig&>(cfg);
    const auto dim = dataset.GetDim();
    const auto num_rows = dataset.GetRows();
    if (!CheckMetric(kmeans_conf.metric_type.value())) {
        LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << kmeans_conf.metric_type.value();
        return expected<DataSetPtr>::Err(Status::invalid_metric_type, "Invalid metric type");
    }
    if (!kmeans_conf.num_clusters.has_value()) {
        LOG_KNOWHERE_ERROR_ << "kmeans num_clusters is empty." << std::endl;
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "kmeans num_clusters is empty");
    }
    index_factory = std::make_unique<VariantProgressiveDimIndexFactory>(kmeans_conf.metric_type.value());
    const auto num_clusters = kmeans_conf.num_clusters.value();
    std::shared_ptr<faiss::Clustering> previous_clustering = clustering;
    if (previous_clustering && (std::cmp_not_equal(previous_clustering->k, static_cast<size_t>(num_clusters)) ||
                                std::cmp_not_equal(previous_clustering->d, static_cast<size_t>(dim)))) {
        LOG_KNOWHERE_ERROR_ << "train called again with different params: " << num_clusters << " , " << dim
                            << std::endl;
        return expected<DataSetPtr>::Err(Status::invalid_param_in_json, "rain called again with different params");
    }
    std::vector<size_t> total_points_per_cluster = points_per_cluster;
    size_t best_score = static_cast<size_t>(-1), current_score = 0;
    std::vector<size_t> best_point_per_cluster;
    expected<DataSetPtr> best_res;
    std::shared_ptr<faiss::Clustering> best_clustering;
    // for first train batch try several kmeans to select the one which brings max balance
    int num_iter = previous_clustering ? 1 : kmeans_conf.num_iter.value();
    for (int i = 0; i < num_iter; i++) {
        points_per_cluster.resize(num_clusters);
        clustering = std::make_shared<faiss::Clustering>(dim, num_clusters);
        if (previous_clustering) {
            clustering->centroids = previous_clustering->centroids;
        }
        // clustering->progressive_dim_steps = kmeans_conf.dim_steps.value();
        clustering->seed = -1;
        // clustering->apply_pca = kmeans_conf.with_pca.value();
        clustering->max_points_per_centroid = (num_rows / num_clusters) * 11 / 10;
        clustering->verbose = true;
        clustering->niter = kmeans_conf.num_iter.value();

        LOG_KNOWHERE_INFO_ << "start cluster training with " << num_rows << " vectors, num clusters: " << num_clusters
                           << " metric type: " << kmeans_conf.metric_type.value();
        auto train_data = static_cast<const DataType*>(dataset.GetTensor());
        {
            {
                int num_threads = kmeans_conf.num_build_thread.has_value() ? kmeans_conf.num_build_thread.value() : 0;
                ThreadPool::ScopedBuildOmpSetter setter(num_threads);
                faiss::Index* the_index = (*index_factory)(dataset.GetDim());
                clustering->train(num_rows, train_data, *the_index);
                delete the_index;
            }
            auto res = AssignInternal(dataset, false, current_score, points_per_cluster);
            if (!res.has_value()) {
                return res;
            }
            if (current_score < best_score) {
                best_score = current_score;
                best_clustering = clustering;
                best_point_per_cluster = points_per_cluster;
                best_res = res;
            }
        }
    }
    clustering = best_clustering;
    LOG_KNOWHERE_INFO_ << "training done. best_score: " << best_score;
    float a = 1.0;
    if (previous_clustering) {
        // update streaming training
        // c_t+1 = [(c_t * n_t * a) + (x_t * m_t)] / [n_t + m_t]
        // n_t+t = n_t * a + m_t
        for (size_t i = 0; i < clustering->k; i++) {
            if (best_point_per_cluster[i]) {
                for (size_t j = 0; std::cmp_less(j, static_cast<size_t>(dim)); j++) {
                    size_t index = i * dim + j;
                    previous_clustering->centroids[index] =
                        (previous_clustering->centroids[index] * total_points_per_cluster[i] * a +
                         clustering->centroids[index] * best_point_per_cluster[i]) /
                        (best_point_per_cluster[i] + total_points_per_cluster[i]);
                }
                total_points_per_cluster[i] += best_point_per_cluster[i];
            }
        }
        clustering = previous_clustering;
        points_per_cluster = total_points_per_cluster;
    }
    return best_res;
}

template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::AssignInternal(const DataSet& dataset, bool balance, size_t& score,
                                                 std::vector<size_t>& out_points_per_cluster) {
    if (!clustering) {
        LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
        return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
    }
    const auto num_rows = dataset.GetRows();
    const float* queries = static_cast<const float*>(dataset.GetTensor());
    size_t probes = balance ? clustering->k : 1;
    std::vector<DataType> dis(num_rows * probes);
    std::vector<faiss::idx_t> idx(num_rows * probes);
    size_t minimum_row = 3;
    size_t avg_points_per_cluster = (num_rows / clustering->k);
    size_t max_points_per_cluster = avg_points_per_cluster * 2;
    size_t min_points_per_cluster = avg_points_per_cluster / 100 + 1;
    size_t min_points_for_transfer = min_points_per_cluster * 10;
    size_t num_points_assigned_not_optimally = 0;
    std::vector<size_t> location_diff(num_rows, 0);
    out_points_per_cluster.assign(clustering->k, 0);
    auto p_id = std::make_unique<uint32_t[]>(num_rows);
    std::unique_ptr<faiss::Index> index((*index_factory)(dataset.GetDim()));
    if (!index->is_trained) {
        index->train(clustering->k, clustering->centroids.data());
    }

    index->add(clustering->k, clustering->centroids.data());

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

        const auto dim = dataset.GetDim();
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
            const auto count = std::min(batch_rows, num_rows - row);
            in_flight.emplace_back(search_pool->push([&, row, count, dim] {
                ThreadPool::ScopedSearchOmpSetter setter(1);
                index->search(count, queries + row * dim, probes, dis.data() + row * probes, idx.data() + row * probes);
            }));
            row += count;
        }
        while (!in_flight.empty()) {
            consume_one();
        }
        drain.dismiss();
        if (first_error) {
            first_error.throw_exception();
        }
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
    }
    // Balancing looks for cluster which didn't have enough points
    // and tries to move points from other clusters which have more than enough points.
    // But it moves a point from that cluster only if it is close enough to the cluster we want to move it to.
    if (balance) {
        for (int i = 0; i < num_rows; i++) {
            for (size_t j = 0; j < clustering->k; j++) {
                faiss::idx_t next_best = idx[i * clustering->k + j];
                if (out_points_per_cluster[next_best] < max_points_per_cluster) {
                    p_id.get()[i] = next_best;
                    out_points_per_cluster[next_best]++;
                    if (j > 0) {
                        location_diff[i] = j;
                        num_points_assigned_not_optimally++;
                    }
                    break;
                }
            }
        }
        std::sort(location_diff.begin(), location_diff.end(), std::greater<size_t>());
    } else {
        for (int i = 0; i < num_rows; i++) {
            p_id.get()[i] = idx[i];
            out_points_per_cluster[idx[i]]++;
        }
    }
    size_t min_points = num_rows;
    size_t max_points = 0;

    for (size_t i = 0; i < clustering->k; i++) {
        if (out_points_per_cluster[i] < min_points) {
            min_points = out_points_per_cluster[i];
        }
        if (out_points_per_cluster[i] > max_points) {
            max_points = out_points_per_cluster[i];
        }
        while (balance && out_points_per_cluster[i] < min_points_per_cluster) {
            size_t best_row = clustering->k + 1;
            int selected_point = -1;
            for (int j = 0; j < num_rows; j++) {
                bool found = false;
                if (p_id.get()[j] != static_cast<uint32_t>(i)) {
                    faiss::idx_t* row_selections = idx.data() + j * clustering->k;
                    for (size_t l = 1; l < clustering->k; l++) {
                        if (std::cmp_equal(row_selections[l], static_cast<faiss::idx_t>(i)) &&
                            out_points_per_cluster[row_selections[0]] > min_points_for_transfer) {
                            if (l < best_row) {
                                best_row = l;
                                selected_point = j;
                                if (l <= minimum_row) {
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (found) {
                        break;
                    }
                }
            }
            auto old_cluster = p_id.get()[selected_point];
            p_id.get()[selected_point] = i;
            out_points_per_cluster[i]++;
            out_points_per_cluster[old_cluster]--;
        }
    }
    LOG_KNOWHERE_INFO_ << "End assign: min points: " << min_points << " max points: " << max_points
                       << " num reassigned: " << num_points_assigned_not_optimally
                       << " max shift: " << location_diff[0];
    score = max_points - min_points;
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(num_rows);
    ret_ds->SetTensor(std::move(p_id));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

// return centroids, must be called after trained
// (rows, dim, centroid_vector_list)
template <typename DataType>
expected<DataSetPtr>
FaissKmeansClusterNode<DataType>::GetCentroids() const {
    if (!clustering) {
        LOG_KNOWHERE_ERROR_ << "Kmeans not prepared";
        return expected<DataSetPtr>::Err(Status::empty_index, "kmeans not loaded");
    }
    auto ret_ds = std::make_shared<DataSet>();
    auto centroids = std::make_unique<DataType[]>(clustering->k * clustering->d);
    memcpy(centroids.get(), clustering->centroids.data(), sizeof(DataType) * clustering->k * clustering->d);
    ret_ds->SetRows(clustering->k);
    ret_ds->SetDim(clustering->d);
    ret_ds->SetTensor(std::move(centroids));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

template <typename DataType>
std::unique_ptr<Config>
FaissKmeansClusterNode<DataType>::CreateConfig() const {
    return std::make_unique<KmeansConfig>();
}

template <typename DataType>
std::string
FaissKmeansClusterNode<DataType>::Type() const {
    return knowhere::ClusterEnum::CLUSTER_KMEANS;
}

KNOWHERE_CLUSTER_SIMPLE_REGISTER_GLOBAL(KMEANS, FaissKmeansClusterNode, fp32);

}  // namespace knowhere
