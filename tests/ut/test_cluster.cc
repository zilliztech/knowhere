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

#include <sys/stat.h>

#include <thread>
#include <unordered_set>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/Clustering.h"
#include "faiss/IndexFlat.h"
#include "faiss/SuperKMeans.h"
#include "faiss/cppcontrib/knowhere/utils/binary_distances.h"
#include "faiss/impl/ClusteringHelpers.h"
#include "hnswlib/hnswalg.h"
#include "knowhere/bitsetview.h"
#include "knowhere/cluster/cluster_factory.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/dataset.h"
#include "knowhere/log.h"
#include "utils.h"

namespace {
constexpr float kKnnRecallThreshold = 0.1f;
constexpr float kKnnMinClusterSizeRatio = 0.1f;
constexpr float kKnnMaxClusterSizeRatio = 10.0f;
}  // namespace

// use kNN search to test the correctness of kmeans
TEST_CASE("Test Kmeans With Float Vector", "[float metrics]") {
    using Catch::Approx;

    size_t nb = 100000, nq = 100, nt, ns;
    const int64_t dim = 128;
    const int64_t num_clusters = 10;
    const std::string NUM_CLUSTERS = "num_clusters";
    const std::string NUM_ITER = "num_iter";
    auto topk = 1;
    auto maxTopK = 10;
    auto nprobes = 3;
    auto num_trains = 10;
    auto base_gen = [=]() {
        knowhere::Json json;
        json[NUM_CLUSTERS] = num_clusters;
        json[NUM_ITER] = 7;
        json[knowhere::meta::NUM_BUILD_THREAD] = 1;
        return json;
    };

    std::unique_ptr<float[]> sampled_data;
    auto base_ds = GenDataSet(nb, dim);
    auto query_ds = GenDataSet(nq, dim);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
        {knowhere::meta::TOPK, maxTopK},
    };
    knowhere::BitsetView bitset;
    auto gt = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, conf, bitset);

    SECTION("Test Kmeans result") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::ClusterEnum::CLUSTER_KMEANS, base_gen)}));
        auto cluster = knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(name).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(cluster.Type() == name);

        for (int i = 0; i < num_trains; i++) {
            GenRandomSlice<float>((const float*)base_ds->GetTensor(), nb, dim, 0.01, sampled_data, ns);
            auto sample_ds = knowhere::GenDataSet(ns, dim, sampled_data.get());
            auto res = cluster.Train(*sample_ds, json);
            REQUIRE(res.has_value());
        }

        std::vector<std::vector<int64_t>> ids(num_clusters);
        size_t min_cluster_size = nb, max_cluster_size = 0, avg_cluster_size = 0;
        auto res_assign = cluster.Assign(*base_ds);
        REQUIRE(res_assign.has_value());
        for (int64_t i = 0; i < nb; ++i) {
            auto centroid_id = reinterpret_cast<const uint32_t*>(res_assign.value()->GetTensor())[i];
            REQUIRE(centroid_id < num_clusters);
            ids[centroid_id].push_back(i);
        }
        for (size_t i = 0; i < num_clusters; i++) {
            size_t cs = ids[i].size();
            if (cs < min_cluster_size) {
                min_cluster_size = cs;
            }
            if (cs > max_cluster_size) {
                max_cluster_size = cs;
            }
            avg_cluster_size += cs;
        }
        avg_cluster_size /= num_clusters;
        REQUIRE((float(min_cluster_size) / float(avg_cluster_size) > kKnnMinClusterSizeRatio));
        REQUIRE((float(max_cluster_size) / float(avg_cluster_size) < kKnnMaxClusterSizeRatio));
        faiss::IndexFlatL2 index(dim);
        res_assign = cluster.Assign(*query_ds);
        REQUIRE(res_assign.has_value());

        // each query select its nearest cluster as the result
        // like ivfflat choose nprobe=1
        std::vector<std::vector<int64_t>> result_assign(nq);
        for (int64_t i = 0; i < nq; ++i) {
            auto centroid_id = reinterpret_cast<const uint32_t*>(res_assign.value()->GetTensor())[i];
            result_assign[i] = ids[centroid_id];
        }
        res_assign.value().reset();
        float recall_top1 = GetKNNRecall(*gt.value(), result_assign, 1);
        LOG_KNOWHERE_INFO_ << "recall_top1: " << recall_top1;
        float recall_top10 = GetKNNRecall(*gt.value(), result_assign, maxTopK);
        LOG_KNOWHERE_INFO_ << "recall_top10: " << recall_top10;

        result_assign.clear();
        auto res_centroids = cluster.GetCentroids();
        REQUIRE(res_centroids.has_value());
        const float* centroids = static_cast<const float*>(res_centroids.value()->GetTensor());
        const float* queries = static_cast<const float*>(query_ds->GetTensor());
        index.add(num_clusters, centroids);
        nq = 100;
        std::vector<std::vector<int64_t>> result(nq);
        for (int64_t i = 0; i < nq; ++i) {
            std::vector<float> dis(nprobes);
            std::vector<faiss::idx_t> idx(nprobes);
            index.search(1, &queries[i * dim], nprobes, dis.data(), idx.data());
            for (int64_t j = 0; j < nprobes; j++) {
                auto centroid_id = idx[j];
                result[i].insert(result[i].end(), ids[centroid_id].begin(), ids[centroid_id].end());
            }
        }
        float recall = GetKNNRecall(*gt.value(), result, nprobes);
        LOG_KNOWHERE_INFO_ << "recall: " << recall;
        REQUIRE(recall > kKnnRecallThreshold);
    }
}

// Spherical training must return the requested number of unit-normalized centroids.
TEST_CASE("Test SuperKMeans Spherical", "[cluster]") {
    const int d = 64;
    const int k = 16;
    const size_t n = 256;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<float> x(n * d);
    for (auto& v : x) {
        v = dist(rng);
    }

    faiss::SuperKMeansParameters sp;
    sp.seed = 42;
    sp.niter = 2;
    sp.spherical = true;
    faiss::SuperKMeans sc(d, k, sp);
    REQUIRE_NOTHROW(sc.train(n, x.data()));
    REQUIRE(sc.centroids.size() == static_cast<size_t>(k * d));

    // Centroids must be unit norm under spherical clustering.
    for (int j = 0; j < k; ++j) {
        float norm = 0.f;
        for (int i = 0; i < d; ++i) {
            norm += sc.centroids[j * d + i] * sc.centroids[j * d + i];
        }
        norm = std::sqrt(norm);
        REQUIRE(norm == Catch::Approx(1.f).margin(1e-4));
    }
}

TEST_CASE("Test SuperKMeans with 256 centroids", "[cluster]") {
    constexpr int d = 64;
    constexpr int k = 256;
    constexpr size_t n = 1024;

    std::mt19937 rng(43);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<float> x(n * d);
    for (auto& v : x) {
        v = dist(rng);
    }

    faiss::SuperKMeansParameters sp;
    sp.seed = 43;
    sp.niter = 2;
    faiss::SuperKMeans clustering(d, k, sp);
    REQUIRE_NOTHROW(clustering.train(n, x.data()));
    REQUIRE(clustering.centroids.size() == static_cast<size_t>(k * d));
}

TEST_CASE("SuperKMeans subsampled training matches explicitly sampled input", "[cluster][superkmeans][upgrade]") {
    constexpr int d = 64, k = 16, n = 2048;
    const bool subsample = GENERATE(false, true);
    const bool faster = GENERATE(false, true);
    const bool spherical = GENERATE(false, true);
    CAPTURE(subsample, faster, spherical);
    std::mt19937 rng(2048);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(n * d);
    for (auto& v : x) v = normal(rng);
    const auto original = x;
    faiss::SuperKMeansParameters cp;
    cp.seed = 71;
    cp.niter = 4;
    cp.min_points_per_centroid = 1;
    cp.max_points_per_centroid = subsample ? 16 : n;
    cp.use_faster_subsampling = faster;
    cp.spherical = spherical;
    faiss::idx_t reference_n = n;
    const float* reference_x = x.data();
    std::unique_ptr<uint8_t[]> sampled;
    if (subsample) {
        faiss::Clustering sampling_config(d, k, cp);
        uint8_t* data = nullptr;
        float* weights = nullptr;
        reference_n =
            faiss::detail::subsample_training_set(sampling_config, n, reinterpret_cast<const uint8_t*>(x.data()),
                                                  d * sizeof(float), nullptr, &data, &weights);
        sampled.reset(data);
        REQUIRE(weights == nullptr);
        REQUIRE(reference_n == k * cp.max_points_per_centroid);
        reference_x = reinterpret_cast<const float*>(sampled.get());
    }
    faiss::SuperKMeans actual(d, k, cp), reference(d, k, cp);
    actual.train(n, x.data());
    reference.train(reference_n, reference_x);
    REQUIRE(x == original);
    REQUIRE(actual.iteration_stats.size() == static_cast<size_t>(cp.niter));
    REQUIRE(actual.centroids.size() == static_cast<size_t>(k * d));
    for (size_t i = 0; i < actual.centroids.size(); ++i) {
        REQUIRE(std::isfinite(actual.centroids[i]));
        REQUIRE(actual.centroids[i] == Catch::Approx(reference.centroids[i]).margin(1e-5));
    }
    for (size_t i = 0; i < actual.iteration_stats.size(); ++i) {
        REQUIRE(std::isfinite(actual.iteration_stats[i].obj));
        REQUIRE(actual.iteration_stats[i].obj == Catch::Approx(reference.iteration_stats[i].obj).epsilon(1e-5));
    }
}

TEST_CASE("FaissKmeans Assign matches single-row IndexFlat across row counts", "[cluster]") {
    const int64_t num_rows = GENERATE(1, 3, 17, 250, 2500);
    constexpr int64_t dim = 512;
    constexpr int64_t k = 8;
    CAPTURE(num_rows);

    auto train_ds = GenDataSet(128, dim, 101);
    auto query_ds = GenDataSet(num_rows, dim, 202);

    auto cluster_res =
        knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(knowhere::ClusterEnum::CLUSTER_KMEANS);
    REQUIRE(cluster_res.has_value());
    auto cluster = cluster_res.value();

    knowhere::Json cfg = {
        {"num_clusters", k},
        {"num_iter", 5},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
    };
    auto train_res = cluster.Train(*train_ds, cfg);
    REQUIRE(train_res.has_value());

    auto centroids_res = cluster.GetCentroids();
    REQUIRE(centroids_res.has_value());
    const auto* centroids = static_cast<const float*>(centroids_res.value()->GetTensor());

    faiss::IndexFlatL2 ref_index(dim);
    ref_index.add(k, centroids);

    auto assign_res = cluster.Assign(*query_ds);
    REQUIRE(assign_res.has_value());
    REQUIRE(assign_res.value()->GetRows() == num_rows);
    const auto* got_ids = static_cast<const uint32_t*>(assign_res.value()->GetTensor());
    const auto* queries = static_cast<const float*>(query_ds->GetTensor());

    for (int64_t i = 0; i < num_rows; ++i) {
        float dis = 0.0f;
        faiss::idx_t expected_id = -1;
        ref_index.search(1, queries + i * dim, 1, &dis, &expected_id);
        REQUIRE(static_cast<faiss::idx_t>(got_ids[i]) == expected_id);
    }
}

TEST_CASE("FaissKmeans concurrent Assign calls are thread-safe and deterministic", "[cluster]") {
    constexpr int64_t dim = 512;
    constexpr int64_t k = 8;
    constexpr int64_t num_rows = 2500;

    auto train_ds = GenDataSet(128, dim, 303);
    auto query_ds = GenDataSet(num_rows, dim, 404);

    auto cluster_res =
        knowhere::ClusterFactory::Instance().Create<knowhere::fp32>(knowhere::ClusterEnum::CLUSTER_KMEANS);
    REQUIRE(cluster_res.has_value());
    auto cluster = cluster_res.value();

    knowhere::Json cfg = {
        {"num_clusters", k},
        {"num_iter", 5},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
    };
    REQUIRE(cluster.Train(*train_ds, cfg).has_value());

    auto baseline_res = cluster.Assign(*query_ds);
    REQUIRE(baseline_res.has_value());
    const auto* baseline_ptr = static_cast<const uint32_t*>(baseline_res.value()->GetTensor());
    std::vector<uint32_t> baseline(baseline_ptr, baseline_ptr + num_rows);

    constexpr int kThreads = 8;
    constexpr int kIters = 4;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    std::vector<std::vector<uint32_t>> outputs(kThreads * kIters);
    std::vector<uint8_t> ok(kThreads * kIters, 0);

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int it = 0; it < kIters; ++it) {
                auto res = cluster.Assign(*query_ds);
                const int slot = t * kIters + it;
                if (res.has_value() && res.value()->GetRows() == num_rows) {
                    const auto* ptr = static_cast<const uint32_t*>(res.value()->GetTensor());
                    outputs[slot].assign(ptr, ptr + num_rows);
                    ok[slot] = 1;
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    for (int i = 0; i < kThreads * kIters; ++i) {
        REQUIRE(ok[i] == 1);
        REQUIRE(outputs[i] == baseline);
    }
}
