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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <limits>
#include <optional>
#include <random>
#include <thread>
#include <unordered_set>
#include <utility>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "cluster/kmeans/compaction.h"
#include "faiss/Clustering.h"
#include "faiss/IndexFlat.h"
#include "faiss/SuperKMeans.h"
#include "faiss/cppcontrib/knowhere/utils/binary_distances.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/impl/ClusteringHelpers.h"
#include "hnswlib/hnswalg.h"
#include "knowhere/bitsetview.h"
#include "knowhere/cluster/cluster_factory.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/dataset.h"
#include "knowhere/log.h"
#include "knowhere/thread_pool.h"
#include "knowhere/utils.h"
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
        json["random_state"] = 42;
        json[knowhere::meta::NUM_BUILD_THREAD] = 1;
        return json;
    };

    auto sample_slice_deterministic = [&](const float* src, size_t total_rows, uint32_t stride_mod, uint32_t seed,
                                          std::unique_ptr<float[]>& out_buf, size_t& out_rows) {
        std::mt19937 rng(seed);
        std::vector<size_t> picked;
        picked.reserve(total_rows / stride_mod + 64);
        for (size_t r = 0; r < total_rows; ++r) {
            if ((rng() % stride_mod) == 0) {
                picked.push_back(r);
            }
        }
        out_rows = picked.size();
        out_buf = std::make_unique<float[]>(out_rows * static_cast<size_t>(dim));
        for (size_t i = 0; i < out_rows; ++i) {
            std::copy_n(src + picked[i] * static_cast<size_t>(dim), dim, out_buf.get() + i * static_cast<size_t>(dim));
        }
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
            json["random_state"] = 42 + i;
            sample_slice_deterministic(static_cast<const float*>(base_ds->GetTensor()), nb, 100,
                                       static_cast<uint32_t>(100 + i), sampled_data, ns);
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

TEST_CASE("Owned centroid tensors release arrays with their element type", "[cluster_api]") {
    using namespace knowhere;
    struct Element {
        unsigned* destructions;
        ~Element() {
            ++*destructions;
        }
    };
    unsigned destructions = 0;
    const auto make_tensor = [&](size_t count) {
        auto values = std::make_unique<Element[]>(count);
        for (size_t i = 0; i < count; ++i) {
            values[i].destructions = &destructions;
        }
        return values;
    };

    SECTION("replacing a typed tensor releases the old array") {
        auto result = GenResultDataSet(2, 2, make_tensor(4));
        result->SetTensor(std::make_unique<char[]>(8));
        REQUIRE(destructions == 4);
    }
    SECTION("retaining the same raw pointer preserves its typed deleter") {
        auto result = GenResultDataSet(2, 2, make_tensor(4));
        result->SetTensor(result->GetTensor());
        REQUIRE(destructions == 0);
        result.reset();
        REQUIRE(destructions == 4);
    }
    SECTION("restoring ownership after a same-address raw reset keeps the original deleter") {
        auto result = GenResultDataSet(2, 2, make_tensor(4));
        const auto* original = result->GetTensor();
        result->SetIsOwner(false);
        result->SetTensor(original);
        REQUIRE(result->GetTensor() == original);
        REQUIRE(destructions == 0);
        result->SetIsOwner(true);
        result.reset();
        REQUIRE(destructions == 4);
    }
    SECTION("owned chunk tables release each typed array with the original chunk count") {
        auto result = std::make_shared<DataSet>();
        auto chunks = std::make_unique<Element*[]>(2);
        chunks[0] = make_tensor(2).release();
        chunks[1] = make_tensor(3).release();
        result->SetIsChunk(true);
        result->SetNumChunk(2);
        result->SetTensor(std::move(chunks));
        result->SetNumChunk(1);
        auto next = std::make_unique<Element*[]>(1);
        next[0] = make_tensor(4).release();
        result->SetTensor(std::move(next));
        REQUIRE(destructions == 5);
        result->SetTensor(result->GetTensor());
        result.reset();
        REQUIRE(destructions == 9);
    }
    SECTION("clearing a disowned table forgets the deleter before the address is reused") {
        auto result = std::make_shared<DataSet>();
        auto chunks = std::make_unique<char*[]>(2);
        auto* table = chunks.get();
        table[0] = new char[1]{'a'};
        result->SetIsChunk(true);
        result->SetNumChunk(1);
        result->SetTensor(std::move(chunks));
        result->SetIsOwner(false);
        result->SetTensor(nullptr);
        REQUIRE(result->GetTensor() == nullptr);
        // Reuse the exact address with two owned children instead of one.
        table[1] = new char[1]{'b'};
        result->SetNumChunk(2);
        result->SetTensor(table);
        result->SetIsOwner(true);
        REQUIRE(static_cast<char* const*>(result->GetTensor())[1][0] == 'b');
    }
    SECTION("new chunk metadata does not change destruction of the previous dense array") {
        auto dense = std::make_unique<float[]>(2);
        dense[0] = dense[1] = 1.0f;
        auto result = GenResultDataSet(1, 2, std::move(dense));
        auto chunks = std::make_unique<char*[]>(1);
        chunks[0] = new char[2]{'a', 'b'};
        result->SetIsChunk(true);
        result->SetNumChunk(1);
        result->SetTensor(std::move(chunks));
        REQUIRE(static_cast<char* const*>(result->GetTensor())[0][1] == 'b');
    }
    SECTION("replacing a legacy chunk table preserves its previous buffers") {
        auto first = std::make_unique<char*[]>(1);
        first[0] = new char[1]{'a'};
        auto* previous = first.get();
        auto result = GenResultDataSet(1, 1, std::move(first));
        result->SetIsChunk(true);
        result->SetNumChunk(1);
        auto next = std::make_unique<char*[]>(2);
        next[0] = new char[1]{'b'};
        next[1] = new char[1]{'c'};
        result->SetNumChunk(2);
        result->SetTensor(std::move(next));
        REQUIRE(static_cast<char* const*>(result->GetTensor())[1][0] == 'c');
        REQUIRE(previous[0][0] == 'a');
        delete[] previous[0];
        delete[] previous;
    }
    SECTION("disabling ownership transfers the live array to the caller") {
        auto values = make_tensor(3);
        auto* external = values.get();
        auto result = GenResultDataSet(1, 3, std::move(values));
        result->SetIsOwner(false);
        result->SetTensor(nullptr);
        result.reset();
        REQUIRE(destructions == 0);
        delete[] external;
        REQUIRE(destructions == 3);
    }
    SECTION("generic Set with the same address or std::any pointer transfers ownership without double free") {
        auto raw = std::make_unique<size_t[]>(2);
        raw[0] = 7;
        raw[1] = 9;
        auto result = GenResultDataSet(1, 2, std::move(raw));
        result->Set(meta::TENSOR, static_cast<const size_t*>(result->GetTensor()));
        REQUIRE(result->Get<const size_t*>(meta::TENSOR)[1] == 9);
        result.reset();

        auto raw_any = std::make_unique<size_t[]>(2);
        raw_any[0] = 11;
        raw_any[1] = 13;
        auto any_result = GenResultDataSet(1, 2, std::move(raw_any));
        std::any wrapped = static_cast<const size_t*>(any_result->GetTensor());
        any_result->Set(meta::TENSOR, std::move(wrapped));
        REQUIRE(any_result->Get<const size_t*>(meta::TENSOR)[1] == 13);
        any_result.reset();

        auto transferable = DataSet::AllocateTensor(2 * sizeof(float));
        auto* raw_transferable = transferable.get();
        auto ds_transfer = GenDataSet(1, 2, std::move(transferable));
        ds_transfer->SetTensor(ds_transfer->GetTensor());
        REQUIRE(ds_transfer->GetTensor() == raw_transferable);
        REQUIRE(ds_transfer->TakeBuildTensor().get() == raw_transferable);
    }
    SECTION("unique_ptr SetTensor installs its own deleter after disowned replacement") {
        int other_destructions = 0;
        struct OtherElement {
            int* count = nullptr;
            ~OtherElement() {
                if (count) {
                    ++(*count);
                }
            }
        };
        auto first = make_tensor(2);
        auto* external = first.get();
        auto result = GenResultDataSet(1, 2, std::move(first));
        result->SetIsOwner(false);
        delete[] external;
        REQUIRE(destructions == 2);
        auto next = std::make_unique<OtherElement[]>(2);
        next[0].count = &other_destructions;
        next[1].count = &other_destructions;
        result->SetTensor(std::move(next));
        result->SetIsOwner(true);
        result.reset();
        REQUIRE(destructions == 2);
        REQUIRE(other_destructions == 2);
    }
}

namespace {
using namespace knowhere;

template <typename DataType>
void
RunFaissKmeansExtensionSuite(const std::string& metric_name) {
    constexpr int64_t dim = 8;
    constexpr int64_t k = 4;
    constexpr int64_t rows = 64;

    std::vector<DataType> train_buf(rows * dim);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t cluster_idx = r % k;
        for (int64_t d = 0; d < dim; ++d) {
            float val = (d == cluster_idx) ? (10.0f + static_cast<float>(cluster_idx))
                                           : 0.1f * static_cast<float>((r + d) % 5 + 1);
            train_buf[r * dim + d] = DataType(val);
        }
    }

    auto cluster_res = ClusterFactory::Instance().Create<DataType>(ClusterEnum::CLUSTER_KMEANS);
    REQUIRE(cluster_res.has_value());
    auto cluster = std::move(cluster_res.value());

    Json train_cfg = {
        {"num_clusters", k},
        {"num_iter", 8},
        {"random_state", 42},
        {"metric_type", metric_name},
    };
    auto train_ds = knowhere::GenDataSet(rows, dim, train_buf.data());
    auto trained = cluster.Train(*train_ds, train_cfg);
    REQUIRE(trained.has_value());
    const auto* train_ids = static_cast<const uint32_t*>(trained.value()->GetTensor());

    auto centroids_res = cluster.GetCentroids();
    REQUIRE(centroids_res.has_value());
    const auto& centroids = centroids_res.value();
    REQUIRE(centroids->GetRows() == k);
    REQUIRE(centroids->GetDim() == dim);

    // For COSINE, Train normalizes input vectors in place.
    if (metric_name == metric::COSINE) {
        for (int64_t r = 0; r < rows; ++r) {
            float norm_sq = 0.0f;
            for (int64_t d = 0; d < dim; ++d) {
                const float v = static_cast<float>(train_buf[r * dim + d]);
                norm_sq += v * v;
            }
            REQUIRE(norm_sq == Catch::Approx(1.0f).margin(0.02f));
        }
    }

    // Assign(ds) without config uses trained metric; Assign(ds, cfg) validates metric_type (default L2).
    {
        auto assigned_res = cluster.Assign(*train_ds);
        INFO(assigned_res.what());
        REQUIRE(assigned_res.has_value());
        const auto* assign_ids = static_cast<const uint32_t*>(assigned_res.value()->GetTensor());
        for (int64_t r = 0; r < rows; ++r) {
            REQUIRE(assign_ids[r] == train_ids[r]);
        }

        auto assigned_with_cfg = cluster.Assign(*train_ds, {{"metric_type", metric_name}});
        INFO(assigned_with_cfg.what());
        REQUIRE(assigned_with_cfg.has_value());
        const auto* assign_cfg_ids = static_cast<const uint32_t*>(assigned_with_cfg.value()->GetTensor());
        for (int64_t r = 0; r < rows; ++r) {
            REQUIRE(assign_cfg_ids[r] == train_ids[r]);
        }
    }

    const std::string wrong_metric =
        (metric_name == metric::L2) ? std::string(metric::COSINE) : std::string(metric::L2);
    REQUIRE(cluster.Assign(*train_ds, {{"metric_type", wrong_metric}}).error() == Status::invalid_args);

    std::vector<uint64_t> counts = {0, 18, 8, 30};
    const uint64_t expected_total = 56;
    Json plan_cfg = {
        {"compaction_max_rows", 28},
        {"compaction_min_rows_ratio", 0.5f},
    };
    auto invalid_metric_cfg = plan_cfg;
    invalid_metric_cfg["metric_type"] = "invalid";
    REQUIRE(cluster.BuildCompactionPlan(counts, invalid_metric_cfg).error() == Status::invalid_metric_type);
    REQUIRE(cluster.BuildCompactionPlan({1, 2}, plan_cfg).error() == Status::invalid_args);
    REQUIRE(cluster.BuildCompactionPlan({std::numeric_limits<uint64_t>::max(), 1, 0, 0}, plan_cfg).error() ==
            Status::arithmetic_overflow);
    auto full = cluster.BuildCompactionPlan({std::numeric_limits<uint64_t>::max() - 1, 1, 0, 0}, plan_cfg);
    REQUIRE(full.has_value());
    REQUIRE(full.value().row_count == std::numeric_limits<uint64_t>::max());
    auto plan_res = cluster.BuildCompactionPlan(counts, plan_cfg);
    REQUIRE(plan_res.has_value());
    REQUIRE(plan_res.value().row_count == expected_total);
    REQUIRE(plan_res.value().centroid_count == k);
    std::unordered_set<uint32_t> seen;
    uint64_t grouped_rows = 0;
    bool saw_oversized_singleton = false;
    bool saw_merged_pack = false;
    for (size_t gi = 0; gi < plan_res.value().centroid_groups.size(); ++gi) {
        const auto& grp = plan_res.value().centroid_groups[gi];
        REQUIRE(grp.centroid_group_id == gi);
        REQUIRE_FALSE(grp.centroids.empty());
        if (grp.centroids == std::vector<uint32_t>{3}) {
            saw_oversized_singleton = true;
            REQUIRE(grp.rows == 30);
        }
        if (grp.centroids == std::vector<uint32_t>{1, 2}) {
            saw_merged_pack = true;
            REQUIRE(grp.rows == 26);
        }
        uint64_t grp_sum = 0;
        for (uint32_t cid : grp.centroids) {
            REQUIRE(cid != 0);
            REQUIRE(counts[cid] > 0);
            REQUIRE(seen.insert(cid).second);
            grp_sum += counts[cid];
        }
        REQUIRE(grp.rows == grp_sum);
        grouped_rows += grp.rows;
    }
    REQUIRE(grouped_rows == expected_total);
    REQUIRE(saw_oversized_singleton);
    REQUIRE(saw_merged_pack);
}
}  // namespace

TEST_CASE("FaissKmeans supports typed global clustering extensions", "[cluster][cluster_api]") {
    const std::string metric_name =
        GENERATE(std::string(metric::L2), std::string(metric::COSINE), std::string(metric::IP));
    CAPTURE(metric_name);
    RunFaissKmeansExtensionSuite<fp32>(metric_name);
    RunFaissKmeansExtensionSuite<fp16>(metric_name);
    RunFaissKmeansExtensionSuite<bf16>(metric_name);
}

TEST_CASE(
    "FaissKmeans rejects chunk/sparse/nonfinite inputs, falls back past 256-NN window, and serializes concurrent Train",
    "[cluster][cluster_api]") {
    using namespace knowhere;
    auto cluster = ClusterFactory::Instance().Create<fp32>(ClusterEnum::CLUSTER_KMEANS).value();

    // 1. Chunk, sparse, and NaN rejections.
    std::vector<float> buf(16 * 4, 1.0f);
    auto chunk_ds = GenDataSet(16, 4, buf.data());
    chunk_ds->SetIsChunk(true);
    REQUIRE(cluster.Train(*chunk_ds, {{"num_clusters", 2}}).error() == Status::invalid_args);

    auto sparse_ds = GenDataSet(16, 4, buf.data());
    sparse_ds->SetIsSparse(true);
    REQUIRE(cluster.Train(*sparse_ds, {{"num_clusters", 2}}).error() == Status::invalid_args);

    buf[3] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(cluster.Train(*GenDataSet(16, 4, buf.data()), {{"num_clusters", 2}}).error() ==
            Status::arithmetic_overflow);

    // 2. >256 centroids BuildCompactionPlan fallback past oversized 256-NN window neighbors.
    constexpr int64_t kMany = 260;
    std::vector<float> distinct_rows(kMany * 2);
    for (int64_t i = 0; i < kMany; ++i) {
        distinct_rows[i * 2] = static_cast<float>(i * 10);
        distinct_rows[i * 2 + 1] = 0.0f;
    }
    auto many_ds = GenDataSet(kMany, 2, distinct_rows.data());
    REQUIRE(cluster
                .Train(*many_ds,
                       {{"num_clusters", kMany}, {"max_iter", 1}, {"random_state", 7}, {"metric_type", metric::L2}})
                .has_value());
    REQUIRE(cluster.Assign(*chunk_ds).error() == Status::invalid_args);
    REQUIRE(cluster.Assign(*sparse_ds).error() == Status::invalid_args);

    auto centroids_ds = cluster.GetCentroids().value();
    const auto* centers = static_cast<const float*>(centroids_ds->GetTensor());
    // Find the leftmost and rightmost trained centroids along x so they are >256 ranks apart.
    size_t min_c = 0, max_c = 0;
    for (size_t c = 1; c < static_cast<size_t>(kMany); ++c) {
        if (centers[c * 2] < centers[min_c * 2]) {
            min_c = c;
        }
        if (centers[c * 2] > centers[max_c * 2]) {
            max_c = c;
        }
    }
    // Every middle centroid has 90 rows (unmergeable with 60 when max_rows=100), while min_c (60)
    // and max_c (30) are outside each other's 256-NN window and must still pack into 90 <= 100!
    std::vector<uint64_t> window_counts(kMany, 90);
    window_counts[min_c] = 60;
    window_counts[max_c] = 30;
    auto window_plan =
        cluster.BuildCompactionPlan(window_counts, {{"compaction_max_rows", 100}, {"compaction_min_rows_ratio", 0.0f}});
    REQUIRE(window_plan.has_value());
    REQUIRE(window_plan.value().centroid_groups.size() == static_cast<size_t>(kMany - 1));

    // 3. Concurrent overwrite Train() calls + concurrent Assign() readers must not race or expose torn snapshots.
    auto conc_cluster = ClusterFactory::Instance().Create<fp32>(ClusterEnum::CLUSTER_KMEANS).value();
    std::vector<float> s0(32 * 4, 0.0f);
    std::vector<float> s1(32 * 4, 10.0f);
    auto ds0 = GenDataSet(32, 4, s0.data());
    auto ds1 = GenDataSet(32, 4, s1.data());
    Json conc_cfg = {{"num_clusters", 1}, {"num_iter", 2}, {"num_build_thread", 0}, {"metric_type", metric::L2}};
    auto invalid_threads = conc_cfg;
    invalid_threads["num_build_thread"] = -4294967296LL;
    REQUIRE(conc_cluster.Train(*ds0, invalid_threads).error() == Status::arithmetic_overflow);
    invalid_threads["num_build_thread"] = uint64_t{1} << 63;
    REQUIRE(conc_cluster.Train(*ds0, invalid_threads).error() == Status::arithmetic_overflow);
    invalid_threads["num_build_thread"] = -1;
    REQUIRE(conc_cluster.Train(*ds0, invalid_threads).error() == Status::out_of_range_in_json);
    REQUIRE(conc_cluster.Train(*ds0, conc_cfg).has_value());

    std::promise<void> start;
    auto ready = start.get_future().share();
    auto train = [&](const DataSetPtr& batch) {
        ready.wait();
        return conc_cluster.Train(*batch, conc_cfg).has_value();
    };
    auto first = std::async(std::launch::async, train, ds0);
    auto second = std::async(std::launch::async, train, ds1);
    auto reader = std::async(std::launch::async, [&] {
        ready.wait();
        for (int i = 0; i < 10; ++i) {
            auto ids = conc_cluster.Assign(*ds0);
            auto centers = conc_cluster.GetCentroids();
            auto plan = conc_cluster.BuildCompactionPlan({32}, {{"compaction_max_rows", 64}});
            if (!ids.has_value() || !centers.has_value() || !plan.has_value() || centers.value()->GetRows() != 1 ||
                centers.value()->GetDim() != 4 || plan.value().centroid_groups.size() != 1 ||
                plan.value().centroid_groups.front().rows != 32) {
                return false;
            }
            const auto* center = static_cast<const float*>(centers.value()->GetTensor());
            if (!std::all_of(center, center + 4, [&](float v) { return v == center[0]; }) ||
                !(center[0] == 0.0f || center[0] == 10.0f)) {
                return false;
            }
        }
        return true;
    });
    start.set_value();
    REQUIRE(first.get());
    REQUIRE(second.get());
    REQUIRE(reader.get());
    auto final_c = conc_cluster.GetCentroids();
    REQUIRE(final_c.has_value());
    const float c0 = static_cast<const float*>(final_c.value()->GetTensor())[0];
    // Overwrite-snapshot Train() must finish with either batch's exact centroid, never a torn mix.
    REQUIRE((c0 == 0.0f || c0 == 10.0f));

    // Subsequent Train() calls overwrite the snapshot cleanly even with new k or metric_type.
    REQUIRE(conc_cluster.Train(*ds0, {{"num_clusters", 2}, {"num_iter", 2}, {"metric_type", metric::IP}}).has_value());
    REQUIRE(
        conc_cluster.Train(*ds0, {{"num_clusters", 3}, {"num_iter", 2}, {"metric_type", metric::COSINE}}).has_value());
}

TEST_CASE("FaissKmeans normalizes COSINE inputs in place and uses L2 for assignment and compaction",
          "[cluster][cluster_api]") {
    using namespace knowhere;
    const std::string metric_name =
        GENERATE(std::string(metric::L2), std::string(metric::COSINE), std::string(metric::IP));
    CAPTURE(metric_name);
    // For L2/IP, (1.5, 0.25) is closest to (1, 0) in raw L2; for COSINE, inputs are normalized in place
    // so (10, 1) -> (0.995, 0.0995) is closest to (1.5, 0.25) -> (0.986, 0.164).
    std::vector<float> rows = {1.f, 0.f, 2.f, 2.f, 10.f, 1.f};
    std::vector<float> query = {1.5f, 0.25f};
    auto cluster = ClusterFactory::Instance().Create<fp32>(ClusterEnum::CLUSTER_KMEANS).value();
    auto trained = cluster.Train(*GenDataSet(3, 2, rows.data()),
                                 {{"num_clusters", 3}, {"random_state", 7}, {"metric_type", metric_name}});
    REQUIRE(trained.has_value());
    const auto* ids = static_cast<const uint32_t*>(trained.value()->GetTensor());
    REQUIRE(std::unordered_set<uint32_t>(ids, ids + 3).size() == 3);
    const float norm2 = metric_name == metric::COSINE ? std::sqrt(101.0f) : 1.0f;
    // Verify in-place normalization on COSINE inputs (and raw preservation on L2/IP).
    REQUIRE(rows[4] == Catch::Approx(10.0f / norm2).margin(1e-5f));
    REQUIRE(rows[5] == Catch::Approx(1.0f / norm2).margin(1e-5f));

    auto exported = cluster.GetCentroids().value();
    const auto* values = static_cast<const float*>(exported->GetTensor());
    REQUIRE(values[2 * ids[2]] == Catch::Approx(10.0f / norm2).margin(1e-5f));
    REQUIRE(values[2 * ids[2] + 1] == Catch::Approx(1.0f / norm2).margin(1e-5f));

    auto assigned = cluster.Assign(*GenDataSet(1, 2, query.data()));
    REQUIRE(assigned.has_value());
    if (metric_name == metric::COSINE) {
        const float qnorm = std::sqrt(1.5f * 1.5f + 0.25f * 0.25f);
        REQUIRE(query[0] == Catch::Approx(1.5f / qnorm).margin(1e-5f));
        REQUIRE(query[1] == Catch::Approx(0.25f / qnorm).margin(1e-5f));
        REQUIRE(static_cast<const uint32_t*>(assigned.value()->GetTensor())[0] == ids[2]);
    } else {
        REQUIRE(static_cast<const uint32_t*>(assigned.value()->GetTensor())[0] == ids[0]);
    }

    // Assign with an empty JSON config must inherit the trained metric rather than defaulting to L2,
    // while an explicit mismatched metric_type must still be rejected.
    std::vector<float> query_json = {1.5f, 0.25f};
    auto assigned_json = cluster.Assign(*GenDataSet(1, 2, query_json.data()), Json::object());
    REQUIRE(assigned_json.has_value());
    REQUIRE(static_cast<const uint32_t*>(assigned_json.value()->GetTensor())[0] ==
            static_cast<const uint32_t*>(assigned.value()->GetTensor())[0]);

    const std::string other_metric = (metric_name == metric::L2) ? metric::COSINE : metric::L2;
    auto mismatched = cluster.Assign(*GenDataSet(1, 2, query_json.data()), {{"metric_type", other_metric}});
    REQUIRE(!mismatched.has_value());
    REQUIRE(mismatched.error() == Status::invalid_args);

    std::vector<uint64_t> counts(3, 4);
    counts[ids[0]] = 6;
    auto plan = cluster.BuildCompactionPlan(counts, {{"compaction_max_rows", 10}, {"compaction_min_rows_ratio", 0.0f}});
    REQUIRE(plan.has_value());
    REQUIRE(plan.value().centroid_groups.size() == 2);
    const uint32_t expected_singleton = (metric_name == metric::COSINE) ? ids[1] : ids[2];
    for (const auto& group : plan.value().centroid_groups) {
        if (group.rows == 4) {
            REQUIRE(group.centroids == std::vector<uint32_t>{expected_singleton});
        } else {
            REQUIRE(group.rows == 10);
            REQUIRE(std::find(group.centroids.begin(), group.centroids.end(), expected_singleton) ==
                    group.centroids.end());
        }
    }
}

TEST_CASE("FaissKmeans normalizes COSINE inputs in place and exports unit float centroids", "[cluster][cluster_api]") {
    using namespace knowhere;
    auto cluster = ClusterFactory::Instance().Create<fp16>(ClusterEnum::CLUSTER_KMEANS).value();
    Json cfg = {{"num_clusters", 1}, {"random_state", 3}, {"metric_type", metric::COSINE}};
    // (6, 0) -> (1, 0) and (0, 8) -> (0, 1) in place; mean (0.5, 0.5) normalizes on export to (1/sqrt(2), 1/sqrt(2)).
    std::vector<fp16> rows = {fp16(6.f), fp16(0.f), fp16(0.f), fp16(8.f)};
    REQUIRE(cluster.Train(*GenDataSet(2, 2, rows.data()), cfg).has_value());
    REQUIRE(float(rows[0]) == Catch::Approx(1.0f).margin(0.002f));
    REQUIRE(float(rows[1]) == Catch::Approx(0.0f).margin(0.002f));
    REQUIRE(float(rows[2]) == Catch::Approx(0.0f).margin(0.002f));
    REQUIRE(float(rows[3]) == Catch::Approx(1.0f).margin(0.002f));
    auto exported = cluster.GetCentroids().value();
    const auto* values = static_cast<const fp16*>(exported->GetTensor());
    const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
    REQUIRE(float(values[0]) == Catch::Approx(inv_sqrt2).margin(0.002f));
    REQUIRE(float(values[1]) == Catch::Approx(inv_sqrt2).margin(0.002f));

    std::vector<fp16> cancelling = {fp16(1.f), fp16(0.f), fp16(-1.f), fp16(0.f)};
    REQUIRE(cluster.Train(*GenDataSet(2, 2, cancelling.data()), cfg).has_value());
    auto zero = cluster.GetCentroids().value();
    const auto* fallback = static_cast<const fp16*>(zero->GetTensor());
    REQUIRE(float(fallback[0]) == 1.f);
    REQUIRE(float(fallback[1]) == 0.f);
}

TEST_CASE("Compaction absorbs a tail into the nearest group with capacity", "[cluster][cluster_api]") {
    using knowhere::kmeans_detail::GroupBin;
    // The closest group (anchor 1) is full. Anchor 3 is nearer than 8.
    std::vector<GroupBin> bins = {{6, 8, {8}}, {9, 1, {1}}, {7, 3, {3}}, {3, 0, {0}}};
    auto distance = [](uint32_t lhs, uint32_t rhs) { return std::abs(float(lhs) - float(rhs)); };
    knowhere::kmeans_detail::AbsorbUnderfilledBins(bins, 5, 10, distance);
    REQUIRE(bins.size() == 3);
    REQUIRE(bins[0].rows == 6);
    REQUIRE(bins[1].rows == 9);
    REQUIRE(bins[2].rows == 10);
    REQUIRE(bins[2].members == std::vector<uint32_t>{3, 0});

    bins = {{8, 1, {1}}, {3, 2, {2}}};
    knowhere::kmeans_detail::AbsorbUnderfilledBins(bins, 5, 10, distance);
    REQUIRE(bins.size() == 2);
    REQUIRE(bins[1].members == std::vector<uint32_t>{2});
    REQUIRE(bins[1].rows == 3);
}

TEST_CASE("FaissKmeans runs single-trial training when random_state is omitted and preserves seeded reproducibility",
          "[cluster][cluster_api]") {
    using namespace knowhere;
    const std::string metric_name =
        GENERATE(std::string(metric::L2), std::string(metric::COSINE), std::string(metric::IP));
    CAPTURE(metric_name);

    constexpr int64_t dim = 8;
    constexpr int64_t k = 4;
    constexpr int64_t rows = 64;

    auto make_inputs = [&]() {
        std::vector<float> buf(rows * dim);
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t c = r % k;
            for (int64_t d = 0; d < dim; ++d) {
                buf[r * dim + d] =
                    (d == c) ? (8.0f + static_cast<float>(c)) : 0.05f * static_cast<float>((r + d) % 7 + 1);
            }
        }
        return buf;
    };

    struct CountingInterruptCallback : faiss::InterruptCallback {
        std::atomic<size_t>* count;
        faiss::InterruptCallback* prev;
        CountingInterruptCallback(std::atomic<size_t>* c, faiss::InterruptCallback* p) : count(c), prev(p) {
        }
        bool
        want_interrupt() override {
            count->fetch_add(1, std::memory_order_relaxed);
            return prev != nullptr && prev->want_interrupt();
        }
    };

    struct ScopedInterruptCounter {
        std::atomic<size_t> count{0};
        std::unique_ptr<faiss::InterruptCallback> previous;
        ScopedInterruptCounter() {
            auto* prev_raw = faiss::InterruptCallback::instance.get();
            previous = std::exchange(faiss::InterruptCallback::instance,
                                     std::make_unique<CountingInterruptCallback>(&count, prev_raw));
        }
        ~ScopedInterruptCounter() {
            faiss::InterruptCallback::instance = std::move(previous);
        }
    };

    // Independent nredo = 1 baseline directly on faiss::Clustering + 1 final assignment pass.
    size_t baseline_single_trial_checks = 0;
    {
        auto buf = make_inputs();
        if (metric_name == metric::COSINE) {
            for (int64_t r = 0; r < rows; ++r) {
                NormalizeVec<fp32>(buf.data() + r * dim, dim);
            }
        }
        ThreadPool::ScopedBuildOmpSetter setter(1);
        faiss::Clustering ref_clustering(dim, k);
        ref_clustering.nredo = 1;
        ref_clustering.niter = 2;
        ref_clustering.seed = 17;
        ref_clustering.max_points_per_centroid = static_cast<int>((rows / k) * 11 / 10);
        ref_clustering.verbose = false;
        ScopedInterruptCounter counter;
        {
            faiss::IndexFlatL2 train_index(dim);
            ref_clustering.train(rows, buf.data(), train_index);
        }
        {
            faiss::IndexFlatL2 assign_index(dim);
            assign_index.add(k, ref_clustering.centroids.data());
            std::vector<float> dis(rows);
            std::vector<faiss::idx_t> idx(rows);
            assign_index.search(rows, buf.data(), 1, dis.data(), idx.data());
        }
        baseline_single_trial_checks = counter.count.load(std::memory_order_relaxed);
        REQUIRE(baseline_single_trial_checks > 0);
    }

    // 1. Omitted random_state executes the exact nredo = 1 single-trial pass count
    //    (with max_iter = 2 so Faiss's i > 0 convergence check cannot stop early before the final iteration).
    size_t unseeded_checks = 0;
    {
        auto buf = make_inputs();
        auto ds = GenDataSet(rows, dim, buf.data());
        auto cluster = ClusterFactory::Instance().Create<fp32>(ClusterEnum::CLUSTER_KMEANS).value();
        Json unseeded_cfg = {
            {"num_clusters", k},
            {"max_iter", 2},
            {"num_build_thread", 1},
            {"metric_type", metric_name},
        };
        ScopedInterruptCounter counter;
        auto trained = cluster.Train(*ds, unseeded_cfg);
        unseeded_checks = counter.count.load(std::memory_order_relaxed);
        REQUIRE(trained.has_value());
        REQUIRE(unseeded_checks == baseline_single_trial_checks);
        auto assigned = cluster.Assign(*ds);
        REQUIRE(assigned.has_value());
        const auto* train_ids = static_cast<const uint32_t*>(trained.value()->GetTensor());
        const auto* assign_ids = static_cast<const uint32_t*>(assigned.value()->GetTensor());
        for (int64_t r = 0; r < rows; ++r) {
            REQUIRE(train_ids[r] < static_cast<uint32_t>(k));
            REQUIRE(assign_ids[r] == train_ids[r]);
        }
        auto centroids = cluster.GetCentroids();
        REQUIRE(centroids.has_value());
        REQUIRE(centroids.value()->GetRows() == k);
        REQUIRE(centroids.value()->GetDim() == dim);
    }

    // 2. Explicit random_state produces identical centroids/assignments across instances and matches
    //    the nredo = 1 single-trial check count.
    {
        auto buf_a = make_inputs();
        auto buf_b = make_inputs();
        auto cluster_a = ClusterFactory::Instance().Create<fp32>(ClusterEnum::CLUSTER_KMEANS).value();
        auto cluster_b = ClusterFactory::Instance().Create<fp32>(ClusterEnum::CLUSTER_KMEANS).value();
        Json seeded_cfg = {
            {"num_clusters", k},          {"max_iter", 2}, {"num_build_thread", 1}, {"random_state", 17},
            {"metric_type", metric_name},
        };
        size_t seeded_checks = 0;
        expected<DataSetPtr> trained_a = expected<DataSetPtr>::Err(Status::empty_index, "uninitialized");
        {
            ScopedInterruptCounter counter;
            trained_a = cluster_a.Train(*GenDataSet(rows, dim, buf_a.data()), seeded_cfg);
            seeded_checks = counter.count.load(std::memory_order_relaxed);
        }
        auto trained_b = cluster_b.Train(*GenDataSet(rows, dim, buf_b.data()), seeded_cfg);
        REQUIRE(trained_a.has_value());
        REQUIRE(trained_b.has_value());
        REQUIRE(seeded_checks == baseline_single_trial_checks);

        const auto* ids_a = static_cast<const uint32_t*>(trained_a.value()->GetTensor());
        const auto* ids_b = static_cast<const uint32_t*>(trained_b.value()->GetTensor());
        for (int64_t r = 0; r < rows; ++r) {
            REQUIRE(ids_a[r] == ids_b[r]);
        }

        auto cent_a = cluster_a.GetCentroids().value();
        auto cent_b = cluster_b.GetCentroids().value();
        const auto* ca = static_cast<const float*>(cent_a->GetTensor());
        const auto* cb = static_cast<const float*>(cent_b->GetTensor());
        for (int64_t i = 0; i < k * dim; ++i) {
            REQUIRE(ca[i] == cb[i]);
        }
    }
}
