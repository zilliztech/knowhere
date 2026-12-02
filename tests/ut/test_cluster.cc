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
#include <limits>
#include <optional>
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
#include "knowhere/index/index.h"
#include "knowhere/index/index_node_thread_pool_wrapper.h"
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

namespace {
using namespace knowhere;

class DriftTestNode : public ClusterNode {
 public:
    expected<DataSetPtr>
    Train(const DataSet&, const Config&) override {
        return std::make_shared<DataSet>();
    }

    expected<DataSetPtr>
    Assign(const DataSet&) override {
        throw std::logic_error("drift must reuse frozen offsets");
    }

    expected<DataSetPtr>
    GetCentroids() const override {
        return std::make_shared<DataSet>();
    }

    std::unique_ptr<Config>
    CreateConfig() const override {
        return std::make_unique<BaseConfig>();
    }

    std::string
    Type() const override {
        return "drift_test";
    }
};

class RecordingDriftNode : public DriftTestNode {
 public:
    expected<CentroidPartial>
    AccumulateCentroidRows(const DataSet& rows, const std::vector<uint32_t>& offsets,
                           const CentroidDriftSpec& spec) const override {
        ++calls;
        REQUIRE(rows.GetTensor() == input_tensor);
        REQUIRE(offsets == std::vector<uint32_t>{2, 1, 2});
        if (partial_override) {
            return CentroidPartial(*partial_override);
        }
        return CentroidPartial{spec, {1, 2}, {1, 2}, {10, 20, 12, 14}};
    }

    expected<DataSetPtr>
    FinalizeCentroidCandidate(uint32_t first, const std::vector<uint64_t>& historical_counts,
                              const CentroidPartial& partial) const override {
        ++calls;
        REQUIRE(first == 1);
        REQUIRE(historical_counts == std::vector<uint64_t>{uint64_t{1} << 34, 0});
        REQUIRE(partial.offsets == std::vector<uint32_t>{1, 2});
        if (borrow_candidate) {
            return knowhere::GenDataSet(2, 2, input_tensor);
        }
        auto candidate = std::make_unique<float[]>(4);
        std::copy_n(static_cast<const float*>(input_tensor), 4, candidate.get());
        return GenResultDataSet(2, 2, std::move(candidate));
    }

    expected<std::vector<uint8_t>>
    MeasureCentroidOwnership(const DataSet& rows, const std::vector<uint32_t>& offsets,
                             const CentroidDriftSpec& spec) const override {
        ++calls;
        REQUIRE(rows.GetTensor() == input_tensor);
        REQUIRE(offsets == std::vector<uint32_t>{2, 1, 2});
        REQUIRE(spec.centroid_count == 3);
        return std::vector<uint8_t>{1, 0, 1};
    }

    const void* input_tensor = nullptr;
    bool borrow_candidate = false;
    std::optional<CentroidPartial> partial_override;
    mutable int calls = 0;
};
}  // namespace

TEST_CASE("Centroid drift API uses frozen offsets and owns its results", "[cluster_api][centroid_drift]") {
    const CentroidDriftSpec spec{3, 2, DataFormatEnum::fp32, metric::L2};
    std::vector<float> data{1, 2, 10, 20, 11, 12};
    auto rows = knowhere::GenDataSet(3, 2, data.data());
    const std::vector<uint32_t> offsets{2, 1, 2};
    auto recording = Cluster<RecordingDriftNode>::Create();
    recording.Node()->input_tensor = data.data();
    Cluster<ClusterNode> cluster = recording;
    auto part = cluster.AccumulateCentroidRows(*rows, offsets, spec);
    REQUIRE(part.has_value());
    REQUIRE(part.value().counts == std::vector<uint64_t>{1, 2});
    SECTION("backend partials must match the exact frozen histogram") {
        recording.Node()->partial_override = CentroidPartial{spec, {1}, {}, {1, 2}};
        REQUIRE(cluster.AccumulateCentroidRows(*rows, offsets, spec).error() == Status::cluster_inner_error);
        REQUIRE(cluster.FinalizeCentroidCandidate(1, {0}, *recording.Node()->partial_override).error() ==
                Status::invalid_args);
        recording.Node()->partial_override = CentroidPartial{spec, {0}, {3}, {1, 2}};
        const auto wrong_key = cluster.AccumulateCentroidRows(*rows, offsets, spec).error();
        recording.Node()->partial_override = CentroidPartial{spec, {1, 2}, {2, 1}, {10, 20, 12, 14}};
        const auto wrong_counts = cluster.AccumulateCentroidRows(*rows, offsets, spec).error();
        REQUIRE(std::make_pair(wrong_key, wrong_counts) ==
                std::make_pair(Status::cluster_inner_error, Status::cluster_inner_error));
    }
    SECTION("validated results outlive the input") {
        auto hits = cluster.MeasureCentroidOwnership(*rows, offsets, spec);
        REQUIRE(hits.has_value());
        REQUIRE(hits.value() == std::vector<uint8_t>{1, 0, 1});
        auto candidate = cluster.FinalizeCentroidCandidate(1, {uint64_t{1} << 34, 0}, part.value());
        REQUIRE(candidate.has_value());
        data[0] = -1;
        REQUIRE(static_cast<const float*>(candidate.value()->GetTensor())[0] == 1);
        REQUIRE(recording.Node()->calls == 3);
        recording.Node()->borrow_candidate = true;
        REQUIRE(cluster.FinalizeCentroidCandidate(1, {uint64_t{1} << 34, 0}, part.value()).error() ==
                Status::cluster_inner_error);
    }
}

TEST_CASE("Centroid drift validates row metadata before dispatch", "[cluster_api][centroid_drift]") {
    CentroidDriftSpec spec{3, 2, DataFormatEnum::fp16, metric::COSINE};
    const uint16_t data[4]{};
    auto rows = knowhere::GenDataSet(2, 2, data);
    auto recording = Cluster<RecordingDriftNode>::Create();
    Cluster<ClusterNode> cluster = recording;
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {0}, spec).error() == Status::invalid_args);
    REQUIRE(cluster.MeasureCentroidOwnership(*rows, {0, 3}, spec).error() == Status::invalid_args);
    auto missing = knowhere::GenDataSet(2, 2, nullptr);
    REQUIRE(cluster.MeasureCentroidOwnership(*missing, {0, 1}, spec).error() == Status::invalid_args);
    rows->SetIsChunk(true);
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {0, 1}, spec).error() == Status::invalid_args);
    rows->SetIsChunk(false);
    spec.dim = 1;
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {0, 1}, spec).error() == Status::invalid_args);
    spec.dim = 2;
    spec.format = DataFormatEnum::int8;
    REQUIRE(cluster.MeasureCentroidOwnership(*rows, {0, 1}, spec).error() == Status::invalid_args);
    spec.format = DataFormatEnum::bf16;
    auto too_many_rows = knowhere::GenDataSet(std::numeric_limits<int64_t>::max(), 2, data);
    REQUIRE(cluster.AccumulateCentroidRows(*too_many_rows, {}, spec).error() == Status::arithmetic_overflow);
    spec.dim = std::numeric_limits<int64_t>::max();
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {0, 1}, spec).error() == Status::arithmetic_overflow);
    spec.dim = 2;
    spec.metric = metric::IP;
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {0, 1}, spec).error() == Status::invalid_metric_type);
    REQUIRE(recording.Node()->calls == 0);
}

TEST_CASE("Centroid drift slices and validated sparse merges", "[cluster_api][centroid_drift]") {
    const CentroidDriftSpec spec{1000000, 2, DataFormatEnum::fp32, metric::COSINE};
    const uint64_t large = uint64_t{1} << 34;
    const CentroidPartial left{spec, {1, 5}, {large, 2}, {8, 9, 11, 13}};
    CentroidPartial right{spec, {1, 3}, {2, 7}, {1, 2, 3, 4}};
    auto result = MergeCentroidPartials(left, right, 3);
    REQUIRE(result.has_value());
    REQUIRE(result.value().offsets == std::vector<uint32_t>{1, 3, 5});
    REQUIRE(result.value().counts == std::vector<uint64_t>{large + 2, 7, 2});
    REQUIRE(result.value().sums == std::vector<double>{9, 11, 3, 4, 11, 13});
    REQUIRE(MergeCentroidPartials(left, right, 2).error() == Status::invalid_args);
    auto recording = Cluster<RecordingDriftNode>::Create();
    Cluster<ClusterNode> cluster = recording;
    SECTION("partials must belong to the requested shape, metric and range") {
        right.spec.metric = metric::L2;
        REQUIRE(MergeCentroidPartials(left, right, 3).error() == Status::invalid_args);
        REQUIRE(cluster.FinalizeCentroidCandidate(1, {1, 2}, left).error() == Status::invalid_args);
        REQUIRE(cluster.FinalizeCentroidCandidate(spec.centroid_count, {1}, right).error() == Status::invalid_args);
    }
    SECTION("malformed sparse payloads are rejected") {
        right.offsets = {1, 1};
        REQUIRE(MergeCentroidPartials(left, right, 3).error() == Status::invalid_args);
        right.offsets = {1, 3};
        right.sums.pop_back();
        REQUIRE(cluster.FinalizeCentroidCandidate(0, {0, 0, 0, 0}, right).error() == Status::invalid_args);
        right.sums.push_back(std::numeric_limits<double>::infinity());
        REQUIRE(MergeCentroidPartials(left, right, 3).error() == Status::invalid_args);
    }
    SECTION("64-bit weights and sum overflow are checked") {
        right.counts[0] = std::numeric_limits<uint64_t>::max();
        REQUIRE(MergeCentroidPartials(left, right, 3).error() == Status::arithmetic_overflow);
        REQUIRE(cluster.FinalizeCentroidCandidate(1, {1, 0, 0}, right).error() == Status::arithmetic_overflow);
        right.counts[0] = 1;
        right.sums[0] = std::numeric_limits<double>::max();
        REQUIRE(MergeCentroidPartials(right, right, 2).error() == Status::arithmetic_overflow);
    }
    REQUIRE(recording.Node()->calls == 0);
}

TEST_CASE("Legacy cluster nodes expose optional centroid drift operations", "[cluster_api][centroid_drift]") {
    Cluster<ClusterNode> cluster = Cluster<DriftTestNode>::Create();
    const CentroidDriftSpec spec{3, 2, DataFormatEnum::bf16, metric::COSINE};
    auto rows = knowhere::GenDataSet(0, 2, nullptr);
    REQUIRE(cluster.Train(*rows, Json::object()).has_value());
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {}, spec).error() == Status::not_implemented);
    REQUIRE(cluster.MeasureCentroidOwnership(*rows, {}, spec).error() == Status::not_implemented);
    REQUIRE(cluster.FinalizeCentroidCandidate(1, {0}, CentroidPartial{spec, {}, {}, {}}).error() ==
            Status::not_implemented);
}

TEST_CASE("Owned centroid tensors release arrays with their element type", "[cluster_api][centroid_drift]") {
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
    SECTION("generic Set with the same address transfers ownership without double free") {
        auto raw = std::make_unique<size_t[]>(2);
        raw[0] = 7;
        raw[1] = 9;
        auto result = GenResultDataSet(1, 2, std::move(raw));
        result->Set(meta::TENSOR, static_cast<const size_t*>(result->GetTensor()));
        REQUIRE(result->Get<const size_t*>(meta::TENSOR)[1] == 9);
        result.reset();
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

TEST_CASE("Null cluster handles and embedding lists are rejected cleanly", "[cluster_api][centroid_drift]") {
    const CentroidDriftSpec spec{3, 2, DataFormatEnum::fp32, metric::L2};
    const float data[2]{1.0f, 2.0f};
    auto rows = knowhere::GenDataSet(2, 2, data);
    Cluster<ClusterNode> empty;
    CentroidPartial part{spec, {0}, {1}, {1.0, 2.0}};
    REQUIRE(empty.AccumulateCentroidRows(*rows, {0, 1}, spec).error() == Status::invalid_cluster_error);
    REQUIRE(empty.FinalizeCentroidCandidate(0, {1, 1, 1}, part).error() == Status::invalid_cluster_error);
    REQUIRE(empty.MeasureCentroidOwnership(*rows, {0, 1}, spec).error() == Status::invalid_cluster_error);

    auto recording = Cluster<RecordingDriftNode>::Create();
    Cluster<ClusterNode> cluster = recording;
    const size_t offsets_meta[3]{0, 0, 1};
    rows->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(offsets_meta));
    REQUIRE(rows->HasEmbListMetadata());
    REQUIRE(cluster.AccumulateCentroidRows(*rows, {0, 1}, spec).error() == Status::invalid_args);
    REQUIRE(cluster.MeasureCentroidOwnership(*rows, {0, 1}, spec).error() == Status::invalid_args);

    CentroidPartial right{spec, {1, 2}, {1, 1}, {3.0, 4.0, 5.0, 6.0}};
    REQUIRE(MergeCentroidPartials(part, right, 2).error() == Status::invalid_args);
    auto merged = MergeCentroidPartials(part, right, UINT32_MAX);
    REQUIRE(merged.has_value());
    REQUIRE(merged.value().offsets == std::vector<uint32_t>{0, 1, 2});
}

namespace {
class DummyLayoutIndexNode : public IndexNode {
 public:
    DummyLayoutIndexNode(bool can_build, bool has_search) : can_build_(can_build), has_search_(has_search) {
    }
    Status
    Train(const DataSetPtr, std::shared_ptr<Config>, bool) override {
        return Status::success;
    }
    Status
    Add(const DataSetPtr, std::shared_ptr<Config>, bool) override {
        return Status::success;
    }
    expected<DataSetPtr>
    Search(const DataSetPtr, std::unique_ptr<Config>, const BitsetView&, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "unused");
    }
    expected<DataSetPtr>
    RangeSearch(const DataSetPtr, std::unique_ptr<Config>, const BitsetView&, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "unused");
    }
    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "unused");
    }
    bool
    HasRawData(const std::string&) const override {
        return false;
    }
    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "unused");
    }
    Status
    Serialize(BinarySet&) const override {
        return Status::success;
    }
    Status
    Deserialize(const BinarySet&, std::shared_ptr<Config>) override {
        return Status::success;
    }
    Status
    DeserializeFromFile(const std::string&, std::shared_ptr<Config>) override {
        return Status::success;
    }
    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return std::make_unique<BaseConfig>();
    }
    int64_t
    Dim() const override {
        return 0;
    }
    int64_t
    Size() const override {
        return 0;
    }
    int64_t
    Count() const override {
        return 0;
    }
    std::string
    Type() const override {
        return "DUMMY";
    }
    bool
    CanBuildClusterLayout() const override {
        return can_build_;
    }
    bool
    HasClusterSearchLayout() const override {
        return has_search_;
    }

 private:
    bool can_build_;
    bool has_search_;
};

class DefaultLayoutIndexNode : public DummyLayoutIndexNode {
 public:
    DefaultLayoutIndexNode() : DummyLayoutIndexNode(false, false) {
    }
    bool
    CanBuildClusterLayout() const override {
        return IndexNode::CanBuildClusterLayout();
    }
    bool
    HasClusterSearchLayout() const override {
        return IndexNode::HasClusterSearchLayout();
    }
};
}  // namespace

TEST_CASE("Index cluster layout capability queries handle null, embedding lists, and thread pool wrappers",
          "[cluster_api][cluster_layout]") {
    Index<IndexNode> null_index;
    REQUIRE_FALSE(null_index.CanBuildClusterLayout());
    REQUIRE_FALSE(null_index.CanBuildClusterLayout(true));
    REQUIRE_FALSE(null_index.HasClusterSearchLayout());

    DefaultLayoutIndexNode def_node;
    REQUIRE_FALSE(def_node.CanBuildClusterLayout());
    REQUIRE_FALSE(def_node.HasClusterSearchLayout());

    auto build_only = Index<DummyLayoutIndexNode>::Create(true, false);
    Index<IndexNode> erased_build = build_only;
    REQUIRE(erased_build.CanBuildClusterLayout(false));
    REQUIRE_FALSE(erased_build.CanBuildClusterLayout(true));
    REQUIRE_FALSE(erased_build.HasClusterSearchLayout());

    auto wrapped_node =
        std::make_unique<IndexNodeThreadPoolWrapper>(std::make_unique<DummyLayoutIndexNode>(true, true), nullptr);
    REQUIRE(wrapped_node->CanBuildClusterLayout());
    REQUIRE(wrapped_node->HasClusterSearchLayout());
}

namespace {
template <typename DataType>
void
RunFaissKmeansExtensionSuite(DataFormatEnum fmt, const std::string& metric_name) {
    constexpr int64_t dim = 8;
    constexpr int64_t k = 4;
    constexpr int64_t rows = 64;

    std::vector<DataType> train_buf(rows * dim);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t cluster_idx = r % k;
        for (int64_t d = 0; d < dim; ++d) {
            float val = (d == cluster_idx) ? 10.0f : 0.1f * static_cast<float>((r + d) % 5 + 1);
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

    auto centroids_res = cluster.GetCentroids();
    REQUIRE(centroids_res.has_value());
    const auto& centroids = centroids_res.value();
    REQUIRE(centroids->GetRows() == k);
    REQUIRE(centroids->GetDim() == dim);

    // Import into a fresh instance via SetCentroids and verify AssignWithDistance + CompactionPlan + Drift + Score.
    auto imported = ClusterFactory::Instance().Create<DataType>(ClusterEnum::CLUSTER_KMEANS).value();
    REQUIRE(imported.SetCentroids(*centroids) == Status::success);

    Json assign_cfg = {{"metric_type", metric_name}};
    auto assigned_res = imported.AssignWithDistance(*train_ds, assign_cfg);
    REQUIRE(assigned_res.has_value());
    const auto& assigned = assigned_res.value();
    REQUIRE(assigned->GetRows() == rows);
    REQUIRE(assigned->GetIds() != nullptr);
    REQUIRE(assigned->GetDistance() != nullptr);

    std::vector<uint32_t> offsets(rows);
    std::vector<uint64_t> counts(k, 0);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t cid = assigned->GetIds()[r];
        REQUIRE(cid >= 0);
        REQUIRE(cid < k);
        REQUIRE(std::isfinite(assigned->GetDistance()[r]));
        REQUIRE(assigned->GetDistance()[r] >= 0.0f);
        offsets[r] = static_cast<uint32_t>(cid);
        ++counts[cid];
    }

    // Ownership against exact assigned centroids must be 100% hits.
    const CentroidDriftSpec spec{static_cast<uint32_t>(k), dim, fmt, metric_name};
    auto hits_res = imported.MeasureCentroidOwnership(*train_ds, offsets, spec);
    REQUIRE(hits_res.has_value());
    REQUIRE(hits_res.value() == std::vector<uint8_t>(rows, 1));

    // Accumulate and finalize centroid drift, preserving untouched buckets byte-for-byte.
    std::vector<DataType> single_row(train_buf.begin(), train_buf.begin() + dim);
    auto single_ds = knowhere::GenDataSet(1, dim, single_row.data());
    const uint32_t target_bucket = offsets[0];
    auto part_res = imported.AccumulateCentroidRows(*single_ds, {target_bucket}, spec);
    REQUIRE(part_res.has_value());
    REQUIRE(part_res.value().offsets == std::vector<uint32_t>{target_bucket});
    REQUIRE(part_res.value().counts == std::vector<uint64_t>{1});

    auto cand_res = imported.FinalizeCentroidCandidate(0, counts, part_res.value());
    REQUIRE(cand_res.has_value());
    const auto* old_raw = static_cast<const DataType*>(centroids->GetTensor());
    const auto* new_raw = static_cast<const DataType*>(cand_res.value()->GetTensor());
    for (int64_t c = 0; c < k; ++c) {
        if (static_cast<uint32_t>(c) == target_bucket) {
            continue;
        }
        REQUIRE(std::memcmp(old_raw + c * dim, new_raw + c * dim, dim * sizeof(DataType)) == 0);
    }

    // BuildCompactionPlan omits zero-count buckets and partitions populated buckets cleanly.
    counts[0] = 0;
    uint64_t expected_total = 0;
    for (auto cnt : counts) {
        expected_total += cnt;
    }
    Json plan_cfg = {
        {"metric_type", metric_name},
        {"compaction_max_rows", 24},
        {"compaction_min_rows_ratio", 0.5f},
    };
    auto plan_res = imported.BuildCompactionPlan(counts, plan_cfg);
    REQUIRE(plan_res.has_value());
    REQUIRE(plan_res.value().row_count == expected_total);
    REQUIRE(plan_res.value().centroid_count == k);
    std::unordered_set<uint32_t> seen;
    uint64_t grouped_rows = 0;
    for (size_t gi = 0; gi < plan_res.value().centroid_groups.size(); ++gi) {
        const auto& grp = plan_res.value().centroid_groups[gi];
        REQUIRE(grp.centroid_group_id == gi);
        REQUIRE_FALSE(grp.centroids.empty());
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
}
}  // namespace

TEST_CASE("FaissKmeans supports typed global clustering extensions", "[cluster][cluster_api][centroid_drift]") {
    const std::string metric_name = GENERATE(std::string(metric::L2), std::string(metric::COSINE));
    CAPTURE(metric_name);
    RunFaissKmeansExtensionSuite<fp32>(DataFormatEnum::fp32, metric_name);
    RunFaissKmeansExtensionSuite<fp16>(DataFormatEnum::fp16, metric_name);
    RunFaissKmeansExtensionSuite<bf16>(DataFormatEnum::bf16, metric_name);
}
