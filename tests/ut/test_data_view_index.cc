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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/utils/distances.h"
#include "folly/CancellationToken.h"
#include "folly/ScopeGuard.h"
#include "index/data_view_dense_index/index_node_with_data_view_refiner.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/context.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/object.h"
#include "simd/hook.h"
#include "utils.h"

namespace {
constexpr float kKnnRecallThreshold = 0.6f;
constexpr float kEmbListRecallThreshold = 0.6f;  // same as kKnnRecallThreshold
constexpr float kBruteForceRecallThreshold = 0.95f;
constexpr int kCosineMaxMissNum = 5;
}  // namespace

TEST_CASE("Test SCANN with data view refiner", "[float metrics]") {
    using Catch::Approx;
    auto version = GenTestVersionList();
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }

    const int64_t nb = 1000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 5, 120);
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.99;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    auto scann_gen1 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        return json;
    };

    auto scann_gen2 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        return json;
    };

    auto scann_gen3 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        return json;
    };

    auto scann_gen4 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        return json;
    };

    auto rand = GENERATE(1);
    const auto train_ds = GenDataSet(nb, dim, rand);
    const auto query_ds = GenDataSet(nq, dim, rand + 777);

    auto gen = GENERATE_REF(as<std::function<knowhere::Json()>>{}, scann_gen1, scann_gen2, scann_gen3, scann_gen4);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };
    auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, conf, nullptr);
    knowhere::ViewDataOp data_view = [&train_ds, data_size = dim](size_t id) {
        auto data = (const float*)train_ds->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    SECTION("Accuraccy with refine") {
        auto cfg_json = gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);

        auto scann_with_dv_refiner =
            knowhere::IndexFactory::Instance()
                .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
                .value();

        REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
        REQUIRE(scann_with_dv_refiner.Build(train_ds, json, false) == knowhere::Status::success);
        REQUIRE(scann_with_dv_refiner.Count() == nb);
        REQUIRE(scann_with_dv_refiner.Size() > 0);
        REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
        REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR,
                                                                       version, cfg_json));

        SECTION("knn search") {
            auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query_ds, json, nullptr);
            REQUIRE(scann_with_dv_refiner_results.has_value());
            float recall = GetKNNRecall(*gt.value(), *scann_with_dv_refiner_results.value());
            REQUIRE(recall > kKnnRecallThreshold);

            if (metric == knowhere::metric::COSINE) {
                REQUIRE(CheckDistanceInScope(*scann_with_dv_refiner_results.value(), topk, -1.00001, 1.00001));
            }
        }

        SECTION("knn search with bitset") {
            std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
            const auto bitset_percentages = {0.22f, 0.98f};
            for (const float percentage : bitset_percentages) {
                for (const auto& gen_func : gen_bitset_funcs) {
                    auto bitset_data = gen_func(nb, percentage * nb);
                    knowhere::BitsetView bitset(bitset_data.data(), nb);
                    auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query_ds, json, bitset);
                    auto gt_with_filter =
                        knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, bitset);
                    REQUIRE(scann_with_dv_refiner_results.has_value());
                    float recall = GetKNNRecall(*gt_with_filter.value(), *scann_with_dv_refiner_results.value());
                    REQUIRE(recall > kKnnRecallThreshold);
                    if (metric == knowhere::metric::COSINE) {
                        REQUIRE(CheckDistanceInScope(*scann_with_dv_refiner_results.value(), topk, -1.00001, 1.00001));
                    }
                }
            }
        }
    }
}

TEST_CASE("SCANN_DVR observes cancellation requested during base search", "[dvr_base_search][cancel]") {
    using namespace knowhere;
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }

    constexpr int64_t dim = 16;
    const auto data = GenDataSet(128, dim);
    const auto* vectors = static_cast<const float*>(data->GetTensor());
    std::atomic<size_t> refine_reads{0};
    ViewDataOp view = [&](size_t row) {
        ++refine_reads;
        return vectors + row * dim;
    };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto index = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view)).value();
    const Json config = {{"metric_type", metric::IP}, {"dim", dim}, {"nlist", 2}, {"nprobe", 2}, {"k", 1}};
    REQUIRE(index.Build(data, config) == Status::success);
    const auto query = knowhere::GenDataSet(1, dim, vectors);
    refine_reads = 0;
    REQUIRE(index.Search(query, config, nullptr).has_value());
    REQUIRE(refine_reads.load() > 0);

    struct CancelInQuantizer final : faiss::InterruptCallback {
        folly::CancellationSource source;
        bool
        want_interrupt() override {
            source.requestCancellation();
            return false;  // Let Faiss finish normally so only the OpContext can cancel the DVR search.
        }
    };
    auto callback = std::make_unique<CancelInQuantizer>();
    milvus::OpContext context(callback->source.getToken());
    // The coarse quantizer polls the Faiss callback on its BLAS path, inside the base search worker.
    auto saved_callback = std::exchange(faiss::InterruptCallback::instance, std::move(callback));
    const auto saved_threshold = std::exchange(faiss::distance_compute_blas_threshold, 0);
    auto restore = folly::makeGuard([&] {
        faiss::distance_compute_blas_threshold = saved_threshold;
        faiss::InterruptCallback::instance = std::move(saved_callback);
    });

    refine_reads = 0;
    expected<DataSetPtr> result;
    SECTION("public search") {
        result = index.Search(query, config, nullptr, &context);
    }
    SECTION("direct node search") {
        auto cfg = index.Node()->CreateConfig();
        REQUIRE(Config::Load(*cfg, config, PARAM_TYPE::SEARCH) == Status::success);
        result = index.Node()->Search(query, std::move(cfg), nullptr, &context);
    }
    REQUIRE(context.cancellation_token.isCancellationRequested());
    CAPTURE(result.error(), refine_reads.load());
    REQUIRE(result.error() == Status::cancelled);
    REQUIRE(refine_reads.load() == 0);
}

TEST_CASE("DVR cancels while refining dense search candidates", "[dvr_refinement][cancel]") {
    using namespace knowhere;
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }
    const auto type = IndexEnum::INDEX_FAISS_SCANN_DVR;
    constexpr int64_t dim = 16, rows = 1024;
    std::vector<float> vectors(rows * dim, 1.0f);
    std::vector<int64_t> ids(rows);
    std::iota(ids.begin(), ids.end(), 0);
    for (auto id : ids) {
        vectors[id * dim] = static_cast<float>(id);
    }

    enum class OnRead { no_context, keep_running, cancel, throw_cancel };
    const auto [action, cancel_at] = GENERATE_COPY(table<OnRead, int64_t>({
        {OnRead::no_context, 0},
        {OnRead::keep_running, 0},
        {OnRead::cancel, 1},
        {OnRead::cancel, rows},
        {OnRead::throw_cancel, 1},
    }));
    const bool by_id = GENERATE(false, true);
    CAPTURE(type, by_id, action, cancel_at);

    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    milvus::OpContext* query_context = nullptr;
    std::atomic<int64_t> reads{0};
    ViewDataOp view = [&](size_t id) {
        if (query_context && ++reads == cancel_at) {
            source.requestCancellation();
            if (action == OnRead::throw_cancel) {
                checkCancellation(query_context);
            }
        }
        return vectors.data() + id * dim;
    };
    auto index =
        IndexFactory::Instance().Create<fp32>(type, Version::GetCurrentVersion().VersionNumber(), Pack(view)).value();
    const Json config = {{"metric_type", metric::L2}, {"dim", dim}, {"nlist", 1}, {"nprobe", 1}, {"k", rows}};
    REQUIRE(index.Build(knowhere::GenDataSet(rows, dim, vectors.data()), config) == Status::success);

    query_context = action == OnRead::no_context ? nullptr : &context;
    const auto query = knowhere::GenDataSet(1, dim, vectors.data());
    const auto result = by_id ? index.CalcDistByIDs(query, nullptr, ids.data(), ids.size(), false, query_context)
                              : index.Search(query, config, nullptr, query_context);
    if (cancel_at > 0) {
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error() == Status::cancelled);
        REQUIRE(reads.load() >= cancel_at);
        if (cancel_at < rows) {
            REQUIRE(reads.load() < rows);
        }
        return;
    }
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetRows() == 1);
    REQUIRE(result.value()->GetDim() == rows);
    if (!by_id) {
        REQUIRE(std::equal(ids.begin(), ids.end(), result.value()->GetIds()));
    }
    REQUIRE(std::equal(ids.begin(), ids.end(), result.value()->GetDistance(),
                       [](int64_t id, float distance) { return distance == static_cast<float>(id * id); }));
}

TEST_CASE("Ensure topk test", "[float metrics]") {
    using Catch::Approx;
    auto version = GenTestVersionList();
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }

    const int64_t nb = 10000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = nb;
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.99;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 512;
        json[knowhere::indexparam::NPROBE] = 1;
        json[knowhere::indexparam::REFINE_RATIO] = 1.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    auto rand = GENERATE(1);
    const auto train_ds = GenDataSet(nb, dim, rand);
    const auto query_ds = GenDataSet(nq, dim, rand + 777);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };
    knowhere::ViewDataOp data_view = [&train_ds, data_size = sizeof(float) * dim](size_t id) {
        auto data = (const char*)train_ds->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    auto cfg_json = scann_gen().dump();
    knowhere::Json json = knowhere::Json::parse(cfg_json);

    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();

    REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
    REQUIRE(scann_with_dv_refiner.Build(train_ds, json, false) == knowhere::Status::success);
    REQUIRE(scann_with_dv_refiner.Count() == nb);
    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
            knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version,
                                                                   cfg_json));
    auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query_ds, json, nullptr);
    auto res_ids = scann_with_dv_refiner_results.value()->GetIds();
    // check we can get all vectors in (topk = nb, nprobe = 1 )
    for (auto i = 0; i < nq * topk; i++) {
        REQUIRE(res_ids[i] != -1);
    }
}

template <typename DataType>
void
BaseTest(const knowhere::DataSetPtr train_ds, const knowhere::DataSetPtr query_ds, const int64_t k,
         const knowhere::MetricType metric, const knowhere::Json& conf, const float loss_range = 1.00001) {
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto base = knowhere::ConvertToDataTypeIfNeeded<DataType>(train_ds);
    auto query = knowhere::ConvertToDataTypeIfNeeded<DataType>(query_ds);
    auto dim = base->GetDim();
    auto nq = query->GetRows();

    auto knn_gt = knowhere::BruteForce::Search<DataType>(base, query, conf, nullptr);
    knowhere::ViewDataOp data_view = [&base, data_size = dim](size_t id) {
        auto data = (const DataType*)base->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<DataType>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();

    REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
    REQUIRE(scann_with_dv_refiner.Build(base, conf, false) == knowhere::Status::success);

    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(
                                                            knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, conf));

    // knn search
    auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_results.has_value());
    float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_results.value());

    if (metric == knowhere::metric::COSINE) {
        REQUIRE(CheckDistanceInScope(*scann_with_dv_refiner_results.value(), k, -loss_range, loss_range));
    }
    REQUIRE(recall > kKnnRecallThreshold);
    // range search
    auto scann_with_dv_refiner_range_results = scann_with_dv_refiner.RangeSearch(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_range_results.has_value());
    auto scann_with_dv_ids = scann_with_dv_refiner_range_results.value()->GetIds();
    auto scann_with_dv_lims = scann_with_dv_refiner_range_results.value()->GetLims();
    if (metric == knowhere::metric::L2 || metric == knowhere::metric::COSINE) {
        for (int i = 0; i < nq; ++i) {
            CHECK(scann_with_dv_ids[scann_with_dv_lims[i]] == i);
        }
    }
}

template <typename DataType>
void
EmbListTest(const knowhere::DataSetPtr train_ds, const knowhere::DataSetPtr query_ds, const int64_t k,
            const knowhere::MetricType metric, const knowhere::Json& conf, const size_t num_el) {
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto base = knowhere::ConvertToDataTypeIfNeeded<DataType>(train_ds);
    auto query = knowhere::ConvertToDataTypeIfNeeded<DataType>(query_ds);
    auto dim = base->GetDim();
    auto nq = query->GetRows();

    knowhere::ViewDataOp data_view = [&base, data_size = dim](size_t id) {
        auto data = (const DataType*)base->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<DataType>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();
    REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
    REQUIRE(scann_with_dv_refiner.Build(base, conf, false) == knowhere::Status::success);
    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(
                                                            knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, conf));

    // emb list search
    auto knn_gt = knowhere::BruteForce::Search<DataType>(base, query, conf, nullptr);
    auto scann_with_dv_refiner_emb_list_results = scann_with_dv_refiner.Search(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_emb_list_results.has_value());
    float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_emb_list_results.value());
    printf("recall: %f\n", recall);
    REQUIRE(recall > kEmbListRecallThreshold);

    // emb list search with bitset
    const auto bitset_percentages = {0.5f, 0.9f, 0.98f};
    for (const float percentage : bitset_percentages) {
        auto bitset_data = GenerateBitsetByPartition(num_el, 1 - percentage, 1);
        knowhere::BitsetView bitset(bitset_data.data(), num_el);
        auto knn_gt = knowhere::BruteForce::Search<DataType>(base, query, conf, bitset);
        auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query, conf, bitset);
        REQUIRE(scann_with_dv_refiner_results.has_value());
        float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_results.value());
        REQUIRE(recall > kEmbListRecallThreshold);
    }
}

template <typename DataType>
void
EmbListAddTest(const knowhere::DataSetPtr train_ds_in, const knowhere::DataSetPtr query_ds, const int64_t k,
               const knowhere::MetricType metric, const knowhere::Json& conf, const size_t each_el_len) {
    auto train_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(train_ds_in);
    auto partition_num = 3;
    auto train_ds_list = SplitEmbListDataSet<DataType>(train_ds, partition_num, each_el_len);
    auto query = knowhere::ConvertToDataTypeIfNeeded<DataType>(query_ds);
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto dim = train_ds->GetDim();
    auto rows = train_ds->GetRows();
    auto num_el = (rows + each_el_len - 1) / each_el_len;

    knowhere::ViewDataOp data_view = [&train_ds, data_size = dim](size_t id) {
        auto data = (const DataType*)train_ds->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);

    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<DataType>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();
    for (size_t i = 0; i < train_ds_list.size(); i++) {
        auto& base = train_ds_list[i];
        auto part_num_el = static_cast<size_t>(base->template Get<int64_t>(knowhere::meta::NQ));
        std::vector<int32_t> part_ids(part_num_el);
        std::iota(part_ids.begin(), part_ids.end(), 0);
        base->SetIdMapData(knowhere::IdMapData::FromIds(part_ids.data(), part_ids.size(), part_ids.size()));
        if (i == 0) {
            knowhere::BuildOptions build_options;
            build_options.growing = true;
            REQUIRE(scann_with_dv_refiner.Build(base, conf, false, build_options) == knowhere::Status::success);
        } else {
            REQUIRE(scann_with_dv_refiner.Add(base, conf, false) == knowhere::Status::success);
        }
    }

    auto knn_gt = knowhere::BruteForce::Search<DataType>(train_ds, query, conf, nullptr);

    auto scann_with_dv_refiner_emb_list_results = scann_with_dv_refiner.Search(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_emb_list_results.has_value());

    float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_emb_list_results.value());
    printf("recall: %f\n", recall);
    REQUIRE(recall > kEmbListRecallThreshold);

    const auto bitset_percentages = {0.5f, 0.9f, 0.98f};
    for (const float percentage : bitset_percentages) {
        auto bitset_data = GenerateBitsetByPartition(num_el, 1 - percentage, 1);
        knowhere::BitsetView bitset(bitset_data.data(), num_el);
        auto knn_gt = knowhere::BruteForce::Search<DataType>(train_ds, query, conf, bitset);
        auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query, conf, bitset);
        REQUIRE(scann_with_dv_refiner_results.has_value());
        float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_results.value());
        printf("bitset_rate: %f, recall: %f\n", percentage, recall);
        REQUIRE(recall > kEmbListRecallThreshold);
    }
}

TEST_CASE("Test SCANN_DVR with emb list", "[multi metrics]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    const int64_t nb = 1000, nq = 1;
    size_t each_el_len = 10;
    size_t num_el = (nb + each_el_len - 1) / each_el_len;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::MAX_SIM_COSINE, knowhere::metric::MAX_SIM_IP,
                           knowhere::metric::MAX_SIM_L2);
    auto topk = GENERATE(as<int64_t>{}, 10);
    auto dim = GENERATE(as<int64_t>{}, 31);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    uint64_t seed = 42;
    auto train_ds = GenEmbListDataSet(nb, dim, seed, each_el_len);
    auto query_ds = GenQueryEmbListDataSet(nq, dim, seed);

    SECTION("Test with different data type") {
        auto cfg_json = scann_gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        EmbListTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json, num_el);
        EmbListTest<knowhere::bf16>(train_ds, query_ds, topk, metric, json, num_el);
        EmbListTest<knowhere::fp16>(train_ds, query_ds, topk, metric, json, num_el);
    }

    SECTION("Test with different scann config") {
        auto scann_gen1 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
            return json;
        };

        auto scann_gen2 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
            return json;
        };

        auto scann_gen3 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
            return json;
        };

        auto scann_gen4 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
            return json;
        };

        auto gen = GENERATE_REF(as<std::function<knowhere::Json()>>{}, scann_gen1, scann_gen2, scann_gen3, scann_gen4);
        auto cfg_json = gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        EmbListTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json, num_el);
    }

    SECTION("Add Test emb list with different data type") {
        auto cfg_json = scann_gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto total_nb = nb * 2;
        auto train_ds = GenEmbListDataSet(total_nb, dim, seed, each_el_len);
        EmbListAddTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json, each_el_len);
        EmbListAddTest<knowhere::bf16>(train_ds, query_ds, topk, metric, json, each_el_len);
        EmbListAddTest<knowhere::fp16>(train_ds, query_ds, topk, metric, json, each_el_len);
    }
}

TEST_CASE("Test difference dim with difference data type", "[multi metrics]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    const int64_t nb = 1000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 10);
    auto dim = GENERATE(as<int64_t>{}, 31, 511, 1024);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.9;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 24;
        json[knowhere::indexparam::NPROBE] = 16;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);
    auto cfg_json = scann_gen().dump();
    knowhere::Json json = knowhere::Json::parse(cfg_json);
    BaseTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json);
    BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, json);
    BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, json);
}

TEST_CASE("Test fp16/bf16 with quant refine", "[multi metrics]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    const int64_t nb = 1000, nq = 1;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 10);
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.9;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 24;
        json[knowhere::indexparam::NPROBE] = 16;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);
    // data type == bfloat16
    // with refine_type = bfloat16, refine_with_quant = false
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json);
    }
    // with refine_type = bfloat16, refine_with_quant = true
    {
        // some precision loss by the difference between knowhere fp32->bf16 and faiss fp32->bf16
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;

        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json, 1.0001);
    }
    // with refine_type = uint8, refine_with_quant = false
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json);
    }
    // with refine_type = uint8, refine_with_quant = true
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json, 1.001);
    }
    // with refine_type = float16, refine_with_quant = false
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json);
    }
    // with refine_type = float16, refine_with_quant = true
    {
        // some precision loss by the difference between knowhere fp32->bf16 and faiss fp32->bf16
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json, 1.0001);
    }
    // with refine_type = uint8, refine_with_quant = false
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json);
    }
    // with refine_type = uint8, refine_with_quant = true
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json, 1.001);
    }
}

namespace {

class CustomDvrTestConfig final : public knowhere::IndexWithDataViewRefinerBaseConfig {
 public:
    CFG_INT custom_nlist;
    CFG_INT pad_to_dim;

    KNOWHERE_DECLARE_CONFIG(CustomDvrTestConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(custom_nlist)
            .description("custom list count for generic DVR framework test")
            .set_default(8)
            .set_range(1, 1024)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(pad_to_dim)
            .description("optional padded coarse dim for native padding test")
            .set_default(0)
            .set_range(0, 4096)
            .for_train();
    }
};

thread_local bool g_fail_after_before_publish = false;

class ScopedFailAfterBeforePublish {
 public:
    ScopedFailAfterBeforePublish() : prev_(g_fail_after_before_publish) {
        g_fail_after_before_publish = true;
    }

    ~ScopedFailAfterBeforePublish() {
        g_fail_after_before_publish = prev_;
    }

 private:
    bool prev_;
};

template <typename DataType>
class MockNativePreparedBaseNode final : public knowhere::IndexNode {
 public:
    static constexpr bool kAcceptsNativeDataType = true;

    struct PreparedBatch {
        MockNativePreparedBaseNode* owner;
        std::vector<DataType> rows;
        int64_t count = 0;

        void
        Commit(const std::function<void()>& before_publish = {}) && {
            const size_t prev_size = owner->stored_.size();
            owner->stored_.insert(owner->stored_.end(), rows.begin(), rows.end());
            try {
                if (before_publish) {
                    before_publish();
                }
                if (g_fail_after_before_publish) {
                    throw std::runtime_error("injected post-before_publish commit failure");
                }
            } catch (...) {
                owner->stored_.resize(prev_size);
                throw;
            }
            owner->count_ += count;
        }
    };

    MockNativePreparedBaseNode(const int32_t& version, const knowhere::Object&) : knowhere::IndexNode(version) {
    }

    static std::unique_ptr<knowhere::BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<CustomDvrTestConfig>();
    }

    std::unique_ptr<knowhere::BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    knowhere::Status
    Train(const knowhere::DataSetPtr dataset, std::shared_ptr<knowhere::Config> cfg, bool) override {
        const auto& custom_cfg = static_cast<const CustomDvrTestConfig&>(*cfg);
        if (custom_cfg.custom_nlist.value() > dataset->GetRows()) {
            return knowhere::Status::invalid_args;
        }
        trained_metric_ = custom_cfg.metric_type.value();
        trained_nlist_ = custom_cfg.custom_nlist.value();
        const int64_t pad_dim = custom_cfg.pad_to_dim.value_or(0);
        dim_ = pad_dim > dataset->GetDim() ? pad_dim : dataset->GetDim();
        trained_ = true;
        return knowhere::Status::success;
    }

    PreparedBatch
    PrepareAdd(const knowhere::DataSetPtr& dataset) {
        if (!trained_ || dataset == nullptr || dataset->GetDim() != dim_) {
            throw std::invalid_argument("invalid prepared add input");
        }
        const int64_t n = dataset->GetRows();
        const auto* ptr = static_cast<const DataType*>(dataset->GetTensor());
        for (int64_t i = 0; i < n * dim_; ++i) {
            if (!std::isfinite(static_cast<float>(ptr[i]))) {
                throw std::invalid_argument("non-finite vector in prepared add");
            }
        }
        PreparedBatch batch;
        batch.owner = this;
        batch.rows.assign(ptr, ptr + n * dim_);
        batch.count = n;
        return batch;
    }

    knowhere::Status
    Add(const knowhere::DataSetPtr, std::shared_ptr<knowhere::Config>, bool) override {
        return knowhere::Status::not_implemented;
    }

    knowhere::expected<knowhere::DataSetPtr>
    Search(const knowhere::DataSetPtr dataset, std::unique_ptr<knowhere::Config> cfg,
           const knowhere::BitsetView& bitset, milvus::OpContext*) const override {
        const auto& base_cfg = static_cast<const CustomDvrTestConfig&>(*cfg);
        const int64_t nq = dataset->GetRows();
        const int64_t k = base_cfg.k.value();
        if (k > std::max<int64_t>(count_, 1024)) {
            return knowhere::expected<knowhere::DataSetPtr>::Err(knowhere::Status::invalid_args,
                                                                 "unbounded coarse candidate count exceeds index size");
        }
        const bool is_l2 = knowhere::IsMetricType(base_cfg.metric_type.value(), knowhere::metric::L2);
        const auto* queries = static_cast<const DataType*>(dataset->GetTensor());

        auto ids = std::make_unique<int64_t[]>(nq * k);
        auto dists = std::make_unique<float[]>(nq * k);
        for (int64_t q = 0; q < nq; ++q) {
            std::vector<std::pair<float, int64_t>> scored;
            scored.reserve(count_);
            for (int64_t i = 0; i < count_; ++i) {
                if (!bitset.empty() && bitset.test(i)) {
                    continue;
                }
                float acc = 0.0f;
                for (int64_t d = 0; d < dim_; ++d) {
                    const float a = static_cast<float>(queries[q * dim_ + d]);
                    const float b = static_cast<float>(stored_[i * dim_ + d]);
                    if (is_l2) {
                        const float diff = a - b;
                        acc += diff * diff;
                    } else {
                        acc += a * b;
                    }
                }
                scored.emplace_back(acc, i);
            }
            std::sort(scored.begin(), scored.end(),
                      [&](const auto& lhs, const auto& rhs) { return is_l2 ? lhs < rhs : lhs > rhs; });
            for (int64_t j = 0; j < k; ++j) {
                if (std::cmp_less(j, scored.size())) {
                    ids[q * k + j] = scored[j].second;
                    dists[q * k + j] = scored[j].first;
                } else {
                    ids[q * k + j] = -1;
                    dists[q * k + j] = is_l2 ? std::numeric_limits<float>::max() : std::numeric_limits<float>::lowest();
                }
            }
        }
        return knowhere::GenResultDataSet(nq, k, std::move(ids), std::move(dists));
    }

    knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>>
    AnnIterator(const knowhere::DataSetPtr dataset, std::unique_ptr<knowhere::Config> cfg,
                const knowhere::BitsetView& bitset, bool, milvus::OpContext*) const override {
        const auto& base_cfg = static_cast<const CustomDvrTestConfig&>(*cfg);
        const bool is_l2 = knowhere::IsMetricType(base_cfg.metric_type.value(), knowhere::metric::L2);
        const int64_t nq = dataset->GetRows();
        const auto* queries = static_cast<const DataType*>(dataset->GetTensor());

        class MockIter final : public knowhere::IndexNode::iterator {
         public:
            explicit MockIter(std::vector<std::pair<int64_t, float>> items) : items_(std::move(items)) {
            }

            knowhere::expected<std::pair<int64_t, float>>
            Next() override {
                if (pos_ >= items_.size()) {
                    return knowhere::expected<std::pair<int64_t, float>>::Err(knowhere::Status::knowhere_inner_error,
                                                                              "No more elements");
                }
                return items_[pos_++];
            }

            knowhere::expected<bool>
            HasNext() override {
                return pos_ < items_.size();
            }

         private:
            std::vector<std::pair<int64_t, float>> items_;
            size_t pos_ = 0;
        };

        std::vector<knowhere::IndexNode::IteratorPtr> iters;
        iters.reserve(nq);
        for (int64_t q = 0; q < nq; ++q) {
            std::vector<std::pair<int64_t, float>> items;
            for (int64_t i = 0; i < count_; ++i) {
                if (!bitset.empty() && bitset.test(i)) {
                    continue;
                }
                float acc = 0.0f;
                for (int64_t d = 0; d < dim_; ++d) {
                    const float a = static_cast<float>(queries[q * dim_ + d]);
                    const float b = static_cast<float>(stored_[i * dim_ + d]);
                    if (is_l2) {
                        const float diff = a - b;
                        acc += diff * diff;
                    } else {
                        acc += a * b;
                    }
                }
                items.emplace_back(i, acc);
            }
            std::reverse(items.begin(), items.end());
            iters.push_back(std::make_shared<MockIter>(std::move(items)));
        }
        return iters;
    }

    knowhere::expected<knowhere::DataSetPtr>
    GetVectorByIds(const knowhere::DataSetPtr, milvus::OpContext*) const override {
        return knowhere::expected<knowhere::DataSetPtr>::Err(knowhere::Status::not_implemented, "no raw data");
    }

    bool
    HasRawData(const std::string&) const override {
        return false;
    }

    knowhere::expected<knowhere::DataSetPtr>
    GetIndexMeta(std::unique_ptr<knowhere::Config>) const override {
        return knowhere::expected<knowhere::DataSetPtr>::Err(knowhere::Status::not_implemented, "no meta");
    }

    knowhere::Status
    Serialize(knowhere::BinarySet&) const override {
        return knowhere::Status::not_implemented;
    }

    knowhere::Status
    Deserialize(const knowhere::BinarySet&, std::shared_ptr<knowhere::Config>, milvus::OpContext*) override {
        return knowhere::Status::not_implemented;
    }

    knowhere::Status
    DeserializeFromFile(const std::string&, std::shared_ptr<knowhere::Config>, milvus::OpContext*) override {
        return knowhere::Status::not_implemented;
    }

    int64_t
    Dim() const override {
        return dim_;
    }

    int64_t
    Size() const override {
        return static_cast<int64_t>(stored_.size() * sizeof(DataType));
    }

    int64_t
    Count() const override {
        return count_;
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ;
    }

 private:
    bool trained_ = false;
    int64_t dim_ = -1;
    int64_t count_ = 0;
    int32_t trained_nlist_ = 0;
    std::string trained_metric_;
    std::vector<DataType> stored_;
};

class PostMutateThrowingDataViewIndexFlat final : public knowhere::DataViewIndexFlat {
 public:
    using knowhere::DataViewIndexFlat::DataViewIndexFlat;

    void
    SetThrowAfterAdd(bool enable) {
        throw_after_add_ = enable;
    }

    bool
    SawZeroAt(knowhere::idx_t id) const {
        return saw_zero_id_.has_value() && saw_zero_id_.value() == id;
    }

    void
    CommitAdd(PreparedAddBatch&& batch) override {
        const knowhere::idx_t base_id = this->Count();
        knowhere::DataViewIndexFlat::CommitAdd(std::move(batch));
        if (throw_after_add_) {
            if (this->IsZeroVector(base_id)) {
                saw_zero_id_ = base_id;
            }
            throw std::runtime_error("injected post-mutation refiner commit failure");
        }
    }

 private:
    bool throw_after_add_ = false;
    std::optional<knowhere::idx_t> saw_zero_id_;
};

template <typename DataType>
class TestablePreparedDvrNode final
    : public knowhere::IndexNodeWithDataViewRefiner<DataType, MockNativePreparedBaseNode<DataType>> {
 public:
    using Base = knowhere::IndexNodeWithDataViewRefiner<DataType, MockNativePreparedBaseNode<DataType>>;
    using Base::Base;

    std::shared_ptr<knowhere::DataViewIndexFlat>
    SwapRefiner(std::shared_ptr<knowhere::DataViewIndexFlat> replacement) {
        auto prev = std::move(this->refine_offset_index_);
        this->refine_offset_index_ = std::move(replacement);
        return prev;
    }

    int64_t
    RefinerCount() const {
        return this->refine_offset_index_ != nullptr ? this->refine_offset_index_->Count() : -1;
    }

    size_t
    QuantCount() const {
        if (this->refine_offset_index_ == nullptr || this->refine_offset_index_->GetQuantData() == nullptr) {
            return 0;
        }
        return this->refine_offset_index_->GetQuantData()->Count();
    }

    size_t
    QuantSizeInBytes() const {
        if (this->refine_offset_index_ == nullptr || this->refine_offset_index_->GetQuantData() == nullptr) {
            return 0;
        }
        return this->refine_offset_index_->GetQuantData()->SizeInBytes();
    }

    bool
    IsZeroVector(knowhere::idx_t id) const {
        return this->refine_offset_index_ != nullptr && this->refine_offset_index_->IsZeroVector(id);
    }
};

template <typename DataType>
void
RunGenericDvrFrameworkTest(const std::string& metric_name) {
    using namespace knowhere;
    using Node = IndexNodeWithDataViewRefiner<DataType, MockNativePreparedBaseNode<DataType>>;

    constexpr int64_t dim = 16;
    constexpr int64_t first = 24;
    constexpr int64_t second = 12;
    constexpr int64_t total = first + second;
    constexpr int64_t k = 3;

    auto fp32_all = GenDataSet(total, dim, 42);
    auto native_all = ConvertToDataTypeIfNeeded<DataType>(fp32_all);
    auto* raw_all = static_cast<const DataType*>(native_all->GetTensor());

    ViewDataOp view = [raw_all, dim](size_t id) { return raw_all + id * dim; };
    auto version = Version::GetCurrentVersion().VersionNumber();
    Node node(version, Pack(view));

    REQUIRE(node.Type() == IndexEnum::INDEX_IVF_RABITQ_DVR);

    // Custom config derived from IndexWithDataViewRefinerBaseConfig is preserved.
    auto static_cfg = Node::StaticCreateConfig();
    REQUIRE(dynamic_cast<CustomDvrTestConfig*>(static_cfg.get()) != nullptr);
    auto instance_cfg = node.CreateConfig();
    REQUIRE(dynamic_cast<CustomDvrTestConfig*>(instance_cfg.get()) != nullptr);

    // Add before Train is rejected.
    auto add_before_train_cfg = node.CreateConfig();
    Json train_json = {
        {meta::METRIC_TYPE, metric_name}, {"custom_nlist", 4}, {indexparam::REFINE_TYPE, RefineType::DATA_VIEW}};
    REQUIRE(Config::Load(*add_before_train_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Add(GenDataSet(first, dim, raw_all), std::move(add_before_train_cfg), false) ==
            Status::index_not_trained);

    // Failed Train leaves the index cleanly untrained so a later valid Train succeeds.
    auto bad_train_cfg = node.CreateConfig();
    Json bad_train_json = {
        {meta::METRIC_TYPE, metric_name}, {"custom_nlist", 100}, {indexparam::REFINE_TYPE, RefineType::DATA_VIEW}};
    REQUIRE(Config::Load(*bad_train_cfg, bad_train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Train(GenDataSet(first, dim, raw_all), std::move(bad_train_cfg), false) == Status::invalid_args);
    REQUIRE(node.Dim() == -1);

    // Valid Train without explicit "dim" succeeds (AdaptToBaseIndexConfig sets dim).
    auto train_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*train_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Train(GenDataSet(first, dim, raw_all), std::move(train_cfg), false) == Status::success);
    REQUIRE(node.Dim() == dim);
    REQUIRE(node.Count() == 0);

    // Online rebuild (second Train) is rejected without clobbering state.
    auto second_train_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*second_train_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Train(GenDataSet(first, dim, raw_all), std::move(second_train_cfg), false) == Status::not_implemented);

    // Add first batch via two-phase PrepareAdd + Commit.
    auto add1_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*add1_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Add(GenDataSet(first, dim, raw_all), std::move(add1_cfg), false) == Status::success);
    REQUIRE(node.Count() == first);

    // Mismatched dim and non-finite vector are rejected without polluting refiner count or norms.
    auto bad_dim_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*bad_dim_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Add(GenDataSet(1, dim - 1, raw_all), std::move(bad_dim_cfg), false) == Status::invalid_args);
    REQUIRE(node.Count() == first);

    std::vector<DataType> nan_row(dim, DataType(1.0f));
    nan_row[0] = DataType(std::numeric_limits<float>::quiet_NaN());
    auto nan_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*nan_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Add(GenDataSet(1, dim, nan_row.data()), std::move(nan_cfg), false) == Status::invalid_args);
    REQUIRE(node.Count() == first);

    // Add second batch concurrently with Search; IDs and norms must remain aligned.
    auto query_ds = GenDataSet(2, dim, raw_all + (total - 2) * dim);
    Json search_json = {{meta::METRIC_TYPE, metric_name}, {meta::TOPK, k}, {indexparam::REFINE_RATIO, 3.0f}};
    auto reader = std::async(std::launch::async, [&] {
        for (int iter = 0; iter < 16; ++iter) {
            auto scfg = node.CreateConfig();
            if (Config::Load(*scfg, search_json, PARAM_TYPE::SEARCH) != Status::success) {
                return false;
            }
            auto r = node.Search(query_ds, std::move(scfg), BitsetView{}, nullptr);
            if (!r.has_value() || r.value()->GetRows() != 2 || r.value()->GetDim() != k) {
                return false;
            }
        }
        return true;
    });
    auto add2_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*add2_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
    REQUIRE(node.Add(GenDataSet(second, dim, raw_all + first * dim), std::move(add2_cfg), false) == Status::success);
    REQUIRE(reader.get());
    REQUIRE(node.Count() == total);

    // Search and AnnIterator reject mismatched query dim cleanly.
    {
        auto bad_search_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*bad_search_cfg, search_json, PARAM_TYPE::SEARCH) == Status::success);
        auto bad_search =
            node.Search(GenDataSet(1, dim - 1, raw_all), std::move(bad_search_cfg), BitsetView{}, nullptr);
        REQUIRE(!bad_search.has_value());
        REQUIRE(bad_search.error() == Status::invalid_args);

        Json bad_iter_json = {{meta::METRIC_TYPE, metric_name}, {"iterator_refine_ratio", 0.5f}};
        auto bad_iter_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*bad_iter_cfg, bad_iter_json, PARAM_TYPE::ITERATOR) == Status::success);
        auto bad_iter =
            node.AnnIterator(GenDataSet(1, dim - 1, raw_all), std::move(bad_iter_cfg), BitsetView{}, false, nullptr);
        REQUIRE(!bad_iter.has_value());
        REQUIRE(bad_iter.error() == Status::invalid_args);
    }

    // Empty query datasets (nq == 0, null tensor) return empty results cleanly without dereferencing null.
    {
        auto empty_q = GenDataSet(0, dim, nullptr);
        auto empty_search_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*empty_search_cfg, search_json, PARAM_TYPE::SEARCH) == Status::success);
        auto empty_search = node.Search(empty_q, std::move(empty_search_cfg), BitsetView{}, nullptr);
        REQUIRE(empty_search.has_value());
        REQUIRE(empty_search.value()->GetRows() == 0);
        REQUIRE(empty_search.value()->GetDim() == k);

        Json empty_iter_json = {{meta::METRIC_TYPE, metric_name}, {"iterator_refine_ratio", 0.5f}};
        auto empty_iter_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*empty_iter_cfg, empty_iter_json, PARAM_TYPE::ITERATOR) == Status::success);
        auto empty_iter = node.AnnIterator(empty_q, std::move(empty_iter_cfg), BitsetView{}, false, nullptr);
        REQUIRE(empty_iter.has_value());
        REQUIRE(empty_iter.value().empty());

        Json empty_range_json = {
            {meta::METRIC_TYPE, metric_name}, {meta::RADIUS, 0.5f}, {meta::RANGE_FILTER, defaultRangeFilter}};
        auto empty_range_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*empty_range_cfg, empty_range_json, PARAM_TYPE::RANGE_SEARCH) == Status::success);
        auto empty_range = node.RangeSearch(empty_q, std::move(empty_range_cfg), BitsetView{}, nullptr);
        REQUIRE(empty_range.has_value());
        REQUIRE(empty_range.value()->GetRows() == 0);
        REQUIRE(empty_range.value()->GetLims()[0] == 0);

        const bool is_cos = IsMetricType(metric_name, metric::COSINE);
        auto empty_calc_q = node.CalcDistByStorageIds(empty_q, BitsetView{}, nullptr, 0, is_cos, nullptr);
        REQUIRE(empty_calc_q.has_value());
        REQUIRE(empty_calc_q.value()->GetRows() == 0);
        REQUIRE(empty_calc_q.value()->GetDim() == 0);

        auto single_q = GenDataSet(1, dim, raw_all);
        auto empty_calc_ids = node.CalcDistByStorageIds(single_q, BitsetView{}, nullptr, 0, is_cos, nullptr);
        REQUIRE(empty_calc_ids.has_value());
        REQUIRE(empty_calc_ids.value()->GetRows() == 1);
        REQUIRE(empty_calc_ids.value()->GetDim() == 0);
    }

    // Extreme refine_ratio is bounded by max(k, Count()) so base_index_->Search never allocates INT32_MAX candidates.
    {
        Json huge_ratio_json = {{meta::METRIC_TYPE, metric_name}, {meta::TOPK, k}, {indexparam::REFINE_RATIO, 1e20f}};
        auto huge_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*huge_cfg, huge_ratio_json, PARAM_TYPE::SEARCH) == Status::success);
        auto huge_res = node.Search(query_ds, std::move(huge_cfg), BitsetView{}, nullptr);
        REQUIRE(huge_res.has_value());
        REQUIRE(huge_res.value()->GetRows() == 2);
        REQUIRE(huge_res.value()->GetDim() == k);
    }

    // Search with refine_ratio and verify exact brute-force ground truth match.
    auto search_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*search_cfg, search_json, PARAM_TYPE::SEARCH) == Status::success);
    auto res = node.Search(query_ds, std::move(search_cfg), BitsetView{}, nullptr);
    REQUIRE(res.has_value());

    Json gt_json = {{meta::METRIC_TYPE, metric_name}, {meta::TOPK, k}};
    auto gt = BruteForce::Search<DataType>(native_all, query_ds, gt_json, nullptr);
    REQUIRE(gt.has_value());
    for (int64_t q = 0; q < 2; ++q) {
        for (int64_t j = 0; j < k; ++j) {
            CAPTURE(metric_name, q, j);
            REQUIRE(res.value()->GetIds()[q * k + j] == gt.value()->GetIds()[q * k + j]);
            REQUIRE(res.value()->GetDistance()[q * k + j] ==
                    Catch::Approx(gt.value()->GetDistance()[q * k + j]).margin(1e-3f));
        }
    }

    // Verify CalcDistByStorageIds computes exact distances and returns empty ids.
    {
        const bool is_cos = IsMetricType(metric_name, metric::COSINE);
        auto single_q = GenDataSet(1, dim, raw_all + (total - 2) * dim);
        const auto calc_res =
            node.CalcDistByStorageIds(single_q, BitsetView{}, gt.value()->GetIds(), k, is_cos, nullptr);
        REQUIRE(calc_res.has_value());
        REQUIRE(calc_res.value()->GetIds() == nullptr);
        for (int64_t j = 0; j < k; ++j) {
            REQUIRE(calc_res.value()->GetDistance()[j] == Catch::Approx(gt.value()->GetDistance()[j]).margin(1e-3f));
        }

        const int64_t oob_id = total;
        auto oob_calc = node.CalcDistByStorageIds(single_q, BitsetView{}, &oob_id, 1, is_cos, nullptr);
        REQUIRE_FALSE(oob_calc.has_value());
        REQUIRE(oob_calc.error() == Status::invalid_args);
        const int64_t neg_id = -1;
        auto neg_calc = node.CalcDistByStorageIds(single_q, BitsetView{}, &neg_id, 1, is_cos, nullptr);
        REQUIRE_FALSE(neg_calc.has_value());
        REQUIRE(neg_calc.error() == Status::invalid_args);
    }

    // AnnIterator with retain_iterator_order = true yields monotonically ordered refined scores.
    Json iter_json = {
        {meta::METRIC_TYPE, metric_name}, {meta::RETAIN_ITERATOR_ORDER, true}, {"iterator_refine_ratio", 0.5f}};
    auto iter_cfg = node.CreateConfig();
    REQUIRE(Config::Load(*iter_cfg, iter_json, PARAM_TYPE::ITERATOR) == Status::success);
    auto iters = node.AnnIterator(GenDataSet(1, dim, raw_all), std::move(iter_cfg), BitsetView{}, false, nullptr);
    REQUIRE(iters.has_value());
    REQUIRE(iters.value().size() == 1);
    const bool larger_is_closer = !IsMetricType(metric_name, metric::L2);
    std::optional<float> prev_dist;
    size_t seen = 0;
    while (true) {
        auto has = iters.value()[0]->HasNext();
        REQUIRE(has.has_value());
        if (!has.value()) {
            break;
        }
        auto next = iters.value()[0]->Next();
        REQUIRE(next.has_value());
        if (prev_dist.has_value()) {
            if (larger_is_closer) {
                REQUIRE(next.value().second <= prev_dist.value() + 1e-6f);
            } else {
                REQUIRE(next.value().second >= prev_dist.value() - 1e-6f);
            }
        }
        prev_dist = next.value().second;
        ++seen;
    }
    REQUIRE(seen > 0);
}

}  // namespace

TEST_CASE("Data view config adapts case-insensitive COSINE and refine_ratio", "[dvr][config]") {
    using namespace knowhere;
    REQUIRE(std::string(IndexEnum::INDEX_IVF_RABITQ_DVR) == "IVF_RABITQ_DVR");

    for (const char* cosine : {"cosine", "Cosine", "COSINE"}) {
        ScannWithDataViewRefinerConfig scann_cfg;
        scann_cfg.metric_type = cosine;
        scann_cfg.sub_dim = 2;
        AdaptToBaseIndexConfig(&scann_cfg, PARAM_TYPE::TRAIN, 15);
        REQUIRE(scann_cfg.metric_type.value() == metric::L2);
        REQUIRE(scann_cfg.dim.value() == 16);

        scann_cfg.k = 10;
        scann_cfg.refine_ratio = 0.5f;
        AdaptToBaseIndexConfig(&scann_cfg, PARAM_TYPE::SEARCH, 15, 250);
        REQUIRE(scann_cfg.k.value() == 10);
        REQUIRE(scann_cfg.reorder_k.value() == 10);

        scann_cfg.k = 100;
        scann_cfg.refine_ratio = 1e20f;
        AdaptToBaseIndexConfig(&scann_cfg, PARAM_TYPE::SEARCH, 15, 250);
        REQUIRE(scann_cfg.k.value() == 250);
        REQUIRE(scann_cfg.reorder_k.value() == 250);

        IndexWithDataViewRefinerBaseConfig generic_cfg;
        generic_cfg.metric_type = cosine;
        AdaptToBaseIndexConfig(&generic_cfg, PARAM_TYPE::TRAIN, 37);
        REQUIRE(generic_cfg.metric_type.value() == metric::IP);
        REQUIRE(generic_cfg.dim.value() == 37);

        generic_cfg.metric_type = cosine;
        generic_cfg.k = 5;
        generic_cfg.refine_ratio = 3.5f;
        AdaptToBaseIndexConfig(&generic_cfg, PARAM_TYPE::SEARCH, 37);
        REQUIRE(generic_cfg.metric_type.value() == metric::IP);
        REQUIRE(generic_cfg.k.value() == 18);

        generic_cfg.k = 5;
        generic_cfg.refine_ratio = 0.5f;
        AdaptToBaseIndexConfig(&generic_cfg, PARAM_TYPE::SEARCH, 37);
        REQUIRE(generic_cfg.k.value() == 5);

        generic_cfg.k = 100;
        generic_cfg.refine_ratio = 1e20f;
        AdaptToBaseIndexConfig(&generic_cfg, PARAM_TYPE::SEARCH, 37);
        REQUIRE(generic_cfg.k.value() == std::numeric_limits<CFG_INT::value_type>::max());

        generic_cfg.k = 100;
        generic_cfg.refine_ratio = 1e20f;
        AdaptToBaseIndexConfig(&generic_cfg, PARAM_TYPE::SEARCH, 37, 250);
        REQUIRE(generic_cfg.k.value() == 250);

        generic_cfg.k = 500;
        generic_cfg.refine_ratio = 1e20f;
        AdaptToBaseIndexConfig(&generic_cfg, PARAM_TYPE::SEARCH, 37, 250);
        REQUIRE(generic_cfg.k.value() == 500);
    }

    if (faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        constexpr int64_t nb = 128;
        constexpr int64_t dim = 32;
        const auto data = GenDataSet(nb, dim, 11);
        const auto* raw = static_cast<const float*>(data->GetTensor());
        ViewDataOp view = [raw, dim](size_t id) { return raw + id * dim; };
        const auto version = Version::GetCurrentVersion().VersionNumber();
        auto index =
            IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view)).value();
        Json cfg = {{meta::METRIC_TYPE, "cosine"},   {meta::DIM, dim},        {meta::TOPK, 4},
                    {indexparam::NLIST, 4},          {indexparam::NPROBE, 4}, {indexparam::SUB_DIM, 2},
                    {indexparam::REFINE_RATIO, 2.0f}};
        REQUIRE(index.Build(data, cfg, false) == Status::success);
        auto res = index.Search(GenDataSet(1, dim, raw), cfg, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetIds()[0] == 0);
        REQUIRE(res.value()->GetDistance()[0] == Catch::Approx(1.0f).margin(1e-3f));

        // SCANN_DVR Search must clamp refine_ratio < 1.0f up to k (avoiding base_n < k OOB)
        // and cap extreme refine_ratio to max(k, Count()) (avoiding huge candidate allocations).
        for (const float ratio : {0.5f, 1e8f}) {
            Json ratio_cfg = cfg;
            ratio_cfg[indexparam::REFINE_RATIO] = ratio;
            auto ratio_res = index.Search(GenDataSet(1, dim, raw), ratio_cfg, nullptr);
            REQUIRE(ratio_res.has_value());
            REQUIRE(ratio_res.value()->GetRows() == 1);
            REQUIRE(ratio_res.value()->GetDim() == 4);
            REQUIRE(ratio_res.value()->GetIds()[0] == 0);
        }

        // Unrefined iterator (iterator_refine_ratio = 0) and RangeSearch must still return cosine similarity (~1.0),
        // not squared L2 (~0.0), for both lowercase and uppercase COSINE.
        for (const char* cosine_variant : {"cosine", "COSINE"}) {
            Json unrefined_iter_cfg = {
                {meta::METRIC_TYPE, cosine_variant}, {indexparam::NPROBE, 4}, {"iterator_refine_ratio", 0.0f}};
            auto iters = index.AnnIterator(GenDataSet(1, dim, raw), unrefined_iter_cfg, nullptr, false);
            REQUIRE(iters.has_value());
            REQUIRE(iters.value().size() == 1);
            REQUIRE(iters.value()[0]->HasNext().value());
            auto top = iters.value()[0]->Next();
            REQUIRE(top.has_value());
            REQUIRE(top.value().second > 0.8f);
            REQUIRE(top.value().second <= 1.1f);

            Json range_cfg = {{meta::METRIC_TYPE, cosine_variant},
                              {indexparam::NPROBE, 4},
                              {meta::RADIUS, 0.8f},
                              {meta::RANGE_FILTER, defaultRangeFilter},
                              {"iterator_refine_ratio", 0.0f}};
            auto range_res = index.RangeSearch(GenDataSet(1, dim, raw), range_cfg, nullptr);
            REQUIRE(range_res.has_value());
            const auto* lims = range_res.value()->GetLims();
            const auto* r_ids = range_res.value()->GetIds();
            const auto* r_dists = range_res.value()->GetDistance();
            REQUIRE(lims[1] > 0);
            bool found_self = false;
            for (size_t i = 0; i < lims[1]; ++i) {
                REQUIRE(r_dists[i] > 0.8f);
                if (r_ids[i] == 0) {
                    found_self = true;
                }
            }
            REQUIRE(found_self);
        }
    }
}

TEST_CASE("IndexNodeWithDataViewRefiner supports custom base config, native rows, and two-phase PrepareAdd",
          "[dvr][framework]") {
    const std::string metric = GENERATE(as<std::string>{}, "L2", "IP", "cosine");
    SECTION("fp32") {
        RunGenericDvrFrameworkTest<knowhere::fp32>(metric);
    }
    SECTION("fp16") {
        RunGenericDvrFrameworkTest<knowhere::fp16>(metric);
    }
    SECTION("bf16") {
        RunGenericDvrFrameworkTest<knowhere::bf16>(metric);
    }
}

TEST_CASE("IndexNodeWithDataViewRefiner guarantees atomic multi-block Add, Commit rollback, and native dim padding",
          "[dvr][framework][atomicity]") {
    using namespace knowhere;
    const auto version = Version::GetCurrentVersion().VersionNumber();

    SECTION("Cross-4096-row failure publishes zero rows and allows clean full-batch retry") {
        constexpr int64_t dim = 8;
        constexpr int64_t train_n = 16;
        constexpr int64_t batch_n = 4097;  // exceeds kBatchSize (4096)

        auto train_ds = GenDataSet(train_n, dim, 101);
        auto batch_ds = GenDataSet(batch_n, dim, 202);
        auto* batch_raw = const_cast<float*>(static_cast<const float*>(batch_ds->GetTensor()));
        const float saved_last = batch_raw[(batch_n - 1) * dim];

        ViewDataOp view = [batch_raw, dim](size_t id) { return batch_raw + id * dim; };
        TestablePreparedDvrNode<fp32> node(version, Pack(view));
        Json train_json = {
            {meta::METRIC_TYPE, "cosine"}, {"custom_nlist", 4}, {indexparam::REFINE_TYPE, RefineType::DATA_VIEW}};
        auto train_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*train_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
        REQUIRE(node.Train(train_ds, std::move(train_cfg), false) == Status::success);

        // Corrupt the very last row (index 4096, past the first 4096-row block).
        batch_raw[(batch_n - 1) * dim] = std::numeric_limits<float>::quiet_NaN();
        auto bad_add_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*bad_add_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
        REQUIRE(node.Add(batch_ds, std::move(bad_add_cfg), false) == Status::invalid_args);
        REQUIRE(node.Count() == 0);
        REQUIRE(node.RefinerCount() == 0);

        // Restore the last row and retry the full 4097-row batch cleanly without duplicates.
        batch_raw[(batch_n - 1) * dim] = saved_last;
        auto good_add_cfg = node.CreateConfig();
        REQUIRE(Config::Load(*good_add_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
        REQUIRE(node.Add(batch_ds, std::move(good_add_cfg), false) == Status::success);
        REQUIRE(node.Count() == batch_n);
        REQUIRE(node.RefinerCount() == batch_n);

        Json search_json = {{meta::METRIC_TYPE, "cosine"}, {meta::TOPK, 1}, {indexparam::REFINE_RATIO, 2.0f}};
        auto scfg = node.CreateConfig();
        REQUIRE(Config::Load(*scfg, search_json, PARAM_TYPE::SEARCH) == Status::success);
        auto res =
            node.Search(GenDataSet(1, dim, batch_raw + (batch_n - 1) * dim), std::move(scfg), BitsetView{}, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetIds()[0] == batch_n - 1);
        REQUIRE(res.value()->GetDistance()[0] == Catch::Approx(1.0f).margin(1e-3f));
    }

    SECTION("Commit failures roll back real refiner quant_data_, norms_, and zero-vector tracking cleanly") {
        constexpr int64_t dim = 16;
        constexpr int64_t first = 32;
        constexpr int64_t second = 64;  // spans QuantRefine chunk 0 (64 rows) into chunk 1 so Truncate crosses chunks
        auto first_ds = GenDataSet(first, dim, 303);
        auto bad_second_ds = GenDataSet(second, dim, 505);
        auto good_second_ds = GenDataSet(second, dim, 707);

        // Span [-5, +5] in first_buf so UINT8_QUANT learns a dynamic range covering both bad_second and good_second
        // without clipping, while giving bad_second and good_second distinct norms, directions, and a zero vector at
        // bad_second[0] so any stale norms_, quant_data_, or zero_vector_ids_ left behind after rollback fails.
        std::vector<float> first_buf(first * dim);
        const auto* first_src = static_cast<const float*>(first_ds->GetTensor());
        for (int64_t i = 0; i < first * dim; ++i) {
            first_buf[i] = (first_src[i] - 0.5f) * 10.0f;
        }

        std::vector<float> bad_second_buf(second * dim);
        const auto* bad_src = static_cast<const float*>(bad_second_ds->GetTensor());
        for (int64_t i = 0; i < second * dim; ++i) {
            bad_second_buf[i] = (bad_src[i] - 0.5f) * 0.5f;
        }
        std::fill_n(bad_second_buf.begin(), dim, 0.0f);

        std::vector<float> good_second_buf(second * dim);
        const auto* good_src = static_cast<const float*>(good_second_ds->GetTensor());
        for (int64_t i = 0; i < second * dim; ++i) {
            good_second_buf[i] = (good_src[i] - 0.5f) * 8.0f;
        }

        auto verify_rollback_and_retry = [&](bool fail_after_before_publish) {
            std::vector<float> storage(static_cast<size_t>((first + second) * dim), 0.0f);
            std::copy(first_buf.begin(), first_buf.end(), storage.begin());
            ViewDataOp view = [&storage, dim](size_t id) { return storage.data() + id * dim; };

            TestablePreparedDvrNode<fp32> node(version, Pack(view));
            Json train_json = {
                {meta::METRIC_TYPE, "cosine"}, {"custom_nlist", 4}, {indexparam::REFINE_TYPE, RefineType::UINT8_QUANT}};
            auto train_cfg = node.CreateConfig();
            REQUIRE(Config::Load(*train_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
            REQUIRE(node.Train(GenDataSet(first, dim, storage.data()), std::move(train_cfg), false) == Status::success);

            std::shared_ptr<PostMutateThrowingDataViewIndexFlat> throwing_refiner;
            if (!fail_after_before_publish) {
                throwing_refiner = std::make_shared<PostMutateThrowingDataViewIndexFlat>(
                    dim, datatype_v<fp32>, metric::IP, view, true, RefineType::UINT8_QUANT, std::nullopt, true);
                throwing_refiner->Train(first, storage.data(), false);
                node.SwapRefiner(throwing_refiner);
            }

            auto add1_cfg = node.CreateConfig();
            REQUIRE(Config::Load(*add1_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
            REQUIRE(node.Add(GenDataSet(first, dim, storage.data()), std::move(add1_cfg), false) == Status::success);
            REQUIRE(node.Count() == first);
            REQUIRE(node.RefinerCount() == first);
            REQUIRE(node.QuantCount() == static_cast<size_t>(first));
            REQUIRE(node.QuantSizeInBytes() > 0);

            // Stage bad_second into raw storage and fail either after before_publish returns or after
            // refiner->CommitAdd mutates quant_data_, norms_, zero_vector_ids_, and ntotal_.
            std::copy(bad_second_buf.begin(), bad_second_buf.end(), storage.begin() + first * dim);
            auto add2_fail_cfg = node.CreateConfig();
            REQUIRE(Config::Load(*add2_fail_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
            if (fail_after_before_publish) {
                ScopedFailAfterBeforePublish fail_guard;
                REQUIRE(node.Add(GenDataSet(second, dim, storage.data() + first * dim), std::move(add2_fail_cfg),
                                 false) == Status::internal_error);
            } else {
                throwing_refiner->SetThrowAfterAdd(true);
                REQUIRE(node.Add(GenDataSet(second, dim, storage.data() + first * dim), std::move(add2_fail_cfg),
                                 false) == Status::internal_error);
                throwing_refiner->SetThrowAfterAdd(false);
                REQUIRE(throwing_refiner->SawZeroAt(first));
            }

            // Same refiner instance must be rolled back to exact pre-Add logical state.
            REQUIRE(node.Count() == first);
            REQUIRE(node.RefinerCount() == first);
            REQUIRE(node.QuantCount() == static_cast<size_t>(first));
            REQUIRE(!node.IsZeroVector(first));

            // Now replace the failed second batch with completely distinct vectors and retry on the SAME refiner.
            std::copy(good_second_buf.begin(), good_second_buf.end(), storage.begin() + first * dim);
            auto add2_ok_cfg = node.CreateConfig();
            REQUIRE(Config::Load(*add2_ok_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
            REQUIRE(node.Add(GenDataSet(second, dim, storage.data() + first * dim), std::move(add2_ok_cfg), false) ==
                    Status::success);
            REQUIRE(node.Count() == first + second);
            REQUIRE(node.RefinerCount() == first + second);
            REQUIRE(node.QuantCount() == static_cast<size_t>(first + second));

            // Verify both exact view refinement (norms_) and quantized refinement (quant_data_ + norms_) match the
            // retried good_second batch across boundary rows (slot `first` and slot `first + second - 1`).
            auto full_ds = GenDataSet(first + second, dim, storage.data());
            const std::vector<int64_t> probe_ids = {0, first, first + 20, first + second - 1};
            for (const bool refine_with_quant : {false, true}) {
                for (const int64_t target_id : probe_ids) {
                    auto q_ds = GenDataSet(1, dim, storage.data() + target_id * dim);
                    Json search_json = {{meta::METRIC_TYPE, "cosine"},
                                        {meta::TOPK, 1},
                                        {indexparam::REFINE_RATIO, 2.0f},
                                        {indexparam::REFINE_WITH_QUANT, refine_with_quant}};
                    auto scfg = node.CreateConfig();
                    REQUIRE(Config::Load(*scfg, search_json, PARAM_TYPE::SEARCH) == Status::success);
                    auto res = node.Search(q_ds, std::move(scfg), BitsetView{}, nullptr);
                    REQUIRE(res.has_value());
                    CAPTURE(fail_after_before_publish, refine_with_quant, target_id);
                    REQUIRE(res.value()->GetIds()[0] == target_id);
                    if (!refine_with_quant) {
                        REQUIRE(res.value()->GetDistance()[0] == Catch::Approx(1.0f).margin(1e-3f));
                    } else {
                        REQUIRE(res.value()->GetDistance()[0] > 0.90f);
                        REQUIRE(res.value()->GetDistance()[0] <= 1.10f);
                    }
                }
            }

            // Full brute-force check on exact refinement over the combined storage.
            auto probe_q = GenDataSet(2, dim, storage.data() + (first + second - 2) * dim);
            Json exact_json = {{meta::METRIC_TYPE, "cosine"},
                               {meta::TOPK, 3},
                               {indexparam::REFINE_RATIO, 3.0f},
                               {indexparam::REFINE_WITH_QUANT, false}};
            auto exact_cfg = node.CreateConfig();
            REQUIRE(Config::Load(*exact_cfg, exact_json, PARAM_TYPE::SEARCH) == Status::success);
            auto exact_res = node.Search(probe_q, std::move(exact_cfg), BitsetView{}, nullptr);
            REQUIRE(exact_res.has_value());
            Json gt_json = {{meta::METRIC_TYPE, "cosine"}, {meta::TOPK, 3}};
            auto gt = BruteForce::Search<fp32>(full_ds, probe_q, gt_json, nullptr);
            REQUIRE(gt.has_value());
            for (int64_t i = 0; i < 6; ++i) {
                REQUIRE(exact_res.value()->GetIds()[i] == gt.value()->GetIds()[i]);
                REQUIRE(exact_res.value()->GetDistance()[i] ==
                        Catch::Approx(gt.value()->GetDistance()[i]).margin(1e-3f));
            }
        };

        verify_rollback_and_retry(true);
        verify_rollback_and_retry(false);
    }

    SECTION("Native fp16/bf16 base index keeps native element type when coarse dim is padded") {
        auto run_padded = [&](auto tag) {
            using DataType = decltype(tag);
            using Node = IndexNodeWithDataViewRefiner<DataType, MockNativePreparedBaseNode<DataType>>;
            constexpr int64_t dim = 12;
            constexpr int64_t padded_dim = 16;
            constexpr int64_t n = 32;
            constexpr int64_t k = 3;

            auto fp32_ds = GenDataSet(n, dim, 404);
            auto native_ds = ConvertToDataTypeIfNeeded<DataType>(fp32_ds);
            const auto* raw = static_cast<const DataType*>(native_ds->GetTensor());
            ViewDataOp view = [raw, dim](size_t id) { return raw + id * dim; };

            for (const char* metric_name : {"L2", "IP", "cosine"}) {
                Node node(version, Pack(view));
                Json train_json = {{meta::METRIC_TYPE, metric_name},
                                   {"custom_nlist", 4},
                                   {"pad_to_dim", padded_dim},
                                   {indexparam::REFINE_TYPE, RefineType::DATA_VIEW}};
                auto train_cfg = node.CreateConfig();
                REQUIRE(Config::Load(*train_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
                REQUIRE(node.Train(native_ds, std::move(train_cfg), false) == Status::success);
                REQUIRE(node.Dim() == dim);

                auto add_cfg = node.CreateConfig();
                REQUIRE(Config::Load(*add_cfg, train_json, PARAM_TYPE::TRAIN) == Status::success);
                REQUIRE(node.Add(native_ds, std::move(add_cfg), false) == Status::success);
                REQUIRE(node.Count() == n);

                auto query_ds = GenDataSet(2, dim, raw + (n - 2) * dim);
                Json search_json = {
                    {meta::METRIC_TYPE, metric_name}, {meta::TOPK, k}, {indexparam::REFINE_RATIO, 2.0f}};
                auto scfg = node.CreateConfig();
                REQUIRE(Config::Load(*scfg, search_json, PARAM_TYPE::SEARCH) == Status::success);
                auto res = node.Search(query_ds, std::move(scfg), BitsetView{}, nullptr);
                REQUIRE(res.has_value());

                Json gt_json = {{meta::METRIC_TYPE, metric_name}, {meta::TOPK, k}};
                auto gt = BruteForce::Search<DataType>(native_ds, query_ds, gt_json, nullptr);
                REQUIRE(gt.has_value());
                for (int64_t q = 0; q < 2; ++q) {
                    for (int64_t j = 0; j < k; ++j) {
                        REQUIRE(res.value()->GetIds()[q * k + j] == gt.value()->GetIds()[q * k + j]);
                        REQUIRE(res.value()->GetDistance()[q * k + j] ==
                                Catch::Approx(gt.value()->GetDistance()[q * k + j]).margin(1e-3f));
                    }
                }
            }
        };
        run_padded(fp16{});
        run_padded(bf16{});
    }
}

TEST_CASE("SCANN_DVR handles zero queries, unrefined COSINE zero vectors, and concurrent EmbList Add/Search",
          "[dvr][scann][regression]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    using namespace knowhere;
    const auto version = Version::GetCurrentVersion().VersionNumber();

    SECTION("Empty query datasets (nq == 0, null tensor) succeed across fp32/fp16/bf16 and padded dim") {
        auto run_empty_queries = [&](auto tag) {
            using DataType = decltype(tag);
            constexpr int64_t nb = 128;
            constexpr int64_t dim = 31;  // odd dim exercises SCANN sub_dim=2 padding
            auto fp32_ds = GenDataSet(nb, dim, 601);
            auto native_ds = ConvertToDataTypeIfNeeded<DataType>(fp32_ds);
            const auto* raw = static_cast<const DataType*>(native_ds->GetTensor());
            ViewDataOp view = [raw, dim](size_t id) { return raw + id * dim; };

            for (const char* metric_name : {"cosine", "L2"}) {
                auto index = IndexFactory::Instance()
                                 .Create<DataType>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view))
                                 .value();
                Json cfg = {{meta::METRIC_TYPE, metric_name}, {meta::DIM, dim},        {meta::TOPK, 4},
                            {indexparam::NLIST, 4},           {indexparam::NPROBE, 4}, {indexparam::SUB_DIM, 2},
                            {indexparam::REFINE_RATIO, 2.0f}};
                REQUIRE(index.Build(native_ds, cfg, false) == Status::success);

                auto empty_q = GenDataSet(0, dim, nullptr);
                auto sres = index.Search(empty_q, cfg, nullptr);
                REQUIRE(sres.has_value());
                REQUIRE(sres.value()->GetRows() == 0);
                REQUIRE(sres.value()->GetDim() == 4);

                Json iter_cfg = {
                    {meta::METRIC_TYPE, metric_name}, {indexparam::NPROBE, 4}, {"iterator_refine_ratio", 0.0f}};
                auto iters = index.AnnIterator(empty_q, iter_cfg, nullptr, false);
                REQUIRE(iters.has_value());
                REQUIRE(iters.value().empty());

                Json range_cfg = {{meta::METRIC_TYPE, metric_name},
                                  {indexparam::NPROBE, 4},
                                  {meta::RADIUS, 0.5f},
                                  {meta::RANGE_FILTER, defaultRangeFilter},
                                  {"iterator_refine_ratio", 0.0f}};
                auto rres = index.RangeSearch(empty_q, range_cfg, nullptr);
                REQUIRE(rres.has_value());
                REQUIRE(rres.value()->GetRows() == 0);
                REQUIRE(rres.value()->GetLims()[0] == 0);
            }
        };
        run_empty_queries(fp32{});
        run_empty_queries(fp16{});
        run_empty_queries(bf16{});
    }

    SECTION("Unrefined COSINE iterator returns 0.0f for zero query and zero stored vectors without false positives") {
        auto run_zero_vector_test = [&](auto tag) {
            using DataType = decltype(tag);
            constexpr int64_t nb = 128;
            constexpr int64_t dim = 32;
            auto fp32_ds = GenDataSet(nb, dim, 602);
            std::vector<DataType> data_buf(nb * dim);
            const auto* src = static_cast<const float*>(fp32_ds->GetTensor());
            for (int64_t i = 0; i < nb * dim; ++i) {
                data_buf[i] = static_cast<DataType>(src[i] - 0.5f);
            }
            // Row 0: unit vector e0.
            std::fill_n(data_buf.begin(), dim, static_cast<DataType>(0.0f));
            data_buf[0] = static_cast<DataType>(1.0f);
            // Row 1: all-zero vector.
            std::fill_n(data_buf.begin() + dim, dim, static_cast<DataType>(0.0f));
            // Row 2: unit vector with cos(e0, row 2) == 0.35 (between 0.0 and 0.5).
            std::fill_n(data_buf.begin() + 2 * dim, dim, static_cast<DataType>(0.0f));
            data_buf[2 * dim] = static_cast<DataType>(0.35f);
            data_buf[2 * dim + 1] = static_cast<DataType>(std::sqrt(1.0f - 0.35f * 0.35f));

            ViewDataOp view = [&data_buf, dim](size_t id) { return data_buf.data() + id * dim; };
            auto index = IndexFactory::Instance()
                             .Create<DataType>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view))
                             .value();
            Json build_cfg = {{meta::METRIC_TYPE, "cosine"}, {meta::DIM, dim},        {indexparam::NLIST, 1},
                              {indexparam::SUB_DIM, 2},      {indexparam::NPROBE, 1}, {meta::TOPK, 4}};
            REQUIRE(index.Build(GenDataSet(nb, dim, data_buf.data()), build_cfg, false) == Status::success);

            std::vector<DataType> zero_query(dim, static_cast<DataType>(0.0f));
            auto zero_q_ds = GenDataSet(1, dim, zero_query.data());
            auto unit_q_ds = GenDataSet(1, dim, data_buf.data());

            for (const char* cosine_variant : {"cosine", "COSINE"}) {
                for (const bool retain_order : {false, true}) {
                    // 1) Zero query against normal and zero stored vectors must yield 0.0f everywhere and 0 range hits.
                    Json zero_iter_cfg = {{meta::METRIC_TYPE, cosine_variant},
                                          {indexparam::NPROBE, 1},
                                          {meta::RETAIN_ITERATOR_ORDER, retain_order},
                                          {"iterator_refine_ratio", 0.0f}};
                    auto z_iters = index.AnnIterator(zero_q_ds, zero_iter_cfg, nullptr, false);
                    REQUIRE(z_iters.has_value());
                    REQUIRE(z_iters.value().size() == 1);
                    size_t z_seen = 0;
                    bool z_saw_row0 = false;
                    bool z_saw_row1 = false;
                    while (z_iters.value()[0]->HasNext().value()) {
                        auto item = z_iters.value()[0]->Next();
                        REQUIRE(item.has_value());
                        REQUIRE(item.value().second == 0.0f);
                        if (item.value().first == 0) {
                            z_saw_row0 = true;
                        } else if (item.value().first == 1) {
                            z_saw_row1 = true;
                        }
                        ++z_seen;
                    }
                    REQUIRE(z_seen == nb);
                    REQUIRE(z_saw_row0);
                    REQUIRE(z_saw_row1);

                    Json zero_range_cfg = {{meta::METRIC_TYPE, cosine_variant},
                                           {indexparam::NPROBE, 1},
                                           {meta::RADIUS, 0.25f},
                                           {meta::RANGE_FILTER, defaultRangeFilter},
                                           {meta::RETAIN_ITERATOR_ORDER, retain_order},
                                           {"iterator_refine_ratio", 0.0f}};
                    auto z_range = index.RangeSearch(zero_q_ds, zero_range_cfg, nullptr);
                    REQUIRE(z_range.has_value());
                    REQUIRE(z_range.value()->GetLims()[1] == 0);

                    // 2) Unit query must score zero stored vector (row 1) as 0.0f and exclude it from radius=0.25.
                    auto u_iters = index.AnnIterator(unit_q_ds, zero_iter_cfg, nullptr, false);
                    REQUIRE(u_iters.has_value());
                    REQUIRE(u_iters.value().size() == 1);
                    size_t u_seen = 0;
                    bool u_saw_zero_doc = false;
                    bool u_saw_row0 = false;
                    while (u_iters.value()[0]->HasNext().value()) {
                        auto item = u_iters.value()[0]->Next();
                        REQUIRE(item.has_value());
                        if (item.value().first == 0) {
                            REQUIRE(item.value().second > 0.8f);
                            u_saw_row0 = true;
                        } else if (item.value().first == 1) {
                            REQUIRE(item.value().second == 0.0f);
                            u_saw_zero_doc = true;
                        }
                        ++u_seen;
                    }
                    REQUIRE(u_seen == nb);
                    REQUIRE(u_saw_row0);
                    REQUIRE(u_saw_zero_doc);

                    auto u_range = index.RangeSearch(unit_q_ds, zero_range_cfg, nullptr);
                    REQUIRE(u_range.has_value());
                    const auto* lims = u_range.value()->GetLims();
                    const auto* r_ids = u_range.value()->GetIds();
                    const auto* r_dists = u_range.value()->GetDistance();
                    bool found_row0 = false;
                    bool found_row1 = false;
                    bool found_row2 = false;
                    for (size_t i = 0; i < lims[1]; ++i) {
                        REQUIRE(r_dists[i] > 0.25f);
                        if (r_ids[i] == 0) {
                            found_row0 = true;
                        } else if (r_ids[i] == 1) {
                            found_row1 = true;
                        } else if (r_ids[i] == 2) {
                            found_row2 = true;
                        }
                    }
                    REQUIRE(found_row0);
                    REQUIRE(!found_row1);
                    if (!retain_order) {
                        REQUIRE(found_row2);
                    }
                }
            }
        };
        run_zero_vector_test(fp32{});
        run_zero_vector_test(fp16{});
        run_zero_vector_test(bf16{});
    }

    SECTION("Concurrent SearchEmbList and AddEmbList do not deadlock on FairRWLock") {
        constexpr int64_t nb = 800;
        constexpr int64_t dim = 32;
        constexpr int64_t topk = 5;
        constexpr size_t each_el_len = 8;
        constexpr size_t num_parts = 8;

        auto train_ds = GenEmbListDataSet(nb, dim, 603, each_el_len);
        auto parts = SplitEmbListDataSet<fp32>(train_ds, num_parts, each_el_len);
        auto query_ds = GenQueryEmbListDataSet(2, dim, 604);

        const auto* raw = static_cast<const float*>(train_ds->GetTensor());
        ViewDataOp view = [raw, dim](size_t id) { return raw + id * dim; };
        auto index =
            IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view)).value();

        Json conf = {{meta::DIM, dim},
                     {meta::METRIC_TYPE, metric::MAX_SIM_COSINE},
                     {meta::TOPK, topk},
                     {indexparam::NLIST, 8},
                     {indexparam::NPROBE, 8},
                     {indexparam::REFINE_RATIO, 2.0f},
                     {indexparam::SUB_DIM, 2},
                     {indexparam::WITH_RAW_DATA, true},
                     {indexparam::ENSURE_TOPK_FULL, true}};

        auto make_part_id_map = [](DataSetPtr& part) {
            const auto part_num_el = static_cast<size_t>(part->Get<int64_t>(meta::NQ));
            std::vector<int32_t> part_ids(part_num_el);
            std::iota(part_ids.begin(), part_ids.end(), 0);
            part->SetIdMapData(IdMapData::FromIds(part_ids.data(), part_ids.size(), part_ids.size()));
            return part_ids;
        };

        {
            auto part0_ids = make_part_id_map(parts[0]);
            BuildOptions build_options;
            build_options.growing = true;
            REQUIRE(index.Build(parts[0], conf, false, build_options) == Status::success);
        }

        // Concurrent readers calling SearchEmbList (both unfiltered and with a non-empty bitset to exercise
        // PrepareBitset) while writer calls AddEmbList repeatedly.
        std::atomic<bool> writer_done{false};
        std::atomic<bool> reader_ok{true};
        std::atomic<int> total_searches{0};
        const size_t total_el = (static_cast<size_t>(nb) + each_el_len - 1) / each_el_len;
        std::vector<uint8_t> bitset_bytes((total_el + 7) / 8, 0);
        bitset_bytes[0] = 0x1;  // mask doc 0
        BitsetView bitset(bitset_bytes.data(), total_el);

        std::vector<std::thread> readers;
        readers.reserve(4);
        auto join_readers = folly::makeGuard([&] {
            writer_done.store(true, std::memory_order_release);
            for (auto& th : readers) {
                if (th.joinable()) {
                    th.join();
                }
            }
        });
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&, t] {
                while (!writer_done.load(std::memory_order_acquire) || total_searches.load() < 20) {
                    const BitsetView active_bitset = (t % 2 == 0) ? BitsetView{} : bitset;
                    auto res = index.Search(query_ds, conf, active_bitset);
                    if (!res.has_value() || res.value()->GetRows() != 2 || res.value()->GetDim() != topk) {
                        reader_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    total_searches.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }

        // Wait until readers are actively searching before issuing AddEmbList writes to guarantee contention.
        while (total_searches.load() < 4 && reader_ok.load()) {
            std::this_thread::yield();
        }
        for (size_t i = 1; i < parts.size(); ++i) {
            auto part_ids = make_part_id_map(parts[i]);
            REQUIRE(index.Add(parts[i], conf, false) == Status::success);
        }
        join_readers.dismiss();
        writer_done.store(true, std::memory_order_release);
        for (auto& th : readers) {
            th.join();
        }
        REQUIRE(reader_ok.load());
        REQUIRE(index.Count() == nb);

        auto final_res = index.Search(query_ds, conf, nullptr);
        REQUIRE(final_res.has_value());
        REQUIRE(final_res.value()->GetRows() == 2);
        REQUIRE(final_res.value()->GetDim() == topk);
    }

    SECTION("AddEmbList on a non-growing EmbList DVR index fails before mutating base_index or refiner") {
        constexpr int64_t nb = 256;
        constexpr int64_t dim = 32;
        constexpr int64_t topk = 4;
        constexpr size_t each_el_len = 8;

        auto train_ds = GenEmbListDataSet(nb, dim, 605, each_el_len);
        auto parts = SplitEmbListDataSet<fp32>(train_ds, 2, each_el_len);
        auto query_ds = GenQueryEmbListDataSet(1, dim, 606);

        const auto* raw = static_cast<const float*>(train_ds->GetTensor());
        ViewDataOp view = [raw, dim](size_t id) { return raw + id * dim; };
        auto index =
            IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view)).value();

        Json conf = {{meta::DIM, dim},
                     {meta::METRIC_TYPE, metric::MAX_SIM_COSINE},
                     {meta::TOPK, topk},
                     {indexparam::NLIST, 4},
                     {indexparam::NPROBE, 4},
                     {indexparam::REFINE_RATIO, 2.0f},
                     {indexparam::SUB_DIM, 2},
                     {indexparam::WITH_RAW_DATA, true},
                     {indexparam::ENSURE_TOPK_FULL, true}};

        // Default BuildOptions (growing = false) creates a sealed EmbList id map (ARRAY, not APPEND_ARRAY).
        REQUIRE(index.Build(parts[0], conf, false) == Status::success);
        const int64_t initial_count = index.Count();
        REQUIRE(initial_count == parts[0]->GetRows());

        // Attempting to append must fail cleanly BEFORE Add() mutates base_index_ / refiner.
        REQUIRE(index.Add(parts[1], conf, false) == Status::invalid_args);
        REQUIRE(index.Count() == initial_count);

        // Subsequent SearchEmbList must still succeed cleanly without out-of-range vector IDs.
        auto res = index.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetRows() == 1);
        REQUIRE(res.value()->GetDim() == topk);
    }
}
