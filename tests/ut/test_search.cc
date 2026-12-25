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

#include <folly/CancellationToken.h>
#include <folly/futures/Future.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/IndexIVFPQFastScan.h"
#include "faiss/cppcontrib/knowhere/IndexFlat.h"
#include "faiss/cppcontrib/knowhere/IndexIVFFlat.h"
#include "faiss/cppcontrib/knowhere/IndexIVFPQFastScan.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#ifndef _MSC_VER
#include <unistd.h>

#include "faiss/cppcontrib/knowhere/invlists/OnDiskInvertedLists.h"
#include "faiss/impl/io.h"
#endif
#include "faiss/cppcontrib/knowhere/utils/binary_distances.h"
#include "faiss/invlists/InvertedLists.h"
#include "hnswlib/hnswalg.h"
#include "index/clustering_config.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/context.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/thread_pool.h"
#include "simd/hook.h"
#include "utils.h"

namespace {
constexpr float kKnnRecallThreshold = 0.6f;
constexpr float kBruteForceRecallThreshold = 0.95f;
constexpr const char* kMmapIndexPath = "/tmp/knowhere_dense_mmap_index_test";

bool
serialized_index_contains_fourcc(const knowhere::BinarySet& bs, const std::string& name, const char* fourcc) {
    auto binary = bs.GetByName(name);
    REQUIRE(binary != nullptr);
    const auto* begin = binary->data.get();
    const auto* end = begin + binary->size;
    return std::search(begin, end, fourcc, fourcc + 4) != end;
}
}  // namespace

TEST_CASE("Test Mem Index With Float Vector", "[float metrics]") {
    using Catch::Approx;

    const int64_t nb = 1000, nq = 10;
    const int64_t dim = 128;

    auto metric = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::COSINE);
    auto topk = GENERATE(as<int64_t>{}, 5, 120);
    auto bits_query = GENERATE(as<uint8_t>{}, 0, 8);
    auto version = GenTestVersionList();

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 200.0 : 0.99;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto ivfflat_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 8;
        return json;
    };

    auto ivfflatcc_gen = [ivfflat_gen]() {
        knowhere::Json json = ivfflat_gen();
        json[knowhere::indexparam::SSIZE] = 48;
        return json;
    };

    auto ivfsqcc_code_size_4_gen = [ivfflatcc_gen]() {
        knowhere::Json json = ivfflatcc_gen();
        json[knowhere::indexparam::SSIZE] = 48;
        json[knowhere::indexparam::CODE_SIZE] = 4;
        return json;
    };

    auto ivfsqcc_code_size_6_gen = [ivfflatcc_gen]() {
        knowhere::Json json = ivfflatcc_gen();
        json[knowhere::indexparam::SSIZE] = 48;
        json[knowhere::indexparam::CODE_SIZE] = 6;
        return json;
    };

    auto ivfsqcc_code_size_8_gen = [ivfflatcc_gen]() {
        knowhere::Json json = ivfflatcc_gen();
        json[knowhere::indexparam::SSIZE] = 48;
        json[knowhere::indexparam::CODE_SIZE] = 8;
        return json;
    };

    auto ivfsqcc_code_size_16_gen = [ivfflatcc_gen]() {
        knowhere::Json json = ivfflatcc_gen();
        json[knowhere::indexparam::SSIZE] = 48;
        json[knowhere::indexparam::CODE_SIZE] = 16;
        return json;
    };

    auto ivfsq_gen = ivfflat_gen;

    auto flat_gen = base_gen;

    auto ivfpq_gen = [ivfflat_gen]() {
        knowhere::Json json = ivfflat_gen();
        json[knowhere::indexparam::M] = 4;
        json[knowhere::indexparam::NBITS] = 8;
        return json;
    };

    auto scann_gen = [ivfflat_gen]() {
        knowhere::Json json = ivfflat_gen();
        json[knowhere::indexparam::NPROBE] = 14;
        json[knowhere::indexparam::REORDER_K] = 200;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        return json;
    };

    auto scann_gen2 = [scann_gen]() {
        knowhere::Json json = scann_gen();
        json[knowhere::indexparam::WITH_RAW_DATA] = false;
        return json;
    };

    auto hnsw_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::HNSW_M] = 32;
        json[knowhere::indexparam::EFCONSTRUCTION] = 120;
        json[knowhere::indexparam::EF] = 120;
        return json;
    };

    auto ordered_rs_hnsw_gen = [=]() {
        knowhere::Json json = hnsw_gen();
        json[knowhere::meta::RANGE_SEARCH_K] = topk;
        json[knowhere::meta::RETAIN_ITERATOR_ORDER] = true;
        if (knowhere::IsMetricType(metric, knowhere::metric::L2)) {
            json[knowhere::meta::RANGE_FILTER] = 0.0f;
            json[knowhere::meta::RADIUS] = 1000000.0f;
        } else if (knowhere::IsMetricType(metric, knowhere::metric::COSINE)) {
            json[knowhere::meta::RANGE_FILTER] = 1.0f;
            json[knowhere::meta::RADIUS] = 0.0f;
        } else if (knowhere::IsMetricType(metric, knowhere::metric::IP)) {
            json[knowhere::meta::RANGE_FILTER] = 1000000.0f;
            json[knowhere::meta::RADIUS] = 0.0f;
        }
        return json;
    };

    auto ivfrabitq_gen = [ivfflat_gen, bits_query]() {
        knowhere::Json json = ivfflat_gen();
        json[knowhere::indexparam::RABITQ_QUERY_BITS] = bits_query;
        return json;
    };

    auto ivfrabitq_refine_flat_gen = [ivfrabitq_gen]() {
        knowhere::Json json = ivfrabitq_gen();
        json["refine"] = true;
        json["refine_type"] = "FLAT";
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };
    auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, conf, nullptr);

    SECTION("Test Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::IndexEnum::INDEX_FAISS_IDMAP, flat_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, ivfflat_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivfflatcc_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ8, ivfsq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFPQ, ivfpq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfsqcc_code_size_4_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfsqcc_code_size_6_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfsqcc_code_size_8_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfsqcc_code_size_16_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen2),
             make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen),
             make_tuple(knowhere::IndexEnum::INDEX_HNSW_SQ, hnsw_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, ivfrabitq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, ivfrabitq_refine_flat_gen)}));
        knowhere::BinarySet bs;
        // build process
        {
            auto idx_expected = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
            if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN) {
                // need to check cpu model for scann
                if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
                    REQUIRE(idx_expected.error() == knowhere::Status::invalid_index_error);
                    return;
                }
            }
            auto idx = idx_expected.value();
            auto cfg_json = gen().dump();
            CAPTURE(name, cfg_json);
            knowhere::Json json = knowhere::Json::parse(cfg_json);
            REQUIRE(idx.Type() == name);
            REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
            REQUIRE(idx.Size() > 0);
            REQUIRE(idx.Count() == nb);

            REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        }
        // search process
        auto load_with_mmap = GENERATE(as<bool>{}, true, false);
        {
            auto idx_expected = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
            auto idx = idx_expected.value();
            auto cfg_json = gen().dump();
            CAPTURE(name, cfg_json);
            knowhere::Json json = knowhere::Json::parse(cfg_json);
            // TODO: qianya(DeserializeFromFile need raw data path. Next pr will remove raw data in ivf sq cc index, and
            // use a knowhere struct to maintain raw data)
            if (load_with_mmap && knowhere::KnowhereCheck::SupportMmapIndexTypeCheck(name) &&
                name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC) {
                auto binary = bs.GetByName(idx.Type());
                auto data = binary->data.get();
                auto size = binary->size;
                std::remove(kMmapIndexPath);
                std::ofstream out(kMmapIndexPath, std::ios::binary);
                out.write((const char*)data, size);
                out.close();
                json["enable_mmap"] = true;
                REQUIRE(idx.DeserializeFromFile(kMmapIndexPath, json) == knowhere::Status::success);
            } else {
                REQUIRE(idx.Deserialize(bs, json) == knowhere::Status::success);
            }

            // TODO: qianya (IVFSQ_CC deserialize casted from the IVFSQ directly, which will cause the hasRawData
            // reference to an uncertain address)
            if (name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC) {
                REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                        knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
            }

            auto results = idx.Search(query_ds, json, nullptr);
            REQUIRE(results.has_value());
            float recall = GetKNNRecall(*gt.value(), *results.value());
            bool scann_without_raw_data =
                (name == knowhere::IndexEnum::INDEX_FAISS_SCANN && scann_gen2().dump() == cfg_json);
            if (name != knowhere::IndexEnum::INDEX_FAISS_IVFPQ && name != knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ &&
                !scann_without_raw_data) {
                REQUIRE(recall > kKnnRecallThreshold);
            }

            if (metric == knowhere::metric::COSINE) {
                if (name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ8 && name != knowhere::IndexEnum::INDEX_FAISS_IVFPQ &&
                    name != knowhere::IndexEnum::INDEX_HNSW_SQ && name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC &&
                    name != knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ && !scann_without_raw_data) {
                    REQUIRE(CheckDistanceInScope(*results.value(), topk, -1.00001, 1.00001));
                }
            }
        }
        if (load_with_mmap && knowhere::KnowhereCheck::SupportMmapIndexTypeCheck(name) &&
            name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC) {
            std::remove(kMmapIndexPath);
        }
    }

    SECTION("Test Range Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::IndexEnum::INDEX_FAISS_IDMAP, flat_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, ivfflat_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivfflatcc_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ8, ivfsq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFPQ, ivfpq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfsq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen2),
             make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen),
             make_tuple(knowhere::IndexEnum::INDEX_HNSW_SQ, hnsw_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, ivfrabitq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, ivfrabitq_refine_flat_gen)}));
        auto idx_expected = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
        if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN) {
            // need to check cpu model for scann
            if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
                REQUIRE(idx_expected.error() == knowhere::Status::invalid_index_error);
                return;
            }
        }
        auto idx = idx_expected.value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        REQUIRE(idx.Deserialize(bs, json) == knowhere::Status::success);

        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        auto lims = results.value()->GetLims();
        bool scann_without_raw_data =
            (name == knowhere::IndexEnum::INDEX_FAISS_SCANN && scann_gen2().dump() == cfg_json);
        if (name != knowhere::IndexEnum::INDEX_FAISS_IVFPQ && name != knowhere::IndexEnum::INDEX_FAISS_SCANN &&
            name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC && name != knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ) {
            for (int i = 0; i < nq; ++i) {
                CHECK(ids[lims[i]] == i);
            }
        }

        if (metric == knowhere::metric::COSINE) {
            if (name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ8 && name != knowhere::IndexEnum::INDEX_FAISS_IVFPQ &&
                name != knowhere::IndexEnum::INDEX_HNSW_SQ && name != knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC &&
                name != knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ && !scann_without_raw_data) {
                REQUIRE(CheckDistanceInScope(*results.value(), -1.00001, 1.00001));
            }
        }
    }

#ifdef KNOWHERE_WITH_CARDINAL
    // currently, only cardinal support iterator_retain_order
    SECTION("TEST Range Search (iterator-based) with ordered iterator") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_HNSW, ordered_rs_hnsw_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);

        CAPTURE(name, json.dump());
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        auto lims = results.value()->GetLims();
        auto dists = results.value()->GetDistance();

        // the results count should not be more than range_search_k and top_k.
        for (int i = 0; i < nq; ++i) {
            int64_t size = lims[i + 1] - lims[i];
            REQUIRE(size <= topk);
        }

        // top-k results should be same with first-k of top-2k.
        json[knowhere::meta::RANGE_SEARCH_K] = topk * 2;
        CAPTURE(name, json.dump());
        auto more_results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(more_results.has_value());
        auto more_ids = more_results.value()->GetIds();
        auto more_lims = more_results.value()->GetLims();
        for (int i = 0; i < nq; ++i) {
            int size = lims[i + 1] - lims[i];
            int more_size = more_lims[i + 1] - more_lims[i];
            REQUIRE(more_size >= size);
            for (int j = 0; j < size; ++j) {
                REQUIRE(ids[lims[i] + j] == more_ids[more_lims[i] + j]);
            }
        }
    }
#endif

    SECTION("Test Search with super large topk") {
        using std::make_tuple;
        auto hnsw_gen_ = [base_gen]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::HNSW_M] = 12;
            json[knowhere::indexparam::EFCONSTRUCTION] = 30;
            json[knowhere::meta::TOPK] = GENERATE(as<int64_t>{}, 600);
            return json;
        };
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen_),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        auto results = idx.Search(query_ds, json, nullptr);
        auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, nullptr);
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall > kBruteForceRecallThreshold);
    }

    SECTION("Test Search with IVFFLATCC ensure topk full") {
        using std::make_tuple;
        auto ivfflatcc_gen_ = [base_gen, nb]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 32;
            json[knowhere::indexparam::NPROBE] = 1;
            json[knowhere::indexparam::SSIZE] = 48;
            json[knowhere::meta::TOPK] = nb;
            return json;
        };
        auto ivfflatcc_gen_no_ensure_topk_ = [ivfflatcc_gen_, nb]() {
            knowhere::Json json = ivfflatcc_gen_();
            json[knowhere::meta::TOPK] = nb / 2;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = false;
            return json;
        };
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivfflatcc_gen_),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfflatcc_gen_),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivfflatcc_gen_no_ensure_topk_),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfflatcc_gen_no_ensure_topk_),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        auto results = idx.Search(query_ds, json, nullptr);
        auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, nullptr);
        float recall = GetKNNRecall(*gt.value(), *results.value());
        if (ivfflatcc_gen_().dump() == cfg_json) {
            REQUIRE(recall > kBruteForceRecallThreshold);
        } else {
            REQUIRE(recall < kBruteForceRecallThreshold);
        }

        std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
            GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
        const auto bitset_percentages = 0.5f;
        for (const auto& gen_func : gen_bitset_funcs) {
            auto bitset_data = gen_func(nb, bitset_percentages * nb);
            knowhere::BitsetView bitset(bitset_data.data(), nb);
            auto results = idx.Search(query_ds, json, bitset);
            auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, bitset);
            float recall = GetKNNRecall(*gt.value(), *results.value());
            if (ivfflatcc_gen_().dump() == cfg_json) {
                REQUIRE(recall > kBruteForceRecallThreshold);
            } else {
                REQUIRE(recall < kBruteForceRecallThreshold);
            }
        }
    }

    SECTION("Test Search with Bitset") {
        using std::make_tuple;
        auto [name, gen, threshold] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>, float>({
            make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen, hnswlib::kHnswSearchKnnBFFilterThreshold),
            make_tuple(knowhere::IndexEnum::INDEX_HNSW_SQ, hnsw_gen, hnswlib::kHnswSearchKnnBFFilterThreshold),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
            GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
        const auto bitset_percentages = {0.4f, 0.8f, 0.98f};
        for (const float percentage : bitset_percentages) {
            for (const auto& gen_func : gen_bitset_funcs) {
                auto bitset_data = gen_func(nb, percentage * nb);
                knowhere::BitsetView bitset(bitset_data.data(), nb);
                auto results = idx.Search(query_ds, json, bitset);
                auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, bitset);
                float recall = GetKNNRecall(*gt.value(), *results.value());
                if (percentage > threshold ||
                    json[knowhere::meta::TOPK] > (1 - percentage) * nb * hnswlib::kHnswSearchBFTopkThreshold) {
                    REQUIRE(recall > kBruteForceRecallThreshold);
                } else {
                    REQUIRE(recall > kKnnRecallThreshold);
                }
            }
        }
    }

    SECTION("Test Serialize/Deserialize") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::IndexEnum::INDEX_FAISS_IDMAP, flat_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, ivfflat_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivfflatcc_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ8, ivfsq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFPQ, ivfpq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivfsq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen2),
             make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen),
             make_tuple(knowhere::IndexEnum::INDEX_HNSW_SQ, hnsw_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, ivfrabitq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, ivfrabitq_refine_flat_gen)}));

        auto idx_expected = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
        if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN) {
            // need to check cpu model for scann
            if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
                REQUIRE(idx_expected.error() == knowhere::Status::invalid_index_error);
                return;
            }
        }
        auto idx = idx_expected.value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        knowhere::BinarySet bs;
        idx.Serialize(bs);

        auto idx_ = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        idx_.Deserialize(bs);
        auto results = idx_.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
    }

    SECTION("Test IVFPQ with invalid params") {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFPQ, version)
                       .value();
        uint32_t nb = 1000;
        uint32_t dim = 128;
        auto ivf_pq_gen = [=]() {
            knowhere::Json json;
            json[knowhere::meta::DIM] = dim;
            json[knowhere::meta::METRIC_TYPE] = knowhere::metric::L2;
            json[knowhere::meta::TOPK] = 10;
            json[knowhere::indexparam::M] = 15;
            json[knowhere::indexparam::NLIST] = 128;
            json[knowhere::indexparam::NBITS] = 8;
            return json;
        };
        auto train_ds = GenDataSet(nb, dim);
        auto res = idx.Build(train_ds, ivf_pq_gen());
        REQUIRE(res == knowhere::Status::invalid_args);
    }

    SECTION("Test IVFPQ with invalid params") {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, version)
                       .value();
        uint32_t nb = 1000;
        uint32_t dim = 128;
        auto ivf_pq_gen = [=]() {
            knowhere::Json json;
            json[knowhere::meta::DIM] = dim;
            json[knowhere::meta::METRIC_TYPE] = knowhere::metric::L2;
            json[knowhere::meta::TOPK] = 10;
            json[knowhere::indexparam::NLIST] = 128;
            json[knowhere::indexparam::CODE_SIZE] = 7;
            return json;
        };
        auto train_ds = GenDataSet(nb, dim);
        auto res = idx.Build(train_ds, ivf_pq_gen());
        REQUIRE(res == knowhere::Status::invalid_value_in_json);
    }
}

TEST_CASE("Test IVF SuperKMeans opt-out and low-dimensional fallback", "[float metrics][superkmeans]") {
    const auto name =
        GENERATE(as<std::string>{}, knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, knowhere::IndexEnum::INDEX_FAISS_SCANN);
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    constexpr int64_t nb = 256, nq = 4, topk = 5;
    int64_t dim = 32;
    knowhere::Json json{{knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
                        {knowhere::meta::TOPK, topk},
                        {knowhere::meta::NUM_BUILD_THREAD, 1},
                        {knowhere::indexparam::NLIST, 4},
                        {knowhere::indexparam::NPROBE, 2}};

    SECTION("Explicitly disable SuperKMeans") {
        json[knowhere::indexparam::USE_SUPER_KMEANS] = false;
    }
    SECTION("Low-dimensional input with default SuperKMeans") {
        dim = 16;
    }
    json[knowhere::meta::DIM] = dim;
    if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN) {
        json[knowhere::indexparam::WITH_RAW_DATA] = false;
    }
    CAPTURE(name, dim, json);

    auto idx_expected = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
    if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN && !faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        REQUIRE(idx_expected.error() == knowhere::Status::invalid_index_error);
        return;
    }
    REQUIRE(idx_expected.has_value());
    auto idx = idx_expected.value();
    const auto train_ds = GenDataSet(nb, dim, kSeed);
    const auto query_ds = GenDataSet(nq, dim, kSeed + 1);
    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
    REQUIRE(idx.Count() == nb);
    auto results = idx.Search(query_ds, json, nullptr);
    REQUIRE(results.has_value());
    REQUIRE(results.value()->GetRows() == nq);
    REQUIRE(results.value()->GetDim() == topk);
}

TEST_CASE("CPU IVF coarse quantizer honors kmeans training options", "[ivf][kmeans_controls]") {
    const auto name = GENERATE(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, knowhere::IndexEnum::INDEX_FAISS_IVFSQ8);
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    constexpr int64_t rows = 256, dim = 64, nlist = 4, nq = 4, topk = 3;
    const auto dataset = GenDataSet(rows, dim, kSeed);
    const auto queries = GenDataSet(nq, dim, kSeed + 1);
    knowhere::Json json{{knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                        {knowhere::meta::NUM_BUILD_THREAD, 1},
                        {knowhere::meta::TOPK, topk},
                        {knowhere::indexparam::NLIST, nlist},
                        {knowhere::indexparam::NPROBE, nlist}};

    faiss::cppcontrib::knowhere::IndexFlat quantizer(dim, faiss::METRIC_L2);
    faiss::cppcontrib::knowhere::IndexIVFFlat reference(&quantizer, dim, nlist, faiss::METRIC_L2);
    knowhere::ApplyClusteringConfig(reference.cp);
    SECTION("Omitted controls keep legacy training and Faiss defaults") {
        reference.cp.use_super_kmeans = true;
    }
    SECTION("Omitted controls keep legacy opt-out and Faiss defaults") {
        json[knowhere::indexparam::USE_SUPER_KMEANS] = false;
    }
    SECTION("E-means with an omitted iteration count uses the Faiss epoch default") {
        json[knowhere::indexparam::USE_SUPER_KMEANS] = false;
        json[knowhere::indexparam::KMEANS_ALGO] = "emeans";
        reference.cp.use_emeans = true;
    }
    SECTION("Explicit algorithm and iteration count") {
        const std::string algo = GENERATE("kmeans", "superkmeans", "emeans");
        json[knowhere::indexparam::USE_SUPER_KMEANS] = false;
        json[knowhere::indexparam::KMEANS_ALGO] = algo;
        json[knowhere::indexparam::KMEANS_N_ITERS] = 2;
        reference.cp.use_super_kmeans = algo == "superkmeans";
        reference.cp.use_emeans = algo == "emeans";
        if (reference.cp.use_emeans) {
            reference.cp.emeans_nepochs = 2;
        } else {
            reference.cp.niter = 2;
        }
    }

    CAPTURE(name, json);
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
    REQUIRE(index.has_value());
    REQUIRE(index.value().Build(dataset, json) == knowhere::Status::success);
    knowhere::BinarySet serialized;
    REQUIRE(index.value().Serialize(serialized) == knowhere::Status::success);
    const auto binary = serialized.GetByName(index.value().Type());
    REQUIRE(binary != nullptr);
    knowhere::MemoryIOReader reader(binary->data.get(), binary->size);
    std::unique_ptr<faiss::Index> restored(faiss::cppcontrib::knowhere::read_index(&reader));
    const auto* ivf = dynamic_cast<const faiss::IndexIVF*>(restored.get());
    REQUIRE(ivf != nullptr);
    REQUIRE(ivf->quantizer->ntotal == nlist);

    {
        knowhere::ThreadPool::ScopedBuildOmpSetter omp_setter(1);
        reference.train(rows, static_cast<const float*>(dataset->GetTensor()));
    }
    std::vector<float> centroids(nlist * dim);
    ivf->quantizer->reconstruct_n(0, nlist, centroids.data());
    for (size_t i = 0; i < centroids.size(); ++i) {
        REQUIRE(centroids[i] == Catch::Approx(quantizer.get_xb()[i]).margin(1e-5));
    }

    const auto before = index.value().Search(queries, json, nullptr);
    REQUIRE(before.has_value());
    REQUIRE(index.value().Deserialize(serialized, json) == knowhere::Status::success);
    const auto after = index.value().Search(queries, json, nullptr);
    REQUIRE(after.has_value());
    REQUIRE(std::equal(before.value()->GetIds(), before.value()->GetIds() + nq * topk, after.value()->GetIds()));
}

TEST_CASE("CPU IVF rejects unsupported coarse quantizer settings", "[ivf][kmeans_controls]") {
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    const auto name = knowhere::IndexEnum::INDEX_FAISS_IVFFLAT;
    knowhere::Json json{{knowhere::meta::METRIC_TYPE, knowhere::metric::L2}, {knowhere::indexparam::NLIST, 4}};
    auto expected = knowhere::Status::invalid_args;
    SECTION("Legacy SuperKMeans enabled") {
        json[knowhere::indexparam::KMEANS_ALGO] = GENERATE("kmeans", "emeans");
    }
    SECTION("Unsupported algorithm") {
        json[knowhere::indexparam::KMEANS_ALGO] = "unknown";
    }
    SECTION("Explicit SuperKMeans below the minimum dimension") {
        json[knowhere::meta::DIM] = 16;
        json[knowhere::indexparam::KMEANS_ALGO] = "superkmeans";
    }
    SECTION("Zero iterations") {
        json[knowhere::indexparam::KMEANS_N_ITERS] = 0;
        expected = knowhere::Status::out_of_range_in_json;
    }
    SECTION("Iteration count outside a 32-bit integer") {
        json[knowhere::indexparam::KMEANS_N_ITERS] = GENERATE(-(INT64_C(1) << 32) + 1, INT64_C(1) << 32);
        expected = knowhere::Status::out_of_range_in_json;
    }

    CAPTURE(json);
    std::string message;
    REQUIRE(knowhere::IndexStaticFaced<knowhere::fp32>::ConfigCheck(name, version, json, message) == expected);
    REQUIRE_FALSE(message.empty());

    // Build uses the actual dataset dimension even when the config omits it.
    const auto dim = json.value(knowhere::meta::DIM, 64);
    json.erase(knowhere::meta::DIM);
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version);
    REQUIRE(index.has_value());
    REQUIRE(index.value().Build(GenDataSet(256, dim, kSeed), json) == expected);
}

TEST_CASE("Test IVFPQFastScan early termination dispatch", "[ivfpq_fastscan][early_termination]") {
    constexpr int64_t nb = 1000;
    constexpr int64_t nq = 2;
    constexpr int64_t dim = 32;
    constexpr int64_t topk = 10;
    constexpr size_t nlist = 16;
    constexpr size_t pq_m = 4;
    constexpr size_t nbits = 4;

    const auto train_ds = GenDataSet(nb, dim, 1001);
    const auto query_ds = GenDataSet(nq, dim, 2002);
    const auto* xb = static_cast<const float*>(train_ds->GetTensor());
    const auto* xq = static_cast<const float*>(query_ds->GetTensor());

    auto quantizer = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, faiss::METRIC_L2);
    faiss::IndexIVFPQFastScan index(quantizer.release(), dim, nlist, pq_m, nbits, faiss::METRIC_L2);
    index.own_fields = true;
    index.cp.seed = 1234;
    index.cp.niter = 5;
    index.train(nb, xb);
    index.add(nb, xb);

    std::vector<float> distances(nq * topk);
    std::vector<faiss::idx_t> labels(nq * topk);

    faiss::IVFSearchParameters params;
    params.nprobe = nlist;
    params.max_lists_num = 2;
    REQUIRE_NOTHROW(index.search(nq, xq, topk, distances.data(), labels.data(), &params));
    CHECK(std::any_of(labels.begin(), labels.end(), [](faiss::idx_t label) { return label >= 0; }));

    index.implem = 12;
    REQUIRE_THROWS(index.search(nq, xq, topk, distances.data(), labels.data(), &params));
}

TEST_CASE("Test Mem Index With Binary Vector", "[float metrics]") {
    using Catch::Approx;

    const int64_t nb = 1000, nq = 10;
    const int64_t dim = 1024;

    auto metric = GENERATE(as<std::string>{}, knowhere::metric::HAMMING, knowhere::metric::JACCARD);
    auto topk = GENERATE(as<int64_t>{}, 5, 120);
    auto version = GenTestVersionList();
    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::HAMMING) ? 10.0 : 0.1;
        json[knowhere::meta::RANGE_FILTER] = 0.0;
        return json;
    };

    auto flat_gen = base_gen;
    auto ivfflat_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 14;
        return json;
    };

    auto hnsw_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::HNSW_M] = 128;
        json[knowhere::indexparam::EFCONSTRUCTION] = 200;
        json[knowhere::indexparam::EF] = 200;
        return json;
    };

    const auto train_ds = GenBinDataSet(nb, dim);
    const auto query_ds = GenBinDataSet(nq, dim);
    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };

    auto gt = knowhere::BruteForce::Search<knowhere::bin1>(train_ds, query_ds, conf, nullptr);
    SECTION("Test Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP, flat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT, ivfflat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        REQUIRE(idx.Size() > 0);
        REQUIRE(idx.Count() == nb);
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall > kKnnRecallThreshold);
    }

    SECTION("Test Range Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP, flat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT, ivfflat_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        auto lims = results.value()->GetLims();
        for (int i = 0; i < nq; ++i) {
            CHECK(ids[lims[i]] == i);
        }
    }

    SECTION("Test Serialize/Deserialize") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP, flat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT, ivfflat_gen),
        }));

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        knowhere::BinarySet bs;
        idx.Serialize(bs);

        auto idx_ = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        idx_.Deserialize(bs);
        auto results = idx_.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
    }
}

// this is a special case that once triggered a problem in clustering.cpp
TEST_CASE("Test Mem Index With Binary Vector", "[float metrics][special case 1]") {
    using Catch::Approx;

    const int64_t nb = 10, nq = 1;
    const int64_t dim = 16;

    auto metric = GENERATE(as<std::string>{}, knowhere::metric::JACCARD);
    auto topk = GENERATE(as<int64_t>{}, 1, 1);
    auto version = GenTestVersionList();
    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::HAMMING) ? 10.0 : 0.1;
        json[knowhere::meta::RANGE_FILTER] = 0.0;
        return json;
    };

    auto flat_gen = base_gen;
    auto ivfflat_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 1;
        return json;
    };

    const auto train_ds = GenBinDataSet(nb, dim);
    const auto query_ds = GenBinDataSet(nq, dim);
    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };

    auto gt = knowhere::BruteForce::Search<knowhere::bin1>(train_ds, query_ds, conf, nullptr);
    SECTION("Test Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT, ivfflat_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        REQUIRE(idx.Size() > 0);
        REQUIRE(idx.Count() == nb);
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall > kKnnRecallThreshold);
    }
}

TEST_CASE("Test Mem Index With Binary Vector", "[bool metrics]") {
    using Catch::Approx;

    const int64_t nb = 1000, nq = 10;

    auto dim = GENERATE(as<int64_t>{}, 8, 16, 32, 64, 128, 256, 512, 160);
    auto version = GenTestVersionList();
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::SUPERSTRUCTURE, knowhere::metric::SUBSTRUCTURE);
    auto topk = GENERATE(as<int64_t>{}, 5, 100);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        return json;
    };

    auto flat_gen = base_gen;
    auto ivfflat_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 8;
        return json;
    };

    auto GenTestDataSet = [](int rows, int dim) {
        std::mt19937 rng(42);
        std::uniform_int_distribution<> distrib(0.0, 100.0);
        int uint8_num = dim / 8;
        uint8_t* ts = new uint8_t[rows * uint8_num];
        for (int i = 0; i < rows; ++i) {
            auto v = (uint8_t)distrib(rng);
            for (int j = 0; j < uint8_num; ++j) {
                ts[i * uint8_num + j] = v;
            }
        }
        auto ds = knowhere::GenDataSet(rows, dim, ts);
        ds->SetIsOwner(true);
        return ds;
    };
    const auto train_ds = GenTestDataSet(nb, dim);
    const auto query_ds = GenTestDataSet(nq, dim);

    SECTION("Test Search") {
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            std::make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP, flat_gen),
            std::make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT, ivfflat_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        if (name == knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP) {
            REQUIRE(res == knowhere::Status::success);
        } else {
            REQUIRE(res == knowhere::Status::invalid_metric_type);
            return;
        }
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();

        auto code_size = dim / 8;
        for (int64_t i = 0; i < nq; i++) {
            const uint8_t* query_vector = (const uint8_t*)query_ds->GetTensor() + i * code_size;
            // filter out -1 when the result num less than topk
            int64_t real_topk = 0;
            for (; real_topk < topk; real_topk++) {
                if (ids[i * topk + real_topk] < 0)
                    break;
            }
            std::vector<int64_t> ids_v(ids + i * topk, ids + i * topk + real_topk);
            auto ds = GenIdsDataSet(real_topk, ids_v);
            auto gv_res = idx.GetVectorByIds(ds);
            REQUIRE(gv_res.has_value());
            for (int64_t j = 0; j < real_topk; j++) {
                const uint8_t* res_vector = (const uint8_t*)gv_res.value()->GetTensor() + j * code_size;
                if (metric == knowhere::metric::SUPERSTRUCTURE) {
                    REQUIRE(faiss::cppcontrib::knowhere::is_subset(res_vector, query_vector, code_size));
                } else {
                    REQUIRE(faiss::cppcontrib::knowhere::is_subset(query_vector, res_vector, code_size));
                }
            }
        }
    }

#if 0
    SECTION("Test Range Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP, flat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT, ivfflat_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        if (name == knowhere::IndexEnum::INDEX_FAISS_BIN_IDMAP) {
            REQUIRE(res == knowhere::Status::success);
        } else {
            REQUIRE(res == knowhere::Status::faiss_inner_error);
            return;
        }
        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.error() == knowhere::Status::faiss_inner_error);
    }
#endif
}

TEST_CASE("Test Search Cancellation", "[search][cancellation]") {
    const int64_t nb = 10000, nq = 100;
    const int64_t dim = 128;
    const int64_t topk = 10;

    auto metric = knowhere::metric::L2;
    auto version = GenTestVersionList();

    auto hnsw_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::indexparam::HNSW_M] = 16;
        json[knowhere::indexparam::EFCONSTRUCTION] = 100;
        json[knowhere::indexparam::EF] = 64;
        return json;
    };

    auto ivfflat_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 8;
        return json;
    };

    auto scann_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 8;
        json[knowhere::indexparam::REORDER_K] = 200;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);

    using std::make_tuple;
    auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
        make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen),
        make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, ivfflat_gen),
        make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen),
    }));

    // Skip SCANN if CPU doesn't support it
    if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN && !faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        return;
    }

    SECTION("Test Search with cancellation from another thread") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto json = gen();
        CAPTURE(name, json.dump());
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        std::atomic<bool> search_started{false};
        std::atomic<bool> search_finished{false};

        // Start search in a separate thread
        std::thread search_thread([&]() {
            search_started = true;
            auto results = idx.Search(query_ds, json, nullptr, &op_context);
            search_finished = true;
            // Results may be either successful (if completed before cancellation)
            // or error (if cancelled) - both are acceptable outcomes
            (void)results;
        });

        // Wait for search to start
        while (!search_started) {
            std::this_thread::yield();
        }

        // Request cancellation
        cs.requestCancellation();

        // Wait for search thread to finish
        search_thread.join();

        // The search should have finished (either completed or cancelled)
        REQUIRE(search_finished);
    }

    SECTION("Test Search with pre-cancelled context should return error") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto json = gen();
        CAPTURE(name, json.dump());
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        // Request cancellation before search
        cs.requestCancellation();
        REQUIRE((op_context.cancellation_token.isCancellationRequested()));

        // Search should return error due to cancellation
        auto results = idx.Search(query_ds, json, nullptr, &op_context);
        REQUIRE(!results.has_value());
        // A cancellation the caller asked for is reported as such, never as an
        // engine failure. Cardinal still reports its own inner error until the
        // matching change lands there.
        REQUIRE((results.error() == knowhere::Status::cancelled ||
                 results.error() == knowhere::Status::cardinal_inner_error));
    }

    SECTION("Test Search without cancellation should succeed") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto json = gen();
        CAPTURE(name, json.dump());
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        // Search without OpContext should succeed
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());

        // Search with non-cancelled OpContext should also succeed
        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());
        auto results2 = idx.Search(query_ds, json, nullptr, &op_context);
        REQUIRE(results2.has_value());
    }
}

TEST_CASE("Test RangeSearch Cancellation", "[range_search][cancellation]") {
    const int64_t nb = 10000, nq = 100;
    const int64_t dim = 128;

    auto metric = knowhere::metric::L2;
    auto version = GenTestVersionList();

    auto hnsw_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = 10;
        json[knowhere::meta::RADIUS] = 200.0;
        json[knowhere::meta::RANGE_FILTER] = 0.0;
        json[knowhere::indexparam::HNSW_M] = 16;
        json[knowhere::indexparam::EFCONSTRUCTION] = 100;
        json[knowhere::indexparam::EF] = 64;
        return json;
    };

    auto ivfflat_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = 10;
        json[knowhere::meta::RADIUS] = 200.0;
        json[knowhere::meta::RANGE_FILTER] = 0.0;
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 8;
        return json;
    };

    auto scann_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = 10;
        json[knowhere::meta::RADIUS] = 200.0;
        json[knowhere::meta::RANGE_FILTER] = 0.0;
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 8;
        json[knowhere::indexparam::REORDER_K] = 200;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);

    using std::make_tuple;
    auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
        make_tuple(knowhere::IndexEnum::INDEX_HNSW, hnsw_gen),
        make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, ivfflat_gen),
        make_tuple(knowhere::IndexEnum::INDEX_FAISS_SCANN, scann_gen),
    }));

    // Skip SCANN if CPU doesn't support it
    if (name == knowhere::IndexEnum::INDEX_FAISS_SCANN && !faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        return;
    }

    SECTION("Test RangeSearch with cancellation from another thread") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto json = gen();
        CAPTURE(name, json.dump());
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        std::atomic<bool> search_started{false};
        std::atomic<bool> search_finished{false};

        // Start range search in a separate thread
        std::thread search_thread([&]() {
            search_started = true;
            auto results = idx.RangeSearch(query_ds, json, nullptr, &op_context);
            search_finished = true;
            // Results may be either successful (if completed before cancellation)
            // or error (if cancelled) - both are acceptable outcomes
            (void)results;
        });

        // Wait for search to start
        while (!search_started) {
            std::this_thread::yield();
        }

        // Request cancellation
        cs.requestCancellation();

        // Wait for search thread to finish
        search_thread.join();

        // The search should have finished (either completed or cancelled)
        REQUIRE(search_finished);
    }

    SECTION("Test RangeSearch with pre-cancelled context should return error") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto json = gen();
        CAPTURE(name, json.dump());
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        // Request cancellation before search
        cs.requestCancellation();
        REQUIRE((op_context.cancellation_token.isCancellationRequested()));

        // RangeSearch should return error due to cancellation
        auto results = idx.RangeSearch(query_ds, json, nullptr, &op_context);
        REQUIRE(!results.has_value());
        // A cancellation the caller asked for is reported as such, never as an
        // engine failure. Cardinal still reports its own inner error until the
        // matching change lands there.
        REQUIRE((results.error() == knowhere::Status::cancelled ||
                 results.error() == knowhere::Status::cardinal_inner_error));
    }

    SECTION("Test RangeSearch without cancellation should succeed") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto json = gen();
        CAPTURE(name, json.dump());
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        // RangeSearch without OpContext should succeed
        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.has_value());

        // RangeSearch with non-cancelled OpContext should also succeed
        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());
        auto results2 = idx.RangeSearch(query_ds, json, nullptr, &op_context);
        REQUIRE(results2.has_value());
    }
}

TEST_CASE("Test IVF_RABITQ multi-bit rbq_bits", "[ivf_rabitq]") {
    const int64_t nb = 1000, nq = 10;
    const int64_t dim = 128;
    const int64_t topk = 10;

    auto metric = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::COSINE);
    auto version = GenTestVersionList();

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = metric;
    json[knowhere::meta::TOPK] = topk;
    json[knowhere::indexparam::NLIST] = 16;
    json[knowhere::indexparam::NPROBE] = 8;

    const auto idx_type = knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ;

    SECTION("build/search/range/serialize with multi-bit codes") {
        auto rbq_bits = GENERATE(as<int>{}, 2, 3, 4);
        json[knowhere::indexparam::RABITQ_BITS] = rbq_bits;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        auto results_before = idx.value().Search(query_ds, json, nullptr);
        REQUIRE(results_before.has_value());

        knowhere::Json range_json = json;
        if (knowhere::IsMetricType(metric, knowhere::metric::L2)) {
            range_json[knowhere::meta::RADIUS] = 1000000.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 0.0f;
        } else {
            range_json[knowhere::meta::RADIUS] = 0.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 1.0f;
        }
        REQUIRE(idx.value().RangeSearch(query_ds, range_json, nullptr).has_value());

        knowhere::BinarySet bs;
        REQUIRE(idx.value().Serialize(bs) == knowhere::Status::success);
        REQUIRE(serialized_index_contains_fourcc(bs, idx.value().Type(), "Iwrr"));

        auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx2.has_value());
        REQUIRE(idx2.value().Deserialize(bs, json) == knowhere::Status::success);

        auto results_after = idx2.value().Search(query_ds, json, nullptr);
        REQUIRE(results_after.has_value());

        auto ids_before = results_before.value()->GetIds();
        auto ids_after = results_after.value()->GetIds();
        for (int i = 0; i < nq * topk; i++) {
            REQUIRE(ids_before[i] == ids_after[i]);
        }
    }

    SECTION("default build keeps 1-bit legacy IwrQ nested format") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        knowhere::BinarySet bs;
        REQUIRE(idx.value().Serialize(bs) == knowhere::Status::success);
        REQUIRE(serialized_index_contains_fourcc(bs, idx.value().Type(), "IwrQ"));
        REQUIRE_FALSE(serialized_index_contains_fourcc(bs, idx.value().Type(), "Iwrr"));
    }

    SECTION("1-bit range search accepts rbq_bits_query") {
        json[knowhere::indexparam::RABITQ_QUERY_BITS] = 4;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        knowhere::Json range_json = json;
        if (knowhere::IsMetricType(metric, knowhere::metric::L2)) {
            range_json[knowhere::meta::RADIUS] = 1000000.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 0.0f;
        } else {
            range_json[knowhere::meta::RADIUS] = 0.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 1.0f;
        }
        REQUIRE(idx.value().RangeSearch(query_ds, range_json, nullptr).has_value());
    }

    SECTION("invalid rbq_bits rejected at build") {
        auto rbq_bits = GENERATE(as<int>{}, 0, 10);
        json[knowhere::indexparam::RABITQ_BITS] = rbq_bits;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::out_of_range_in_json);
    }
}

TEST_CASE("Test IVF_RABITQ_FASTSCAN", "[ivf_rabitq_fastscan]") {
    const int64_t nb = 1000, nq = 10;
    const int64_t dim = 128;
    const int64_t topk = 10;

    auto metric = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::COSINE);
    auto version = GenTestVersionList();

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = metric;
    json[knowhere::meta::TOPK] = topk;
    json[knowhere::indexparam::NLIST] = 16;
    json[knowhere::indexparam::NPROBE] = 8;

    const auto idx_type = knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ_FASTSCAN;

    SECTION("build and search") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        auto results = idx.value().Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        for (int i = 0; i < nq; i++) {
            REQUIRE(ids[i * topk] >= 0);
            REQUIRE(ids[i * topk] < nb);
        }
    }

    SECTION("serialize/deserialize round-trip") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        auto results_before = idx.value().Search(query_ds, json, nullptr);
        REQUIRE(results_before.has_value());

        knowhere::BinarySet bs;
        REQUIRE(idx.value().Serialize(bs) == knowhere::Status::success);

        auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx2.has_value());
        REQUIRE(idx2.value().Deserialize(bs, json) == knowhere::Status::success);

        auto results_after = idx2.value().Search(query_ds, json, nullptr);
        REQUIRE(results_after.has_value());

        auto ids_before = results_before.value()->GetIds();
        auto ids_after = results_after.value()->GetIds();
        for (int i = 0; i < nq * topk; i++) {
            REQUIRE(ids_before[i] == ids_after[i]);
        }
    }

    SECTION("range search") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        knowhere::Json range_json = json;
        if (knowhere::IsMetricType(metric, knowhere::metric::L2)) {
            range_json[knowhere::meta::RADIUS] = 1000000.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 0.0f;
        } else {
            range_json[knowhere::meta::RADIUS] = 0.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 1.0f;
        }
        REQUIRE(idx.value().RangeSearch(query_ds, range_json, nullptr).has_value());
    }

    SECTION("refine flat build/search") {
        knowhere::Json refine_json = json;
        refine_json["refine"] = true;
        refine_json["refine_type"] = "FLAT";
        refine_json["refine_k"] = 2.0f;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, refine_json) == knowhere::Status::success);
        REQUIRE(idx.value().Search(query_ds, refine_json, nullptr).has_value());
    }

    SECTION("refine flat range search") {
        knowhere::Json refine_json = json;
        refine_json["refine"] = true;
        refine_json["refine_type"] = "FLAT";
        refine_json["refine_k"] = 2.0f;
        if (knowhere::IsMetricType(metric, knowhere::metric::L2)) {
            refine_json[knowhere::meta::RADIUS] = 1000000.0f;
            refine_json[knowhere::meta::RANGE_FILTER] = 0.0f;
        } else {
            refine_json[knowhere::meta::RADIUS] = 0.0f;
            refine_json[knowhere::meta::RANGE_FILTER] = 1.0f;
        }
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, refine_json) == knowhere::Status::success);
        REQUIRE(idx.value().RangeSearch(query_ds, refine_json, nullptr).has_value());
    }

    SECTION("refine flat serialize/deserialize") {
        knowhere::Json refine_json = json;
        refine_json["refine"] = true;
        refine_json["refine_type"] = "FLAT";
        refine_json["refine_k"] = 2.0f;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, refine_json) == knowhere::Status::success);

        // Search before serialization and verify that a round-trip preserves
        // the same top-k output for the same queries.
        auto results_before = idx.value().Search(query_ds, refine_json, nullptr);
        REQUIRE(results_before.has_value());

        knowhere::BinarySet bs;
        REQUIRE(idx.value().Serialize(bs) == knowhere::Status::success);

        auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx2.has_value());
        REQUIRE(idx2.value().Deserialize(bs, refine_json) == knowhere::Status::success);

        auto results_after = idx2.value().Search(query_ds, refine_json, nullptr);
        REQUIRE(results_after.has_value());

        auto ids_before = results_before.value()->GetIds();
        auto ids_after = results_after.value()->GetIds();
        for (int i = 0; i < nq * topk; i++) {
            REQUIRE(ids_before[i] == ids_after[i]);
        }
    }

    SECTION("rbq_bits_query > 0 rejected at search") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        knowhere::Json bad_json = json;
        bad_json[knowhere::indexparam::RABITQ_QUERY_BITS] = 4;
        REQUIRE_FALSE(idx.value().Search(query_ds, bad_json, nullptr).has_value());
    }

    SECTION("non-flat refine type rejected") {
        knowhere::Json bad_json = json;
        bad_json["refine"] = true;
        bad_json["refine_type"] = "SQ8";

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, bad_json) != knowhere::Status::success);
    }

    SECTION("iterator rejected") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);
        REQUIRE_FALSE(idx.value().AnnIterator(query_ds, json, nullptr).has_value());
    }

    SECTION("bitset filtering works") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        std::vector<uint8_t> bitset_data((nb + 7) / 8, 0);
        for (int i = 0; i < nb / 2; i++) {
            bitset_data[i >> 3] |= (1 << (i & 7));
        }
        knowhere::BitsetView bitset(bitset_data.data(), nb);
        auto results = idx.value().Search(query_ds, json, bitset);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        for (int i = 0; i < nq * topk; i++) {
            if (ids[i] >= 0) {
                REQUIRE_FALSE(bitset.test(ids[i]));
            }
        }
    }

    SECTION("bitset filtering works with refine") {
        knowhere::Json refine_json = json;
        refine_json["refine"] = true;
        refine_json["refine_type"] = "FLAT";
        refine_json["refine_k"] = 2.0f;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, refine_json) == knowhere::Status::success);

        std::vector<uint8_t> bitset_data((nb + 7) / 8, 0);
        for (int i = 0; i < nb / 2; i++) {
            bitset_data[i >> 3] |= (1 << (i & 7));
        }
        knowhere::BitsetView bitset(bitset_data.data(), nb);
        auto results = idx.value().Search(query_ds, refine_json, bitset);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        for (int i = 0; i < nq * topk; i++) {
            if (ids[i] >= 0) {
                REQUIRE_FALSE(bitset.test(ids[i]));
            }
        }
    }

    SECTION("range search with bitset filtering works") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);

        knowhere::Json range_json = json;
        if (knowhere::IsMetricType(metric, knowhere::metric::L2)) {
            range_json[knowhere::meta::RADIUS] = 1000000.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 0.0f;
        } else {
            range_json[knowhere::meta::RADIUS] = 0.0f;
            range_json[knowhere::meta::RANGE_FILTER] = 1.0f;
        }

        std::vector<uint8_t> bitset_data((nb + 7) / 8, 0);
        for (int i = 0; i < nb / 2; i++) {
            bitset_data[i >> 3] |= (1 << (i & 7));
        }
        knowhere::BitsetView bitset(bitset_data.data(), nb);
        auto results = idx.value().RangeSearch(query_ds, range_json, bitset);
        REQUIRE(results.has_value());
        auto lims = results.value()->GetLims();
        auto ids = results.value()->GetIds();
        for (int64_t q = 0; q < nq; q++) {
            for (size_t j = lims[q]; j < lims[q + 1]; j++) {
                if (ids[j] >= 0) {
                    REQUIRE_FALSE(bitset.test(ids[j]));
                }
            }
        }
    }

    SECTION("search without bitset works") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(idx_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().Build(train_ds, json) == knowhere::Status::success);
        REQUIRE(idx.value().Search(query_ds, json, nullptr).has_value());
    }
}

#ifndef _MSC_VER
TEST_CASE("Test Mmap IVF OnDiskInvertedLists Disables Background Prefetch", "[ivf][mmap]") {
    struct TempFileGuard {
        std::string path;
        ~TempFileGuard() {
            std::remove(path.c_str());
        }
    };
    const std::string base_path =
        "/tmp/knowhere_ivf_mmap_prefetch_test_" + std::to_string(static_cast<long>(::getpid()));

    SECTION("cppcontrib OnDiskInvertedLists disables prefetch and matches in-memory Search/RangeSearch") {
        const int64_t nb = 2000;
        const int64_t nq = 512;
        const int64_t dim = 36;
        const int64_t nlist = 32;
        const int64_t nprobe = 32;
        const int64_t topk = 5;
        const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();

        const std::string mmap_path = base_path + ".idx";
        TempFileGuard file_guard{mmap_path};

        auto train_ds = GenDataSet(nb, dim);
        auto query_ds = GenDataSet(nq, dim);

        knowhere::Json cfg;
        cfg[knowhere::meta::DIM] = dim;
        cfg[knowhere::meta::METRIC_TYPE] = knowhere::metric::COSINE;
        cfg[knowhere::indexparam::NLIST] = nlist;
        cfg[knowhere::indexparam::NPROBE] = nprobe;
        cfg[knowhere::meta::TOPK] = topk;

        knowhere::BinarySet bs;
        {
            auto build_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(
                knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version);
            REQUIRE(build_idx.has_value());
            REQUIRE(build_idx.value().Build(train_ds, cfg) == knowhere::Status::success);
            REQUIRE(build_idx.value().Serialize(bs) == knowhere::Status::success);

            auto binary = bs.GetByName(build_idx.value().Type());
            REQUIRE(binary != nullptr);
            std::ofstream out(mmap_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(binary->data.get()), static_cast<std::streamsize>(binary->size));
            out.close();
        }

        {
            std::unique_ptr<faiss::Index> raw_idx(
                faiss::cppcontrib::knowhere::read_index(mmap_path.c_str(), faiss::cppcontrib::knowhere::IO_FLAG_MMAP));
            REQUIRE(raw_idx != nullptr);
            auto* ivf = dynamic_cast<faiss::IndexIVF*>(raw_idx.get());
            REQUIRE(ivf != nullptr);
            auto* ondisk = dynamic_cast<faiss::cppcontrib::knowhere::OnDiskInvertedLists*>(ivf->invlists);
            REQUIRE(ondisk != nullptr);
            REQUIRE(ondisk->read_only);
            REQUIRE(ondisk->prefetch_nthread == 0);
            REQUIRE_FALSE(ondisk->has_ongoing_prefetch_threads());

            const faiss::idx_t list_no = 0;
            ondisk->prefetch_lists(&list_no, 1);
            REQUIRE_FALSE(ondisk->has_ongoing_prefetch_threads());
        }

        auto mem_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(
            knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version);
        auto mmap_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(
            knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version);
        REQUIRE(mem_idx.has_value());
        REQUIRE(mmap_idx.has_value());

        knowhere::Json mem_cfg = cfg;
        mem_cfg["enable_mmap"] = false;
        REQUIRE(mem_idx.value().Deserialize(bs, mem_cfg) == knowhere::Status::success);

        knowhere::Json mmap_cfg = cfg;
        mmap_cfg["enable_mmap"] = true;
        REQUIRE(mmap_idx.value().DeserializeFromFile(mmap_path, mmap_cfg) == knowhere::Status::success);

        auto expected_search = mem_idx.value().Search(query_ds, cfg, nullptr);
        REQUIRE(expected_search.has_value());

        constexpr int kConcurrentCallers = 3;
        std::vector<knowhere::DataSetPtr> actual_searches(kConcurrentCallers);
        std::atomic<bool> all_ok{true};
        std::vector<std::thread> threads;
        threads.reserve(kConcurrentCallers);
        for (int t = 0; t < kConcurrentCallers; ++t) {
            threads.emplace_back([&, t]() {
                auto res = mmap_idx.value().Search(query_ds, cfg, nullptr);
                if (!res.has_value()) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                actual_searches[t] = res.value();
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        REQUIRE(all_ok.load());

        const auto* exp_ids = expected_search.value()->GetIds();
        const auto* exp_dis = expected_search.value()->GetDistance();
        for (int t = 0; t < kConcurrentCallers; ++t) {
            const auto* act_ids = actual_searches[t]->GetIds();
            const auto* act_dis = actual_searches[t]->GetDistance();
            for (int64_t i = 0; i < nq * topk; ++i) {
                REQUIRE(act_ids[i] == exp_ids[i]);
                REQUIRE(act_dis[i] == Catch::Approx(exp_dis[i]).margin(1e-5f));
            }
        }

        knowhere::Json range_cfg = cfg;
        range_cfg[knowhere::meta::RADIUS] = 0.5f;
        range_cfg[knowhere::meta::RANGE_FILTER] = 1.01f;
        auto exp_range = mem_idx.value().RangeSearch(query_ds, range_cfg, nullptr);
        auto act_range = mmap_idx.value().RangeSearch(query_ds, range_cfg, nullptr);
        REQUIRE(exp_range.has_value());
        REQUIRE(act_range.has_value());
        const auto* exp_lims = exp_range.value()->GetLims();
        const auto* act_lims = act_range.value()->GetLims();
        const auto* exp_r_ids = exp_range.value()->GetIds();
        const auto* act_r_ids = act_range.value()->GetIds();
        const auto* exp_r_dis = exp_range.value()->GetDistance();
        const auto* act_r_dis = act_range.value()->GetDistance();
        for (int64_t q = 0; q < nq; ++q) {
            REQUIRE(act_lims[q] == exp_lims[q]);
            REQUIRE(act_lims[q + 1] == exp_lims[q + 1]);
            const size_t slice_len = exp_lims[q + 1] - exp_lims[q];
            std::vector<std::pair<int64_t, float>> exp_slice(slice_len);
            std::vector<std::pair<int64_t, float>> act_slice(slice_len);
            for (size_t j = 0; j < slice_len; ++j) {
                exp_slice[j] = {exp_r_ids[exp_lims[q] + j], exp_r_dis[exp_lims[q] + j]};
                act_slice[j] = {act_r_ids[act_lims[q] + j], act_r_dis[act_lims[q] + j]};
            }
            std::sort(exp_slice.begin(), exp_slice.end());
            std::sort(act_slice.begin(), act_slice.end());
            for (size_t j = 0; j < slice_len; ++j) {
                REQUIRE(act_slice[j].first == exp_slice[j].first);
                REQUIRE(act_slice[j].second == Catch::Approx(exp_slice[j].second).margin(1e-5f));
            }
        }
    }

    SECTION("cppcontrib ilod deserialization flags and prefetch thread draining") {
        const size_t nlist = 4;
        const size_t code_size = 16;
        const std::string ondisk_data_path = base_path + ".ondisk";
        TempFileGuard ondisk_guard{ondisk_data_path};

        faiss::VectorIOWriter writer;
        {
            faiss::cppcontrib::knowhere::OnDiskInvertedLists od_src(nlist, code_size, ondisk_data_path.c_str());
            const faiss::idx_t entry_id = 42;
            std::vector<uint8_t> code(code_size, 7);
            od_src.add_entries(0, 1, &entry_id, code.data());
            faiss::cppcontrib::knowhere::write_InvertedLists(&od_src, &writer);
        }

        // 1. "ilod" deserialized WITH IO_FLAG_READ_ONLY sets prefetch_nthread = 0
        {
            faiss::VectorIOReader reader_ro;
            reader_ro.data = writer.data;
            std::unique_ptr<faiss::InvertedLists> il_ro(faiss::cppcontrib::knowhere::read_InvertedLists(
                &reader_ro, faiss::cppcontrib::knowhere::IO_FLAG_READ_ONLY));
            auto* od_ro = dynamic_cast<faiss::cppcontrib::knowhere::OnDiskInvertedLists*>(il_ro.get());
            REQUIRE(od_ro != nullptr);
            REQUIRE(od_ro->read_only);
            REQUIRE(od_ro->prefetch_nthread == 0);
            const faiss::idx_t list_no = 0;
            od_ro->prefetch_lists(&list_no, 1);
            REQUIRE_FALSE(od_ro->has_ongoing_prefetch_threads());
        }

        // 2. "ilod" deserialized WITHOUT IO_FLAG_READ_ONLY retains prefetch_nthread = 32
        //    and drains spawned workers on n == 0 as well as dynamic prefetch_nthread = 0.
        {
            faiss::VectorIOReader reader_rw;
            reader_rw.data = writer.data;
            std::unique_ptr<faiss::InvertedLists> il_rw(faiss::cppcontrib::knowhere::read_InvertedLists(&reader_rw, 0));
            auto* od_rw = dynamic_cast<faiss::cppcontrib::knowhere::OnDiskInvertedLists*>(il_rw.get());
            REQUIRE(od_rw != nullptr);
            REQUIRE_FALSE(od_rw->read_only);
            REQUIRE(od_rw->prefetch_nthread == 32);
            REQUIRE_FALSE(od_rw->has_ongoing_prefetch_threads());

            const faiss::idx_t list_no = 0;
            od_rw->prefetch_lists(&list_no, 1);
            REQUIRE(od_rw->has_ongoing_prefetch_threads());

            // Calling prefetch_lists(..., 0) must drain and join active background workers.
            od_rw->prefetch_lists(nullptr, 0);
            REQUIRE_FALSE(od_rw->has_ongoing_prefetch_threads());

            // Dynamically setting prefetch_nthread = 0 after an active batch must also drain workers.
            od_rw->prefetch_lists(&list_no, 1);
            REQUIRE(od_rw->has_ongoing_prefetch_threads());
            od_rw->prefetch_nthread = 0;
            od_rw->prefetch_lists(&list_no, 1);
            REQUIRE_FALSE(od_rw->has_ongoing_prefetch_threads());

            // Subsequent calls take the lock-free fast exit without spawning threads.
            od_rw->prefetch_lists(&list_no, 1);
            REQUIRE_FALSE(od_rw->has_ongoing_prefetch_threads());
        }
    }
}
#endif
