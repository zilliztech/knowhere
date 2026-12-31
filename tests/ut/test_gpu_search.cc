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
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/index/index_factory.h"
#include "utils.h"

#ifdef KNOWHERE_WITH_CUVS

#include <cuvs/distance/distance.hpp>
#include <raft/core/detail/mdspan_numpy_serializer.hpp>

inline knowhere::DataSetPtr
GenNormalizedInt8DataSet(int rows, int dim, int seed = 42) {
    auto* tensor = new knowhere::int8[rows * dim];
    std::vector<float> row(dim);
    for (int i = 0; i < rows; ++i) {
        double norm = 0.0;
        for (int j = 0; j < dim; ++j) {
            row[j] = std::sin(float((i + seed + 1) * (j + 3))) + std::cos(float((i + seed + 5) * (j + 1)));
            norm += double(row[j]) * row[j];
        }
        norm = std::sqrt(norm);

        auto nonzero = false;
        for (int j = 0; j < dim; ++j) {
            auto scaled = norm == 0.0 ? 0 : int(std::llround(double(row[j]) / norm * 127.0));
            scaled = std::max(-127, std::min(127, scaled));
            tensor[i * dim + j] = knowhere::int8(scaled);
            nonzero = nonzero || scaled != 0;
        }
        if (!nonzero) {
            tensor[i * dim] = knowhere::int8(127);
        }
    }

    auto ds = knowhere::GenDataSet(rows, dim, tensor);
    ds->SetIsOwner(true);
    return ds;
}

template <typename T>
void
check_search(const int64_t nb, const int64_t nq, const int64_t dim, const int64_t seed, std::string name, int version,
             const knowhere::Json& conf, float min_recall = 0.9f) {
    auto train_ds = knowhere::ConvertToDataTypeIfNeeded<T>(GenDataSet(nb, dim, seed));
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<T>(GenDataSet(nq, dim, seed + 2));

    if (std::is_same_v<T, knowhere::fp16> &&
        (name == knowhere::IndexEnum::INDEX_GPU_IVFFLAT || name == knowhere::IndexEnum::INDEX_CUVS_IVFFLAT)) {
        // IVF-FLAT FP16 distances become too large, so we normalize the dataset
        // https://github.com/rapidsai/cuvs/issues/914
        knowhere::NormalizeDataset<T>(train_ds);
        knowhere::NormalizeDataset<T>(query_ds);
    }

    auto idx = knowhere::IndexFactory::Instance().Create<T>(name, version).value();

    // 1. Self-search
    auto res = idx.Build(train_ds, conf);
    REQUIRE(res == knowhere::Status::success);
    auto results = idx.Search(train_ds, conf, nullptr);
    REQUIRE(results.has_value());

    auto ids = results.value()->GetIds();
    for (int i = 1; i < nq; ++i) {
        CHECK(ids[i] == i);
    }

    // 2. Search a query dataset

    results = idx.Search(query_ds, conf, nullptr);
    REQUIRE(results.has_value());

    auto gt = knowhere::BruteForce::Search<T>(train_ds, query_ds, conf, nullptr);
    REQUIRE(gt.has_value());

    float recall = GetKNNRecall(*gt.value(), *results.value());
    REQUIRE(recall >= min_recall);
}

TEST_CASE("Test Cagra CPU Load Historical Formats", "[cagra][serialization]") {
    namespace serializer = raft::detail::numpy_serializer;
    const auto format_version = GENERATE(4, 5, 6);
    const auto binary_name = GENERATE("GPU_CUVS_CAGRA", "GPU_RAFT_CAGRA");
    const auto metric_dtype = GENERATE("uint16", "uint32", "int32");
    CAPTURE(format_version, binary_name, metric_dtype);
    constexpr uint32_t rows = 8, dim = 2, degree = rows - 1;
    std::vector<uint32_t> graph(rows * degree);
    std::vector<float> vectors(rows * dim, 0.0f);
    for (uint32_t i = 0; i < rows; ++i) {
        vectors[i * dim] = 2.0f * i;
        for (uint32_t j = 0; j < degree; ++j) {
            graph[i * degree + j] = (i + j + 1) % rows;
        }
    }

    // Encode the documented wire layouts independently of the current cuVS writer.
    // v4 uses a bool; v5 and v6 use a uint32 content map, and v6 adds a uint32 dataset kind after the version.
    // All contain a strided dataset.
    std::ostringstream stream;
    stream.write("<f4\0", 4);
    serializer::serialize_scalar(stream, format_version);
    if (format_version >= 6) {
        constexpr uint32_t device_padded_dataset = 1;
        serializer::serialize_scalar(stream, device_padded_dataset);
    }
    serializer::serialize_scalar(stream, rows);
    serializer::serialize_scalar(stream, dim);
    serializer::serialize_scalar(stream, degree);
    constexpr auto metric = cuvs::distance::DistanceType::L2Expanded;
    if (std::string(metric_dtype) == "uint16") {
        serializer::serialize_scalar(stream, static_cast<uint16_t>(metric));
    } else if (std::string(metric_dtype) == "uint32") {
        serializer::serialize_scalar(stream, static_cast<uint32_t>(metric));
    } else {
        serializer::serialize_scalar(stream, static_cast<int32_t>(metric));
    }
    serializer::serialize_host_mdspan(stream, raft::make_host_matrix_view(graph.data(), rows, degree));
    if (format_version == 4) {
        serializer::serialize_scalar(stream, true);
    } else {
        constexpr uint32_t content_dataset = uint32_t{1} << 0;
        serializer::serialize_scalar(stream, content_dataset);
    }
    constexpr uint32_t strided_dataset = 2;
    serializer::serialize_scalar(stream, strided_dataset);
    serializer::serialize_scalar(stream, CUDA_R_32F);
    serializer::serialize_scalar(stream, int64_t{rows});
    serializer::serialize_scalar(stream, dim);
    serializer::serialize_scalar(stream, dim);
    serializer::serialize_host_mdspan(stream, raft::make_host_matrix_view(vectors.data(), rows, dim));
    auto payload = stream.str();
    auto binary = std::shared_ptr<uint8_t[]>(new uint8_t[payload.size()]);
    std::copy(payload.begin(), payload.end(), binary.get());
    knowhere::BinarySet binaries;
    binaries.Append(binary_name, binary, payload.size());
    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_GPU_CAGRA,
                                             knowhere::Version::GetCurrentVersion().VersionNumber())
                     .value();
    knowhere::Json config = {{"metric_type", "L2"}, {"adapt_for_cpu", true}, {"k", 1}, {"ef", rows}};
    REQUIRE(index.Deserialize(binaries, config) == knowhere::Status::success);
    REQUIRE(index.Count() == rows);
    REQUIRE(index.Dim() == dim);
    // Nonzero distances also verify that the vector payload was read at the correct offset.
    for (uint32_t i = 0; i < rows; ++i) {
        vectors[i * dim] += 0.25f;
    }
    auto queries = knowhere::GenDataSet(rows, dim, vectors.data());
    queries->SetIsOwner(false);
    auto results = index.Search(queries, config, nullptr);
    REQUIRE(results.has_value());
    for (uint32_t i = 0; i < rows; ++i) {
        REQUIRE(results.value()->GetIds()[i] == i);
        REQUIRE(results.value()->GetDistance()[i] == Catch::Approx(0.0625f));
    }
}

TEST_CASE("Test Cagra CPU Load Rejects Unsupported Versions", "[cagra][serialization]") {
    const auto format_version = GENERATE(1, 2, 3, 7);
    CAPTURE(format_version);
    // Only the header is needed: unsupported versions must be rejected before reading index data.
    std::ostringstream stream;
    if (format_version >= 3) {
        stream.write("<f4\0", 4);
    }
    raft::detail::numpy_serializer::serialize_scalar(stream, format_version);
    auto payload = stream.str();
    auto binary = std::shared_ptr<uint8_t[]>(new uint8_t[payload.size()]);
    std::copy(payload.begin(), payload.end(), binary.get());
    const std::string name = knowhere::IndexEnum::INDEX_CUVS_CAGRA;
    knowhere::BinarySet binaries;
    binaries.Append(name, binary, payload.size());
    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::fp32>(name, knowhere::Version::GetCurrentVersion().VersionNumber())
                     .value();
    knowhere::Json config = {{"metric_type", "L2"}, {"adapt_for_cpu", true}};
    REQUIRE(index.Deserialize(binaries, config) == knowhere::Status::hnsw_inner_error);
}

TEST_CASE("Test All GPU Index", "[search]") {
    using Catch::Approx;

    int64_t nb = 10000, nq = 1000;
    int64_t dim = 128;
    int64_t seed = 42;

    auto version = GenTestVersionList();

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = knowhere::metric::L2;
        json[knowhere::meta::TOPK] = 1;
        json[knowhere::meta::RADIUS] = 10.0;
        json[knowhere::meta::RANGE_FILTER] = 0.0;
        return json;
    };

    auto bruteforce_gen = base_gen;

    auto ivfflat_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 20;
        json[knowhere::indexparam::NPROBE] = 18;
        return json;
    };

    auto ivfpq_gen = [ivfflat_gen]() {
        knowhere::Json json = ivfflat_gen();
        json[knowhere::indexparam::M] = 0;
        json[knowhere::indexparam::NBITS] = 8;
        return json;
    };

    auto cagra_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::INTERMEDIATE_GRAPH_DEGREE] = 64;
        json[knowhere::indexparam::GRAPH_DEGREE] = 32;
        json[knowhere::indexparam::ITOPK_SIZE] = 128;
        return json;
    };

    auto cagra_hnsw_gen = [](auto&& upstream_gen) {
        return [upstream_gen]() {
            knowhere::Json json = upstream_gen();
            json[knowhere::indexparam::ADAPT_FOR_CPU] = false;
            json[knowhere::indexparam::EF] = 128;
            return json;
        };
    };

    auto refined_gen = [](auto&& upstream_gen) {
        return [upstream_gen]() {
            knowhere::Json json = upstream_gen();
            json[knowhere::indexparam::REFINE_RATIO] = 1.5;
            json[knowhere::indexparam::CACHE_DATASET_ON_DEVICE] = true;
            return json;
        };
    };

    auto cosine_gen = [](auto&& upstream_gen) {
        return [upstream_gen]() {
            knowhere::Json json = upstream_gen();
            json[knowhere::meta::METRIC_TYPE] = knowhere::metric::COSINE;
            return json;
        };
    };
    auto hamming_gen = [](auto&& upstream_gen) {
        return [upstream_gen]() {
            knowhere::Json json = upstream_gen();
            json[knowhere::meta::METRIC_TYPE] = knowhere::metric::HAMMING;
            json[knowhere::indexparam::BUILD_ALGO] = "ITERATIVE";
            return json;
        };
    };

    SECTION("Test Gpu Index Search") {
        using std::make_tuple;
        auto [name, gen, min_recall] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>, float>({
            make_tuple(knowhere::IndexEnum::INDEX_GPU_BRUTEFORCE, bruteforce_gen, 0.999f),
            make_tuple(knowhere::IndexEnum::INDEX_GPU_IVFFLAT, ivfflat_gen, 0.95f),
            make_tuple(knowhere::IndexEnum::INDEX_GPU_IVFFLAT, refined_gen(ivfflat_gen), 0.95f),
            make_tuple(knowhere::IndexEnum::INDEX_GPU_IVFPQ, ivfpq_gen, 0.75f),
            make_tuple(knowhere::IndexEnum::INDEX_GPU_IVFPQ, refined_gen(ivfpq_gen), 0.75f),
            make_tuple(knowhere::IndexEnum::INDEX_GPU_CAGRA, cagra_gen, 0.9f),
            make_tuple(knowhere::IndexEnum::INDEX_GPU_CAGRA, cagra_hnsw_gen(cagra_gen), 0.9f),
        }));

        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json conf = knowhere::Json::parse(cfg_json);
        conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::L2;
        if (knowhere::IndexFactory::Instance().FeatureCheck(name, knowhere::feature::FLOAT32)) {
            check_search<knowhere::fp32>(nb, nq, dim, seed, name, version, conf, min_recall);
        }
        if (knowhere::IndexFactory::Instance().FeatureCheck(name, knowhere::feature::FP16)) {
            check_search<knowhere::fp16>(nb, nq, dim, seed, name, version, conf, min_recall);
        }
        if (knowhere::IndexFactory::Instance().FeatureCheck(name, knowhere::feature::INT8)) {
            check_search<knowhere::int8>(nb, nq, dim, seed, name, version, conf, min_recall);
        }
    }

    SECTION("Test Gpu Index Search With Bitset") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, bruteforce_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, ivfflat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, refined_gen(ivfflat_gen)),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, ivfpq_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, refined_gen(ivfpq_gen)),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
        std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
            GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
        const auto bitset_percentages = {0.4f, 0.98f};
        for (const float percentage : bitset_percentages) {
            for (const auto& gen_func : gen_bitset_funcs) {
                auto bitset_data = gen_func(nb, percentage * nb);
                knowhere::BitsetView bitset(bitset_data.data(), nb);
                auto results = idx.Search(query_ds, json, bitset);
                REQUIRE(results.has_value());
                auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, bitset);
                float recall = GetKNNRecall(*gt.value(), *results.value());
                if (percentage == 0.98f) {
                    REQUIRE(recall > 0.4f);
                } else {
                    REQUIRE(recall > 0.7f);
                }
            }
        }
    }

    SECTION("Test Gpu Index Search TopK") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, bruteforce_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, ivfflat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, refined_gen(ivfflat_gen)),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, ivfpq_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, refined_gen(ivfpq_gen)),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_hnsw_gen(cagra_gen)),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
        const auto topk_values = {// Tuple with [TopKValue, Threshold]
                                  make_tuple(5, 0.85f), make_tuple(25, 0.85f), make_tuple(100, 0.85f)};

        for (const auto& topKTuple : topk_values) {
            json[knowhere::meta::TOPK] = std::get<0>(topKTuple);
            auto results = idx.Search(query_ds, json, nullptr);
            REQUIRE(results.has_value());
            auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, nullptr);
            float recall = GetKNNRecall(*gt.value(), *results.value());
            REQUIRE(recall >= std::get<1>(topKTuple));
        }
    }

    SECTION("Test Gpu Index Serialize/Deserialize") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, bruteforce_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, ivfflat_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, refined_gen(ivfflat_gen)),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, ivfpq_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, refined_gen(ivfpq_gen)),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_gen),
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_hnsw_gen(cagra_gen)),
        }));

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        knowhere::BinarySet bs;
        idx.Serialize(bs);
        auto idx_ = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        idx_.Deserialize(bs);
        REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
        auto results = idx_.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        // Due to issues with the filtering of invalid values, index 0 is temporarily not being checked.
        for (int i = 1; i < nq; ++i) {
            CHECK(ids[i] == i);
        }
    }

    SECTION("Test Gpu Index Cagra Adapt For Cpu") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        const auto adapt_for_cpu = GENERATE(false, true);
        CAPTURE(adapt_for_cpu);
        json[knowhere::indexparam::ADAPT_FOR_CPU] = adapt_for_cpu;
        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        auto idx_ = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        json[knowhere::indexparam::ADAPT_FOR_CPU] = true;
        json[knowhere::indexparam::EF] = 128;
        REQUIRE(idx_.Deserialize(bs, json) == knowhere::Status::success);
        REQUIRE(idx_.Dim() == dim);
        REQUIRE(idx_.Count() == nb);
        REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
        auto results = idx_.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        // Due to issues with the filtering of invalid values, index 0 is temporarily not being checked.
        for (int i = 1; i < nq; ++i) {
            CHECK(ids[i] == i);
        }
    }

    SECTION("Test Gpu Index Cagra Adapt For Cpu Without Ef") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        auto idx_ = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        knowhere::Json deser_json = json;
        deser_json[knowhere::indexparam::ADAPT_FOR_CPU] = true;
        // Intentionally NOT setting ef — this is the bug scenario
        REQUIRE(idx_.Deserialize(bs, deser_json) == knowhere::Status::success);
        // Search without ef in params — should not crash
        auto results = idx_.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        // The default ef is small; approximate search need not recover every self-match.
        int correct = 0;
        for (int i = 1; i < nq; ++i) {
            REQUIRE(ids[i] >= 0);
            REQUIRE(ids[i] < nb);
            correct += ids[i] == i;
        }
        REQUIRE(correct >= (nq - 1) * 0.95);
    }

    SECTION("Test Gpu Index Search Simple Bitset") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, bruteforce_gen),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, refined_gen(ivfflat_gen)),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, ivfpq_gen),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, refined_gen(ivfpq_gen)),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_gen)}));
        auto rows = 64;
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        if (name == knowhere::IndexEnum::INDEX_CUVS_CAGRA) {
            json[knowhere::indexparam::INTERMEDIATE_GRAPH_DEGREE] = 32;
            json[knowhere::indexparam::GRAPH_DEGREE] = 32;
            json[knowhere::indexparam::ITOPK_SIZE] = 32;
        } else if (name == knowhere::IndexEnum::INDEX_CUVS_IVFPQ) {
            // The PQ codebook size (2^nbits) must not exceed the number of rows.
            json[knowhere::indexparam::NBITS] = 4;
        }
        auto train_ds = GenDataSet(rows, dim, seed);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
        std::vector<uint8_t> bitset_data(8);
        bitset_data[0] = 0b10100010;
        bitset_data[1] = 0b00100011;
        bitset_data[2] = 0b10100010;
        bitset_data[3] = 0b00100111;
        bitset_data[4] = 0b10100000;
        bitset_data[5] = 0b00000000;
        bitset_data[6] = 0b00000010;
        bitset_data[7] = 0b11100011;
        knowhere::BitsetView bitset(bitset_data.data(), rows);
        auto results = idx.Search(train_ds, json, bitset);
        REQUIRE(results.has_value());
        auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, train_ds, json, bitset);
        // Go through the results and check if the id is in the bitset
        for (int i = 0; i < rows; ++i) {
            auto id = results.value()->GetIds()[i];
            if (id == -1) {
                continue;
            }
            REQUIRE(!(bitset_data[id / 8] & (1 << (id % 8))));
        }
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.8f);
    }

    SECTION("Test Gpu Index Search Cosine Metric") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, cosine_gen(bruteforce_gen)),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, cosine_gen(ivfflat_gen)),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, cosine_gen(ivfpq_gen)),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_IVFPQ, cosine_gen(refined_gen(ivfpq_gen))),
             make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, cosine_gen(cagra_gen))}));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed + 1);
        REQUIRE(idx.Type() == name);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.HasRawData(json[knowhere::meta::METRIC_TYPE]) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, nullptr);
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall > 0.65f);
    }

    SECTION("Test Gpu Cagra Int8 Cosine Score Range") {
        constexpr auto rows = 512;
        constexpr auto query_rows = 64;
        constexpr auto test_dim = 64;
        constexpr auto topk = 10;

        knowhere::Json json;
        json[knowhere::meta::DIM] = test_dim;
        json[knowhere::meta::METRIC_TYPE] = knowhere::metric::COSINE;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::indexparam::INTERMEDIATE_GRAPH_DEGREE] = 64;
        json[knowhere::indexparam::GRAPH_DEGREE] = 32;
        json[knowhere::indexparam::ITOPK_SIZE] = 64;
        json[knowhere::indexparam::NUM_RANDOM_SAMPLINGS] = 4;

        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::int8>(knowhere::IndexEnum::INDEX_CUVS_CAGRA, version)
                       .value();
        auto train_ds = GenNormalizedInt8DataSet(rows, test_dim, seed);
        auto query_ds = GenNormalizedInt8DataSet(query_rows, test_dim, seed);

        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());

        auto ids = results.value()->GetIds();
        auto distances = results.value()->GetDistance();
        auto max_distance = -1.0f;
        for (auto i = 0; i < query_rows * topk; ++i) {
            if (ids[i] < 0) {
                continue;
            }
            max_distance = std::max(max_distance, distances[i]);
            CHECK(distances[i] >= -1.00001f);
            CHECK(distances[i] <= 1.00001f);
        }
        CHECK(max_distance > 0.5f);
    }

    SECTION("Test Gpu Index Search Hamming Metric") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>(
            {make_tuple(knowhere::IndexEnum::INDEX_CUVS_CAGRA, hamming_gen(cagra_gen))}));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        nb = 1500;  // Reduce dataset size to have less distance = 0 when testing query distance
        auto train_ds = GenBinDataSet(nb, dim, seed);
        auto query_ds = GenBinDataSet(nq, dim, seed + 1);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.Count() == nb);
        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto gt = knowhere::BruteForce::Search<knowhere::bin1>(train_ds, query_ds, json, nullptr);
        auto dist = results.value()->GetDistance();
        auto gt_dist = gt.value()->GetDistance();
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall > 0.8f);
        recall = GetKNNRelativeRecall(*gt.value(), *results.value(), true);
        REQUIRE(recall > 0.95f);
        for (int i = 1; i < nq; ++i) {
            // Check query distance
            CHECK(GetRelativeLoss(gt_dist[i], dist[i]) < 0.1f);
        }
    }
}

TEST_CASE("Test INT8 CAGRA rejects CPU adaptation before GPU allocation", "[cagra][cpu-adaptation]") {
    const auto name = GENERATE(knowhere::IndexEnum::INDEX_GPU_CAGRA, knowhere::IndexEnum::INDEX_CUVS_CAGRA);
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    CAPTURE(name);
    std::vector<knowhere::int8> vectors(32);
    auto dataset = knowhere::GenDataSet(1, 32, vectors.data());
    dataset->SetIsOwner(false);
    knowhere::Json config{{knowhere::meta::DIM, 32},
                          {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                          {knowhere::indexparam::ADAPT_FOR_CPU, true}};
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::int8>(name, version).value();
    REQUIRE(index.Train(dataset, config) == knowhere::Status::invalid_args);
    REQUIRE(index.Build(dataset, config) == knowhere::Status::invalid_args);
    // Reject the load option before reading the artifact or allocating GPU memory.
    REQUIRE(index.Deserialize(knowhere::BinarySet{}, config) == knowhere::Status::invalid_args);
}

TEST_CASE("Test INT8 CAGRA rejects CPU build and load", "[gpu][cagra]") {
    const auto name = GENERATE(knowhere::IndexEnum::INDEX_GPU_CAGRA, knowhere::IndexEnum::INDEX_CUVS_CAGRA);
    const auto explicit_false = GENERATE(false, true);
    CAPTURE(name, explicit_false);
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    constexpr int64_t rows = 512;
    constexpr int64_t dim = 32;
    std::mt19937 generator(42);
    std::uniform_int_distribution<int> distribution(-16, 16);
    std::vector<knowhere::int8> vectors(rows * dim);
    for (auto& value : vectors) {
        value = static_cast<knowhere::int8>(distribution(generator));
    }
    auto dataset = knowhere::GenDataSet(rows, dim, vectors.data());
    dataset->SetIsOwner(false);
    knowhere::Json config{{knowhere::meta::DIM, dim},
                          {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                          {knowhere::meta::TOPK, 1},
                          {knowhere::indexparam::INTERMEDIATE_GRAPH_DEGREE, 64},
                          {knowhere::indexparam::GRAPH_DEGREE, 32},
                          {knowhere::indexparam::CACHE_DATASET_ON_DEVICE, true}};
    if (explicit_false) {
        config[knowhere::indexparam::ADAPT_FOR_CPU] = false;
    }
    auto cpu_config = config;
    cpu_config[knowhere::indexparam::ADAPT_FOR_CPU] = true;
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::int8>(name, version).value();
    REQUIRE(index.Train(dataset, cpu_config) == knowhere::Status::invalid_args);
    REQUIRE(index.Build(dataset, cpu_config) == knowhere::Status::invalid_args);
    REQUIRE(index.Build(dataset, config) == knowhere::Status::success);
    knowhere::BinarySet binary;
    REQUIRE(index.Serialize(binary) == knowhere::Status::success);

    auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::int8>(name, version).value();
    REQUIRE(loaded.Deserialize(binary, cpu_config) == knowhere::Status::invalid_args);
    REQUIRE(loaded.Deserialize(binary, config) == knowhere::Status::success);
    REQUIRE(loaded.Count() == rows);
    auto query = knowhere::GenDataSet(1, dim, vectors.data());
    query->SetIsOwner(false);
    auto result = loaded.Search(query, config, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 0);
    REQUIRE(result.value()->GetDistance()[0] == 0.0f);
}

TEST_CASE("Test GPU cuVS indexes pad filtered results", "[search][gpu][cuvs]") {
    constexpr int64_t rows = 512;
    constexpr int64_t queries = 2;
    constexpr int64_t dim = 16;
    constexpr int64_t topk = 10;
    constexpr int64_t seed = 42;

    const auto version = GenTestVersionList();

    auto base_config = [=](const std::string& metric) {
        knowhere::Json config{
            {knowhere::meta::DIM, dim},
            {knowhere::meta::METRIC_TYPE, metric},
            {knowhere::meta::TOPK, topk},
        };
        return config;
    };

    auto ivf_flat_config = [&base_config](const std::string& metric) {
        auto config = base_config(metric);
        config[knowhere::indexparam::NLIST] = 16;
        config[knowhere::indexparam::NPROBE] = 16;
        return config;
    };

    auto ivf_pq_config = [&ivf_flat_config](const std::string& metric) {
        auto config = ivf_flat_config(metric);
        config[knowhere::indexparam::M] = 4;
        config[knowhere::indexparam::NBITS] = 8;
        return config;
    };

    auto cagra_config = [&base_config](const std::string& metric) {
        auto config = base_config(metric);
        config[knowhere::indexparam::INTERMEDIATE_GRAPH_DEGREE] = 32;
        config[knowhere::indexparam::GRAPH_DEGREE] = 32;
        config[knowhere::indexparam::ITOPK_SIZE] = 32;
        return config;
    };

    const std::vector<std::pair<std::string, knowhere::Json>> index_cases = {
        {knowhere::IndexEnum::INDEX_GPU_BRUTEFORCE, base_config(knowhere::metric::L2)},
        {knowhere::IndexEnum::INDEX_GPU_BRUTEFORCE, base_config(knowhere::metric::IP)},
        {knowhere::IndexEnum::INDEX_GPU_BRUTEFORCE, base_config(knowhere::metric::COSINE)},
        {knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, base_config(knowhere::metric::L2)},
        {knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, base_config(knowhere::metric::IP)},
        {knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, base_config(knowhere::metric::COSINE)},
        {knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, ivf_flat_config(knowhere::metric::L2)},
        {knowhere::IndexEnum::INDEX_CUVS_IVFPQ, ivf_pq_config(knowhere::metric::L2)},
        {knowhere::IndexEnum::INDEX_CUVS_CAGRA, cagra_config(knowhere::metric::L2)},
    };

    for (const auto& [name, config] : index_cases) {
        CAPTURE(name, config.dump());
        auto train_ds = GenDataSet(rows, dim, seed);
        auto query_ds = GenDataSet(queries, dim, seed + 1);
        auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        REQUIRE(index.Build(train_ds, config) == knowhere::Status::success);

        for (const int64_t live_count : {topk, int64_t{5}, int64_t{0}}) {
            CAPTURE(live_count);
            std::vector<uint8_t> bitset_data((rows + 7) / 8, 0xFF);
            for (int64_t id = 0; id < live_count; ++id) {
                bitset_data[id / 8] &= static_cast<uint8_t>(~(uint8_t{1} << (id % 8)));
            }
            knowhere::BitsetView bitset(bitset_data.data(), rows);

            for (int repeat = 0; repeat < 3; ++repeat) {
                CAPTURE(repeat);
                auto result = index.Search(query_ds, config, bitset);
                REQUIRE(result.has_value());
                const auto* ids = result.value()->GetIds();
                const auto* distances = result.value()->GetDistance();

                for (int64_t query = 0; query < queries; ++query) {
                    std::vector<bool> seen(rows, false);
                    int64_t returned_count = 0;
                    for (int64_t slot = 0; slot < topk; ++slot) {
                        const auto offset = query * topk + slot;
                        const auto id = ids[offset];
                        if (id == -1) {
                            CHECK(distances[offset] >= std::numeric_limits<float>::max() / 2);
                            continue;
                        }
                        REQUIRE(id >= 0);
                        REQUIRE(id < rows);
                        REQUIRE_FALSE(bitset.test(id));
                        REQUIRE_FALSE(seen[id]);
                        seen[id] = true;
                        ++returned_count;
                    }
                    REQUIRE(returned_count <= live_count);
                    if (name == knowhere::IndexEnum::INDEX_GPU_BRUTEFORCE ||
                        name == knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE) {
                        REQUIRE(returned_count == live_count);
                    }
                }
            }
        }
    }
}

TEST_CASE("cuVS preserves negative similarities", "[search][gpu][cuvs]") {
    for (const std::string metric : {knowhere::metric::IP, knowhere::metric::COSINE}) {
        CAPTURE(metric);
        float data[] = {-1, 0, -0.5f, 0.5f};
        float query[] = {1, 0};
        knowhere::Json config{
            {knowhere::meta::DIM, 2}, {knowhere::meta::METRIC_TYPE, metric}, {knowhere::meta::TOPK, 2}};
        auto index = knowhere::IndexFactory::Instance()
                         .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE, GenTestVersionList())
                         .value();
        REQUIRE(index.Build(knowhere::GenDataSet(2, 2, data), config) == knowhere::Status::success);
        auto result = index.Search(knowhere::GenDataSet(1, 2, query), config, nullptr);
        REQUIRE(result.has_value());
        const auto* ids = result.value()->GetIds();
        const auto* scores = result.value()->GetDistance();
        REQUIRE(ids[0] == 1);
        REQUIRE(ids[1] == 0);
        CHECK(scores[0] == Catch::Approx(metric == knowhere::metric::IP ? -0.5f : -0.70710678f));
        CHECK(scores[1] == Catch::Approx(-1.0f));
    }
}

TEST_CASE("cuVS IVF orders each query with its IDs", "[search][gpu][cuvs]") {
    constexpr int64_t rows = 1024;
    constexpr int64_t dim = 16;
    constexpr int64_t k = 257;
    const auto name = GENERATE(knowhere::IndexEnum::INDEX_CUVS_IVFFLAT, knowhere::IndexEnum::INDEX_CUVS_IVFPQ);
    const std::string metric = GENERATE(knowhere::metric::IP, knowhere::metric::COSINE, knowhere::metric::L2);
    CAPTURE(name, metric);
    knowhere::Json config{{knowhere::meta::DIM, dim},
                          {knowhere::meta::METRIC_TYPE, metric},
                          {knowhere::meta::TOPK, k},
                          {knowhere::indexparam::NLIST, 8},
                          {knowhere::indexparam::NPROBE, 8}};
    if (name == knowhere::IndexEnum::INDEX_CUVS_IVFPQ) {
        config[knowhere::indexparam::M] = 4;
        config[knowhere::indexparam::NBITS] = 8;
    }
    // Small integer coordinates keep the exact IP reference independent of rounding.
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> values(-10, 10);
    std::vector<float> data((rows + 2) * dim);
    std::generate(data.begin(), data.end(), [&] { return static_cast<float>(values(rng)); });
    auto train = knowhere::GenDataSet(rows, dim, data.data());
    auto queries = knowhere::GenDataSet(2, dim, data.data() + rows * dim);
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, GenTestVersionList()).value();
    REQUIRE(index.Build(train, config) == knowhere::Status::success);
    auto result = index.Search(queries, config, nullptr);
    REQUIRE(result.has_value());
    for (int64_t row = 0; row < 2; ++row) {
        const auto* ids = result.value()->GetIds() + row * k;
        const auto* scores = result.value()->GetDistance() + row * k;
        std::vector<bool> seen(rows, false);
        for (int i = 0; i < k; ++i) {
            REQUIRE(ids[i] >= 0);
            REQUIRE(ids[i] < rows);
            REQUIRE_FALSE(seen[ids[i]]);
            seen[ids[i]] = true;
            if (i > 0) {
                CHECK((metric == knowhere::metric::L2 ? scores[i - 1] <= scores[i] : scores[i - 1] >= scores[i]));
            }
            if (name == knowhere::IndexEnum::INDEX_CUVS_IVFFLAT && metric == knowhere::metric::IP) {
                const auto* x = static_cast<const float*>(train->GetTensor()) + ids[i] * dim;
                const auto* q = static_cast<const float*>(queries->GetTensor()) + row * dim;
                CHECK(scores[i] == Catch::Approx(std::inner_product(x, x + dim, q, 0.f)).margin(1e-4));
            }
        }
    }
}
#endif
