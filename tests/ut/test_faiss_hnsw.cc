// Copyright (C) 2019-2024 Zilliz. All rights reserved.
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
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/cppcontrib/knowhere/IndexCosine.h"
#include "faiss/cppcontrib/knowhere/IndexHNSW.h"
#include "faiss/cppcontrib/knowhere/IndexHNSWBinary.h"
#include "faiss/cppcontrib/knowhere/IndexSQ4Uniform.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#include "index/hnsw/faiss_hnsw_config.h"
#include "io/memory_io.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"
#include "utils.h"

namespace {

knowhere::DataSetPtr
GenDataSet(int rows, int dim, const uint64_t seed = 42) {
    std::mt19937 rng(seed);
    // use int type to cover test cases for fb16, bf16, int8
    std::uniform_int_distribution<> distrib(-100.0, 100.0);
    float* ts = new float[rows * dim];
    for (int i = 0; i < rows * dim; ++i) {
        ts[i] = (float)distrib(rng);
    }
    auto ds = knowhere::GenDataSet(rows, dim, ts);
    ds->SetIsOwner(true);
    return ds;
}

uint64_t
get_params_hash(const std::vector<int32_t>& params) {
    std::hash<int32_t> h;
    std::hash<uint64_t> h64;

    uint64_t result = 0;

    for (const auto value : params) {
        result = h64((result ^ h(value)) + 17);
    }

    return result;
}

template <typename T>
void
match_datasets(const knowhere::DataSetPtr& baseline, const knowhere::DataSetPtr& candidate, const int64_t* const ids) {
    REQUIRE(baseline != nullptr);
    REQUIRE(candidate != nullptr);
    REQUIRE(baseline->GetDim() == candidate->GetDim());
    REQUIRE(baseline->GetRows() == candidate->GetRows());

    const int64_t dim = baseline->GetDim();
    const int64_t rows = candidate->GetRows();

    const T* const baseline_data = reinterpret_cast<const T*>(baseline->GetTensor());
    const T* const candidate_data = reinterpret_cast<const T*>(candidate->GetTensor());

    for (int64_t i = 0; i < rows; i++) {
        const int64_t id = ids[i];
        for (int64_t j = 0; j < dim; j++) {
            REQUIRE(baseline_data[id * dim + j] == candidate_data[i * dim + j]);
        }
    }
}

struct FileIOWriter {
    std::fstream fs;
    std::string name;

    explicit FileIOWriter(const std::string& fname) {
        name = fname;
        fs = std::fstream(name, std::ios::out | std::ios::binary);
    }

    ~FileIOWriter() {
        fs.close();
    }

    size_t
    operator()(void* ptr, size_t size) {
        fs.write(reinterpret_cast<char*>(ptr), size);
        return size;
    }
};

struct FileIOReader {
    std::fstream fs;
    std::string name;

    explicit FileIOReader(const std::string& fname) {
        name = fname;
        fs = std::fstream(name, std::ios::in | std::ios::binary);
    }

    ~FileIOReader() {
        fs.close();
    }

    size_t
    operator()(void* ptr, size_t size) {
        fs.read(reinterpret_cast<char*>(ptr), size);
        return size;
    }

    size_t
    size() {
        fs.seekg(0, fs.end);
        size_t len = fs.tellg();
        fs.seekg(0, fs.beg);
        return len;
    }
};

void
write_index(knowhere::Index<knowhere::IndexNode>& index, const std::string& filename, const knowhere::Json& conf) {
    FileIOWriter writer(filename);

    knowhere::BinarySet binary_set;
    index.Serialize(binary_set);

    const auto& m = binary_set.binary_map_;
    for (auto it = m.begin(); it != m.end(); ++it) {
        const std::string& name = it->first;
        size_t name_size = name.length();
        const knowhere::BinaryPtr data = it->second;
        size_t data_size = data->size;

        writer(&name_size, sizeof(name_size));
        writer(&data_size, sizeof(data_size));
        writer((void*)name.c_str(), name_size);
        writer(data->data.get(), data_size);
    }
}

void
read_index(knowhere::Index<knowhere::IndexNode>& index, const std::string& filename, const knowhere::Json& conf) {
    FileIOReader reader(filename);
    int64_t file_size = reader.size();
    if (file_size < 0) {
        throw std::exception();
    }

    knowhere::BinarySet binary_set;
    int64_t offset = 0;
    while (offset < file_size) {
        size_t name_size, data_size;
        reader(&name_size, sizeof(size_t));
        offset += sizeof(size_t);
        reader(&data_size, sizeof(size_t));
        offset += sizeof(size_t);

        std::string name;
        name.resize(name_size);
        reader(name.data(), name_size);
        offset += name_size;
        auto data = new uint8_t[data_size];
        reader(data, data_size);
        offset += data_size;

        std::shared_ptr<uint8_t[]> data_ptr(data);
        binary_set.Append(name, data_ptr, data_size);
    }

    auto status = index.Deserialize(binary_set, conf);
    if (status != knowhere::Status::success) {
        throw std::runtime_error("failed to deserialize test index");
    }
}

template <typename T>
knowhere::Index<knowhere::IndexNode>
create_index(const std::string& index_type, const std::string& index_file_name,
             const knowhere::DataSetPtr& default_ds_ptr, const knowhere::Json& conf, const bool mv_only_enable,
             const std::optional<std::string>& additional_name = std::nullopt) {
    std::string additional_name_s = additional_name.value_or("");

    printf("Creating %sindex \"%s\"\n", additional_name_s.c_str(), index_type.c_str());

    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto index = knowhere::IndexFactory::Instance().Create<T>(index_type, version);

    try {
        printf("Reading %sindex file: %s\n", additional_name_s.c_str(), index_file_name.c_str());

        read_index(index.value(), index_file_name, conf);
    } catch (...) {
        printf("Building %sindex all on %ld vectors\n", additional_name_s.c_str(), default_ds_ptr->GetRows());

        auto base = knowhere::ConvertToDataTypeIfNeeded<T>(default_ds_ptr);

        if (mv_only_enable) {
            base->Set(knowhere::meta::SCALAR_INFO,
                      default_ds_ptr->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(
                          knowhere::meta::SCALAR_INFO));
        }

        StopWatch sw;
        index.value().Build(base, conf);
        double elapsed = sw.elapsed();
        printf("Building %sindex took %f msec\n", additional_name_s.c_str(), elapsed);

        printf("Writing %sindex file: %s\n", additional_name_s.c_str(), index_file_name.c_str());

        write_index(index.value(), index_file_name, conf);
    }

    return index.value();
}

template <typename T>
std::string
get_index_name(const std::string& ann_test_name, const std::string& index_type, const std::vector<int32_t>& params) {
    std::string params_str = "";
    for (size_t i = 0; i < params.size(); i++) {
        params_str += "_" + std::to_string(params[i]);
    }
    if constexpr (std::is_same_v<T, knowhere::fp32>) {
        return ann_test_name + "_" + index_type + params_str + "_fp32" + ".index";
    } else if constexpr (std::is_same_v<T, knowhere::fp16>) {
        return ann_test_name + "_" + index_type + params_str + "_fp16" + ".index";
    } else if constexpr (std::is_same_v<T, knowhere::bf16>) {
        return ann_test_name + "_" + index_type + params_str + "_bf16" + ".index";
    } else if constexpr (std::is_same_v<T, knowhere::int8>) {
        return ann_test_name + "_" + index_type + params_str + "_int8" + ".index";
    } else {
        return ann_test_name + "_" + index_type + params_str + ".index";
    }
}

//
const std::string ann_test_name_ = "faiss_hnsw";

bool
index_support_int8(const knowhere::Json& conf) {
    const std::string index_type = conf[knowhere::meta::INDEX_TYPE].get<std::string>();
    return knowhere::IndexFactory::Instance().FeatureCheck(index_type, knowhere::feature::INT8);
}

//
template <typename T>
std::string
test_hnsw(const knowhere::DataSetPtr& default_ds_ptr, const knowhere::DataSetPtr& query_ds_ptr,
          const knowhere::DataSetPtr& golden_result, const std::vector<int32_t>& index_params,
          const knowhere::Json& conf, const bool mv_only_enable, const knowhere::BitsetView bitset_view,
          float expected_recall = 0.8) {
    const std::string index_type = conf[knowhere::meta::INDEX_TYPE].get<std::string>();

    // load indices
    std::string index_file_name = get_index_name<T>(ann_test_name_, index_type, index_params);

    // training data
    auto default_t_ds_ptr = knowhere::ConvertToDataTypeIfNeeded<T>(default_ds_ptr);

    // our index
    // first, we create an index and save it
    auto index = create_index<T>(index_type, index_file_name, default_ds_ptr, conf, mv_only_enable);

    // then, we force it to be loaded in order to test load & save
    auto index_loaded = create_index<T>(index_type, index_file_name, default_ds_ptr, conf, mv_only_enable);

    // query
    auto query_t_ds_ptr = knowhere::ConvertToDataTypeIfNeeded<T>(query_ds_ptr);

    StopWatch sw_search;
    auto result = index.Search(query_t_ds_ptr, conf, bitset_view);
    double search_elapsed = sw_search.elapsed();

    auto result_loaded = index_loaded.Search(query_t_ds_ptr, conf, bitset_view);

    // calc recall
    auto recall = GetKNNRecall(*golden_result, *result.value());
    auto recall_loaded = GetKNNRecall(*golden_result, *result_loaded.value());

    printf("Recall is %f, %f. Search took %f ms\n", recall, recall_loaded, search_elapsed);

    REQUIRE(recall >= expected_recall);
    REQUIRE(recall_loaded >= expected_recall);
    REQUIRE(recall == recall_loaded);

    // test HasRawData()
    auto metric_type = conf[knowhere::meta::METRIC_TYPE];
    REQUIRE(index_loaded.HasRawData(metric_type) ==
            knowhere::IndexStaticFaced<T>::HasRawData(index_type,
                                                      knowhere::Version::GetCurrentVersion().VersionNumber(), conf));

    // test GetVectorByIds()
    if (index_loaded.HasRawData(metric_type)) {
        const auto rows = default_t_ds_ptr->GetRows();

        int64_t* ids = new int64_t[rows];
        printf("match_datasets ids: ");
        for (int64_t i = 0; i < rows; i++) {
            ids[i] = i;
        }

        auto ids_ds = knowhere::GenIdsDataSet(rows, ids);
        ids_ds->SetIsOwner(true);

        auto vectors = index_loaded.GetVectorByIds(ids_ds);
        REQUIRE(vectors.has_value());

        match_datasets<T>(default_t_ds_ptr, vectors.value(), ids);
    }
    return index_file_name;
}

//
template <typename T>
std::string
test_hnsw_range(const knowhere::DataSetPtr& default_ds_ptr, const knowhere::DataSetPtr& query_ds_ptr,
                const knowhere::DataSetPtr& golden_result, const std::vector<int32_t>& index_params,
                const knowhere::Json& conf, const bool mv_only_enable, const knowhere::BitsetView bitset_view,
                float expected_recall = 0.8) {
    const std::string index_type = conf[knowhere::meta::INDEX_TYPE].get<std::string>();

    // load indices
    std::string index_file_name = get_index_name<T>(ann_test_name_, index_type, index_params);

    // training data
    auto default_t_ds_ptr = knowhere::ConvertToDataTypeIfNeeded<T>(default_ds_ptr);

    // our index
    // first, we create an index and save it
    auto index = create_index<T>(index_type, index_file_name, default_ds_ptr, conf, mv_only_enable);

    // then, we force it to be loaded in order to test load & save
    auto index_loaded = create_index<T>(index_type, index_file_name, default_ds_ptr, conf, mv_only_enable);

    // query
    auto query_t_ds_ptr = knowhere::ConvertToDataTypeIfNeeded<T>(query_ds_ptr);

    // perform the search
    StopWatch sw_range_search;
    auto result = index.RangeSearch(query_t_ds_ptr, conf, bitset_view);
    double range_search_elapsed = sw_range_search.elapsed();

    auto result_loaded = index_loaded.RangeSearch(query_t_ds_ptr, conf, bitset_view);

    // compute the recall
    float recall = GetRangeSearchRecall(*golden_result, *result.value());
    float recall_loaded = GetRangeSearchRecall(*golden_result, *result_loaded.value());

    printf("Recall is %f, %f. Filtered %zd of %zd (on average), bitset rate %.2f. Search took %f ms\n", recall,
           recall_loaded, result.value()->GetLims()[query_ds_ptr->GetRows()] / query_ds_ptr->GetRows(),
           default_t_ds_ptr->GetRows(), bitset_view.filter_ratio(), range_search_elapsed);

    REQUIRE(recall >= expected_recall);
    REQUIRE(recall_loaded >= expected_recall);
    REQUIRE(recall == recall_loaded);

    // test HasRawData()
    auto metric_type = conf[knowhere::meta::METRIC_TYPE];
    REQUIRE(index_loaded.HasRawData(metric_type) ==
            knowhere::IndexStaticFaced<T>::HasRawData(index_type,
                                                      knowhere::Version::GetCurrentVersion().VersionNumber(), conf));

    // test GetVectorByIds()
    if (index_loaded.HasRawData(metric_type)) {
        const auto rows = default_t_ds_ptr->GetRows();

        int64_t* ids = new int64_t[rows];
        for (int64_t i = 0; i < rows; i++) {
            ids[i] = i;
        }

        auto ids_ds = knowhere::GenIdsDataSet(rows, ids);
        ids_ds->SetIsOwner(true);

        auto vectors = index_loaded.GetVectorByIds(ids_ds);
        REQUIRE(vectors.has_value());

        match_datasets<T>(default_t_ds_ptr, vectors.value(), ids);
    }
    return index_file_name;
}

}  // namespace

TEST_CASE("Search for FAISS HNSW Indices", "Benchmark and validation") {
    // various constants and restrictions

    // metrics to test
    const std::vector<std::string> DISTANCE_TYPES = {"L2", "IP", "COSINE"};

    // // for benchmarking
    // const std::vector<int32_t> DIMS = {13, 16, 27};
    // const std::vector<int32_t> NBS = {16384, 9632 + 16384};
    // const int32_t NQ = 256;
    // const int32_t TOPK = 64;

    // for unit tests
    const std::vector<int32_t> DIMS = {4};
    const std::vector<int32_t> NBS = {256};
    const int32_t NQ = 16;
    const int32_t TOPK = 16;

    const std::vector<bool> MV_ONLYs = {false, true};

    const std::vector<std::string> SQ_TYPES = {"SQ4U", "SQ6", "SQ8", "BF16", "FP16"};

    // random bitset rates
    // 0.0 means unfiltered, 1.0 means all filtered out
    const std::vector<float> BITSET_RATES = {0.0f, 0.1f, 0.5f, 0.95f, 1.0f};

    // todo: enable 10 and 12 bits when the PQ training code is provided
    // const std::vector<int32_t> NBITS = {8, 10, 12};
    const std::vector<int32_t> NBITS = {8};

    // accepted refines for a given SQ type for a FP32 data type
    std::unordered_map<std::string, std::vector<std::string>> SQ_ALLOWED_REFINES_FP32 = {
        {"SQ4U", {"SQ6", "SQ8", "BF16", "FP16", "FLAT"}},
        {"SQ6", {"SQ8", "BF16", "FP16", "FLAT"}},
        {"SQ8", {"BF16", "FP16", "FLAT"}},
        {"BF16", {"FLAT"}},
        {"FP16", {"FLAT"}}};

    // accepted refines for a given SQ type for a FP16 data type
    std::unordered_map<std::string, std::vector<std::string>> SQ_ALLOWED_REFINES_FP16 = {
        {"SQ4U", {"SQ8", "FP16"}}, {"SQ6", {"SQ8", "FP16"}}, {"SQ8", {"FP16"}}, {"BF16", {}}, {"FP16", {}}};

    // accepted refines for a given SQ type for a BF16 data type
    std::unordered_map<std::string, std::vector<std::string>> SQ_ALLOWED_REFINES_BF16 = {
        {"SQ4U", {"SQ8", "BF16"}}, {"SQ6", {"SQ8", "BF16"}}, {"SQ8", {"BF16"}}, {"BF16", {}}, {"FP16", {}}};

    // accepted refines for PQ for FP32 data type
    std::vector<std::string> PQ_ALLOWED_REFINES_FP32 = {{"SQ6", "SQ8", "BF16", "FP16", "FLAT"}};

    // accepted refines for PQ for FP16 data type
    std::vector<std::string> PQ_ALLOWED_REFINES_FP16 = {{"SQ6", "SQ8", "FP16"}};

    // accepted refines for PQ for BF16 data type
    std::vector<std::string> PQ_ALLOWED_REFINES_BF16 = {{"SQ6", "SQ8", "BF16"}};

    // create base json config
    knowhere::Json default_conf;

    default_conf[knowhere::indexparam::HNSW_M] = 16;
    default_conf[knowhere::indexparam::EFCONSTRUCTION] = 96;
    default_conf[knowhere::indexparam::EF] = 64;
    default_conf[knowhere::meta::TOPK] = TOPK;

    // create golden indices for search
    {
        const std::string golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            for (const int32_t dim : DIMS) {
                for (const int32_t nb : NBS) {
                    knowhere::Json conf = default_conf;
                    conf[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                    conf[knowhere::meta::DIM] = dim;

                    std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                    const uint64_t rng_seed = get_params_hash(golden_params);
                    auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                    // create or load a golden index
                    std::string golden_index_file_name =
                        get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                    create_index<knowhere::fp32>(golden_index_type, golden_index_file_name, default_ds_ptr, conf, false,
                                                 "golden ");
                }
            }
        }
    }

    // I'd like to have a sequential process here, because every item in the loop
    //   is parallelized on its own

    SECTION("FLAT") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            for (const int32_t dim : DIMS) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    knowhere::Json conf = default_conf;
                    conf[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                    conf[knowhere::meta::DIM] = dim;
                    conf[knowhere::meta::ROWS] = nb;
                    conf[knowhere::meta::INDEX_TYPE] = index_type;

                    std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};
                    std::vector<int32_t> params = {(int)distance_type, dim, nb};

                    // generate a default dataset
                    const uint64_t rng_seed = get_params_hash(golden_params);
                    auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                    // create or load a golden index
                    std::string golden_index_file_name =
                        get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                    auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                     default_ds_ptr, conf, false, "golden ");

                    std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                        GenerateScalarInfo(nb);
                    auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                    for (const bool mv_only_enable : MV_ONLYs) {
                        printf("with mv only enabled : %d\n", mv_only_enable);
                        if (mv_only_enable) {
                            default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                        }

                        std::vector<std::string> index_files;
                        std::string index_file;

                        for (const float bitset_rate : BITSET_RATES) {
                            // nbits_set is the number of bits that should be set to 1 (skipped during search)
                            const int32_t nbits_set = mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                            const int32_t filter_out_bits =
                                mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                            const std::vector<uint8_t> bitset_data =
                                mv_only_enable
                                    ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                    : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);

                            // initialize bitset_view.
                            // provide a default one if nbits_set == 0
                            knowhere::BitsetView bitset_view = nullptr;
                            if (filter_out_bits != 0) {
                                bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                            }

                            // get a golden result
                            auto golden_result = golden_index.Search(query_ds_ptr, conf, bitset_view);

                            // fp32 candidate
                            printf(
                                "\nProcessing HNSW,Flat fp32 for %s distance, dim=%d, nrows=%d, %d%% points filtered "
                                "out\n",
                                DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                            index_file = test_hnsw<knowhere::fp32>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                   params, conf, mv_only_enable, bitset_view);
                            index_files.emplace_back(index_file);

                            // fp16 candidate
                            printf(
                                "\nProcessing HNSW,Flat fp16 for %s distance, dim=%d, nrows=%d, %d%% points filtered "
                                "out\n",
                                DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                            index_file = test_hnsw<knowhere::fp16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                   params, conf, mv_only_enable, bitset_view);
                            index_files.emplace_back(index_file);

                            // bf16 candidate
                            printf(
                                "\nProcessing HNSW,Flat bf16 for %s distance, dim=%d, nrows=%d, %d%% points filtered "
                                "out\n",
                                DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                            index_file = test_hnsw<knowhere::bf16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                   params, conf, mv_only_enable, bitset_view);
                            index_files.emplace_back(index_file);
                            if (index_support_int8(conf)) {
                                // int8 candidate
                                printf(
                                    "\nProcessing HNSW,Flat int8 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered "
                                    "out\n",
                                    DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::int8>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);
                            }

                            std::remove(get_index_name<knowhere::fp32>(ann_test_name_, index_type, params).c_str());
                            std::remove(get_index_name<knowhere::fp16>(ann_test_name_, index_type, params).c_str());
                            std::remove(get_index_name<knowhere::bf16>(ann_test_name_, index_type, params).c_str());
                            if (index_support_int8(conf)) {
                                std::remove(get_index_name<knowhere::int8>(ann_test_name_, index_type, params).c_str());
                            }
                        }
                        for (auto index : index_files) {
                            std::remove(index.c_str());
                        }
                    }
                }
            }
        }
    }

    SECTION("SQ") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW_SQ;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            for (const int32_t dim : DIMS) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    // create golden conf
                    knowhere::Json conf_golden = default_conf;
                    conf_golden[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                    conf_golden[knowhere::meta::DIM] = dim;
                    conf_golden[knowhere::meta::ROWS] = nb;

                    std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                    // generate a default dataset
                    const uint64_t rng_seed = get_params_hash(golden_params);
                    auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                    // create or load a golden index
                    std::string golden_index_file_name =
                        get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                    auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                     default_ds_ptr, conf_golden, false, "golden ");

                    std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                        GenerateScalarInfo(nb);
                    auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                    for (const bool mv_only_enable : MV_ONLYs) {
                        printf("with mv only enabled : %d\n", mv_only_enable);
                        if (mv_only_enable) {
                            default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                        }
                        std::vector<std::string> index_files;
                        std::string index_file;

                        // test various bitset rates
                        for (const float bitset_rate : BITSET_RATES) {
                            const int32_t nbits_set = mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                            const int32_t filter_out_bits =
                                mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                            const std::vector<uint8_t> bitset_data =
                                mv_only_enable
                                    ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                    : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);

                            // initialize bitset_view.
                            // provide a default one if nbits_set == 0
                            knowhere::BitsetView bitset_view = nullptr;
                            if (filter_out_bits != 0) {
                                bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                            }

                            // get a golden result
                            auto golden_result = golden_index.Search(query_ds_ptr, conf_golden, bitset_view);

                            // go SQ
                            for (size_t i_sq_type = 0; i_sq_type < SQ_TYPES.size(); i_sq_type++) {
                                knowhere::Json conf = conf_golden;
                                conf[knowhere::meta::INDEX_TYPE] = index_type;

                                const std::string sq_type = SQ_TYPES[i_sq_type];
                                conf[knowhere::indexparam::SQ_TYPE] = sq_type;

                                std::vector<int32_t> params = {(int)distance_type, dim, nb, (int)i_sq_type};

                                // fp32 candidate
                                printf(
                                    "\nProcessing HNSW,SQ(%s) fp32 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered "
                                    "out\n",
                                    sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::fp32>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // fp16 candidate
                                printf(
                                    "\nProcessing HNSW,SQ(%s) fp16 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered "
                                    "out\n",
                                    sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::fp16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // bf16 candidate
                                printf(
                                    "\nProcessing HNSW,SQ(%s) bf16 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered "
                                    "out\n",
                                    sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::bf16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                if (index_support_int8(conf)) {
                                    // int8 candidate
                                    printf(
                                        "\nProcessing HNSW,SQ(%s) int8 for %s distance, dim=%d, nrows=%d, %d%% points "
                                        "filtered "
                                        "out\n",
                                        sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                        int(bitset_rate * 100));

                                    index_file =
                                        test_hnsw<knowhere::int8>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                  params, conf, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }
                                // test refines for FP32
                                {
                                    const auto& allowed_refs = SQ_ALLOWED_REFINES_FP32[sq_type];
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < allowed_refs.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = allowed_refs[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {(int)distance_type, dim, nb,
                                                                              (int)i_sq_type, (int)allowed_ref_idx};

                                        // fp32 candidate
                                        printf(
                                            "\nProcessing HNSW,SQ(%s) with %s refine, fp32 for %s distance, dim=%d, "
                                            "nrows=%d, %d%% points filtered out\n",
                                            sq_type.c_str(), allowed_ref.c_str(), DISTANCE_TYPES[distance_type].c_str(),
                                            dim, nb, int(bitset_rate * 100));

                                        index_file = test_hnsw<knowhere::fp32>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view);
                                        index_files.emplace_back(index_file);
                                    }
                                }

                                // test refines for FP16
                                {
                                    const auto& allowed_refs = SQ_ALLOWED_REFINES_FP16[sq_type];
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < allowed_refs.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = allowed_refs[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {(int)distance_type, dim, nb,
                                                                              (int)i_sq_type, (int)allowed_ref_idx};

                                        // fp16 candidate
                                        printf(
                                            "\nProcessing HNSW,SQ(%s) with %s refine, fp16 for %s distance, dim=%d, "
                                            "nrows=%d, %d%% points filtered out\n",
                                            sq_type.c_str(), allowed_ref.c_str(), DISTANCE_TYPES[distance_type].c_str(),
                                            dim, nb, int(bitset_rate * 100));

                                        index_file = test_hnsw<knowhere::fp16>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view);
                                        index_files.emplace_back(index_file);
                                    }
                                }

                                // test refines for BF16
                                {
                                    const auto& allowed_refs = SQ_ALLOWED_REFINES_BF16[sq_type];
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < allowed_refs.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = allowed_refs[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {(int)distance_type, dim, nb,
                                                                              (int)i_sq_type, (int)allowed_ref_idx};

                                        // bf16 candidate
                                        printf(
                                            "\nProcessing HNSW,SQ(%s) with %s refine, bf16 for %s distance, dim=%d, "
                                            "nrows=%d, %d%% points filtered out\n",
                                            sq_type.c_str(), allowed_ref.c_str(), DISTANCE_TYPES[distance_type].c_str(),
                                            dim, nb, int(bitset_rate * 100));

                                        index_file = test_hnsw<knowhere::bf16>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view);
                                        index_files.emplace_back(index_file);
                                    }
                                }
                            }
                        }
                        for (auto index : index_files) {
                            std::remove(index.c_str());
                        }
                    }
                }
            }
        }
    }

    SECTION("PQ") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW_PQ;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            for (const int32_t dim : {16}) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    // set up a golden cfg
                    knowhere::Json conf_golden = default_conf;
                    conf_golden[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                    conf_golden[knowhere::meta::DIM] = dim;
                    conf_golden[knowhere::meta::ROWS] = nb;

                    std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                    // generate a default dataset
                    const uint64_t rng_seed = get_params_hash(golden_params);
                    auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                    // create or load a golden index
                    std::string golden_index_file_name =
                        get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                    auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                     default_ds_ptr, conf_golden, false, "golden ");

                    std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                        GenerateScalarInfo(nb);
                    auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                    for (const bool mv_only_enable : MV_ONLYs) {
                        printf("with mv only enabled : %d\n", mv_only_enable);
                        if (mv_only_enable) {
                            default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                        }
                        std::vector<std::string> index_files;
                        std::string index_file;

                        // test various bitset rates
                        for (const float bitset_rate : BITSET_RATES) {
                            const int32_t nbits_set = mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                            const int32_t filter_out_bits =
                                mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                            const std::vector<uint8_t> bitset_data =
                                mv_only_enable
                                    ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                    : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);

                            // initialize bitset_view.
                            // provide a default one if nbits_set == 0
                            knowhere::BitsetView bitset_view = nullptr;
                            if (filter_out_bits != 0) {
                                bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                            }

                            // get a golden result
                            auto golden_result = golden_index.Search(query_ds_ptr, conf_golden, bitset_view);

                            // go PQ
                            for (size_t nbits_type = 0; nbits_type < NBITS.size(); nbits_type++) {
                                const int pq_m = 8;

                                knowhere::Json conf = conf_golden;
                                conf[knowhere::meta::INDEX_TYPE] = index_type;
                                conf[knowhere::indexparam::NBITS] = NBITS[nbits_type];
                                conf[knowhere::indexparam::M] = pq_m;

                                std::vector<int32_t> params = {(int)distance_type, dim, nb, pq_m, (int)nbits_type};

                                // test fp32 candidate
                                printf(
                                    "\nProcessing HNSW,PQ%dx%d fp32 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered out\n",
                                    pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::fp32>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // test fp16 candidate
                                printf(
                                    "\nProcessing HNSW,PQ%dx%d fp16 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered out\n",
                                    pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::fp16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // test bf16 candidate
                                printf(
                                    "\nProcessing HNSW,PQ%dx%d bf16 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered out\n",
                                    pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::bf16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);
                                if (index_support_int8(conf)) {
                                    // test int8 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d int8 for %s distance, dim=%d, nrows=%d, %d%% points "
                                        "filtered out\n",
                                        pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                        int(bitset_rate * 100));

                                    index_file =
                                        test_hnsw<knowhere::int8>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                  params, conf, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }
                                // test refines for fp32
                                for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP32.size();
                                     allowed_ref_idx++) {
                                    auto conf_refine = conf;
                                    conf_refine["refine"] = true;
                                    conf_refine["refine_k"] = 1.5;

                                    const std::string allowed_ref = PQ_ALLOWED_REFINES_FP32[allowed_ref_idx];
                                    conf_refine["refine_type"] = allowed_ref;

                                    std::vector<int32_t> params_refine = {
                                        (int)distance_type, dim, nb, pq_m, (int)nbits_type, (int)allowed_ref_idx};

                                    // test fp32 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d with %s refine, fp32 for %s distance, dim=%d, "
                                        "nrows=%d, "
                                        "%d%% points filtered out\n",
                                        pq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                    index_file = test_hnsw<knowhere::fp32>(default_ds_ptr, query_ds_ptr,
                                                                           golden_result.value(), params_refine,
                                                                           conf_refine, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }

                                // test refines for fp16
                                for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP16.size();
                                     allowed_ref_idx++) {
                                    auto conf_refine = conf;
                                    conf_refine["refine"] = true;
                                    conf_refine["refine_k"] = 1.5;

                                    const std::string allowed_ref = PQ_ALLOWED_REFINES_FP16[allowed_ref_idx];
                                    conf_refine["refine_type"] = allowed_ref;

                                    std::vector<int32_t> params_refine = {
                                        (int)distance_type, dim, nb, pq_m, (int)nbits_type, (int)allowed_ref_idx};

                                    // test fp16 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d with %s refine, fp16 for %s distance, dim=%d, "
                                        "nrows=%d, "
                                        "%d%% points filtered out\n",
                                        pq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                    index_file = test_hnsw<knowhere::fp16>(default_ds_ptr, query_ds_ptr,
                                                                           golden_result.value(), params_refine,
                                                                           conf_refine, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }

                                // test refines for bf16
                                for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_BF16.size();
                                     allowed_ref_idx++) {
                                    auto conf_refine = conf;
                                    conf_refine["refine"] = true;
                                    conf_refine["refine_k"] = 1.5;

                                    const std::string allowed_ref = PQ_ALLOWED_REFINES_BF16[allowed_ref_idx];
                                    conf_refine["refine_type"] = allowed_ref;

                                    std::vector<int32_t> params_refine = {
                                        (int)distance_type, dim, nb, pq_m, (int)nbits_type, (int)allowed_ref_idx};

                                    // test bf16 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d with %s refine, bf16 for %s distance, dim=%d, "
                                        "nrows=%d, "
                                        "%d%% points filtered out\n",
                                        pq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                    index_file = test_hnsw<knowhere::bf16>(default_ds_ptr, query_ds_ptr,
                                                                           golden_result.value(), params_refine,
                                                                           conf_refine, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }
                            }
                        }
                        for (auto index : index_files) {
                            std::remove(index.c_str());
                        }
                    }
                }
            }
        }
    }

    SECTION("PRQ") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW_PRQ;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            for (const int32_t dim : {16}) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    // set up a golden cfg
                    knowhere::Json conf_golden = default_conf;
                    conf_golden[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                    conf_golden[knowhere::meta::DIM] = dim;
                    conf_golden[knowhere::meta::ROWS] = nb;

                    std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                    // generate a default dataset
                    const uint64_t rng_seed = get_params_hash(golden_params);
                    auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                    // create or load a golden index
                    std::string golden_index_file_name =
                        get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                    auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                     default_ds_ptr, conf_golden, false, "golden ");
                    std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                        GenerateScalarInfo(nb);
                    auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                    for (const bool mv_only_enable : MV_ONLYs) {
                        printf("with mv only enabled : %d\n", mv_only_enable);
                        if (mv_only_enable) {
                            default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                        }
                        std::vector<std::string> index_files;
                        std::string index_file;

                        // test various bitset rates
                        for (const float bitset_rate : BITSET_RATES) {
                            const int32_t nbits_set = mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                            const int32_t filter_out_bits =
                                mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                            const std::vector<uint8_t> bitset_data =
                                mv_only_enable
                                    ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                    : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);

                            // initialize bitset_view.
                            // provide a default one if nbits_set == 0
                            knowhere::BitsetView bitset_view = nullptr;
                            if (filter_out_bits != 0) {
                                bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                            }

                            // get a golden result
                            auto golden_result = golden_index.Search(query_ds_ptr, conf_golden, bitset_view);

                            // go PRQ
                            for (size_t nbits_type = 0; nbits_type < NBITS.size(); nbits_type++) {
                                const int prq_m = 4;
                                const int prq_num = 2;

                                knowhere::Json conf = conf_golden;
                                conf[knowhere::meta::INDEX_TYPE] = index_type;
                                conf[knowhere::indexparam::NBITS] = NBITS[nbits_type];
                                conf[knowhere::indexparam::M] = prq_m;
                                conf[knowhere::indexparam::PRQ_NUM] = prq_num;

                                std::vector<int32_t> params = {(int)distance_type, dim, nb, prq_m, prq_num,
                                                               (int)nbits_type};

                                // test fp32 candidate
                                printf(
                                    "\nProcessing HNSW,PRQ%dx%dx%d fp32 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered out\n",
                                    prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::fp32>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // test fp16 candidate
                                printf(
                                    "\nProcessing HNSW,PRQ%dx%dx%d fp16 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered out\n",
                                    prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::fp16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // test bf16 candidate
                                printf(
                                    "\nProcessing HNSW,PRQ%dx%dx%d bf16 for %s distance, dim=%d, nrows=%d, %d%% points "
                                    "filtered out\n",
                                    prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw<knowhere::bf16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                              params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                if (index_support_int8(conf)) {
                                    // test int8 candidate
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d int8 for %s distance, dim=%d, nrows=%d, %d%% "
                                        "points "
                                        "filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim,
                                        nb, int(bitset_rate * 100));

                                    index_file =
                                        test_hnsw<knowhere::int8>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                  params, conf, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }
                                // test fp32 refines
                                for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP32.size();
                                     allowed_ref_idx++) {
                                    auto conf_refine = conf;
                                    conf_refine["refine"] = true;
                                    conf_refine["refine_k"] = 1.5;

                                    const std::string allowed_ref = PQ_ALLOWED_REFINES_FP32[allowed_ref_idx];
                                    conf_refine["refine_type"] = allowed_ref;

                                    std::vector<int32_t> params_refine = {
                                        (int)distance_type,  dim, nb, prq_m, prq_num, (int)nbits_type,
                                        (int)allowed_ref_idx};

                                    //
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d with %s refine, fp32 for %s distance, dim=%d, "
                                        "nrows=%d, %d%% points filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                    // test a candidate
                                    index_file = test_hnsw<knowhere::fp32>(default_ds_ptr, query_ds_ptr,
                                                                           golden_result.value(), params_refine,
                                                                           conf_refine, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }

                                // test fp16 refines
                                for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP16.size();
                                     allowed_ref_idx++) {
                                    auto conf_refine = conf;
                                    conf_refine["refine"] = true;
                                    conf_refine["refine_k"] = 1.5;

                                    const std::string allowed_ref = PQ_ALLOWED_REFINES_FP16[allowed_ref_idx];
                                    conf_refine["refine_type"] = allowed_ref;

                                    std::vector<int32_t> params_refine = {
                                        (int)distance_type,  dim, nb, prq_m, prq_num, (int)nbits_type,
                                        (int)allowed_ref_idx};

                                    //
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d with %s refine, fp16 for %s distance, dim=%d, "
                                        "nrows=%d, %d%% points filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                    // test a candidate
                                    index_file = test_hnsw<knowhere::fp16>(default_ds_ptr, query_ds_ptr,
                                                                           golden_result.value(), params_refine,
                                                                           conf_refine, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }

                                // test bf16 refines
                                for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_BF16.size();
                                     allowed_ref_idx++) {
                                    auto conf_refine = conf;
                                    conf_refine["refine"] = true;
                                    conf_refine["refine_k"] = 1.5;

                                    const std::string allowed_ref = PQ_ALLOWED_REFINES_BF16[allowed_ref_idx];
                                    conf_refine["refine_type"] = allowed_ref;

                                    std::vector<int32_t> params_refine = {
                                        (int)distance_type,  dim, nb, prq_m, prq_num, (int)nbits_type,
                                        (int)allowed_ref_idx};

                                    //
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d with %s refine, bf16 for %s distance, dim=%d, "
                                        "nrows=%d, %d%% points filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, int(bitset_rate * 100));

                                    // test a candidate
                                    index_file = test_hnsw<knowhere::bf16>(default_ds_ptr, query_ds_ptr,
                                                                           golden_result.value(), params_refine,
                                                                           conf_refine, mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }
                            }
                        }
                        for (auto index : index_files) {
                            std::remove(index.c_str());
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("RangeSearch for FAISS HNSW Indices", "Benchmark and validation for RangeSearch") {
    // various constants and restrictions

    // metrics to test
    const std::vector<std::string> DISTANCE_TYPES = {"L2", "IP", "COSINE"};

    // // for benchmarking
    // const std::vector<int32_t> DIMS = {13, 16, 27};
    // const std::vector<int32_t> NBS = {16384, 9632 + 16384};
    // const int32_t NQ = 256;

    // pairs of (radius, range_filter)
    // for IP, the filtering condition is [radius, range_filter)
    // for L2, the filtering condition is [range_filter, radius)
    using ranges_vec_type = std::vector<std::tuple<float, float>>;

    std::unordered_map<std::string, ranges_vec_type> ranges_dict = {{"L2", {{10000.0f, 5000.0f}, {15000.0f, 10000.0f}}},
                                                                    {"IP", {{1000.0f, 1700.0f}, {2000.0f, 3000.0f}}},
                                                                    {"COSINE", {{0.45f, 0.7f}, {0.6f, 0.8f}}}};

    // for unit tests
    const std::vector<int32_t> DIMS = {4};
    const std::vector<int32_t> NBS = {256};
    const int32_t NQ = 16;

    const std::vector<bool> MV_ONLYs = {false, true};

    const std::vector<std::string> SQ_TYPES = {"SQ6", "SQ8", "BF16", "FP16"};

    // random bitset rates
    // 0.0 means unfiltered, 1.0 means all filtered out
    const std::vector<float> BITSET_RATES = {0.0f, 0.1f, 0.5f, 0.95f, 1.0f};

    // todo: enable 10 and 12 bits when the PQ training code is provided
    // const std::vector<int32_t> NBITS = {8, 10, 12};
    const std::vector<int32_t> NBITS = {8};

    // accepted refines for a given SQ type for a FP32 data type
    std::unordered_map<std::string, std::vector<std::string>> SQ_ALLOWED_REFINES_FP32 = {
        {"SQ6", {"SQ8", "BF16", "FP16", "FLAT"}},
        {"SQ8", {"BF16", "FP16", "FLAT"}},
        {"BF16", {"FLAT"}},
        {"FP16", {"FLAT"}}};

    // accepted refines for a given SQ type for a FP16 data type
    std::unordered_map<std::string, std::vector<std::string>> SQ_ALLOWED_REFINES_FP16 = {
        {"SQ6", {"SQ8", "FP16"}}, {"SQ8", {"FP16"}}, {"BF16", {}}, {"FP16", {}}};

    // accepted refines for a given SQ type for a BF16 data type
    std::unordered_map<std::string, std::vector<std::string>> SQ_ALLOWED_REFINES_BF16 = {
        {"SQ6", {"SQ8", "BF16"}}, {"SQ8", {"BF16"}}, {"BF16", {}}, {"FP16", {}}};

    // accepted refines for PQ for FP32 data type
    std::vector<std::string> PQ_ALLOWED_REFINES_FP32 = {{"SQ6", "SQ8", "BF16", "FP16", "FLAT"}};

    // accepted refines for PQ for FP16 data type
    std::vector<std::string> PQ_ALLOWED_REFINES_FP16 = {{"SQ6", "SQ8", "FP16"}};

    // accepted refines for PQ for BF16 data type
    std::vector<std::string> PQ_ALLOWED_REFINES_BF16 = {{"SQ6", "SQ8", "BF16"}};

    // create base json config
    knowhere::Json default_conf;

    default_conf[knowhere::indexparam::HNSW_M] = 16;
    default_conf[knowhere::indexparam::EFCONSTRUCTION] = 96;
    default_conf[knowhere::indexparam::EF] = 64;

    // create golden indices for search
    {
        const std::string golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            for (const int32_t dim : DIMS) {
                for (const int32_t nb : NBS) {
                    knowhere::Json conf = default_conf;
                    conf[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                    conf[knowhere::meta::DIM] = dim;

                    std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                    const uint64_t rng_seed = get_params_hash(golden_params);
                    auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                    // create or load a golden index
                    std::string golden_index_file_name =
                        get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                    create_index<knowhere::fp32>(golden_index_type, golden_index_file_name, default_ds_ptr, conf, false,
                                                 "golden ");
                }
            }
        }
    }

    // I'd like to have a sequential process here, because every item in the loop
    //  is parallelized on its own

    SECTION("FLAT") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            const ranges_vec_type& ranges_vec = ranges_dict[DISTANCE_TYPES[distance_type]];

            for (const int32_t dim : DIMS) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    for (const auto& [radius_in, range_filter_in] : ranges_vec) {
                        float radius = radius_in;
                        float range_filter = range_filter_in;

                        if (DISTANCE_TYPES[distance_type] == "IP" || DISTANCE_TYPES[distance_type] == "L2") {
                            radius *= dim;
                            range_filter *= dim;
                        }

                        knowhere::Json conf = default_conf;
                        conf[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                        conf[knowhere::meta::DIM] = dim;
                        conf[knowhere::meta::ROWS] = nb;
                        conf[knowhere::meta::INDEX_TYPE] = index_type;
                        conf[knowhere::meta::RADIUS] = radius;
                        conf[knowhere::meta::RANGE_FILTER] = range_filter;

                        std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};
                        std::vector<int32_t> params = {(int)distance_type, dim, nb};

                        // generate a default dataset
                        const uint64_t rng_seed = get_params_hash(golden_params);
                        auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                        // create or load a golden index
                        std::string golden_index_file_name =
                            get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                        auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                         default_ds_ptr, conf, false, "golden ");

                        std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                            GenerateScalarInfo(nb);
                        auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                        for (const bool mv_only_enable : MV_ONLYs) {
#ifdef KNOWHERE_WITH_CARDINAL
                            if (mv_only_enable) {
                                continue;
                            }
#endif
                            printf("with mv only enabled : %d\n", mv_only_enable);
                            if (mv_only_enable) {
                                default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                            }
                            std::vector<std::string> index_files;
                            std::string index_file;

                            // test various bitset rates
                            for (const float bitset_rate : BITSET_RATES) {
                                const int32_t nbits_set =
                                    mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                                const int32_t filter_out_bits =
                                    mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                                const std::vector<uint8_t> bitset_data =
                                    mv_only_enable
                                        ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                        : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);

                                // initialize bitset_view.
                                // provide a default one if nbits_set == 0
                                knowhere::BitsetView bitset_view = nullptr;
                                if (filter_out_bits != 0) {
                                    bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                                }

                                // get a golden result
                                auto golden_result = golden_index.RangeSearch(query_ds_ptr, conf, bitset_view);

                                // fp32 candidate
                                printf(
                                    "\nProcessing HNSW,Flat fp32 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                    "range_filter=%f, %d%% points filtered out\n",
                                    DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw_range<knowhere::fp32>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                    params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // fp16 candidate
                                printf(
                                    "\nProcessing HNSW,Flat fp16 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                    "range_filter=%f, %d%% points filtered out\n",
                                    DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw_range<knowhere::fp16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                    params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);

                                // bf16 candidate
                                printf(
                                    "\nProcessing HNSW,Flat bf16 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                    "range_filter=%f, %d%% points filtered out\n",
                                    DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                    int(bitset_rate * 100));

                                index_file =
                                    test_hnsw_range<knowhere::bf16>(default_ds_ptr, query_ds_ptr, golden_result.value(),
                                                                    params, conf, mv_only_enable, bitset_view);
                                index_files.emplace_back(index_file);
                                if (index_support_int8(conf)) {
                                    // int8 candidate
                                    printf(
                                        "\nProcessing HNSW,Flat int8 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                        int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::int8>(default_ds_ptr, query_ds_ptr,
                                                                                 golden_result.value(), params, conf,
                                                                                 mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);
                                }
                            }
                            for (auto index : index_files) {
                                std::remove(index.c_str());
                            }
                        }
                    }
                }
            }
        }
    }

    SECTION("SQ") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW_SQ;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            const ranges_vec_type& ranges_vec = ranges_dict[DISTANCE_TYPES[distance_type]];

            for (const int32_t dim : DIMS) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    for (const auto& [radius_in, range_filter_in] : ranges_vec) {
                        float radius = radius_in;
                        float range_filter = range_filter_in;

                        if (DISTANCE_TYPES[distance_type] == "IP" || DISTANCE_TYPES[distance_type] == "L2") {
                            radius *= dim;
                            range_filter *= dim;
                        }

                        // create golden conf
                        knowhere::Json conf_golden = default_conf;
                        conf_golden[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                        conf_golden[knowhere::meta::DIM] = dim;
                        conf_golden[knowhere::meta::ROWS] = nb;
                        conf_golden[knowhere::meta::RADIUS] = radius;
                        conf_golden[knowhere::meta::RANGE_FILTER] = range_filter;

                        std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                        // generate a default dataset
                        const uint64_t rng_seed = get_params_hash(golden_params);
                        auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                        // create or load a golden index
                        std::string golden_index_file_name =
                            get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                        auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                         default_ds_ptr, conf_golden, false, "golden ");

                        std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                            GenerateScalarInfo(nb);
                        auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                        for (const bool mv_only_enable : MV_ONLYs) {
                            printf("with mv only enabled : %d\n", mv_only_enable);
                            if (mv_only_enable) {
                                default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                            }
                            std::vector<std::string> index_files;
                            std::string index_file;

                            // test various bitset rates
                            for (const float bitset_rate : BITSET_RATES) {
                                const int32_t nbits_set =
                                    mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                                const int32_t filter_out_bits =
                                    mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                                const std::vector<uint8_t> bitset_data =
                                    mv_only_enable
                                        ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                        : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);

                                // initialize bitset_view.
                                // provide a default one if nbits_set == 0
                                knowhere::BitsetView bitset_view = nullptr;
                                if (filter_out_bits != 0) {
                                    bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                                }

                                // get a golden result
                                auto golden_result = golden_index.RangeSearch(query_ds_ptr, conf_golden, bitset_view);

                                // go SQ
                                for (size_t i_sq_type = 0; i_sq_type < SQ_TYPES.size(); i_sq_type++) {
                                    knowhere::Json conf = conf_golden;
                                    conf[knowhere::meta::INDEX_TYPE] = index_type;

                                    const std::string sq_type = SQ_TYPES[i_sq_type];
                                    conf[knowhere::indexparam::SQ_TYPE] = sq_type;

                                    std::vector<int32_t> params = {(int)distance_type, dim, nb, (int)i_sq_type};

                                    // fp32 candidate
                                    printf(
                                        "\nProcessing HNSW,SQ(%s) fp32 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                        range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::fp32>(default_ds_ptr, query_ds_ptr,
                                                                                 golden_result.value(), params, conf,
                                                                                 mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);

                                    // fp16 candidate
                                    printf(
                                        "\nProcessing HNSW,SQ(%s) fp16 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                        range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::fp16>(default_ds_ptr, query_ds_ptr,
                                                                                 golden_result.value(), params, conf,
                                                                                 mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);

                                    // bf16 candidate
                                    printf(
                                        "\nProcessing HNSW,SQ(%s) bf16 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                        range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::bf16>(default_ds_ptr, query_ds_ptr,
                                                                                 golden_result.value(), params, conf,
                                                                                 mv_only_enable, bitset_view);
                                    index_files.emplace_back(index_file);

                                    if (index_support_int8(conf)) {
                                        // int8 candidate
                                        printf(
                                            "\nProcessing HNSW,SQ(%s) int8 for %s distance, dim=%d, nrows=%d, "
                                            "radius=%f, "
                                            "range_filter=%f, %d%% points filtered out\n",
                                            sq_type.c_str(), DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                            range_filter, int(bitset_rate * 100));

                                        index_file = test_hnsw_range<knowhere::int8>(default_ds_ptr, query_ds_ptr,
                                                                                     golden_result.value(), params,
                                                                                     conf, mv_only_enable, bitset_view);
                                        index_files.emplace_back(index_file);
                                    }

                                    // test refines for FP32
                                    {
                                        const auto& allowed_refs = SQ_ALLOWED_REFINES_FP32[sq_type];
                                        for (size_t allowed_ref_idx = 0; allowed_ref_idx < allowed_refs.size();
                                             allowed_ref_idx++) {
                                            auto conf_refine = conf;
                                            conf_refine["refine"] = true;
                                            conf_refine["refine_k"] = 1.5;

                                            const std::string allowed_ref = allowed_refs[allowed_ref_idx];
                                            conf_refine["refine_type"] = allowed_ref;

                                            std::vector<int32_t> params_refine = {(int)distance_type, dim, nb,
                                                                                  (int)i_sq_type, (int)allowed_ref_idx};

                                            // fp32 candidate
                                            printf(
                                                "\nProcessing HNSW,SQ(%s) with %s refine, fp32 for %s distance, "
                                                "dim=%d, "
                                                "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                                sq_type.c_str(), allowed_ref.c_str(),
                                                DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                                int(bitset_rate * 100));

                                            index_file = test_hnsw_range<knowhere::fp32>(
                                                default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                                conf_refine, mv_only_enable, bitset_view);
                                            index_files.emplace_back(index_file);
                                        }
                                    }

                                    // test refines for FP16
                                    {
                                        const auto& allowed_refs = SQ_ALLOWED_REFINES_FP16[sq_type];
                                        for (size_t allowed_ref_idx = 0; allowed_ref_idx < allowed_refs.size();
                                             allowed_ref_idx++) {
                                            auto conf_refine = conf;
                                            conf_refine["refine"] = true;
                                            conf_refine["refine_k"] = 1.5;

                                            const std::string allowed_ref = allowed_refs[allowed_ref_idx];
                                            conf_refine["refine_type"] = allowed_ref;

                                            std::vector<int32_t> params_refine = {(int)distance_type, dim, nb,
                                                                                  (int)i_sq_type, (int)allowed_ref_idx};

                                            // fp16 candidate
                                            printf(
                                                "\nProcessing HNSW,SQ(%s) with %s refine, fp16 for %s distance, "
                                                "dim=%d, "
                                                "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                                sq_type.c_str(), allowed_ref.c_str(),
                                                DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                                int(bitset_rate * 100));

                                            index_file = test_hnsw_range<knowhere::fp16>(
                                                default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                                conf_refine, mv_only_enable, bitset_view);
                                            index_files.emplace_back(index_file);
                                        }
                                    }

                                    // test refines for BF16
                                    {
                                        const auto& allowed_refs = SQ_ALLOWED_REFINES_BF16[sq_type];
                                        for (size_t allowed_ref_idx = 0; allowed_ref_idx < allowed_refs.size();
                                             allowed_ref_idx++) {
                                            auto conf_refine = conf;
                                            conf_refine["refine"] = true;
                                            conf_refine["refine_k"] = 1.5;

                                            const std::string allowed_ref = allowed_refs[allowed_ref_idx];
                                            conf_refine["refine_type"] = allowed_ref;

                                            std::vector<int32_t> params_refine = {(int)distance_type, dim, nb,
                                                                                  (int)i_sq_type, (int)allowed_ref_idx};

                                            // bf16 candidate
                                            printf(
                                                "\nProcessing HNSW,SQ(%s) with %s refine, bf16 for %s distance, "
                                                "dim=%d, "
                                                "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                                sq_type.c_str(), allowed_ref.c_str(),
                                                DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                                int(bitset_rate * 100));

                                            index_file = test_hnsw_range<knowhere::bf16>(
                                                default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                                conf_refine, mv_only_enable, bitset_view);
                                            index_files.emplace_back(index_file);
                                        }
                                    }
                                }
                            }

                            for (auto index : index_files) {
                                std::remove(index.c_str());
                            }
                        }
                    }
                }
            }
        }
    }

    SECTION("PQ") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW_PQ;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            const ranges_vec_type& ranges_vec = ranges_dict[DISTANCE_TYPES[distance_type]];

            for (const int32_t dim : {16}) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    for (const auto& [radius_in, range_filter_in] : ranges_vec) {
                        float radius = radius_in;
                        float range_filter = range_filter_in;

                        if (DISTANCE_TYPES[distance_type] == "IP" || DISTANCE_TYPES[distance_type] == "L2") {
                            radius *= dim;
                            range_filter *= dim;
                        }

                        // set up a golden cfg
                        knowhere::Json conf_golden = default_conf;
                        conf_golden[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                        conf_golden[knowhere::meta::DIM] = dim;
                        conf_golden[knowhere::meta::ROWS] = nb;
                        conf_golden[knowhere::meta::RADIUS] = radius;
                        conf_golden[knowhere::meta::RANGE_FILTER] = range_filter;

                        std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                        // generate a default dataset
                        const uint64_t rng_seed = get_params_hash(golden_params);
                        auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                        // create or load a golden index
                        std::string golden_index_file_name =
                            get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                        auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                         default_ds_ptr, conf_golden, false, "golden ");

                        std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                            GenerateScalarInfo(nb);
                        auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                        float expected_recall = 0.75;
                        for (const bool mv_only_enable : MV_ONLYs) {
                            printf("with mv only enabled : %d\n", mv_only_enable);
                            if (mv_only_enable) {
                                default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                            }
                            std::vector<std::string> index_files;
                            std::string index_file;

                            // test various bitset rates
                            for (const float bitset_rate : BITSET_RATES) {
                                const int32_t nbits_set =
                                    mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                                const int32_t filter_out_bits =
                                    mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                                const std::vector<uint8_t> bitset_data =
                                    mv_only_enable
                                        ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                        : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);
                                // initialize bitset_view.
                                // provide a default one if nbits_set == 0
                                knowhere::BitsetView bitset_view = nullptr;
                                if (filter_out_bits != 0) {
                                    bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                                }

                                // get a golden result
                                auto golden_result = golden_index.RangeSearch(query_ds_ptr, conf_golden, bitset_view);

                                // go PQ
                                for (size_t nbits_type = 0; nbits_type < NBITS.size(); nbits_type++) {
                                    const int pq_m = 8;

                                    knowhere::Json conf = conf_golden;
                                    conf[knowhere::meta::INDEX_TYPE] = index_type;
                                    conf[knowhere::indexparam::NBITS] = NBITS[nbits_type];
                                    conf[knowhere::indexparam::M] = pq_m;

                                    std::vector<int32_t> params = {(int)distance_type, dim, nb, pq_m, (int)nbits_type};

                                    // test fp32 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d fp32 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                        range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::fp32>(
                                        default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                        mv_only_enable, bitset_view, expected_recall);
                                    index_files.emplace_back(index_file);

                                    // test fp16 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d fp16 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                        range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::fp16>(
                                        default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                        mv_only_enable, bitset_view, expected_recall);
                                    index_files.emplace_back(index_file);

                                    // test bf16 candidate
                                    printf(
                                        "\nProcessing HNSW,PQ%dx%d bf16 for %s distance, dim=%d, nrows=%d, radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius,
                                        range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::bf16>(
                                        default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                        mv_only_enable, bitset_view, expected_recall);
                                    index_files.emplace_back(index_file);

                                    if (index_support_int8(conf)) {
                                        // test int8 candidate
                                        printf(
                                            "\nProcessing HNSW,PQ%dx%d int8 for %s distance, dim=%d, nrows=%d, "
                                            "radius=%f, "
                                            "range_filter=%f, %d%% points filtered out\n",
                                            pq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim, nb,
                                            radius, range_filter, int(bitset_rate * 100));

                                        index_file = test_hnsw_range<knowhere::int8>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                            mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }

                                    // test refines for fp32
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP32.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = PQ_ALLOWED_REFINES_FP32[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {
                                            (int)distance_type, dim, nb, pq_m, (int)nbits_type, (int)allowed_ref_idx};

                                        // test fp32 candidate
                                        printf(
                                            "\nProcessing HNSW,PQ%dx%d with %s refine, fp32 for %s distance, dim=%d, "
                                            "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                            pq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                            DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                            int(bitset_rate * 100));

                                        index_file = test_hnsw_range<knowhere::fp32>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }

                                    // test refines for fp16
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP16.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = PQ_ALLOWED_REFINES_FP16[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {
                                            (int)distance_type, dim, nb, pq_m, (int)nbits_type, (int)allowed_ref_idx};

                                        // test fp16 candidate
                                        printf(
                                            "\nProcessing HNSW,PQ%dx%d with %s refine, fp16 for %s distance, dim=%d, "
                                            "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                            pq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                            DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                            int(bitset_rate * 100));

                                        index_file = test_hnsw_range<knowhere::fp16>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }

                                    // test refines for bf16
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_BF16.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = PQ_ALLOWED_REFINES_BF16[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {
                                            (int)distance_type, dim, nb, pq_m, (int)nbits_type, (int)allowed_ref_idx};

                                        // test bf16 candidate
                                        printf(
                                            "\nProcessing HNSW,PQ%dx%d with %s refine, bf16 for %s distance, dim=%d, "
                                            "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                            pq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                            DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                            int(bitset_rate * 100));

                                        index_file = test_hnsw_range<knowhere::bf16>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }
                                }
                            }
                            for (auto index : index_files) {
                                std::remove(index.c_str());
                            }
                        }
                    }
                }
            }
        }
    }

    SECTION("PRQ") {
        const std::string& index_type = knowhere::IndexEnum::INDEX_HNSW_PRQ;
        const std::string& golden_index_type = knowhere::IndexEnum::INDEX_FAISS_IDMAP;

        for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
            const ranges_vec_type& ranges_vec = ranges_dict[DISTANCE_TYPES[distance_type]];

            for (const int32_t dim : {16}) {
                // generate a query
                const uint64_t query_rng_seed = get_params_hash({(int)distance_type, dim});
                auto query_ds_ptr = GenDataSet(NQ, dim, query_rng_seed);

                for (const int32_t nb : NBS) {
                    for (const auto& [radius_in, range_filter_in] : ranges_vec) {
                        float radius = radius_in;
                        float range_filter = range_filter_in;

                        if (DISTANCE_TYPES[distance_type] == "IP" || DISTANCE_TYPES[distance_type] == "L2") {
                            radius *= dim;
                            range_filter *= dim;
                        }

                        // set up a golden cfg
                        knowhere::Json conf_golden = default_conf;
                        conf_golden[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
                        conf_golden[knowhere::meta::DIM] = dim;
                        conf_golden[knowhere::meta::ROWS] = nb;
                        conf_golden[knowhere::meta::RADIUS] = radius;
                        conf_golden[knowhere::meta::RANGE_FILTER] = range_filter;

                        std::vector<int32_t> golden_params = {(int)distance_type, dim, nb};

                        // generate a default dataset
                        const uint64_t rng_seed = get_params_hash(golden_params);
                        auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

                        // create or load a golden index
                        std::string golden_index_file_name =
                            get_index_name<knowhere::fp32>(ann_test_name_, golden_index_type, golden_params);

                        auto golden_index = create_index<knowhere::fp32>(golden_index_type, golden_index_file_name,
                                                                         default_ds_ptr, conf_golden, false, "golden ");

                        std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
                            GenerateScalarInfo(nb);
                        auto partition_size = scalar_info[0][0].size();  // will be masked by partition key value

                        float expected_recall = 0.75;
                        for (const bool mv_only_enable : MV_ONLYs) {
                            printf("with mv only enabled : %d\n", mv_only_enable);
                            if (mv_only_enable) {
                                default_ds_ptr->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                            }

                            std::vector<std::string> index_files;
                            std::string index_file;

                            // test various bitset rates
                            for (const float bitset_rate : BITSET_RATES) {
                                const int32_t nbits_set =
                                    mv_only_enable ? partition_size * bitset_rate : nb * bitset_rate;
                                const int32_t filter_out_bits =
                                    mv_only_enable ? (nb - partition_size) + nbits_set : nbits_set;
                                const std::vector<uint8_t> bitset_data =
                                    mv_only_enable
                                        ? GenerateBitsetByScalarInfoAndFirstTBits(scalar_info[0][0], nb, nbits_set)
                                        : GenerateBitsetWithRandomTbitsSet(nb, nbits_set);
                                // initialize bitset_view.
                                // provide a default one if nbits_set == 0
                                knowhere::BitsetView bitset_view = nullptr;
                                if (filter_out_bits != 0) {
                                    bitset_view = knowhere::BitsetView(bitset_data.data(), nb, filter_out_bits);
                                }

                                // get a golden result
                                auto golden_result = golden_index.RangeSearch(query_ds_ptr, conf_golden, bitset_view);

                                // go PRQ
                                for (size_t nbits_type = 0; nbits_type < NBITS.size(); nbits_type++) {
                                    const int prq_m = 4;
                                    const int prq_num = 2;

                                    knowhere::Json conf = conf_golden;
                                    conf[knowhere::meta::INDEX_TYPE] = index_type;
                                    conf[knowhere::indexparam::NBITS] = NBITS[nbits_type];
                                    conf[knowhere::indexparam::M] = prq_m;
                                    conf[knowhere::indexparam::PRQ_NUM] = prq_num;

                                    std::vector<int32_t> params = {(int)distance_type, dim, nb, prq_m, prq_num,
                                                                   (int)nbits_type};

                                    // test fp32 candidate
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d fp32 for %s distance, dim=%d, nrows=%d, "
                                        "radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim,
                                        nb, radius, range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::fp32>(
                                        default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                        mv_only_enable, bitset_view, expected_recall);
                                    index_files.emplace_back(index_file);

                                    // test fp16 candidate
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d fp16 for %s distance, dim=%d, nrows=%d, "
                                        "radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim,
                                        nb, radius, range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::fp16>(
                                        default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                        mv_only_enable, bitset_view, expected_recall);
                                    index_files.emplace_back(index_file);

                                    // test bf16 candidate
                                    printf(
                                        "\nProcessing HNSW,PRQ%dx%dx%d bf16 for %s distance, dim=%d, nrows=%d, "
                                        "radius=%f, "
                                        "range_filter=%f, %d%% points filtered out\n",
                                        prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(), dim,
                                        nb, radius, range_filter, int(bitset_rate * 100));

                                    index_file = test_hnsw_range<knowhere::bf16>(
                                        default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                        mv_only_enable, bitset_view, expected_recall);
                                    index_files.emplace_back(index_file);

                                    if (index_support_int8(conf)) {
                                        // test int8 candidate
                                        printf(
                                            "\nProcessing HNSW,PRQ%dx%dx%d int8 for %s distance, dim=%d, nrows=%d, "
                                            "radius=%f, "
                                            "range_filter=%f, %d%% points filtered out\n",
                                            prq_num, prq_m, NBITS[nbits_type], DISTANCE_TYPES[distance_type].c_str(),
                                            dim, nb, radius, range_filter, int(bitset_rate * 100));

                                        index_file = test_hnsw_range<knowhere::int8>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params, conf,
                                            mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }

                                    // test fp32 refines
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP32.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = PQ_ALLOWED_REFINES_FP32[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {
                                            (int)distance_type,  dim, nb, prq_m, prq_num, (int)nbits_type,
                                            (int)allowed_ref_idx};

                                        printf(
                                            "\nProcessing HNSW,PRQ%dx%dx%d with %s refine, fp32 for %s distance, "
                                            "dim=%d, "
                                            "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                            prq_num, prq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                            DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                            int(bitset_rate * 100));

                                        // test a candidate
                                        index_file = test_hnsw_range<knowhere::fp32>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }

                                    // test fp16 refines
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_FP16.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = PQ_ALLOWED_REFINES_FP16[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {
                                            (int)distance_type,  dim, nb, prq_m, prq_num, (int)nbits_type,
                                            (int)allowed_ref_idx};

                                        printf(
                                            "\nProcessing HNSW,PRQ%dx%dx%d with %s refine, fp16 for %s distance, "
                                            "dim=%d, "
                                            "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                            prq_num, prq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                            DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                            int(bitset_rate * 100));

                                        // test a candidate
                                        index_file = test_hnsw_range<knowhere::fp16>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view, expected_recall);

                                        index_files.emplace_back(index_file);
                                    }

                                    // test bf16 refines
                                    for (size_t allowed_ref_idx = 0; allowed_ref_idx < PQ_ALLOWED_REFINES_BF16.size();
                                         allowed_ref_idx++) {
                                        auto conf_refine = conf;
                                        conf_refine["refine"] = true;
                                        conf_refine["refine_k"] = 1.5;

                                        const std::string allowed_ref = PQ_ALLOWED_REFINES_BF16[allowed_ref_idx];
                                        conf_refine["refine_type"] = allowed_ref;

                                        std::vector<int32_t> params_refine = {
                                            (int)distance_type,  dim, nb, prq_m, prq_num, (int)nbits_type,
                                            (int)allowed_ref_idx};

                                        printf(
                                            "\nProcessing HNSW,PRQ%dx%dx%d with %s refine, bf16 for %s distance, "
                                            "dim=%d, "
                                            "nrows=%d, radius=%f, range_filter=%f, %d%% points filtered out\n",
                                            prq_num, prq_m, NBITS[nbits_type], allowed_ref.c_str(),
                                            DISTANCE_TYPES[distance_type].c_str(), dim, nb, radius, range_filter,
                                            int(bitset_rate * 100));

                                        // test a candidate
                                        index_file = test_hnsw_range<knowhere::bf16>(
                                            default_ds_ptr, query_ds_ptr, golden_result.value(), params_refine,
                                            conf_refine, mv_only_enable, bitset_view, expected_recall);
                                        index_files.emplace_back(index_file);
                                    }
                                }
                            }
                            for (auto index : index_files) {
                                std::remove(index.c_str());
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("hnswlib to FAISS HNSW for HNSW_FLAT", "Check search fallback") {
    // the goal is the following. We train and save the index using hnswlib,
    //   but load as faiss

    const std::vector<std::string> DISTANCE_TYPES = {"L2", "IP", "COSINE"};

    const size_t DIM = 16;

    const int32_t NB = 256;
    // const int32_t NQ = 16;
    const int32_t TOPK = 16;

    // create base json config
    knowhere::Json default_conf;

    default_conf[knowhere::indexparam::HNSW_M] = 16;
    default_conf[knowhere::indexparam::EFCONSTRUCTION] = 96;
    default_conf[knowhere::indexparam::EF] = 64;
    default_conf[knowhere::meta::TOPK] = TOPK;

    //
    const std::string hnswlib_index_type = knowhere::IndexEnum::INDEX_HNSW;
    const std::string faiss_index_type = knowhere::IndexEnum::INDEX_HNSW;

    //
    const auto dim = DIM;
    const auto nb = NB;

    //
    auto query_ds_ptr = GenDataSet(nb, dim, 123);

    // create indices
    for (size_t distance_type = 0; distance_type < DISTANCE_TYPES.size(); distance_type++) {
        knowhere::Json conf = default_conf;
        conf[knowhere::meta::METRIC_TYPE] = DISTANCE_TYPES[distance_type];
        conf[knowhere::meta::DIM] = dim;
        conf[knowhere::meta::ROWS] = nb;
        conf[knowhere::meta::INDEX_TYPE] = hnswlib_index_type;

        //
        std::vector<int32_t> hnswlib_params = {(int)distance_type, dim, nb};

        // generate a default dataset
        const uint64_t rng_seed = get_params_hash(hnswlib_params);
        auto default_ds_ptr = GenDataSet(nb, dim, rng_seed);

        // create or load an hnswlib
        std::string hnswlib_index_file_name =
            get_index_name<knowhere::fp32>(ann_test_name_, hnswlib_index_type, hnswlib_params);

        auto hnswlib_index = create_index<knowhere::fp32>(hnswlib_index_type, hnswlib_index_file_name, default_ds_ptr,
                                                          conf, false, "hnswlib");

        // perform an hnswlib search
        auto hnswlib_result = hnswlib_index.Search(query_ds_ptr, conf, nullptr);
        REQUIRE(hnswlib_result.has_value());

        // create an alternative conf for faiss
        knowhere::Json faiss_conf = conf;
        faiss_conf[knowhere::meta::INDEX_TYPE] = faiss_index_type;

        // load index back, but as a faiss index
        auto faiss_index = create_index<knowhere::fp32>(faiss_index_type, hnswlib_index_file_name, default_ds_ptr,
                                                        faiss_conf, false, "hnswlib ");

        // perform a faiss search
        auto faiss_result = faiss_index.Search(query_ds_ptr, faiss_conf, nullptr);
        REQUIRE(faiss_result.has_value());

        // validate
        auto recall = GetKNNRecall(*hnswlib_result.value(), *faiss_result.value());
        REQUIRE(recall == 1);
    }
}

TEST_CASE("External ID Map for 1-hop Bitset Check", "[id_map]") {
    const int64_t NB = 1000;
    const int64_t dim = 128;
    const int64_t NQ = 10;
    const int64_t k = 10;
    const int64_t range_search_k = k;
    const float radius = std::numeric_limits<float>::max();

    // Configure index
    knowhere::Json conf;
    conf[knowhere::meta::INDEX_TYPE] = knowhere::IndexEnum::INDEX_HNSW;
    conf[knowhere::meta::ROWS] = NB;
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::L2;
    conf[knowhere::meta::TOPK] = k;
    conf[knowhere::meta::RANGE_SEARCH_K] = range_search_k;
    conf[knowhere::meta::RADIUS] = radius;
    conf[knowhere::indexparam::M] = 16;
    conf[knowhere::indexparam::EFCONSTRUCTION] = 96;
    conf[knowhere::indexparam::EF] = 64;
    const std::string index_type = conf[knowhere::meta::INDEX_TYPE].get<std::string>();

    const std::vector<bool> MV_ONLYs = {false, true};
    const std::vector<int64_t> PARTITION_NUMS = {1, 5};
    const std::vector<float> FILTER_RATES = {0.0, 0.5, 0.98, 1.0};

    for (const int64_t partition_num : PARTITION_NUMS) {
        std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info =
            GenerateScalarInfo(NB, partition_num);

        for (const bool mv_only_enable : MV_ONLYs) {
            // Generate test data
            auto dataset = GenDataSet(NB, dim, (uint64_t)123);
            auto query_dataset = GenDataSet(NQ, dim, (uint64_t)456);
            if (mv_only_enable) {
                dataset->Set(knowhere::meta::SCALAR_INFO, scalar_info);
            }
            std::string index_file_name =
                std::string("hnsw_1hop_bitset_check") + (mv_only_enable ? "_mv_only" : "") + ".index";

            knowhere::Index<knowhere::IndexNode> index =
                create_index<knowhere::fp32>(index_type, index_file_name, dataset, conf, mv_only_enable);

            // Train and add data
            auto build_res = index.Build(dataset, conf);
            REQUIRE(build_res == knowhere::Status::success);

// TODO: foxspy implement idmapping interface for cardinal
#ifdef KNOWHERE_WITH_CARDINAL
            continue;
#endif

            auto make_bitset_view = [&](std::vector<uint8_t>& bitset_data, uint32_t valid_cnt,
                                        int64_t selected_partition_idx) {
                bitset_data.assign((NB + 7) / 8, 0);
                size_t filtered_count = 0;
                for (int64_t external_id = 0; external_id < NB; ++external_id) {
                    bool keep = external_id < valid_cnt;
                    if (keep && selected_partition_idx >= 0) {
                        const auto& partition = scalar_info[0][selected_partition_idx];
                        keep = std::find(partition.begin(), partition.end(), external_id) != partition.end();
                    }
                    if (!keep) {
                        bitset_data[external_id >> 3] |= static_cast<uint8_t>(1U << (external_id & 0x7));
                        ++filtered_count;
                    }
                }
                return knowhere::BitsetView(bitset_data.data(), NB, filtered_count);
            };

            for (const float filter_rate : FILTER_RATES) {
                printf("mv_only_enable: %d, partition_num: %ld, filter_rate: %f\n", mv_only_enable, partition_num,
                       filter_rate);

                // will filter out the id >= valid_cnt points
                uint32_t valid_cnt = NB * (1.0f - filter_rate);

                auto check_mv_only_result = [&](knowhere::DataSetPtr result, int64_t selected_partition_idx) {
                    auto nq = result->GetRows();
                    auto res_k = result->GetDim();
                    auto lims = result->GetLims();
                    auto res_ids = result->GetIds();

                    auto length = res_k == 0 ? lims[nq] : res_k * nq;

                    for (size_t i = 0; i < length; ++i) {
                        if (res_ids[i] < 0) {
                            continue;
                        }
                        REQUIRE(res_ids[i] < valid_cnt);
                        bool in_partition = std::find(scalar_info[0][selected_partition_idx].begin(),
                                                      scalar_info[0][selected_partition_idx].end(),
                                                      res_ids[i]) != scalar_info[0][selected_partition_idx].end();
                        REQUIRE(in_partition);
                    }
                };

                auto check_not_mv_only_result = [&](knowhere::DataSetPtr result) {
                    auto nq = result->GetRows();
                    auto res_k = result->GetDim();
                    auto lims = result->GetLims();
                    auto res_ids = result->GetIds();
                    auto length = res_k == 0 ? lims[nq] : res_k * nq;

                    for (size_t i = 0; i < length; ++i) {
                        REQUIRE(res_ids[i] < valid_cnt);
                    }
                };

                if (mv_only_enable) {
                    for (auto selected_partition_idx = 0; selected_partition_idx < partition_num;
                         ++selected_partition_idx) {
                        printf("selected_partition_idx: %d\n", selected_partition_idx);

                        std::vector<uint8_t> bitset_data;
                        auto bitset_view = make_bitset_view(bitset_data, valid_cnt, selected_partition_idx);
                        auto knn_result = index.Search(query_dataset, conf, bitset_view).value();
                        check_mv_only_result(knn_result, selected_partition_idx);

                        auto range_result = index.RangeSearch(query_dataset, conf, bitset_view).value();
                        check_mv_only_result(range_result, selected_partition_idx);
                    }
                } else {
                    std::vector<uint8_t> bitset_data;
                    auto bitset_view = make_bitset_view(bitset_data, valid_cnt, -1);
                    auto knn_result = index.Search(query_dataset, conf, bitset_view).value();
                    check_not_mv_only_result(knn_result);

                    auto range_result = index.RangeSearch(query_dataset, conf, bitset_view).value();
                    check_not_mv_only_result(range_result);
                }
            }
        }
    }
}

// Regression test for knowhere#1561 / milvus-io/milvus#44854.
//
// Before the fix, IndexBruteForceWrapper::range_search unconditionally passed
// the caller's IDSelector (a BitsetViewIDSelector wrapping an empty BitsetView
// when no scalar filter is present) to brute_force_range_search_impl.
// BitsetView::test(idx) short-circuits to true when num_bits_ == 0 (see
// bitsetview.h), so BitsetViewIDSelector::is_member returned false for every
// id and the BF loop emitted zero results.
//
// The fix mirrors the empty-bitset fallback already present in the topk
// IndexBruteForceWrapper::search: if sel is null or wraps an empty bitset,
// fall back to IDSelectorAll.
//
// The BF range_search path is only reachable when
// `ef >= ntotal * kHnswSearchBFTopkThreshold` (= 0.5), added by #1535 on main
// and #1536 on 2.6. Setting ef == nb guarantees the BF path is taken.
TEST_CASE("HNSW RangeSearch BF path with empty bitset", "[faiss_hnsw][range_search][regression]") {
    const int32_t nb = 256;
    const int32_t dim = 16;
    const int32_t nq = 1;
    // ef >= nb * kHnswSearchBFTopkThreshold (= 0.5) forces the BF path.
    const int32_t ef = nb;
    // Pick a distance band inside the sorted topk list (positions [5, 50])
    // so the band is known to contain a non-trivial number of vectors.
    const int32_t band_near_pos = 5;
    const int32_t band_far_pos = 50;

    // Covers both BF range_search branches: similarity (RH_max) for IP/COSINE
    // and non-similarity (RH_min) for L2. Both had the same latent bug and
    // share the same fix.
    const std::vector<std::string> metrics = {
        knowhere::metric::IP,
        knowhere::metric::L2,
        knowhere::metric::COSINE,
    };

    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();

    for (const auto& metric : metrics) {
        CAPTURE(metric);

        auto train_ds = GenDataSet(nb, dim, /*seed=*/42);
        auto query_ds = GenDataSet(nq, dim, /*seed=*/43);

        knowhere::Json base_conf;
        base_conf[knowhere::meta::METRIC_TYPE] = metric;
        base_conf[knowhere::meta::DIM] = dim;
        base_conf[knowhere::meta::ROWS] = nb;

        // FLAT oracle index
        auto flat_index = knowhere::IndexFactory::Instance()
                              .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IDMAP, version)
                              .value();
        REQUIRE(flat_index.Build(train_ds, base_conf) == knowhere::Status::success);

        // Probe distance distribution with a topk=nb FLAT search to pick a
        // data-driven band; this avoids hard-coding radius/range_filter values.
        // For every supported metric, FLAT topk returns results in "closest
        // first" order, so position 5 is closer than position 50 regardless
        // of whether larger_is_closer holds.
        knowhere::Json topk_conf = base_conf;
        topk_conf[knowhere::meta::TOPK] = nb;
        auto topk_res = flat_index.Search(query_ds, topk_conf, nullptr);
        REQUIRE(topk_res.has_value());
        const float* dists = topk_res.value()->GetDistance();
        const float range_filter = dists[band_near_pos];
        const float radius = dists[band_far_pos];

        // Build HNSW with ef large enough to trigger the faiss BF range_search path.
        knowhere::Json range_conf = base_conf;
        range_conf[knowhere::meta::INDEX_TYPE] = knowhere::IndexEnum::INDEX_HNSW;
        range_conf[knowhere::indexparam::HNSW_M] = 16;
        range_conf[knowhere::indexparam::EFCONSTRUCTION] = 96;
        range_conf[knowhere::indexparam::EF] = ef;
        range_conf[knowhere::meta::RADIUS] = radius;
        range_conf[knowhere::meta::RANGE_FILTER] = range_filter;
        range_conf[knowhere::meta::RANGE_SEARCH_K] = -1;

        auto hnsw_index =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_HNSW, version).value();
        REQUIRE(hnsw_index.Build(train_ds, range_conf) == knowhere::Status::success);

        // FLAT oracle for the band.
        knowhere::Json flat_range_conf = range_conf;
        flat_range_conf[knowhere::meta::INDEX_TYPE] = knowhere::IndexEnum::INDEX_FAISS_IDMAP;
        auto flat_range_res = flat_index.RangeSearch(query_ds, flat_range_conf, nullptr);
        REQUIRE(flat_range_res.has_value());
        const size_t flat_total = flat_range_res.value()->GetLims()[nq];
        REQUIRE(flat_total > 0);  // sanity: oracle must see vectors inside the band

        // HNSW range_search with empty bitset (the regression target). A
        // nullptr-initialized BitsetView is empty() and triggers the bug path.
        knowhere::BitsetView empty_bitset_view = nullptr;
        REQUIRE(empty_bitset_view.empty());

        auto hnsw_range_res = hnsw_index.RangeSearch(query_ds, range_conf, empty_bitset_view);
        REQUIRE(hnsw_range_res.has_value());
        const size_t hnsw_total = hnsw_range_res.value()->GetLims()[nq];

        INFO("flat_total=" << flat_total << " hnsw_total=" << hnsw_total);

        // Critical regression assertion: without the fix, range_search returned
        // zero here because BitsetViewIDSelector::is_member rejected every id.
        // After the fix, the BF path is exhaustive and returns a result set
        // that covers the FLAT oracle.
        REQUIRE(hnsw_total > 0);
    }
}

// Regression for knowhere#1816: an absent bitset means all vectors are
// eligible, so a graph-search shortage must still trigger enabled fallback.
TEST_CASE("HNSW top-k fallback with an empty bitset", "[faiss_hnsw][fallback][regression]") {
    const int64_t nb = 256;
    const int64_t dim = 16;
    const int64_t k = 10;
    const std::string type = knowhere::IndexEnum::INDEX_HNSW;
#ifdef KNOWHERE_WITH_CARDINAL
    const std::string factory_type = "HNSW_DEPRECATED";
#else
    const std::string factory_type = type;
#endif
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto data = GenDataSet(nb, dim, 35);
    auto query = GenDataSet(1, dim, 36);
    // Keep k well below the threshold that selects brute force before HNSW.
    knowhere::Json conf = {
        {"dim", dim}, {"metric_type", knowhere::metric::L2},  {"M", 16}, {"efConstruction", 96}, {"k", k},
        {"ef", 64},   {"disable_fallback_brute_force", false}};
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(factory_type, version).value();
    REQUIRE(index.Build(data, conf) == knowhere::Status::success);

    // Isolate the entry point while preserving all stored vectors. This forces
    // a deterministic shortage instead of relying on weak build parameters.
    knowhere::BinarySet binary;
    REQUIRE(index.Serialize(binary) == knowhere::Status::success);
    const auto blob = binary.GetByName(type);
    REQUIRE(blob != nullptr);
    knowhere::MemoryIOReader reader(blob->data.get(), blob->size);
    std::unique_ptr<faiss::Index> stored(faiss::cppcontrib::knowhere::read_index(&reader));
    auto* hnsw = dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(stored.get());
    REQUIRE(hnsw != nullptr);
    REQUIRE(hnsw->ntotal == nb);
    REQUIRE(hnsw->hnsw.entry_point >= 0);

    // -1 is the normal end-of-neighbor-list sentinel. Levels and offsets stay valid.
    std::fill(hnsw->hnsw.neighbors.begin(), hnsw->hnsw.neighbors.end(), -1);
    knowhere::MemoryIOWriter writer;
    faiss::cppcontrib::knowhere::write_index(stored.get(), &writer);
    binary.Append(type, std::shared_ptr<uint8_t[]>(writer.data()), writer.tellg());
    REQUIRE(index.Deserialize(binary, conf) == knowhere::Status::success);

    // Knowhere always allocates k result slots; count actual hits, not slots.
    auto count_hits = [&](const knowhere::BitsetView& bitset) {
        auto result = index.Search(query, conf, bitset);
        REQUIRE(result.has_value());
        const auto* ids = result.value()->GetIds();
        return std::count_if(ids, ids + k, [](int64_t id) { return id >= 0; });
    };

    SECTION("Empty bitset with fallback disabled leaves the graph shortage") {
        // Prove HNSW ran: only the isolated entry point is reachable.
        conf["disable_fallback_brute_force"] = true;
        REQUIRE(count_hits(knowhere::BitsetView{}) == 1);
    }

    SECTION("Empty bitset with fallback enabled returns k hits") {
        // The bug treated the absent bitmap as zero eligible vectors and
        // skipped fallback. All nb stored vectors are actually eligible.
        REQUIRE(count_hits(knowhere::BitsetView{}) == k);
    }

    SECTION("Explicit all-pass bitset with fallback enabled returns k hits") {
        // An explicit zero bitmap and an absent bitmap both mean no filtering.
        std::vector<uint8_t> bits((nb + 7) / 8, 0);
        REQUIRE(count_hits(knowhere::BitsetView(bits.data(), nb)) == k);
    }
}

TEST_CASE("HNSW partition-key grouping preserves large groups", "[faiss_hnsw][scalar_info][grouping]") {
    struct GroupingCase {
        std::vector<uint32_t> sizes;
        std::optional<int64_t> threshold;
        std::vector<std::vector<size_t>> expected;
    };
    const std::vector<GroupingCase> cases = {
        {{50, 70, 300}, 128, {{0, 1}, {2}}},
        {{127, 128}, 128, {{0}, {1}}},
        {{128, 128}, 128, {{0}, {1}}},
        {{20, 30, 40}, 128, {{0, 1, 2}}},
        {{60, 70, 80, 300}, 128, {{0, 1, 2}, {3}}},
        {{300, 400}, 128, {{0}, {1}}},
        {{50, 70, 300}, 1, {{0}, {1}, {2}}},
        {{1, 2, 3}, 1, {{0}, {1}, {2}}},
        {{50, 70, 300}, 64, {{0}, {1}, {2}}},
        {{50, 70, 300}, 512, {{0, 1, 2}}},
        {{50, 70, 300}, std::nullopt, {{0, 1, 2}}},
        {{60, 70, 80, 300}, std::nullopt, {{0, 1}, {2, 3}}},
        {{50}, 128, {{0}}},
        {{300}, 128, {{0}}},
        {{0, 50, 70, 300}, 1, {{1}, {2}, {3}}},
    };
    const std::string type = knowhere::IndexEnum::INDEX_HNSW;
#ifdef KNOWHERE_WITH_CARDINAL
    const std::string factory_type = "HNSW_DEPRECATED";
#else
    const std::string factory_type = type;
#endif
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    for (const auto& test : cases) {
        CAPTURE(test.sizes, test.threshold.value_or(0));
        std::vector<std::vector<uint32_t>> groups(test.sizes.size());
        uint32_t rows = 0;
        for (size_t i = 0; i < groups.size(); ++i) {
            groups[i].resize(test.sizes[i]);
            std::iota(groups[i].begin(), groups[i].end(), rows);
            rows += test.sizes[i];
        }
        std::vector<std::vector<uint32_t>> expected;
        for (const auto& bucket : test.expected) {
            std::vector<uint32_t> ids;
            for (auto group : bucket) {
                ids.insert(ids.end(), groups[group].begin(), groups[group].end());
            }
            expected.push_back(std::move(ids));
        }
        std::sort(expected.begin(), expected.end());
        std::vector<size_t> order(groups.size());
        std::iota(order.begin(), order.end(), 0);
        do {
            CAPTURE(order);
            auto data = GenDataSet(rows, 4, uint64_t{42});
            std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info;
            for (auto group : order) {
                scalar_info[0].push_back(groups[group]);
            }
            data->Set(knowhere::meta::SCALAR_INFO, scalar_info);
            knowhere::Json conf = {{"dim", 4}, {"metric_type", "L2"}, {"M", 4}, {"efConstruction", 32}};
            if (test.threshold.has_value()) {
                conf[knowhere::indexparam::PARTITION_KEY_ISOLATION_MIN_ROWS] = test.threshold.value();
            }
            auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(factory_type, version).value();
            REQUIRE(index.Build(data, conf) == knowhere::Status::success);
            knowhere::BinarySet binary;
            REQUIRE(index.Serialize(binary) == knowhere::Status::success);
            const auto blob = binary.GetByName(type);
            REQUIRE(blob != nullptr);
            knowhere::MemoryIOReader reader(blob->data.get(), blob->size);
            std::vector<std::vector<uint32_t>> actual;
            if (faiss::cppcontrib::knowhere::read_is_mv(&reader)) {
                REQUIRE(faiss::cppcontrib::knowhere::read_value(&reader) == 0);  // MV header version
                const auto index_count = faiss::cppcontrib::knowhere::read_value(&reader);
                REQUIRE(faiss::cppcontrib::knowhere::read_value(&reader) == index_count);
                for (uint32_t i = 0; i < index_count; ++i) {
                    std::vector<uint32_t> labels;
                    faiss::cppcontrib::knowhere::read_vector(labels, &reader);
                    std::sort(labels.begin(), labels.end());
                    actual.push_back(std::move(labels));
                }
            } else {
                actual.emplace_back(rows);
                std::iota(actual.back().begin(), actual.back().end(), 0);
            }
            std::sort(actual.begin(), actual.end());
            REQUIRE(actual == expected);
            std::vector<uint32_t> all_ids;
            for (const auto& bucket : actual) {
                all_ids.insert(all_ids.end(), bucket.begin(), bucket.end());
            }
            std::sort(all_ids.begin(), all_ids.end());
            REQUIRE(all_ids.size() == rows);
            for (uint32_t i = 0; i < rows; ++i) {
                REQUIRE(all_ids[i] == i);
            }
            if (test.sizes != std::vector<uint32_t>{50, 70, 300}) {
                break;
            }
        } while (std::next_permutation(order.begin(), order.end()));
    }
}

TEST_CASE("HNSW partition-key grouping validates its threshold", "[faiss_hnsw][scalar_info][grouping][config]") {
    const auto key = knowhere::indexparam::PARTITION_KEY_ISOLATION_MIN_ROWS;
    for (const knowhere::Json& value :
         {knowhere::Json(0), knowhere::Json(-1), knowhere::Json(1.5), knowhere::Json(true), knowhere::Json(),
          knowhere::Json(int64_t{2147483648}), knowhere::Json("invalid"), knowhere::Json("9223372036854775808")}) {
        CAPTURE(value);
        knowhere::FaissHnswFlatConfig cfg;
        knowhere::Json conf = {{key, value}, {"metric_type", "L2"}, {"dim", 4}};
        std::string error;
        const auto formatted = knowhere::Config::FormatAndCheck(cfg, conf, &error);
        if (formatted == knowhere::Status::success) {
            REQUIRE(knowhere::Config::Load(cfg, conf, knowhere::PARAM_TYPE::TRAIN, &error) !=
                    knowhere::Status::success);
        }
        REQUIRE_FALSE(error.empty());
    }
    for (const knowhere::Json& value : {knowhere::Json(1), knowhere::Json(128), knowhere::Json("128"),
                                        knowhere::Json(std::numeric_limits<int32_t>::max())}) {
        knowhere::FaissHnswFlatConfig cfg;
        knowhere::Json conf = {{key, value}, {"metric_type", "L2"}, {"dim", 4}};
        REQUIRE(knowhere::Config::FormatAndCheck(cfg, conf) == knowhere::Status::success);
        REQUIRE(knowhere::Config::Load(cfg, conf, knowhere::PARAM_TYPE::TRAIN) == knowhere::Status::success);
        REQUIRE(cfg.partition_key_isolation_min_rows.has_value());
    }
    knowhere::BaseConfig base;
    knowhere::FaissHnswSqConfig sq;
    knowhere::FaissHnswPqConfig pq;
    knowhere::FaissHnswPrqConfig prq;
    for (auto* cfg : std::vector<knowhere::Config*>{&base, &sq, &pq, &prq}) {
        REQUIRE(cfg->__DICT__.find(key) == cfg->__DICT__.end());
        for (const knowhere::Json& value : {knowhere::Json(128), knowhere::Json(0), knowhere::Json("invalid")}) {
            CAPTURE(value);
            knowhere::Json conf = {{key, value}, {"metric_type", "L2"}, {"dim", 32}};
            REQUIRE(knowhere::Config::FormatAndCheck(*cfg, conf) == knowhere::Status::success);
            REQUIRE(conf[key] == value);
            REQUIRE(knowhere::Config::Load(*cfg, conf, knowhere::PARAM_TYPE::TRAIN) == knowhere::Status::success);
        }
        knowhere::Json conf = {{"metric_type", "L2"}, {"dim", 32}};
        REQUIRE(knowhere::Config::FormatAndCheck(*cfg, conf) == knowhere::Status::success);
        REQUIRE(knowhere::Config::Load(*cfg, conf, knowhere::PARAM_TYPE::TRAIN) == knowhere::Status::success);
    }
#ifndef KNOWHERE_WITH_CARDINAL
    auto data = GenDataSet(128, 4, uint64_t{42});
    knowhere::Json conf = {{key, 128}, {"metric_type", "L2"}, {"dim", 4}};
    auto old_index =
        knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_HNSW, 5).value();
    REQUIRE(old_index.Build(data, conf) == knowhere::Status::invalid_args);
#endif
}

TEST_CASE("HNSW preserved scalar groups retain filtered IDs after serialization",
          "[faiss_hnsw][scalar_info][grouping]") {
    const std::string type = knowhere::IndexEnum::INDEX_HNSW;
#ifdef KNOWHERE_WITH_CARDINAL
    const std::string factory_type = "HNSW_DEPRECATED";
#else
    const std::string factory_type = type;
#endif
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    const int64_t rows = 420;
    const int64_t dim = 4;
    const int64_t k = 5;
    std::vector<float> vectors(rows * dim, 0);
    for (int64_t i = 0; i < rows; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    auto data = knowhere::GenDataSet(rows, dim, vectors.data());
    const std::vector<size_t> sizes = {50, 70, 300};
    std::vector<std::vector<uint32_t>> groups(3);
    for (uint32_t i = 0; i < rows; ++i) {
        size_t group = i % groups.size();
        while (groups[group].size() == sizes[group]) {
            group = (group + 1) % groups.size();
        }
        groups[group].push_back(i);
    }
    data->Set(knowhere::meta::SCALAR_INFO,
              std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>{{0, groups}});
    for (const int64_t threshold : {1, 128}) {
        CAPTURE(threshold);
        knowhere::Json conf = {{"dim", dim},
                               {"metric_type", "L2"},
                               {"M", 16},
                               {"efConstruction", 96},
                               {"k", k},
                               {"ef", 128},
                               {knowhere::indexparam::PARTITION_KEY_ISOLATION_MIN_ROWS, threshold}};
        auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(factory_type, version).value();
        REQUIRE(index.Build(data, conf) == knowhere::Status::success);
        auto check_search = [&](auto& candidate) {
            std::vector<std::vector<int64_t>> results;
            for (const auto& group : groups) {
                std::vector<uint8_t> bits((rows + 7) / 8, 0xff);
                for (auto id : group) {
                    bits[id >> 3] &= static_cast<uint8_t>(~(1U << (id & 7)));
                }
                auto query =
                    knowhere::GenDataSet(1, dim, static_cast<const float*>(data->GetTensor()) + group[0] * dim);
                for (const int64_t search_k : {k, static_cast<int64_t>(group.size())}) {
                    auto search_conf = conf;
                    search_conf["k"] = search_k;
                    search_conf["ef"] = rows;
                    auto result = candidate.Search(query, search_conf,
                                                   knowhere::BitsetView(bits.data(), rows, rows - group.size()));
                    REQUIRE(result.has_value());
                    const auto* ids = result.value()->GetIds();
                    const auto* distances = result.value()->GetDistance();
                    std::unordered_set<int64_t> seen;
                    for (int64_t i = 0; i < search_k; ++i) {
                        REQUIRE(std::find(group.begin(), group.end(), ids[i]) != group.end());
                        REQUIRE(seen.insert(ids[i]).second);
                        const float delta = static_cast<float>(ids[i] - group[0]);
                        REQUIRE(distances[i] == delta * delta);
                    }
                    results.emplace_back(ids, ids + search_k);
                    if (search_k == static_cast<int64_t>(group.size())) {
                        REQUIRE(ids[0] == group[0]);
                        auto all_ids = results.back();
                        std::sort(all_ids.begin(), all_ids.end());
                        REQUIRE(std::equal(all_ids.begin(), all_ids.end(), group.begin(), group.end()));
                    }
                }
            }
            return results;
        };
        const auto original_results = check_search(index);
        knowhere::BinarySet binary;
        REQUIRE(index.Serialize(binary) == knowhere::Status::success);
        auto restored = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(factory_type, version).value();
        REQUIRE(restored.Deserialize(binary, conf) == knowhere::Status::success);
        REQUIRE(check_search(restored) == original_results);
    }
}

namespace {

using HnswIdx = faiss::cppcontrib::knowhere::IndexHNSW;
using HnswId = faiss::cppcontrib::knowhere::HNSW::storage_idx_t;

std::vector<uint8_t>
ReachableAtLevel(const HnswIdx& index, int level) {
    std::vector<uint8_t> visited(index.ntotal, 0);
    std::queue<HnswId> q;
    visited[index.hnsw.entry_point] = 1;
    q.push(index.hnsw.entry_point);
    while (!q.empty()) {
        size_t begin = 0, end = 0;
        index.hnsw.neighbor_range(q.front(), level, &begin, &end);
        q.pop();
        for (size_t j = begin; j < end && index.hnsw.neighbors[j] >= 0; ++j) {
            auto nb = index.hnsw.neighbors[j];
            if (!visited[nb]) {
                visited[nb] = 1;
                q.push(nb);
            }
        }
    }
    return visited;
}

void
RemoveIncomingEdges(HnswIdx& index, int level, const std::unordered_set<HnswId>& targets) {
    for (faiss::idx_t i = 0; i < index.ntotal; ++i) {
        if (index.hnsw.levels[i] <= level || targets.count(static_cast<HnswId>(i)) > 0) {
            continue;
        }
        size_t begin = 0, end = 0;
        index.hnsw.neighbor_range(i, level, &begin, &end);
        size_t write = begin;
        for (size_t j = begin; j < end && index.hnsw.neighbors[j] >= 0; ++j) {
            if (targets.count(index.hnsw.neighbors[j]) == 0) {
                index.hnsw.neighbors[write++] = index.hnsw.neighbors[j];
            }
        }
        std::fill(index.hnsw.neighbors.begin() + write, index.hnsw.neighbors.begin() + end, HnswId{-1});
    }
}

void
RequireValidGraph(const HnswIdx& index, bool full_level0 = false) {
    for (faiss::idx_t i = 0; i < index.ntotal; ++i) {
        for (int level = 0; level < index.hnsw.levels[i]; ++level) {
            size_t begin = 0, end = 0;
            index.hnsw.neighbor_range(i, level, &begin, &end);
            bool seen_empty = false;
            std::unordered_set<HnswId> seen;
            for (size_t j = begin; j < end; ++j) {
                auto nb = index.hnsw.neighbors[j];
                if (nb < 0) {
                    seen_empty = true;
                    continue;
                }
                REQUIRE_FALSE(seen_empty);
                REQUIRE(nb < index.ntotal);
                REQUIRE(nb != i);
                REQUIRE(seen.insert(nb).second);
            }
            if (full_level0 && level == 0) {
                REQUIRE_FALSE(seen_empty);
            }
        }
    }
}

std::vector<float>
GenOutlierData(int rows, int dim, int outlier_id, uint64_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(rows * dim);
    for (auto& v : data) {
        v = dist(rng);
    }
    std::fill_n(data.begin() + outlier_id * dim, dim, 7.0f);
    return data;
}

void
VerifyDisconnectAndRepair(HnswIdx& index, int rows, int preferred_target) {
    const HnswId target =
        (index.hnsw.entry_point == preferred_target) ? (preferred_target + 1) % rows : preferred_target;
    for (int level = 0; level <= index.hnsw.max_level; ++level) {
        RemoveIncomingEdges(index, level, {target});
    }
    REQUIRE(ReachableAtLevel(index, 0)[target] == 0);
    REQUIRE(index.repair_graph_connectivity() >= 1);
    RequireValidGraph(index);
    auto after = ReachableAtLevel(index, 0);
    REQUIRE(std::all_of(after.begin(), after.end(), [](uint8_t v) { return v == 1; }));
    REQUIRE(index.repair_graph_connectivity() == 0);
}

}  // namespace

TEST_CASE("FAISS HNSW repair reconnects isolated outliers, islands, and upper levels", "[faiss_hnsw][graph_repair]") {
    constexpr int rows = 600, dim = 4, outlier_id = 16;
    auto data = GenOutlierData(rows, dim, outlier_id, 2005);

    for (const bool use_cosine : {false, true}) {
        CAPTURE(use_cosine);
        std::unique_ptr<HnswIdx> index =
            use_cosine
                ? std::unique_ptr<HnswIdx>(new faiss::cppcontrib::knowhere::IndexHNSWFlatCosine(dim, 16))
                : std::unique_ptr<HnswIdx>(new faiss::cppcontrib::knowhere::IndexHNSWFlat(dim, 16, faiss::METRIC_L2));
        index->hnsw.efConstruction = 64;
        index->add(rows, data.data());

        int island_a = -1, island_b = -1, upper_target = -1;
        for (int i = 0; i < rows; ++i) {
            if (i == index->hnsw.entry_point || i == outlier_id) {
                continue;
            }
            if (index->hnsw.levels[i] == 1 && island_b < 0) {
                (island_a < 0 ? island_a : island_b) = i;
            } else if (upper_target < 0 && index->hnsw.levels[i] >= 2) {
                upper_target = i;
            }
        }
        REQUIRE(island_b >= 0);

        for (int level = 0; level <= index->hnsw.max_level; ++level) {
            RemoveIncomingEdges(*index, level, {outlier_id, island_a, island_b});
        }
        for (int node : {island_a, island_b}) {
            size_t begin = 0, end = 0;
            index->hnsw.neighbor_range(node, 0, &begin, &end);
            index->hnsw.neighbors[begin] = (node == island_a) ? island_b : island_a;
            std::fill(index->hnsw.neighbors.begin() + begin + 1, index->hnsw.neighbors.begin() + end, HnswId{-1});
        }
        if (upper_target >= 0) {
            RemoveIncomingEdges(*index, 1, {upper_target});
            REQUIRE(ReachableAtLevel(*index, 1)[upper_target] == 0);
        }

        auto before = ReachableAtLevel(*index, 0);
        REQUIRE((before[outlier_id] == 0 && before[island_a] == 0 && before[island_b] == 0));

        faiss::cppcontrib::knowhere::SearchParametersHNSW params;
        std::vector<float> dis(10);
        std::vector<faiss::idx_t> ids(10);
        params.efSearch = 5000;
        index->search(1, data.data() + outlier_id * dim, 10, dis.data(), ids.data(), &params);
        REQUIRE(std::find(ids.begin(), ids.end(), outlier_id) == ids.end());

        REQUIRE(index->repair_graph_connectivity() >= 3);
        RequireValidGraph(*index);
        auto after = ReachableAtLevel(*index, 0);
        REQUIRE(std::all_of(after.begin(), after.end(), [](uint8_t v) { return v == 1; }));
        if (upper_target >= 0) {
            REQUIRE(ReachableAtLevel(*index, 1)[upper_target] == 1);
        }

        params.efSearch = 50;
        for (int target : {outlier_id, island_a, island_b}) {
            index->search(1, data.data() + target * dim, 10, dis.data(), ids.data(), &params);
            REQUIRE(ids[0] == target);
        }
        REQUIRE(index->repair_graph_connectivity() == 0);
    }
}

TEST_CASE("FAISS HNSW repair handles binary, SQ, and SQ4U storage", "[faiss_hnsw][graph_repair]") {
    constexpr int rows = 200, outlier_id = 16;

    SECTION("Binary Hamming and Jaccard") {
        constexpr int bin_dim = 64, code_size = bin_dim / 8;
        std::mt19937 rng(2006);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::vector<float> data(rows * bin_dim, 0.0f);
        for (int i = 0; i < rows; ++i) {
            for (int b = 0; b < code_size; ++b) {
                data[i * bin_dim + b] = static_cast<float>(byte_dist(rng));
            }
        }
        for (const auto metric : {faiss::METRIC_Hamming, faiss::METRIC_Jaccard}) {
            faiss::cppcontrib::knowhere::IndexHNSWBinary index(bin_dim, 8, metric);
            index.hnsw.efConstruction = 64;
            index.add(rows, data.data());
            VerifyDisconnectAndRepair(index, rows, outlier_id);
        }
    }

    SECTION("SQ8 and SQ4U") {
        constexpr int dim = 16;
        auto data = GenOutlierData(rows, dim, outlier_id, 2012);
        auto check = [&](std::unique_ptr<HnswIdx> idx) {
            idx->hnsw.efConstruction = 64;
            idx->train(rows, data.data());
            idx->add(rows, data.data());
            VerifyDisconnectAndRepair(*idx, rows, outlier_id);
        };
        check(std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ>(dim, faiss::ScalarQuantizer::QT_8bit, 8,
                                                                         faiss::METRIC_L2));
        check(std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ>(dim, faiss::ScalarQuantizer::QT_8bit, 8,
                                                                         faiss::METRIC_INNER_PRODUCT));
        check(
            std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQCosine>(dim, faiss::ScalarQuantizer::QT_8bit, 8));
        check(std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ4UniformIP>(
            dim, faiss::ScalarQuantizer::QT_4bit_uniform, 8));
        check(std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ4UniformCosine>(
            dim, faiss::ScalarQuantizer::QT_4bit_uniform, 8));
    }
}

TEST_CASE("FAISS HNSW repair handles keep_max_size_level0 and boundary cases", "[faiss_hnsw][graph_repair]") {
    constexpr int rows = 200, dim = 4, outlier_id = 16;
    auto data = GenOutlierData(rows, dim, outlier_id, 2007);

    faiss::cppcontrib::knowhere::IndexHNSWFlat index(dim, 8, faiss::METRIC_L2);
    index.keep_max_size_level0 = true;
    index.hnsw.efConstruction = 64;
    index.add(rows, data.data());
    RequireValidGraph(index);

    // Ensure every level-0 list is completely full (early parallel inserts can have < 2*M entries)
    // and replace every incoming edge to outlier_id so Pass 2 is exercised deterministically.
    for (int level = 0; level <= index.hnsw.max_level; ++level) {
        for (faiss::idx_t i = 0; i < index.ntotal; ++i) {
            if (index.hnsw.levels[i] <= level) {
                continue;
            }
            size_t begin = 0, end = 0;
            index.hnsw.neighbor_range(i, level, &begin, &end);
            std::unordered_set<HnswId> existing(index.hnsw.neighbors.begin() + begin,
                                                index.hnsw.neighbors.begin() + end);
            for (size_t j = begin; j < end; ++j) {
                const bool replace_outlier = (i != outlier_id && index.hnsw.neighbors[j] == outlier_id);
                const bool fill_empty = (level == 0 && index.hnsw.neighbors[j] < 0);
                if (replace_outlier || fill_empty) {
                    for (int cand = 0; cand < rows; ++cand) {
                        if (cand != i && cand != outlier_id && index.hnsw.levels[cand] > level &&
                            existing.insert(cand).second) {
                            index.hnsw.neighbors[j] = cand;
                            break;
                        }
                    }
                }
            }
        }
    }
    RequireValidGraph(index, true);

    REQUIRE(ReachableAtLevel(index, 0)[outlier_id] == 0);
    REQUIRE(index.repair_graph_connectivity() >= 1);
    RequireValidGraph(index, true);
    auto after = ReachableAtLevel(index, 0);
    REQUIRE(std::all_of(after.begin(), after.end(), [](uint8_t v) { return v == 1; }));

    faiss::cppcontrib::knowhere::SearchParametersHNSW params;
    params.efSearch = 50;
    std::vector<float> dis(10);
    std::vector<faiss::idx_t> ids(10);
    index.search(1, data.data() + outlier_id * dim, 10, dis.data(), ids.data(), &params);
    REQUIRE(ids[0] == outlier_id);
    REQUIRE(index.repair_graph_connectivity() == 0);

    faiss::cppcontrib::knowhere::IndexHNSWFlat empty(dim, 8, faiss::METRIC_L2);
    REQUIRE(empty.repair_graph_connectivity() == 0);

    faiss::cppcontrib::knowhere::IndexHNSWFlat single(dim, 8, faiss::METRIC_L2);
    single.add(1, data.data());
    REQUIRE(single.repair_graph_connectivity() == 0);

    faiss::cppcontrib::knowhere::IndexHNSWFlat no_level0(dim, 8, faiss::METRIC_L2);
    no_level0.init_level0 = false;
    no_level0.add(32, data.data());
    REQUIRE(no_level0.repair_graph_connectivity() == 0);
}

TEST_CASE("FAISS HNSW AddInternal repairs graphs across Knowhere variants", "[faiss_hnsw][graph_repair]") {
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
#ifdef KNOWHERE_WITH_CARDINAL
    const std::string hnsw_name = "HNSW_DEPRECATED";
#else
    const std::string hnsw_name = knowhere::IndexEnum::INDEX_HNSW;
#endif
    constexpr int rows = 600, outlier_id = 16;
    auto check_build = [&](const std::string& type, int dim, knowhere::Json conf,
                           const knowhere::BitsetView& bitset = nullptr,
                           const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>* scalar = nullptr) {
        auto data = GenOutlierData(rows, dim, outlier_id, 2005);
        auto base = knowhere::GenDataSet(rows, dim, data.data());
        auto query = knowhere::GenDataSet(1, dim, data.data() + outlier_id * dim);
        if (scalar != nullptr) {
            base->Set(knowhere::meta::SCALAR_INFO, *scalar);
        }
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(type, version).value();
        REQUIRE(idx.Build(base, conf) == knowhere::Status::success);
        auto res = idx.Search(query, conf, bitset);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetIds()[0] == outlier_id);
    };

    check_build(hnsw_name, 4,
                {{"dim", 4}, {"metric_type", "L2"}, {"M", 16}, {"efConstruction", 360}, {"k", 10}, {"ef", 50}});
    check_build(hnsw_name, 4,
                {{"dim", 4}, {"metric_type", "COSINE"}, {"M", 16}, {"efConstruction", 128}, {"k", 10}, {"ef", 50}});

    std::vector<std::vector<uint32_t>> groups(2);
    std::vector<uint8_t> bits((rows + 7) / 8, 0xff);
    for (uint32_t i = 0; i < rows; ++i) {
        groups[i < 300 ? 0 : 1].push_back(i);
        if (i < 300) {
            bits[i >> 3] &= static_cast<uint8_t>(~(1U << (i & 7)));
        }
    }
    const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info = {{0, groups}};
    check_build(hnsw_name, 4,
                {{"dim", 4},
                 {"metric_type", "L2"},
                 {"M", 16},
                 {"efConstruction", 128},
                 {"k", 10},
                 {"ef", 50},
                 {knowhere::indexparam::PARTITION_KEY_ISOLATION_MIN_ROWS, 128}},
                knowhere::BitsetView(bits.data(), rows, rows - 300), &scalar_info);

    check_build(knowhere::IndexEnum::INDEX_HNSW_SQ, 4,
                {{"dim", 4},
                 {"metric_type", "L2"},
                 {"sq_type", "SQ8"},
                 {"refine", true},
                 {"refine_type", "FLAT"},
                 {"M", 16},
                 {"efConstruction", 128},
                 {"k", 10},
                 {"ef", 50}});
    check_build(knowhere::IndexEnum::INDEX_HNSW_PQ, 16,
                {{"dim", 16},
                 {"metric_type", "L2"},
                 {"M", 16},
                 {"efConstruction", 128},
                 {"m", 4},
                 {"nbits", 8},
                 {"k", 10},
                 {"ef", 50}});
    check_build(knowhere::IndexEnum::INDEX_HNSW_PRQ, 16,
                {{"dim", 16},
                 {"metric_type", "L2"},
                 {"M", 16},
                 {"efConstruction", 128},
                 {"m", 4},
                 {"prq_num", 2},
                 {"nbits", 4},
                 {"k", 10},
                 {"ef", 50}});
    check_build(knowhere::IndexEnum::INDEX_HNSW_RABITQ, 64,
                {{"dim", 64},
                 {"metric_type", "L2"},
                 {"M", 16},
                 {"efConstruction", 128},
                 {"rbq_bits", 8},
                 {"rbq_bits_query", 0},
                 {"k", 10},
                 {"ef", 50}});
}
