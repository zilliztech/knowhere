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

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/sparse/inverted_index.h"
#include "index/sparse/inverted_index_build.h"
#include "index/sparse/inverted_index_format.h"
#include "index/sparse/sindi_bm25_u4.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/context.h"
#include "knowhere/index/index_factory.h"
#include "simd/hook.h"
#include "utils.h"

void
WriteBinaryToFile(const std::string& filename, const knowhere::BinaryPtr binary) {
    auto data = binary->data.get();
    auto size = binary->size;
    // if tmp_file already exists, remove it
    std::remove(filename.c_str());
    std::ofstream out(filename, std::ios::binary);
    out.write((const char*)data, size);
    out.close();
}

namespace {

struct SparseQuantIndexFile {
    char path[64] = "/tmp/knowhere_sparse_quant_XXXXXX";

    explicit SparseQuantIndexFile(const knowhere::BinaryPtr& binary) {
        const auto fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
        REQUIRE(file.good());
    }

    ~SparseQuantIndexFile() {
        std::remove(path);
    }
};

struct SparseIndexSections {
    uint32_t nr_inner_dims;
    std::vector<knowhere::sparse::inverted::InvertedIndexSectionHeader> section_headers;
};

SparseIndexSections
ReadSparseIndexSections(const knowhere::BinaryPtr& binary) {
    REQUIRE(binary != nullptr);

    knowhere::MemoryIOReader reader(binary->data.get(), binary->size);
    uint32_t file_format_version = 0;
    uint32_t nr_inner_dims = 0;
    uint32_t nr_sections = 0;

    reader.read(&file_format_version, sizeof(uint32_t));
    REQUIRE(file_format_version == knowhere::sparse::inverted::kInvertedIndexFileFormatVersion);
    reader.advance(sizeof(uint32_t) * 2);
    reader.read(&nr_inner_dims, sizeof(uint32_t));
    reader.advance(sizeof(knowhere::sparse::inverted::InvertedIndexQuantType) +
                   knowhere::sparse::inverted::kInvertedIndexHeaderReservedBytes);
    reader.read(&nr_sections, sizeof(uint32_t));

    return {nr_inner_dims, knowhere::sparse::inverted::read_section_headers(reader, nr_sections)};
}

const knowhere::sparse::inverted::InvertedIndexSectionHeader*
FindSection(const SparseIndexSections& sections, knowhere::sparse::inverted::InvertedIndexSectionType type) {
    return knowhere::sparse::inverted::find_section_header(sections.section_headers, type);
}

}  // namespace

TEST_CASE("Test Mem Sparse Index With Float Vector", "[float metrics]") {
    auto [nb, dim, doc_sparsity, query_sparsity] = GENERATE(table<int32_t, int32_t, float, float>({
        // 300 dim, avg doc nnz 12, avg query nnz 9
        {2000, 300, 0.95, 0.97},
        // 300 dim, avg doc nnz 9, avg query nnz 3
        {2000, 300, 0.97, 0.99},
        // 3000 dim, avg doc nnz 90, avg query nnz 30
        {2000, 3000, 0.97, 0.99},
    }));
    auto topk = 5;
    int64_t nq = 10;

    auto metric = GENERATE(knowhere::metric::IP, knowhere::metric::BM25);

    auto inverted_index_algo = GENERATE("TAAT_NAIVE", "DAAT_WAND", "DAAT_MAXSCORE");

    auto drop_ratio_search = metric == knowhere::metric::BM25 ? GENERATE(0.0, 0.1) : GENERATE(0.0, 0.3);

    auto version = GenTestVersionList();

    auto base_gen = [=, dim = dim]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::BM25_K1] = 1.2;
        json[knowhere::meta::BM25_B] = 0.75;
        json[knowhere::meta::BM25_AVGDL] = 100;
        return json;
    };

    auto sparse_inverted_index_gen = [base_gen, drop_ratio_search = drop_ratio_search,
                                      inverted_index_algo = inverted_index_algo]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::DROP_RATIO_SEARCH] = drop_ratio_search;
        json[knowhere::indexparam::INVERTED_INDEX_ALGO] = inverted_index_algo;
        return json;
    };

    auto sparse_dataset_gen = [&](int nr, int dim, float sparsity) -> knowhere::DataSetPtr {
        if (metric == knowhere::metric::BM25) {
            return GenSparseDataSetWithMaxVal(nr, dim, sparsity, 256, true);
        } else {
            return GenSparseDataSet(nr, dim, sparsity);
        }
    };

    auto train_ds = sparse_dataset_gen(nb, dim, doc_sparsity);
    auto query_ds = sparse_dataset_gen(nq, dim + 20, query_sparsity);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric}, {knowhere::meta::TOPK, topk},      {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},        {knowhere::meta::BM25_AVGDL, 100},
    };

    auto check_distance_decreasing = [](const knowhere::DataSet& ds) {
        auto nq = ds.GetRows();
        auto k = ds.GetDim();
        auto* distances = ds.GetDistance();
        auto* ids = ds.GetIds();
        for (auto i = 0; i < nq; ++i) {
            for (auto j = 0; j < k - 1; ++j) {
                if (ids[i * k + j] == -1 || ids[i * k + j + 1] == -1) {
                    break;
                }
                REQUIRE(distances[i * k + j] >= distances[i * k + j + 1]);
            }
        }
    };

    auto check_result_match_filter = [](const knowhere::DataSet& ds, const knowhere::BitsetView& bitset) {
        auto nq = ds.GetRows();
        auto k = ds.GetDim();
        auto* ids = ds.GetIds();
        for (auto i = 0; i < nq; ++i) {
            for (auto j = 0; j < k; ++j) {
                if (ids[i * k + j] == -1) {
                    break;
                }
                REQUIRE(!bitset.test(ids[i * k + j]));
            }
        }
    };

    SECTION("Test Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, sparse_inverted_index_gen),
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_WAND, sparse_inverted_index_gen),
        }));
        auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, conf, nullptr);
        check_distance_decreasing(*gt.value());

        auto use_mmap = GENERATE(true, false);
        auto tmp_file = "/tmp/knowhere_sparse_inverted_index_test";
        {
            auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
            auto cfg_json = gen().dump();
            CAPTURE(name, cfg_json);
            knowhere::Json json = knowhere::Json::parse(cfg_json);
            REQUIRE(idx.Type() == name);
            REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
            REQUIRE(idx.Size() > 0);
            REQUIRE(idx.Count() == nb);
            REQUIRE(idx.HasRawData(metric) ==
                    knowhere::IndexStaticFaced<knowhere::sparse_u32_f32>::HasRawData(name, version, json));

            knowhere::BinarySet bs;
            REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
            if (use_mmap) {
                WriteBinaryToFile(tmp_file, bs.GetByName(idx.Type()));
                REQUIRE(idx.DeserializeFromFile(tmp_file, json) == knowhere::Status::success);
            } else {
                REQUIRE(idx.Deserialize(bs, json) == knowhere::Status::success);
            }

            auto results = idx.Search(query_ds, json, nullptr);
            REQUIRE(results.has_value());
            float recall = GetKNNRecall(*gt.value(), *results.value());
            check_distance_decreasing(*results.value());
            auto drop_ratio_search = json[knowhere::indexparam::DROP_RATIO_SEARCH].get<float>();
            if (drop_ratio_search == 0) {
                REQUIRE(recall == 1);
            } else {
                // most test cases are above 0.95, only a few between 0.9 and 0.95
                REQUIRE(recall >= 0.85);
            }
            // idx to destruct and munmap
        }
        if (use_mmap) {
            REQUIRE(std::remove(tmp_file) == 0);
        }
    }

    SECTION("Test Search with Bitset") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, sparse_inverted_index_gen),
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_WAND, sparse_inverted_index_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        REQUIRE(idx.Size() > 0);
        REQUIRE(idx.Count() == nb);

        auto gen_bitset_fn = GENERATE(GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet);
        auto bitset_percentages = GENERATE(0.4f, 0.9f);

        auto bitset_data = gen_bitset_fn(nb, bitset_percentages * nb);
        knowhere::BitsetView bitset(bitset_data.data(), nb);
        auto filter_gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, conf, bitset);
        check_result_match_filter(*filter_gt.value(), bitset);

        auto results = idx.Search(query_ds, json, bitset);
        check_result_match_filter(*results.value(), bitset);

        REQUIRE(results.has_value());
        float recall = GetKNNRecall(*filter_gt.value(), *results.value());
        check_distance_decreasing(*results.value());

        auto drop_ratio_search = json[knowhere::indexparam::DROP_RATIO_SEARCH].get<float>();
        if (drop_ratio_search == 0) {
            REQUIRE(recall == 1);
        } else {
            REQUIRE(recall >= 0.8);
        }
    }

    SECTION("Test Sparse Iterator with Bitset") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, sparse_inverted_index_gen),
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_WAND, sparse_inverted_index_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        REQUIRE(idx.Size() > 0);
        REQUIRE(idx.Count() == nb);

        auto gen_bitset_fn = GENERATE(GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet);
        auto bitset_percentages = GENERATE(0.4f, 0.9f);

        auto bitset_data = gen_bitset_fn(nb, bitset_percentages * nb);
        knowhere::BitsetView bitset(bitset_data.data(), nb);
        auto iterators_or = idx.AnnIterator(query_ds, json, bitset);
        REQUIRE(iterators_or.has_value());
        auto& iterators = iterators_or.value();
        REQUIRE(iterators.size() == (size_t)nq);

        int count = 0;
        int out_of_order = 0;
        for (int i = 0; i < nq; ++i) {
            auto& iter = iterators[i];
            float prev_dist = std::numeric_limits<float>::max();
            while (iter->HasNext().value()) {
                auto [id, dist] = iter->Next().value();
                REQUIRE(!bitset.test(id));
                count++;
                if (prev_dist < dist) {
                    out_of_order++;
                }
                prev_dist = dist;
            }
        }
        // less than 5% of the distances are out of order.
        REQUIRE(out_of_order * 20 <= count);
    }

    SECTION("Test Sparse Range Search") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, sparse_inverted_index_gen),
            make_tuple(knowhere::IndexEnum::INDEX_SPARSE_WAND, sparse_inverted_index_gen),
        }));

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
        REQUIRE(idx.Size() > 0);
        REQUIRE(idx.Count() == nb);

        auto [radius, range_filter] = metric == knowhere::metric::BM25 ? GENERATE(table<float, float>({
                                                                             {80.0, 100.0},
                                                                             {100.0, 200.0},
                                                                         }))
                                                                       : GENERATE(table<float, float>({
                                                                             {0.5, 1},
                                                                             {1, 1.5},
                                                                         }));

        json[knowhere::meta::RADIUS] = radius;
        json[knowhere::meta::RANGE_FILTER] = range_filter;

        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.has_value());

        auto gt =
            knowhere::BruteForce::RangeSearch<knowhere::sparse::SparseRow<float>>(train_ds, query_ds, json, nullptr);
        REQUIRE(gt.has_value());

        auto ids = results.value()->GetIds();
        auto lims = results.value()->GetLims();
        auto distances = results.value()->GetDistance();
        // any distance must be in range
        for (size_t i = 0; i < lims[nq]; ++i) {
            REQUIRE(distances[i] >= radius);
            REQUIRE(distances[i] <= range_filter);
        }

        auto ids_gt = gt.value()->GetIds();
        auto lims_gt = gt.value()->GetLims();
        auto distances_gt = gt.value()->GetDistance();
        // any distance must be in range
        for (size_t i = 0; i < lims_gt[nq]; ++i) {
            REQUIRE(distances_gt[i] > radius);
            REQUIRE(distances_gt[i] <= range_filter);
        }

        int actual_count = 0;
        int gt_count = 0;

        for (int i = 0; i < nq; ++i) {
            gt_count += lims_gt[i + 1] - lims_gt[i];

            std::unordered_set<int64_t> gt_ids;
            for (size_t j = lims_gt[i]; j < lims_gt[i + 1]; ++j) {
                gt_ids.insert(ids_gt[j]);
            }
            for (size_t j = lims[i]; j < lims[i + 1]; ++j) {
                if (gt_ids.find(ids[j]) != gt_ids.end()) {
                    actual_count++;
                }
            }
        }
        // most above 0.95, only a few between 0.9 and 0.83
        REQUIRE(actual_count * 1.0f / gt_count >= 0.83);
    }
}

TEST_CASE("Sparse automatic and explicit bulk windows match brute force", "[sparse][bulk]") {
    constexpr int64_t window_size = 1 << 12;
    constexpr int64_t tail_size = 907;
    constexpr int64_t nb = window_size + tail_size;
    constexpr int64_t nq = 2;
    const int64_t dim = GENERATE(8, 64);
    constexpr int64_t topk = 3;
    constexpr int64_t boundary_doc_ids[] = {window_size - 1, window_size, nb - 1};
    static_assert(nb > window_size);
    static_assert(tail_size > 0 && tail_size < window_size);

    const auto metric = GENERATE(knowhere::metric::IP, knowhere::metric::BM25);
    const auto filter_ratio = GENERATE(0.0f, 0.5f, 0.9f);
    const auto codec = GENERATE("block_streamvbyte", "block_adaptive");
    CAPTURE(metric, filter_ratio, codec, dim);

    // Every document occurs on two high-impact posting lists. The remaining terms rotate across documents,
    // exercising essential-partition shrink. The three dense documents make both sides
    // of the 4096 boundary and the final document mandatory top-k hits.
    std::vector<std::map<int32_t, float>> train_data(nb);
    for (int64_t doc_id = 0; doc_id < nb; ++doc_id) {
        train_data[doc_id][0] = 2.0f;
        train_data[doc_id][1] = 1.0f;
        train_data[doc_id][2 + doc_id % (dim - 2)] = 1.0f;
    }
    for (const auto doc_id : boundary_doc_ids) {
        for (int32_t d = 2; d < dim; ++d) {
            train_data[doc_id][d] = 1.0f;
        }
    }

    std::vector<std::map<int32_t, float>> query_data(nq);
    for (int32_t d = 0; d < dim; ++d) {
        query_data[0][d] = 1.0f;
        query_data[1][d] = d % 2 == 0 ? 1.1f : 0.9f;
    }

    auto train_ds = GenSparseDataSet(train_data, dim);
    auto query_ds = GenSparseDataSet(query_data, dim);
    const auto* queries = static_cast<const knowhere::sparse::SparseRow<float>*>(query_ds->GetTensor());
    for (int64_t i = 0; i < nq; ++i) {
        REQUIRE(queries[i].size() == static_cast<size_t>(dim));
    }

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "BLOCK_MAX_MAXSCORE";
    build_json["inverted_index_codec"] = codec;
    build_json["block_max_block_size"] = 64;
    build_json[knowhere::meta::BM25_K1] = 1.2;
    build_json[knowhere::meta::BM25_B] = 0.75;
    build_json[knowhere::meta::BM25_AVGDL] = 100;

    knowhere::Json search_json = build_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::indexparam::SEARCH_ALGO] = "DAAT_MAXSCORE";
    search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.05;

    std::vector<uint8_t> bitset_data;
    knowhere::BitsetView bitset;
    if (filter_ratio > 0) {
        bitset_data = GenerateBitsetWithRandomTbitsSet(nb, static_cast<size_t>(filter_ratio * nb));
        // Keep the targeted boundary documents visible at every filter ratio.
        for (const auto doc_id : boundary_doc_ids) {
            bitset_data[doc_id / 8] &= static_cast<uint8_t>(~(uint8_t{1} << (doc_id % 8)));
        }
        bitset = knowhere::BitsetView(bitset_data.data(), nb);
    }

    auto expected = knowhere::BruteForce::SearchSparse(train_ds, query_ds, search_json, bitset);
    REQUIRE(expected.has_value());
    auto contains_doc = [&](const knowhere::DataSet& result, int64_t query_id, int64_t doc_id) {
        const auto* ids = result.GetIds() + query_id * topk;
        return std::find(ids, ids + topk, doc_id) != ids + topk;
    };
    for (int64_t query_id = 0; query_id < nq; ++query_id) {
        for (const auto doc_id : boundary_doc_ids) {
            REQUIRE(contains_doc(*expected.value(), query_id, doc_id));
        }
    }

    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                     .value();
    REQUIRE(index.Build(train_ds, build_json) == knowhere::Status::success);
    for (const std::string search_algo : {"DAAT_MAXSCORE", "BLOCK_MAX_MAXSCORE"}) {
        for (const int32_t bulk_query_nnz_threshold : {-1, 0, static_cast<int32_t>(dim + 1)}) {
            CAPTURE(search_algo, bulk_query_nnz_threshold);
            search_json[knowhere::indexparam::SEARCH_ALGO] = search_algo;
            if (bulk_query_nnz_threshold < 0) {
                search_json.erase(knowhere::indexparam::BULK_QUERY_NNZ_THRESHOLD);
            } else {
                search_json[knowhere::indexparam::BULK_QUERY_NNZ_THRESHOLD] = bulk_query_nnz_threshold;
            }
            auto actual = index.Search(query_ds, search_json, bitset);
            REQUIRE(actual.has_value());
            REQUIRE(GetKNNRecall(*expected.value(), *actual.value()) >= 0.99f);
            for (int64_t query_id = 0; query_id < nq; ++query_id) {
                for (const auto doc_id : boundary_doc_ids) {
                    REQUIRE(contains_doc(*actual.value(), query_id, doc_id));
                }
            }
        }
    }
}

TEST_CASE("Test Mem Sparse Index Handle Empty Vector", "[float metrics]") {
    auto [base_data, has_first_result] = GENERATE(table<std::vector<std::map<int32_t, float>>, bool>(
        {{std::vector<std::map<int32_t, float>>{
              {{1, 1.1f}, {2, 2.2f}, {6, 3.3f}},
              {},          // explicitly empty row
              {{5, 0.0f}}  // implicitly empty row
          },
          true},
         {std::vector<std::map<int32_t, float>>{{{1, 0.0f}}, {{3, 0.0f}}, {{5, 0.0f}}}, false},
         {std::vector<std::map<int32_t, float>>{{{1, 0.0f}}, {{3, 0.0f}}, {}}, false},
         {std::vector<std::map<int32_t, float>>{{}, {}, {}}, false}}));

    auto dim = 7;
    const auto train_ds = GenSparseDataSet(base_data, dim);

    auto topk = 5;

    auto metric = GENERATE(knowhere::metric::IP, knowhere::metric::BM25);
    auto version = GenTestVersionList();

    auto drop_ratio_search = GENERATE(0.0, 0.6);

    auto base_gen = [=, dim = dim, drop_ratio_search = drop_ratio_search]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::BM25_K1] = 1.2;
        json[knowhere::meta::BM25_B] = 0.75;
        json[knowhere::meta::BM25_AVGDL] = 100;
        json[knowhere::indexparam::DROP_RATIO_SEARCH] = drop_ratio_search;
        return json;
    };

    auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
        std::make_tuple(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, base_gen),
        std::make_tuple(knowhere::IndexEnum::INDEX_SPARSE_WAND, base_gen),
    }));

    // query data must be constructed to match base_data and has_first_result:
    // if has_first_result is true, only q0 should find doc 0; otherwise, no query should find any neighbor.
    std::vector<std::map<int32_t, float>> query_data = {{{1, 1.1f}}, {{5, 1.1f}}, {}};
    const auto query_ds = GenSparseDataSet(query_data, dim);

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    auto cfg_json = gen().dump();
    CAPTURE(name, cfg_json);
    knowhere::Json json = knowhere::Json::parse(cfg_json);
    REQUIRE(idx.Type() == name);
    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
    REQUIRE(idx.Size() > 0);

    knowhere::BinarySet bs;
    REQUIRE(idx.Serialize(bs) == knowhere::Status::success);

    auto use_mmap = GENERATE(false, true);
    auto tmp_file = "/tmp/knowhere_sparse_inverted_index_test";

    if (use_mmap) {
        WriteBinaryToFile(tmp_file, bs.GetByName(idx.Type()));
        REQUIRE(idx.DeserializeFromFile(tmp_file, json) == knowhere::Status::success);
    } else {
        REQUIRE(idx.Deserialize(bs, json) == knowhere::Status::success);
    }

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric}, {knowhere::meta::TOPK, topk},      {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},        {knowhere::meta::BM25_AVGDL, 100},
    };

    SECTION("Test Search") {
        auto check_result = [&, has_first_result = has_first_result](const knowhere::DataSet& ds) {
            auto nq = ds.GetRows();
            auto k = ds.GetDim();
            auto* ids = ds.GetIds();
            REQUIRE(ids[0] == (has_first_result ? 0 : -1));
            for (auto i = 1; i < nq * k; ++i) {
                REQUIRE(ids[i] == -1);
            }
        };
        auto bf_res = knowhere::BruteForce::SearchSparse(train_ds, query_ds, conf, nullptr);
        REQUIRE(bf_res.has_value());
        check_result(*bf_res.value());

        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        check_result(*results.value());
    }

    SECTION("Test RangeSearch") {
        auto check_result = [&, has_first_result = has_first_result](const knowhere::DataSet& ds) {
            auto lims = ds.GetLims();
            auto* ids = ds.GetIds();
            if (has_first_result) {
                REQUIRE(lims[0] == 0);
                REQUIRE(lims[1] == 1);
                REQUIRE(ids[0] == 0);
                REQUIRE(lims[2] == 1);
                REQUIRE(lims[3] == 1);
            } else {
                // if no result found, lims should be all 0, ids and distances should point at 0-element array instead
                // of all -1, thus cannot be checked.
                REQUIRE(lims[0] == 0);
                REQUIRE(lims[1] == 0);
                REQUIRE(lims[2] == 0);
                REQUIRE(lims[3] == 0);
            }
        };
        json[knowhere::meta::RADIUS] = 0.0f;
        json[knowhere::meta::RANGE_FILTER] = 10000.0f;

        auto bf_res =
            knowhere::BruteForce::RangeSearch<knowhere::sparse::SparseRow<float>>(train_ds, query_ds, json, nullptr);
        REQUIRE(bf_res.has_value());
        check_result(*bf_res.value());

        auto results = idx.RangeSearch(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        check_result(*results.value());
    }
}

TEST_CASE("Test Mem Sparse Index CC", "[float metrics]") {
    std::atomic<int32_t> value_base(0);
    // each time a new batch of vectors are generated, the base value is increased by 1.
    // also the sparse vectors are all full, so newly generated vectors are guaranteed
    // to have larger IP than old vectors.
    auto doc_vector_gen = [&](int32_t nb, int32_t dim) {
        auto base = value_base.fetch_add(1);
        std::vector<std::map<int32_t, float>> data(nb);
        for (int32_t i = 0; i < nb; ++i) {
            for (int32_t j = 0; j < dim; ++j) {
                data[i][j] = base + static_cast<float>(rand()) / RAND_MAX * 0.8 + 0.1;
            }
        }
        return GenSparseDataSet(data, dim);
    };

    auto nb = 1000;
    auto dim = 30;
    auto topk = 50;
    int64_t nq = 100;

    auto query_ds = doc_vector_gen(nq, dim);

    auto inverted_index_algo =
        GENERATE("TAAT_NAIVE", "DAAT_WAND", "DAAT_MAXSCORE", "BLOCK_MAX_MAXSCORE", "BLOCK_MAX_WAND");

    auto drop_ratio_search = GENERATE(0.0, 0.3);

    auto metric = GENERATE(knowhere::metric::IP);
    auto version = GenTestVersionList();

    auto base_gen = [=, dim = dim]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::BM25_K1] = 1.2;
        json[knowhere::meta::BM25_B] = 0.75;
        json[knowhere::meta::BM25_AVGDL] = 100;
        return json;
    };

    auto sparse_inverted_index_gen = [base_gen, drop_ratio_search = drop_ratio_search,
                                      inverted_index_algo = inverted_index_algo]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::DROP_RATIO_SEARCH] = drop_ratio_search;
        json[knowhere::indexparam::INVERTED_INDEX_ALGO] = inverted_index_algo;
        return json;
    };

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric}, {knowhere::meta::TOPK, topk},      {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},        {knowhere::meta::BM25_AVGDL, 100},
    };

    // since all newly inserted vectors are guaranteed to have larger IP than old vectors,
    // the result ids of each search requests shoule be from the same batch of inserted vectors.
    auto check_result = [&](const knowhere::DataSet& ds) {
        auto nq = ds.GetRows();
        auto k = ds.GetDim();
        auto* ids = ds.GetIds();
        auto expected_id_base = ids[0] / nb;
        for (auto i = 0; i < nq; ++i) {
            for (auto j = 0; j < k; ++j) {
                auto base = ids[i * k + j] / nb;
                if (base != expected_id_base) {
                    throw std::runtime_error("id base mismatch at i=" + std::to_string(i) + " j=" + std::to_string(j) +
                                             ": got " + std::to_string(base) + " expected " +
                                             std::to_string(expected_id_base));
                }
            }
        }
    };

    auto test_time = 2;

    using std::make_tuple;
    auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
        make_tuple(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, sparse_inverted_index_gen),
        make_tuple(knowhere::IndexEnum::INDEX_SPARSE_WAND_CC, sparse_inverted_index_gen),
    }));

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    auto cfg_json = gen().dump();
    CAPTURE(name, cfg_json);
    knowhere::Json json = knowhere::Json::parse(cfg_json);
    REQUIRE(idx.Type() == name);
    // build the index with some initial data
    auto train_ds = doc_vector_gen(nb, dim);
    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

    auto add_task = [&]() {
        auto start = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count() <
               test_time) {
            auto doc_ds = doc_vector_gen(nb, dim);
            auto res = idx.Add(doc_ds, json);
            if (res != knowhere::Status::success) {
                throw std::runtime_error("Add failed with status " + std::to_string(static_cast<int>(res)));
            }
        }
    };

    auto search_task = [&]() {
        auto start = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count() <
               test_time) {
            auto results = idx.Search(query_ds, json, nullptr);
            if (!results.has_value()) {
                throw std::runtime_error("Search returned no value");
            }
            check_result(*results.value());
        }
    };

    SECTION("Test Search") {
        std::vector<std::future<void>> task_list;
        for (int thread = 0; thread < 5; thread++) {
            task_list.push_back(std::async(std::launch::async, search_task));
        }
        task_list.push_back(std::async(std::launch::async, add_task));
        for (auto& task : task_list) {
            REQUIRE_NOTHROW(task.get());
        }
    }

    SECTION("Test GetVectorByIds") {
        std::vector<int64_t> ids = {0, 1, 2};
        REQUIRE(idx.HasRawData(metric) ==
                knowhere::IndexStaticFaced<knowhere::sparse_u32_f32>::HasRawData(name, version, json));
        auto results = idx.GetVectorByIds(GenIdsDataSet(3, ids));
        REQUIRE(results.has_value());
        auto xb = (knowhere::sparse::SparseRow<float>*)train_ds->GetTensor();
        auto res_data = (knowhere::sparse::SparseRow<float>*)results.value()->GetTensor();
        for (int i = 0; i < 3; ++i) {
            const auto& truth_row = xb[i];
            const auto& res_row = res_data[i];
            REQUIRE(truth_row.size() == res_row.size());
            for (size_t j = 0; j < truth_row.size(); ++j) {
                REQUIRE(truth_row[j] == res_row[j]);
            }
        }
    }
}

TEST_CASE("Test Sparse Index Codec and Algo Combinations", "[sparse]") {
    auto nb = 1000;
    auto dim = 1000;
    auto topk = 10;
    auto nq = 5;
    auto doc_sparsity = 0.98f;
    auto query_sparsity = 0.99f;

    auto metric = GENERATE(std::string(knowhere::metric::IP), std::string(knowhere::metric::BM25));
    auto version = GenTestVersionList();

    // Test different codecs
    auto inverted_index_codec = GENERATE(std::string("block_streamvbyte"), std::string("block_maskedvbyte"),
                                         std::string("block_adaptive"), std::string("default"));

    // Test different build algorithms (which also test metadata generation)
    auto inverted_index_algo =
        GENERATE(std::string("DAAT_MAXSCORE"), std::string("BLOCK_MAX_MAXSCORE"), std::string("BLOCK_MAX_WAND"));

    // Test different search algorithms
    auto search_algo = GENERATE(std::string("INHERIT"), std::string("DAAT_WAND"), std::string("BLOCK_MAX_WAND"),
                                std::string("TAAT_NAIVE"));

    auto sparse_dataset_gen = [&](int nr, int dim, float sparsity) -> knowhere::DataSetPtr {
        if (metric == knowhere::metric::BM25) {
            return GenSparseDataSetWithMaxVal(nr, dim, sparsity, 256, true);
        } else {
            return GenSparseDataSet(nr, dim, sparsity);
        }
    };

    auto train_ds = sparse_dataset_gen(nb, dim, doc_sparsity);
    auto query_ds = sparse_dataset_gen(nq, dim, query_sparsity);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = inverted_index_algo;
    if (inverted_index_codec != "default") {
        build_json["inverted_index_codec"] = inverted_index_codec;
    }
    build_json["block_max_block_size"] = 64;  // smaller block size for testing
    build_json[knowhere::meta::BM25_K1] = 1.2;
    build_json[knowhere::meta::BM25_B] = 0.75;
    build_json[knowhere::meta::BM25_AVGDL] = 50;

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = metric;
    search_json[knowhere::indexparam::SEARCH_ALGO] = search_algo;
    search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;
    search_json[knowhere::meta::BM25_AVGDL] = 50;

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, build_json, nullptr);

    SECTION("Basic Build and Search") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        auto results = idx.Search(query_ds, search_json, nullptr);
        if (results.has_value()) {
            float recall = GetKNNRecall(*gt.value(), *results.value());
            REQUIRE(recall >= 0.99);
        } else {
            // Some combinations of build_algo and search_algo are incompatible
            // e.g. searching with BLOCK_MAX_WAND on an index built without block max scores
            if (inverted_index_algo == "DAAT_MAXSCORE" &&
                (search_algo == "BLOCK_MAX_WAND" || search_algo == "BLOCK_MAX_MAXSCORE")) {
                REQUIRE(results.error() == knowhere::Status::invalid_value_in_json);
            } else {
                REQUIRE(results.has_value());
            }
        }
    }

    SECTION("Serialization and Encoding Detection") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);

        // Deserialization should automatically detect the encoding used
        auto idx_new = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();

        // Use a config that DOES NOT specify codec, to test auto-detection
        knowhere::Json load_json = build_json;
        load_json.erase("inverted_index_codec");

        REQUIRE(idx_new.Deserialize(bs, load_json) == knowhere::Status::success);

        auto results = idx_new.Search(query_ds, search_json, nullptr);
        if (results.has_value()) {
            float recall = GetKNNRecall(*gt.value(), *results.value());
            REQUIRE(recall >= 0.99);
        } else {
            // Some combinations of build_algo and search_algo are incompatible
            if (inverted_index_algo == "DAAT_MAXSCORE" &&
                (search_algo == "BLOCK_MAX_WAND" || search_algo == "BLOCK_MAX_MAXSCORE")) {
                REQUIRE(results.error() == knowhere::Status::invalid_value_in_json);
            } else {
                REQUIRE(results.has_value());
            }
        }
    }
}

#ifndef KNOWHERE_WITH_CARDINAL
TEST_CASE("Sparse v8 and v9 serialize the legacy flat codec", "[sparse]") {
    const auto version = GENERATE(8, 9);
    const auto dataset = GenSparseDataSet(100, 1000, 0.98f);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = 1000;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "DAAT_MAXSCORE";

    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                     .value();
    REQUIRE(index.Build(dataset, build_json) == knowhere::Status::success);

    knowhere::BinarySet binary_set;
    REQUIRE(index.Serialize(binary_set) == knowhere::Status::success);

    const auto binary = binary_set.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
    const auto sections = ReadSparseIndexSections(binary);
    const auto* posting_lists =
        FindSection(sections, knowhere::sparse::inverted::InvertedIndexSectionType::POSTING_LISTS);
    REQUIRE(posting_lists != nullptr);

    uint32_t encoding = 0;
    std::memcpy(&encoding, binary->data.get() + posting_lists->offset, sizeof(encoding));
    // The v8/v9 wire format defines encoding type 0 as flat.
    REQUIRE(encoding == 0);
}
#endif

TEST_CASE("Sparse v11 defaults to the block adaptive codec", "[sparse]") {
    const auto dataset = GenSparseDataSet(100, 1000, 0.98f);

    auto serialized_encoding = [&](int32_t version, const std::string& codec = "") {
        knowhere::Json build_json;
        build_json[knowhere::meta::DIM] = 1000;
        build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "DAAT_MAXSCORE";
        if (!codec.empty()) {
            build_json["inverted_index_codec"] = codec;
        }

        auto index = knowhere::IndexFactory::Instance()
                         .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                         .value();
        REQUIRE(index.Build(dataset, build_json) == knowhere::Status::success);

        knowhere::BinarySet binary_set;
        REQUIRE(index.Serialize(binary_set) == knowhere::Status::success);

        const auto binary = binary_set.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
        const auto sections = ReadSparseIndexSections(binary);
        const auto* posting_lists =
            FindSection(sections, knowhere::sparse::inverted::InvertedIndexSectionType::POSTING_LISTS);
        REQUIRE(posting_lists != nullptr);

        uint32_t encoding = 0;
        std::memcpy(&encoding, binary->data.get() + posting_lists->offset, sizeof(encoding));
        return static_cast<knowhere::sparse::inverted::InvertedIndexEncoding>(encoding);
    };

    using knowhere::sparse::inverted::InvertedIndexEncoding;
    REQUIRE(serialized_encoding(10) == InvertedIndexEncoding::BLOCK_STREAMVBYTE);
    REQUIRE(serialized_encoding(11) == InvertedIndexEncoding::BLOCK_ADAPTIVE);
    REQUIRE(serialized_encoding(11, "block_streamvbyte") == InvertedIndexEncoding::BLOCK_STREAMVBYTE);
}

TEST_CASE("Sealed BM25 pruning uses the segment average across reloads", "[sparse][avgdl]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    const auto codec = GENERATE(std::string(""), std::string("block_streamvbyte"), std::string("block_adaptive"));
    const bool use_mmap = GENERATE(false, true);
    const auto configured = GENERATE(0, 5, 500);
    const int version = GENERATE(10, 11);
    const float mean = GENERATE(20.0f, 100.0f);
    CAPTURE(codec, use_mmap, configured, version, mean);
    // Include both empty documents in (4 + 36 + 60) / 5. Scaling every length and the
    // query average together leaves all scores unchanged.
    const float scale = mean / 20;
    const auto data =
        GenSparseDataSet({{{0, 1}, {2, 4 * scale - 1}}, {}, {{2, 36 * scale}}, {}, {{1, 1}, {2, 60 * scale - 1}}}, 3);
    const auto query = GenSparseDataSet({{{0, 1}, {1, 3}}}, 3);
    // At 10x the mean row 4 scores 1.75 and beats row 0 (1.67). With a stale load average
    // of 25x the default margin alone would prune row 4 before scoring it.
    const auto longer_avg_query = GenSparseDataSet({{{0, 1}, {1, 1.25f}}}, 3);
    Json cfg{{"metric_type", "BM25"},
             {"dim", 3},
             {"bm25_k1", 1.2},
             {"bm25_b", 0.75},
             {"inverted_index_algo", "BLOCK_MAX_MAXSCORE"},
             {"inverted_index_codec", codec}};
    const auto make_index = [version] {
        return IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version).value();
    };
    if (configured != 0) {
        cfg["bm25_avgdl"] = configured;
    }
    auto built = make_index();
    REQUIRE(built.Build(data, cfg) == Status::success);
    BinarySet bs;
    REQUIRE(built.Serialize(bs) == Status::success);
    const auto blob = bs.GetByName(built.Type());
    uint32_t flags = 0;
    std::memcpy(&flags, blob->data.get() + kInvertedIndexHeaderFlagsOffset, sizeof(flags));
    const uint32_t expected_flags = version == 11 && !codec.empty() ? kInvertedIndexHeaderFlagCompactBlockPosting |
                                                                          kInvertedIndexHeaderFlagHasMergedBlockMax
                                                                    : 0;
    REQUIRE(flags == expected_flags);
    auto* header = blob->data.get() + kInvertedIndexHeaderBm25AvgdlOffset;
    float stored[2];
    std::memcpy(stored, header, sizeof(stored));
    REQUIRE(stored[0] == mean);
    REQUIRE(stored[1] == 0.0f);

    SECTION("The stored average takes precedence over a stale load parameter") {
        cfg["bm25_avgdl"] = 25 * mean;
    }
    SECTION("An old header uses the load parameter, or 100 without one") {
        std::memset(header, 0, sizeof(float));
        if (mean == 100.0f) {
            cfg.erase("bm25_avgdl");
        } else {
            cfg["bm25_avgdl"] = mean;
        }
    }
    SECTION("Reject an average that no build can produce") {
        const float invalid = GENERATE(0.5f, -1.0f, std::numeric_limits<float>::quiet_NaN());
        std::memcpy(header, &invalid, sizeof(invalid));
        REQUIRE(make_index().Deserialize(bs, cfg) == Status::invalid_serialized_index_type);
        return;
    }
    auto loaded = make_index();
    if (use_mmap) {
        SparseQuantIndexFile file(blob);
        cfg["enable_mmap"] = true;
        REQUIRE(loaded.DeserializeFromFile(file.path, cfg) == Status::success);
    } else {
        REQUIRE(loaded.Deserialize(bs, cfg) == Status::success);
    }
    for (const auto algo : {"DAAT_MAXSCORE", "DAAT_WAND", "BLOCK_MAX_MAXSCORE", "BLOCK_MAX_WAND"}) {
        CAPTURE(algo);
        Json search{{"metric_type", "BM25"}, {"bm25_avgdl", mean}, {"k", 1}, {"search_algo", algo}};
        auto result = loaded.Search(query, search, nullptr);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == 4);

        search["bm25_avgdl"] = 10 * mean;
        auto longer_avg_result = loaded.Search(longer_avg_query, search, nullptr);
        REQUIRE(longer_avg_result.has_value());
        REQUIRE(longer_avg_result.value()->GetIds()[0] == 4);
    }
}

TEST_CASE("A sealed BM25 index with mostly empty rows reloads", "[sparse][avgdl]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    const auto codec = GENERATE(std::string(""), std::string("block_adaptive"));
    // The mean length is 0.2. Scorers never use an average below 1.
    const auto data = GenSparseDataSet({{{0, 1}}, {}, {}, {}, {}}, 1);
    Json cfg{{"metric_type", "BM25"}, {"dim", 1}, {"k", 1}, {"bm25_k1", 1.2}, {"bm25_b", 0.75}, {"bm25_avgdl", 100}};
    cfg["inverted_index_codec"] = codec;
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(index.Build(data, cfg) == Status::success);
    BinarySet bs;
    REQUIRE(index.Serialize(bs) == Status::success);
    float stored = 0;
    std::memcpy(&stored, bs.GetByName(index.Type())->data.get() + kInvertedIndexHeaderBm25AvgdlOffset, sizeof(stored));
    REQUIRE(stored == 1.0f);
    REQUIRE(index.Deserialize(bs, cfg) == Status::success);
    auto result = index.Search(GenSparseDataSet({{{0, 1}}}, 1), cfg, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 0);
}

TEST_CASE("Test Sparse Index Dim Max Score Ratio", "[sparse]") {
    auto nb = 1000;
    auto dim = 1000;
    auto topk = 10;
    auto nq = 10;
    auto doc_sparsity = 0.95f;
    auto query_sparsity = 0.95f;

    auto metric = knowhere::metric::IP;
    auto version = GenTestVersionList();

    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "BLOCK_MAX_WAND";

    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                   .value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, build_json, nullptr);

    SECTION("Test dim_max_score_ratio") {
        knowhere::Json search_json;
        search_json[knowhere::meta::TOPK] = topk;
        search_json[knowhere::meta::METRIC_TYPE] = metric;

        // Ratio < 1.0: More aggressive pruning, potentially lower recall but faster
        search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 0.8;
        auto results_aggressive = idx.Search(query_ds, search_json, nullptr);
        REQUIRE(results_aggressive.has_value());
        float recall_aggressive = GetKNNRecall(*gt.value(), *results_aggressive.value());

        // Ratio > 1.0: Less aggressive pruning, higher recall but potentially slower
        search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.2;
        auto results_conservative = idx.Search(query_ds, search_json, nullptr);
        REQUIRE(results_conservative.has_value());
        float recall_conservative = GetKNNRecall(*gt.value(), *results_conservative.value());

        REQUIRE(recall_conservative >= recall_aggressive);
    }
}

TEST_CASE("Test Sparse WAND Index Build and Serialization", "[sparse]") {
    auto nb = 1000;
    auto dim = 1000;
    auto topk = 10;
    auto nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;

    auto metric = GENERATE(std::string(knowhere::metric::IP), std::string(knowhere::metric::BM25));
    auto version = GenTestVersionList();

    auto inverted_index_algo = GENERATE(std::string("DAAT_MAXSCORE"), std::string("BLOCK_MAX_WAND"));

    auto sparse_dataset_gen = [&](int nr, int dim, float sparsity) -> knowhere::DataSetPtr {
        if (metric == knowhere::metric::BM25) {
            return GenSparseDataSetWithMaxVal(nr, dim, sparsity, 256, true);
        } else {
            return GenSparseDataSet(nr, dim, sparsity);
        }
    };

    auto train_ds = sparse_dataset_gen(nb, dim, doc_sparsity);
    auto query_ds = sparse_dataset_gen(nq, dim, query_sparsity);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = inverted_index_algo;
    build_json[knowhere::meta::BM25_K1] = 1.2;
    build_json[knowhere::meta::BM25_B] = 0.75;
    build_json[knowhere::meta::BM25_AVGDL] = 50;

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = metric;
    search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;
    search_json[knowhere::meta::BM25_AVGDL] = 50;

    // Test INDEX_SPARSE_WAND (the WAND-optimized variant)
    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_WAND;

    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, build_json, nullptr);
    REQUIRE(gt.has_value());

    SECTION("Build and search with WAND index") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        auto results = idx.Search(query_ds, search_json, nullptr);
        REQUIRE(results.has_value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.99);
    }

    SECTION("WAND index serialization roundtrip") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);

        auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx2.Deserialize(bs, build_json) == knowhere::Status::success);

        auto results = idx2.Search(query_ds, search_json, nullptr);
        REQUIRE(results.has_value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.99);
    }
}

TEST_CASE("Test Sparse Index Search Algo Override", "[sparse]") {
    // Build with one algorithm, then search with a different compatible one
    auto nb = 1000;
    auto dim = 800;
    auto topk = 10;
    auto nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;
    auto version = GenTestVersionList();

    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    // Build with BLOCK_MAX_WAND to generate all metadata (max scores + block max data)
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "BLOCK_MAX_WAND";

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, build_json, nullptr);
    REQUIRE(gt.has_value());

    // Test that all search algorithms produce correct results on a BLOCK_MAX_WAND-built index
    auto search_algo =
        GENERATE(std::string("INHERIT"), std::string("TAAT_NAIVE"), std::string("DAAT_WAND"),
                 std::string("DAAT_MAXSCORE"), std::string("BLOCK_MAX_WAND"), std::string("BLOCK_MAX_MAXSCORE"));

    CAPTURE(search_algo);

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    search_json[knowhere::indexparam::SEARCH_ALGO] = search_algo;
    search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;

    auto results = idx.Search(query_ds, search_json, nullptr);
    REQUIRE(results.has_value());

    float recall = GetKNNRecall(*gt.value(), *results.value());
    REQUIRE(recall >= 0.99);
}

TEST_CASE("Test Sparse Index Block Size Variations", "[sparse]") {
    auto nb = 1000;
    auto dim = 500;
    auto topk = 10;
    auto nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;
    auto version = GenTestVersionList();

    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    auto gt = knowhere::BruteForce::SearchSparse(
        train_ds, query_ds,
        knowhere::Json({{knowhere::meta::DIM, dim}, {knowhere::meta::METRIC_TYPE, knowhere::metric::IP}}), nullptr);
    REQUIRE(gt.has_value());

    // Test different block sizes for block max algorithms
    auto block_size = GENERATE(32, 64, 128, 256);
    CAPTURE(block_size);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "BLOCK_MAX_WAND";
    build_json["block_max_block_size"] = block_size;

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;

    auto results = idx.Search(query_ds, search_json, nullptr);
    REQUIRE(results.has_value());
    float recall = GetKNNRecall(*gt.value(), *results.value());
    REQUIRE(recall >= 0.99);
}

TEST_CASE("Test Sparse Index Bitset Filtering with Block Max Algos", "[sparse]") {
    auto nb = 1000;
    auto dim = 500;
    auto topk = 5;
    auto nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;
    auto version = GenTestVersionList();

    auto inverted_index_algo =
        GENERATE(std::string("DAAT_MAXSCORE"), std::string("BLOCK_MAX_MAXSCORE"), std::string("BLOCK_MAX_WAND"));

    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = inverted_index_algo;

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    search_json[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;

    // Filter out half of the vectors
    auto filter_count = nb / 2;
    auto bitset_data = GenerateBitsetWithRandomTbitsSet(nb, filter_count);
    knowhere::BitsetView bitset(bitset_data.data(), nb);

    auto results = idx.Search(query_ds, search_json, bitset);
    REQUIRE(results.has_value());

    // Check that filtered IDs are not in results
    auto* ids = results.value()->GetIds();
    auto k = results.value()->GetDim();
    for (int64_t i = 0; i < nq; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            auto id = ids[i * k + j];
            if (id != -1) {
                REQUIRE_FALSE(bitset.test(id));
            }
        }
    }

    // Check that distances are in decreasing order
    auto* distances = results.value()->GetDistance();
    for (int64_t i = 0; i < nq; ++i) {
        for (int64_t j = 0; j < k - 1; ++j) {
            if (ids[i * k + j] == -1 || ids[i * k + j + 1] == -1) {
                break;
            }
            REQUIRE(distances[i * k + j] >= distances[i * k + j + 1]);
        }
    }
}

TEST_CASE("Test Sparse Index Drop Ratio Search", "[sparse]") {
    auto nb = 2000;
    auto dim = 1000;
    auto topk = 10;
    auto nq = 10;
    auto doc_sparsity = 0.95f;
    auto query_sparsity = 0.97f;
    auto version = GenTestVersionList();

    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "DAAT_MAXSCORE";

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, build_json, nullptr);
    REQUIRE(gt.has_value());

    // drop_ratio_search = 0: exact search
    knowhere::Json search_json_exact;
    search_json_exact[knowhere::meta::TOPK] = topk;
    search_json_exact[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    search_json_exact[knowhere::indexparam::DROP_RATIO_SEARCH] = 0.0;
    search_json_exact[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;
    auto results_exact = idx.Search(query_ds, search_json_exact, nullptr);
    REQUIRE(results_exact.has_value());
    float recall_exact = GetKNNRecall(*gt.value(), *results_exact.value());
    REQUIRE(recall_exact >= 0.99);

    // drop_ratio_search > 0: approximate search, recall should still be reasonable
    knowhere::Json search_json_approx;
    search_json_approx[knowhere::meta::TOPK] = topk;
    search_json_approx[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    search_json_approx[knowhere::indexparam::DROP_RATIO_SEARCH] = 0.3;
    search_json_approx[knowhere::meta::DIM_MAX_SCORE_RATIO] = 1.0;
    auto results_approx = idx.Search(query_ds, search_json_approx, nullptr);
    REQUIRE(results_approx.has_value());
    float recall_approx = GetKNNRecall(*gt.value(), *results_approx.value());
    // Approximate search should have lower recall than exact, but still reasonable
    REQUIRE(recall_approx >= 0.5);
    REQUIRE(recall_exact >= recall_approx);
}

TEST_CASE("Test Sparse Index CC Build Add Search", "[sparse]") {
    auto nb = 500;
    auto dim = 500;
    auto topk = 5;
    auto nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;
    auto version = GenTestVersionList();

    auto cc_name = GENERATE(std::string(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC),
                            std::string(knowhere::IndexEnum::INDEX_SPARSE_WAND_CC));

    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    json[knowhere::meta::TOPK] = topk;

    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, json, nullptr);
    REQUIRE(gt.has_value());

    SECTION("Build and search CC index") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(cc_name, version).value();
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.99);
    }

    SECTION("Build then Add more data to CC index") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(cc_name, version).value();
        // Build with initial data first (required for CC indices)
        REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

        // Add more data on top
        auto extra_ds = GenSparseDataSet(100, dim, doc_sparsity);
        REQUIRE(idx.Add(extra_ds, json) == knowhere::Status::success);

        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        // Recall may be slightly different since we added extra data not in gt,
        // but original results should still be findable
        auto* ids = results.value()->GetIds();
        auto k = results.value()->GetDim();
        const auto* queries = static_cast<const knowhere::sparse::SparseRow<float>*>(query_ds->GetTensor());
        for (int64_t i = 0; i < nq; ++i) {
            bool found_valid = false;
            for (int64_t j = 0; j < k; ++j) {
                if (ids[i * k + j] != -1) {
                    found_valid = true;
                    break;
                }
            }
            if (queries[i].size() == 0) {
                REQUIRE_FALSE(found_valid);
            } else {
                REQUIRE(found_valid);
            }
        }
    }
}

TEST_CASE("Test SINDI Sparse Inverted Index CC Build Add Search", "[sparse][sindi]") {
    auto nb = 10;
    auto extra_nb = 4;
    auto dim = 8;
    auto topk = 8;
    auto nq = 3;
    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();

    auto dense_sparse_ds = [](int32_t rows, int32_t dim, float value) {
        std::vector<std::map<int32_t, float>> data(rows);
        for (int32_t i = 0; i < rows; ++i) {
            for (int32_t j = 0; j < dim; ++j) {
                data[i][j] = value;
            }
        }
        return GenSparseDataSet(data, dim);
    };

    auto train_ds = dense_sparse_ds(nb, dim, 1.0f);
    auto query_ds = dense_sparse_ds(nq, dim, 1.0f);

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    json[knowhere::meta::TOPK] = topk;
    json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";
    json[knowhere::indexparam::SEARCH_ALGO] = "SINDI";

    const std::string cc_name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC;
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(cc_name, version).value();
    CAPTURE(cc_name);

    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

    auto extra_ds = dense_sparse_ds(extra_nb, dim, 2.0f);
    REQUIRE(idx.Add(extra_ds, json) == knowhere::Status::success);

    auto results = idx.Search(query_ds, json, nullptr);
    REQUIRE(results.has_value());

    auto* ids = results.value()->GetIds();
    auto k = results.value()->GetDim();
    for (int64_t i = 0; i < nq; ++i) {
        int64_t valid_count = 0;
        for (int64_t j = 0; j < k; ++j) {
            if (ids[i * k + j] != -1) {
                ++valid_count;
            }
        }
        REQUIRE(valid_count == topk);
    }
}

TEST_CASE("Test SINDI Sparse Inverted Index CC Train Multi Add Cross Window Search", "[sparse][sindi]") {
    auto window_size = 1024;
    auto first_nb = window_size;
    auto second_nb = 8;
    auto dim = 8;
    auto topk = 16;
    int64_t nq = 3;
    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();

    auto dense_sparse_ds = [](int32_t rows, int32_t dim, float value) {
        std::vector<std::map<int32_t, float>> data(rows);
        for (int32_t i = 0; i < rows; ++i) {
            for (int32_t j = 0; j < dim; ++j) {
                data[i][j] = value;
            }
        }
        return GenSparseDataSet(data, dim);
    };

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    json[knowhere::meta::TOPK] = topk;
    json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";
    json[knowhere::indexparam::SEARCH_ALGO] = "SINDI";
    json["sindi_window_size"] = window_size;

    const std::string cc_name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC;
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(cc_name, version).value();
    CAPTURE(cc_name);

    auto train_ds = dense_sparse_ds(1, dim, 1.0f);
    REQUIRE(idx.Train(train_ds, json) == knowhere::Status::success);

    auto first_ds = dense_sparse_ds(first_nb, dim, 1.0f);
    REQUIRE(idx.Add(first_ds, json) == knowhere::Status::success);

    auto second_ds = dense_sparse_ds(second_nb, dim, 2.0f);
    REQUIRE(idx.Add(second_ds, json) == knowhere::Status::success);
    REQUIRE(idx.Count() == first_nb + second_nb);

    auto query_ds = dense_sparse_ds(nq, dim, 1.0f);
    auto results = idx.Search(query_ds, json, nullptr);
    REQUIRE(results.has_value());

    auto* ids = results.value()->GetIds();
    auto k = results.value()->GetDim();
    REQUIRE(k == topk);
    for (int64_t i = 0; i < nq; ++i) {
        int64_t valid_count = 0;
        bool found_first_window = false;
        bool found_second_window = false;
        for (int64_t j = 0; j < k; ++j) {
            auto id = ids[i * k + j];
            if (id == -1) {
                continue;
            }
            ++valid_count;
            found_first_window = found_first_window || id < first_nb;
            found_second_window = found_second_window || id >= first_nb;
        }
        REQUIRE(valid_count == topk);
        REQUIRE(found_first_window);
        REQUIRE(found_second_window);
    }
}

TEST_CASE("Test SINDI Index Build and Search", "[sparse][sindi]") {
    auto [nb, dim, doc_sparsity, query_sparsity] = GENERATE(table<int32_t, int32_t, float, float>({
        {2000, 300, 0.95, 0.97},
        {2000, 3000, 0.97, 0.99},
    }));
    auto topk = 5;
    int64_t nq = 10;

    auto metric = GENERATE(knowhere::metric::IP, knowhere::metric::BM25);
    auto search_algo = std::string("SINDI");

    // SINDI requires version >= 10
    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();

    auto sparse_dataset_gen = [&](int nr, int dim, float sparsity) -> knowhere::DataSetPtr {
        if (metric == knowhere::metric::BM25) {
            return GenSparseDataSetWithMaxVal(nr, dim, sparsity, 256, true);
        } else {
            return GenSparseDataSet(nr, dim, sparsity);
        }
    };

    auto train_ds = sparse_dataset_gen(nb, dim, doc_sparsity);
    auto query_ds = sparse_dataset_gen(nq, dim + 20, query_sparsity);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";
    build_json[knowhere::meta::BM25_K1] = 1.2;
    build_json[knowhere::meta::BM25_B] = 0.75;
    build_json[knowhere::meta::BM25_AVGDL] = 100;

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = metric;
    search_json[knowhere::indexparam::SEARCH_ALGO] = search_algo;
    search_json[knowhere::meta::BM25_K1] = 1.2;
    search_json[knowhere::meta::BM25_B] = 0.75;
    search_json[knowhere::meta::BM25_AVGDL] = 100;

    const knowhere::Json gt_conf = {
        {knowhere::meta::METRIC_TYPE, metric}, {knowhere::meta::TOPK, topk},      {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},        {knowhere::meta::BM25_AVGDL, 100},
    };
    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, gt_conf, nullptr);
    REQUIRE(gt.has_value());

    auto check_distance_decreasing = [](const knowhere::DataSet& ds) {
        auto nq = ds.GetRows();
        auto k = ds.GetDim();
        auto* distances = ds.GetDistance();
        auto* ids = ds.GetIds();
        for (auto i = 0; i < nq; ++i) {
            for (auto j = 0; j < k - 1; ++j) {
                if (ids[i * k + j] == -1 || ids[i * k + j + 1] == -1) {
                    break;
                }
                REQUIRE(distances[i * k + j] >= distances[i * k + j + 1]);
            }
        }
    };

    auto name = GENERATE(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, knowhere::IndexEnum::INDEX_SPARSE_WAND);

    SECTION("Test Search") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        CAPTURE(name, metric, search_algo);
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);
        REQUIRE(idx.Size() > 0);
        REQUIRE(idx.Count() == nb);

        auto results = idx.Search(query_ds, search_json, nullptr);
        REQUIRE(results.has_value());
        check_distance_decreasing(*results.value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.85);
    }

    SECTION("Test Search with Bitset") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        CAPTURE(name, metric, search_algo);
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        auto bitset_percentage = GENERATE(0.4f, 0.9f);
        auto bitset_data = GenerateBitsetWithRandomTbitsSet(nb, bitset_percentage * nb);
        knowhere::BitsetView bitset(bitset_data.data(), nb);

        auto results = idx.Search(query_ds, search_json, bitset);
        REQUIRE(results.has_value());
        check_distance_decreasing(*results.value());

        // Check that filtered IDs are not in results
        auto* ids = results.value()->GetIds();
        auto k = results.value()->GetDim();
        for (int64_t i = 0; i < nq; ++i) {
            for (int64_t j = 0; j < k; ++j) {
                if (ids[i * k + j] == -1) {
                    break;
                }
                REQUIRE(!bitset.test(ids[i * k + j]));
            }
        }
    }

    SECTION("Test Serialize and Deserialize") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        CAPTURE(name, metric, search_algo);
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);

        // Deserialize into a new index
        auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx2.Deserialize(bs, build_json) == knowhere::Status::success);
        REQUIRE(idx2.Count() == nb);
        REQUIRE(idx2.Size() > 0);

        auto results = idx2.Search(query_ds, search_json, nullptr);
        REQUIRE(results.has_value());
        check_distance_decreasing(*results.value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.85);
    }

    SECTION("Test Serialize and DeserializeFromFile (mmap)") {
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        CAPTURE(name, metric, search_algo);
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);

        auto tmp_file = "/tmp/knowhere_sindi_test";
        WriteBinaryToFile(tmp_file, bs.GetByName(idx.Type()));

        auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx2.DeserializeFromFile(tmp_file, build_json) == knowhere::Status::success);
        REQUIRE(idx2.Count() == nb);

        auto results = idx2.Search(query_ds, search_json, nullptr);
        REQUIRE(results.has_value());
        check_distance_decreasing(*results.value());
        float recall = GetKNNRecall(*gt.value(), *results.value());
        REQUIRE(recall >= 0.85);

        REQUIRE(std::remove(tmp_file) == 0);
    }
}

TEST_CASE("Test SINDI Index Requires Version 10", "[sparse][sindi]") {
    constexpr int32_t version = 9;
    auto dim = 16;
    auto train_ds = GenSparseDataSet(100, dim, 0.8);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";

    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                   .value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::invalid_args);
}

TEST_CASE("Sparse posting quantization is restored and validated on reload", "[sparse][quant_type]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    const auto quant_type =
        GENERATE(std::string("fp32"), std::string("fp16"), std::string("u32"), std::string("u16"), std::string("u8"));
    const auto codec = quant_type == "u8"
                           ? std::string("sindi")
                           : GENERATE(std::string("block_streamvbyte"), std::string("block_maskedvbyte"),
                                      std::string("block_adaptive"), std::string(""), std::string("sindi"));
    const int version = quant_type == "u8" ? 11 : GENERATE(10, 11);
    const bool legacy = quant_type == "u8" ? false : GENERATE(false, true);
    const auto load_mode =
        legacy
            ? GENERATE(std::string("matching"), std::string("legacy_incompatible"), std::string("legacy_unsupported"))
            : GENERATE(std::string("omitted"), std::string("matching"), std::string("different"), std::string("auto"),
                       std::string("incompatible"), std::string("unsupported"), std::string("invalid"),
                       std::string("wrong_metric"));
    const bool use_mmap = GENERATE(false, true);
    CAPTURE(quant_type, codec, version, legacy, load_mode, use_mmap);

    const bool is_ip = quant_type == "fp32" || quant_type == "fp16";
    constexpr int nb = 3000;
    constexpr int topk = 10;
    auto rows = std::make_unique<sparse::SparseRow<float>[]>(nb);
    for (int i = 0; i < nb; ++i) {
        rows[i] = sparse::SparseRow<float>(4);
        rows[i].set_at(0, 1, is_ip ? static_cast<float>(std::pow(1.003, nb - i)) : 100000.0F - 10 * i);
        rows[i].set_at(1, 2, 1.0F);
        rows[i].set_at(2, 3, is_ip ? 0.5F : 2.0F);
        rows[i].set_at(3, 4, is_ip ? 0.25F : 3.0F);
    }
    auto dataset = GenDataSet(nb, 5, rows.get());
    dataset->SetIsSparse(true);
    sparse::SparseRow<float> query(1);
    query.set_at(0, 1, 1.0F);
    auto query_ds = GenDataSet(1, 5, &query);
    query_ds->SetIsSparse(true);

    Json config = {{"metric_type", is_ip ? metric::IP : metric::BM25},
                   {"inverted_index_algo", codec == "sindi" ? "SINDI" : "DAAT_MAXSCORE"},
                   {"quant_type", quant_type},
                   {"k", topk},
                   {"bm25_k1", 1.2F},
                   {"bm25_b", 0.75F},
                   {"bm25_avgdl", 100000.0F}};
    if (codec != "sindi") {
        config["inverted_index_codec"] = codec;
    }
    const auto make_index = [version] {
        return IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version).value();
    };
    auto built = make_index();
    REQUIRE(built.Build(dataset, config) == Status::success);
    auto expected = built.Search(query_ds, config, nullptr);
    REQUIRE(expected.has_value());
    if (is_ip) {
        for (int i = 0; i < topk; ++i) {
            REQUIRE(expected.value()->GetIds()[i] == i);
        }
    }

    BinarySet binary_set;
    REQUIRE(built.Serialize(binary_set) == Status::success);
    auto binary = binary_set.GetByName(built.Type());
    const auto expected_type =
        is_ip ? (quant_type == "fp32" && codec != "sindi" ? InvertedIndexQuantType::IP_FP32
                                                          : InvertedIndexQuantType::IP_FP16)
              : (quant_type == "u8" ? InvertedIndexQuantType::BM25_U8
                                    : (quant_type == "u32" && codec != "sindi" ? InvertedIndexQuantType::BM25_U32
                                                                               : InvertedIndexQuantType::BM25_U16));
    REQUIRE(peek_quant_type_from_index_data(binary->data.get(), binary->size) == expected_type);
    if (legacy) {
        // Reproduce an existing index with no posting-type metadata, independently of its version.
        std::memset(binary->data.get() + kInvertedIndexQuantTypeOffset, 0, sizeof(InvertedIndexQuantType));
    }
    Json load_config = config;
    load_config.erase("inverted_index_codec");
    if (load_mode == "omitted") {
        load_config.erase("quant_type");
    } else if (load_mode == "different") {
        load_config["quant_type"] =
            is_ip ? (quant_type == "fp32" ? "fp16" : "fp32") : (quant_type == "u32" ? "u16" : "u32");
    } else if (load_mode == "auto") {
        load_config["quant_type"] = "auto";
    } else if (load_mode == "incompatible" || load_mode == "legacy_incompatible") {
        load_config["quant_type"] = is_ip ? "u16" : "fp32";
    } else if (load_mode == "unsupported" || load_mode == "legacy_unsupported") {
        load_config["quant_type"] = "not_a_quant_type";
    } else if (load_mode == "invalid") {
        const uint32_t invalid_quant_type = 99;
        std::memcpy(binary->data.get() + kInvertedIndexQuantTypeOffset, &invalid_quant_type,
                    sizeof(invalid_quant_type));
    } else if (load_mode == "wrong_metric") {
        load_config.erase("quant_type");
        load_config["metric_type"] = is_ip ? metric::BM25 : metric::IP;
    }

    auto loaded = make_index();
    std::unique_ptr<SparseQuantIndexFile> file;
    auto expected_status =
        load_mode == "invalid" || load_mode == "wrong_metric" ? Status::invalid_serialized_index_type : Status::success;
    if (load_mode == "legacy_incompatible" || load_mode == "legacy_unsupported") {
        expected_status = Status::invalid_args;
    }
    if (use_mmap) {
        file = std::make_unique<SparseQuantIndexFile>(binary);
        REQUIRE(loaded.DeserializeFromFile(file->path, load_config) == expected_status);
    } else {
        REQUIRE(loaded.Deserialize(binary_set, load_config) == expected_status);
    }
    if (expected_status != Status::success) {
        return;
    }
    auto actual = loaded.Search(query_ds, config, nullptr);
    REQUIRE(actual.has_value());
    for (int i = 0; i < topk; ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(actual.value()->GetDistance()[i] == expected.value()->GetDistance()[i]);
    }
}

TEST_CASE("Sparse auto quantization persists its resolved type", "[sparse][quant_type]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    const auto codec = GENERATE(std::string("block_streamvbyte"), std::string("block_maskedvbyte"),
                                std::string("block_adaptive"), std::string(""), std::string("sindi"));
    const auto threshold = GENERATE(0.0F, 1.0F);
    const auto load_quant_type = GENERATE(std::string(""), std::string("auto"), std::string("u32"));
    const bool use_mmap = GENERATE(false, true);
    CAPTURE(codec, threshold, load_quant_type, use_mmap);

    sparse::SparseRow<float> rows[3];
    for (int i = 0; i < 3; ++i) {
        rows[i] = sparse::SparseRow<float>(1);
        rows[i].set_at(0, 1, 256.0F + i);
    }
    auto dataset = GenDataSet(3, 2, rows);
    dataset->SetIsSparse(true);
    auto query_ds = GenDataSet(1, 2, rows);
    query_ds->SetIsSparse(true);
    Json config = {{"metric_type", metric::BM25},
                   {"inverted_index_algo", codec == "sindi" ? "SINDI" : "DAAT_MAXSCORE"},
                   {"quant_type", "auto"},
                   {"bm25_u8_max_overflow_ratio", threshold},
                   {"k", 3},
                   {"bm25_k1", 1.2F},
                   {"bm25_b", 0.0F},
                   {"bm25_avgdl", 256.0F}};
    if (codec != "sindi") {
        config["inverted_index_codec"] = codec;
    }
    const auto make_index = [] {
        return IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    };
    auto built = make_index();
    REQUIRE(built.Build(dataset, config) == Status::success);
    const auto expected = built.Search(query_ds, config, nullptr);
    REQUIRE(expected.has_value());
    BinarySet binary_set;
    REQUIRE(built.Serialize(binary_set) == Status::success);
    const auto binary = binary_set.GetByName(built.Type());
    const auto expected_type =
        codec == "sindi" && threshold == 1.0F ? InvertedIndexQuantType::BM25_U8 : InvertedIndexQuantType::BM25_U16;
    REQUIRE(peek_quant_type_from_index_data(binary->data.get(), binary->size) == expected_type);

    auto load_config = config;
    load_config.erase("inverted_index_codec");
    load_config.erase("quant_type");
    if (!load_quant_type.empty()) {
        load_config["quant_type"] = load_quant_type;
    }
    // Reload must restore the build decision even if the auto threshold changes.
    load_config["bm25_u8_max_overflow_ratio"] = 1.0F - threshold;
    auto loaded = make_index();
    std::unique_ptr<SparseQuantIndexFile> file;
    if (use_mmap) {
        file = std::make_unique<SparseQuantIndexFile>(binary);
        REQUIRE(loaded.DeserializeFromFile(file->path, load_config) == Status::success);
    } else {
        REQUIRE(loaded.Deserialize(binary_set, load_config) == Status::success);
    }
    const auto actual = loaded.Search(query_ds, config, nullptr);
    REQUIRE(actual.has_value());
    for (int i = 0; i < 3; ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(actual.value()->GetDistance()[i] == expected.value()->GetDistance()[i]);
    }
}

TEST_CASE("Sparse indexes retain their default types with and without metadata", "[sparse][quant_type]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    const auto quant_type = GENERATE(std::string("fp16"), std::string("u16"));
    const auto codec = GENERATE(std::string("block_streamvbyte"), std::string("block_maskedvbyte"),
                                std::string("block_adaptive"), std::string(""), std::string("sindi"));
    const bool use_mmap = GENERATE(false, true);
    const int version = codec == "sindi" ? GENERATE(10, 11) : GENERATE(8, 9, 10, 11);
    const bool legacy = GENERATE(false, true);
    CAPTURE(quant_type, codec, version, legacy, use_mmap);

    sparse::SparseRow<float> rows[3];
    for (int i = 0; i < 3; ++i) {
        rows[i] = sparse::SparseRow<float>(1);
        rows[i].set_at(0, 1, 256.0F + i);
    }
    auto dataset = GenDataSet(3, 2, rows);
    dataset->SetIsSparse(true);
    auto query_ds = GenDataSet(1, 2, rows);
    query_ds->SetIsSparse(true);
    Json config = {{"metric_type", quant_type == "fp16" ? metric::IP : metric::BM25},
                   {"inverted_index_algo", codec == "sindi" ? "SINDI" : "DAAT_MAXSCORE"},
                   {"quant_type", quant_type},
                   {"k", 3},
                   {"bm25_k1", 1.2F},
                   {"bm25_b", 0.0F},
                   {"bm25_avgdl", 256.0F}};
    if (codec != "sindi") {
        config["inverted_index_codec"] = codec;
    }
    const auto make_index = [version] {
        return IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version).value();
    };
    auto built = make_index();
    REQUIRE(built.Build(dataset, config) == Status::success);
    const auto expected = built.Search(query_ds, config, nullptr);
    REQUIRE(expected.has_value());
    BinarySet binary_set;
    REQUIRE(built.Serialize(binary_set) == Status::success);
    const auto binary = binary_set.GetByName(built.Type());
    const auto posting_type = peek_quant_type_from_index_data(binary->data.get(), binary->size);
    REQUIRE(posting_type.has_value());
    REQUIRE(posting_type.value() != InvertedIndexQuantType::UNSPECIFIED);
    if (legacy) {
        std::memset(binary->data.get() + kInvertedIndexQuantTypeOffset, 0, sizeof(InvertedIndexQuantType));
    }
    auto load_config = config;
    load_config.erase("inverted_index_codec");
    load_config.erase("quant_type");
    auto loaded = make_index();
    std::unique_ptr<SparseQuantIndexFile> file;
    if (use_mmap) {
        file = std::make_unique<SparseQuantIndexFile>(binary);
        REQUIRE(loaded.DeserializeFromFile(file->path, load_config) == Status::success);
    } else {
        REQUIRE(loaded.Deserialize(binary_set, load_config) == Status::success);
    }
    const auto actual = loaded.Search(query_ds, config, nullptr);
    REQUIRE(actual.has_value());
    for (int i = 0; i < 3; ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(actual.value()->GetDistance()[i] == expected.value()->GetDistance()[i]);
    }
}

TEST_CASE("Test SINDI BM25 U8 and auto require version 11", "[sparse][sindi][quant]") {
    constexpr int32_t version = 10;
    const auto train_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}}}, 1);
    knowhere::Json config = {
        {knowhere::meta::DIM, 1},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},
        {knowhere::meta::BM25_AVGDL, 1.0},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {"quant_type", "u8"},
    };

    auto u8_index = knowhere::IndexFactory::Instance()
                        .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                        .value();
    REQUIRE(u8_index.Build(train_ds, config) == knowhere::Status::invalid_args);

    config["quant_type"] = "auto";
    auto auto_index = knowhere::IndexFactory::Instance()
                          .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                          .value();
    REQUIRE(auto_index.Build(train_ds, config) == knowhere::Status::invalid_args);

    config["quant_type"] = "u16";
    auto u16_index = knowhere::IndexFactory::Instance()
                         .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                         .value();
    REQUIRE(u16_index.Build(train_ds, config) == knowhere::Status::success);
    knowhere::BinarySet binary_set;
    REQUIRE(u16_index.Serialize(binary_set) == knowhere::Status::success);
    const auto binary = binary_set.GetByName(u16_index.Type());
    REQUIRE(knowhere::sparse::inverted::peek_quant_type_from_index_data(binary->data.get(), binary->size) ==
            knowhere::sparse::inverted::InvertedIndexQuantType::BM25_U16);
}

TEST_CASE("Test SINDI BM25 U8 posting value quantization", "[sparse][sindi][quant]") {
    const std::string metric = knowhere::metric::BM25;
    const std::string quant_type = "u8";
    const std::string baseline_quant_type = "u16";
    constexpr int64_t nb = 4000;
    constexpr int64_t nq = 20;
    constexpr int64_t dim = 1000;
    constexpr int64_t topk = 20;
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();

    auto train_ds = GenSparseDataSetWithMaxVal(nb, dim, 0.97, 250, true);
    auto query_ds = GenSparseDataSetWithMaxVal(nq, dim, 0.98, 10, true);

    knowhere::Json config = {
        {knowhere::meta::DIM, dim},
        {knowhere::meta::TOPK, topk},
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},
        {knowhere::meta::BM25_AVGDL, 100},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {knowhere::indexparam::SEARCH_ALGO, "SINDI"},
        {"quant_type", quant_type},
    };
    auto baseline_config = config;
    baseline_config["quant_type"] = baseline_quant_type;

    auto quantized = knowhere::IndexFactory::Instance()
                         .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                         .value();
    auto baseline = knowhere::IndexFactory::Instance()
                        .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                        .value();
    REQUIRE(quantized.Build(train_ds, config) == knowhere::Status::success);
    REQUIRE(baseline.Build(train_ds, baseline_config) == knowhere::Status::success);
    REQUIRE(quantized.Size() < baseline.Size());

    const auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, config, nullptr);
    REQUIRE(gt.has_value());
    const auto result = quantized.Search(query_ds, config, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(GetKNNRecall(*gt.value(), *result.value()) >= 0.90f);

    knowhere::BinarySet binary_set;
    REQUIRE(quantized.Serialize(binary_set) == knowhere::Status::success);
    auto restored = knowhere::IndexFactory::Instance()
                        .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                        .value();
    auto load_config = config;
    load_config.erase("quant_type");
    REQUIRE(restored.Deserialize(binary_set, load_config) == knowhere::Status::success);
    const auto restored_result = restored.Search(query_ds, config, nullptr);
    REQUIRE(restored_result.has_value());
    for (int64_t i = 0; i < nq * topk; ++i) {
        REQUIRE(restored_result.value()->GetIds()[i] == result.value()->GetIds()[i]);
        REQUIRE(restored_result.value()->GetDistance()[i] == result.value()->GetDistance()[i]);
    }
}

TEST_CASE("Test SINDI BM25 auto quantization uses only the configured overflow threshold", "[sparse][sindi][quant]") {
    constexpr int32_t dim = 100;
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const knowhere::Json config = {
        {knowhere::meta::DIM, dim},
        {knowhere::meta::TOPK, 1},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},
        {knowhere::meta::BM25_AVGDL, 100},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {knowhere::indexparam::SEARCH_ALGO, "SINDI"},
        {"quant_type", "auto"},
    };

    auto make_dense_sparse_dataset = [=](bool remove_one_posting, bool include_overflow) {
        std::vector<std::map<int32_t, float>> data(dim);
        for (int32_t row = 0; row < dim; ++row) {
            for (int32_t d = 0; d < dim; ++d) {
                data[row][d] = 1.0f;
            }
        }
        if (remove_one_posting) {
            data.back().erase(dim - 1);
        }
        if (include_overflow) {
            data.front()[0] = 256.0f;
        }
        return GenSparseDataSet(data, dim);
    };

    auto serialized_quantization = [&](const knowhere::DataSetPtr& dataset, const knowhere::Json& build_config) {
        auto index = knowhere::IndexFactory::Instance()
                         .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                         .value();
        REQUIRE(index.Build(dataset, build_config) == knowhere::Status::success);
        knowhere::BinarySet binary_set;
        REQUIRE(index.Serialize(binary_set) == knowhere::Status::success);
        const auto binary = binary_set.GetByName(index.Type());
        const auto sections = ReadSparseIndexSections(binary);
        const bool has_sidecar =
            FindSection(sections, knowhere::sparse::inverted::InvertedIndexSectionType::BM25_U8_OVERFLOWS) != nullptr;
        const auto serialized_quant_type =
            knowhere::sparse::inverted::peek_quant_type_from_index_data(binary->data.get(), binary->size);
        REQUIRE(serialized_quant_type.has_value());
        const bool uses_u8 =
            serialized_quant_type.value() == knowhere::sparse::inverted::InvertedIndexQuantType::BM25_U8;
        REQUIRE(
            (uses_u8 || serialized_quant_type.value() == knowhere::sparse::inverted::InvertedIndexQuantType::BM25_U16));

        // Deserialize consumes the concrete representation persisted by Build(auto)
        // without requiring quant_type as an external load parameter.
        auto load_config = build_config;
        load_config.erase("quant_type");
        auto restored = knowhere::IndexFactory::Instance()
                            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                            .value();
        REQUIRE(restored.Deserialize(binary_set, load_config) == knowhere::Status::success);

        const std::string tmp_file = "/tmp/knowhere_sindi_auto_quant_type_test";
        WriteBinaryToFile(tmp_file, binary);
        auto mmap_restored =
            knowhere::IndexFactory::Instance()
                .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                .value();
        REQUIRE(mmap_restored.DeserializeFromFile(tmp_file, load_config) == knowhere::Status::success);
        REQUIRE(std::remove(tmp_file.c_str()) == 0);
        return std::pair{uses_u8, has_sidecar};
    };

    // The default is 0.0001 (0.01%). Equality is included.
    const auto [equal_boundary_uses_u8, equal_boundary_has_sidecar] =
        serialized_quantization(make_dense_sparse_dataset(false, true), config);
    REQUIRE(equal_boundary_uses_u8);
    REQUIRE(equal_boundary_has_sidecar);
    const auto [above_boundary_uses_u8, above_boundary_has_sidecar] =
        serialized_quantization(make_dense_sparse_dataset(true, true), config);
    REQUIRE_FALSE(above_boundary_uses_u8);
    REQUIRE_FALSE(above_boundary_has_sidecar);

    // U8 remains identifiable and reloadable when there are no overflow values
    // and therefore no overflow sidecar section.
    const auto [no_overflow_uses_u8, no_overflow_has_sidecar] =
        serialized_quantization(make_dense_sparse_dataset(false, false), config);
    REQUIRE(no_overflow_uses_u8);
    REQUIRE_FALSE(no_overflow_has_sidecar);

    // The same corpus switches types when only the configured threshold changes.
    auto relaxed_config = config;
    relaxed_config[knowhere::indexparam::BM25_U8_MAX_OVERFLOW_RATIO] = 0.00011;
    const auto [relaxed_uses_u8, relaxed_has_sidecar] =
        serialized_quantization(make_dense_sparse_dataset(true, true), relaxed_config);
    REQUIRE(relaxed_uses_u8);
    REQUIRE(relaxed_has_sidecar);
    auto zero_threshold_config = config;
    zero_threshold_config[knowhere::indexparam::BM25_U8_MAX_OVERFLOW_RATIO] = 0.0;
    const auto [zero_threshold_uses_u8, zero_threshold_has_sidecar] =
        serialized_quantization(make_dense_sparse_dataset(false, true), zero_threshold_config);
    REQUIRE_FALSE(zero_threshold_uses_u8);
    REQUIRE_FALSE(zero_threshold_has_sidecar);
}

TEST_CASE("Test non-SINDI BM25 auto quantization resolves to u16", "[sparse][quant]") {
    constexpr int32_t dim = 4;
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const auto train_ds = GenSparseDataSet(
        std::vector<std::map<int32_t, float>>{
            {{0, 1.0f}, {1, 3.0f}},
            {{0, 2.0f}, {2, 4.0f}},
            {{1, 5.0f}, {3, 6.0f}},
        },
        dim);
    const auto query_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}, {1, 1.0f}}}, dim);
    const knowhere::Json auto_config = {
        {knowhere::meta::DIM, dim},
        {knowhere::meta::TOPK, 3},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},
        {knowhere::meta::BM25_AVGDL, 2.0},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "DAAT_MAXSCORE"},
        {knowhere::indexparam::BM25_U8_MAX_OVERFLOW_RATIO, 1.0},
        {"quant_type", "auto"},
    };
    auto u16_config = auto_config;
    u16_config["quant_type"] = "u16";

    auto auto_index = knowhere::IndexFactory::Instance()
                          .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                          .value();
    auto u16_index = knowhere::IndexFactory::Instance()
                         .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                         .value();
    REQUIRE(auto_index.Build(train_ds, auto_config) == knowhere::Status::success);
    REQUIRE(u16_index.Build(train_ds, u16_config) == knowhere::Status::success);
    REQUIRE(auto_index.Size() == u16_index.Size());

    const auto auto_result = auto_index.Search(query_ds, auto_config, nullptr);
    const auto u16_result = u16_index.Search(query_ds, u16_config, nullptr);
    REQUIRE(auto_result.has_value());
    REQUIRE(u16_result.has_value());
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(auto_result.value()->GetIds()[i] == u16_result.value()->GetIds()[i]);
        REQUIRE(auto_result.value()->GetDistance()[i] == u16_result.value()->GetDistance()[i]);
    }
}

TEST_CASE("Test SINDI IP SQ8 quantization is unsupported", "[sparse][sindi][quant]") {
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const auto train_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}}}, 1);
    const knowhere::Json config = {
        {knowhere::meta::DIM, 1},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {"quant_type", "sq8"},
    };
    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                     .value();
    REQUIRE(index.Build(train_ds, config) == knowhere::Status::invalid_args);
}

TEST_CASE("Test SINDI BM25 U8 restores overflow posting values", "[sparse][sindi][quant]") {
    constexpr float k1 = 1.2f;
    constexpr float unclamped_tf = 512.0f;
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const auto train_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, unclamped_tf}}}, 1);
    const auto query_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}}}, 1);

    const knowhere::Json config = {
        {knowhere::meta::DIM, 1},
        {knowhere::meta::TOPK, 1},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, k1},
        {knowhere::meta::BM25_B, 0.0},
        {knowhere::meta::BM25_AVGDL, 1.0},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {knowhere::indexparam::SEARCH_ALGO, "SINDI"},
        {"quant_type", "u8"},
    };
    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                     .value();
    REQUIRE(index.Build(train_ds, config) == knowhere::Status::success);

    const auto result = index.Search(query_ds, config, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 0);
    const float expected = (k1 + 1.0f) * unclamped_tf / (unclamped_tf + k1);
    REQUIRE(std::abs(result.value()->GetDistance()[0] - expected) < 1e-5f);

    knowhere::BinarySet binary_set;
    REQUIRE(index.Serialize(binary_set) == knowhere::Status::success);
    const auto serialized_index = binary_set.GetByName(index.Type());
    const auto sections = ReadSparseIndexSections(serialized_index);
    const auto* overflow_section =
        FindSection(sections, knowhere::sparse::inverted::InvertedIndexSectionType::BM25_U8_OVERFLOWS);
    REQUIRE(overflow_section != nullptr);
    REQUIRE(overflow_section->size == sizeof(uint32_t) * 2 + sizeof(uint16_t));
    uint32_t overflow_count = 0;
    uint16_t stored_tf = 0;
    std::memcpy(&overflow_count, serialized_index->data.get() + overflow_section->offset, sizeof(overflow_count));
    std::memcpy(&stored_tf,
                serialized_index->data.get() + overflow_section->offset + sizeof(uint32_t) * (1 + overflow_count),
                sizeof(stored_tf));
    REQUIRE(overflow_count == 1);
    REQUIRE(stored_tf == static_cast<uint16_t>(unclamped_tf));

    auto restored = knowhere::IndexFactory::Instance()
                        .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                        .value();
    auto load_config = config;
    load_config.erase("quant_type");
    REQUIRE(restored.Deserialize(binary_set, load_config) == knowhere::Status::success);
    const auto restored_result = restored.Search(query_ds, config, nullptr);
    REQUIRE(restored_result.has_value());
    REQUIRE(restored_result.value()->GetIds()[0] == 0);
    REQUIRE(std::abs(restored_result.value()->GetDistance()[0] - expected) < 1e-5f);
}

TEST_CASE("Test SINDI BM25 loads legacy zero quant type as U16", "[sparse][sindi][quant]") {
    constexpr int64_t dim = 4;
    constexpr int64_t topk = 2;
    constexpr int32_t version = 10;
    const auto train_ds = GenSparseDataSet(
        std::vector<std::map<int32_t, float>>{
            {{0, 2.0f}, {1, 5.0f}},
            {{0, 3.0f}, {2, 7.0f}},
            {{1, 4.0f}, {3, 6.0f}},
        },
        dim);
    const auto query_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}, {1, 1.0f}}}, dim);
    const knowhere::Json u16_config = {
        {knowhere::meta::DIM, dim},
        {knowhere::meta::TOPK, topk},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, 1.2},
        {knowhere::meta::BM25_B, 0.75},
        {knowhere::meta::BM25_AVGDL, 9.0},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {knowhere::indexparam::SEARCH_ALGO, "SINDI"},
        {"quant_type", "u16"},
    };

    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                     .value();
    REQUIRE(index.Build(train_ds, u16_config) == knowhere::Status::success);
    const auto expected = index.Search(query_ds, u16_config, nullptr);
    REQUIRE(expected.has_value());

    knowhere::BinarySet binary_set;
    REQUIRE(index.Serialize(binary_set) == knowhere::Status::success);
    const auto binary = binary_set.GetByName(index.Type());
    // Reproduce a legacy file with no posting-type metadata.
    std::memset(binary->data.get() + knowhere::sparse::inverted::kInvertedIndexQuantTypeOffset, 0,
                sizeof(knowhere::sparse::inverted::InvertedIndexQuantType));
    REQUIRE(knowhere::sparse::inverted::peek_quant_type_from_index_data(binary->data.get(), binary->size) ==
            knowhere::sparse::inverted::InvertedIndexQuantType::UNSPECIFIED);

    auto load_config = u16_config;
    load_config.erase("quant_type");
    auto restored = knowhere::IndexFactory::Instance()
                        .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                        .value();
    REQUIRE(restored.Deserialize(binary_set, load_config) == knowhere::Status::success);
    const auto actual = restored.Search(query_ds, u16_config, nullptr);
    REQUIRE(actual.has_value());
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(actual.value()->GetDistance()[i] == expected.value()->GetDistance()[i]);
    }

    const std::string tmp_file = "/tmp/knowhere_sindi_legacy_u16_quant_type_test";
    WriteBinaryToFile(tmp_file, binary);
    auto mmap_restored =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
            .value();
    REQUIRE(mmap_restored.DeserializeFromFile(tmp_file, load_config) == knowhere::Status::success);
    REQUIRE(std::remove(tmp_file.c_str()) == 0);
}

TEST_CASE("Test SINDI BM25 U8 and U16 saturate TF above uint16 range consistently", "[sparse][sindi][quant]") {
    constexpr float k1 = 1.2f;
    constexpr float saturated_tf = static_cast<float>(std::numeric_limits<uint16_t>::max());
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const auto query_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}}}, 1);

    knowhere::Json u8_config = {
        {knowhere::meta::DIM, 1},
        {knowhere::meta::TOPK, 1},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, k1},
        {knowhere::meta::BM25_B, 0.0},
        {knowhere::meta::BM25_AVGDL, 1.0},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {knowhere::indexparam::SEARCH_ALGO, "SINDI"},
        {"quant_type", "u8"},
    };
    auto u16_config = u8_config;
    u16_config["quant_type"] = "u16";

    for (const float input_tf : {saturated_tf, 65536.0f, 1000000.0f}) {
        CAPTURE(input_tf);
        const auto train_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, input_tf}}}, 1);
        auto u8_index = knowhere::IndexFactory::Instance()
                            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                            .value();
        auto u16_index =
            knowhere::IndexFactory::Instance()
                .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                .value();
        REQUIRE(u8_index.Build(train_ds, u8_config) == knowhere::Status::success);
        REQUIRE(u16_index.Build(train_ds, u16_config) == knowhere::Status::success);

        const auto u8_result = u8_index.Search(query_ds, u8_config, nullptr);
        const auto u16_result = u16_index.Search(query_ds, u16_config, nullptr);
        REQUIRE(u8_result.has_value());
        REQUIRE(u16_result.has_value());
        REQUIRE(u8_result.value()->GetIds()[0] == 0);
        REQUIRE(u16_result.value()->GetIds()[0] == 0);

        const float expected = (k1 + 1.0f) * saturated_tf / (saturated_tf + k1);
        REQUIRE(std::abs(u8_result.value()->GetDistance()[0] - expected) < 1e-5f);
        REQUIRE(std::abs(u16_result.value()->GetDistance()[0] - expected) < 1e-5f);
        REQUIRE(std::abs(u8_result.value()->GetDistance()[0] - u16_result.value()->GetDistance()[0]) < 1e-5f);
    }
}

TEST_CASE("Test growable SINDI BM25 does not use U8", "[sparse][sindi][quant]") {
    constexpr float k1 = 1.2f;
    constexpr float overflow_tf = 1000000.0f;
    constexpr float saturated_tf = static_cast<float>(std::numeric_limits<uint16_t>::max());
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const auto train_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 10.0f}}}, 1);
    const auto extra_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, overflow_tf}}}, 1);
    const auto query_ds = GenSparseDataSet(std::vector<std::map<int32_t, float>>{{{0, 1.0f}}}, 1);
    const knowhere::Json u8_config = {
        {knowhere::meta::DIM, 1},
        {knowhere::meta::TOPK, 2},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
        {knowhere::meta::BM25_K1, k1},
        {knowhere::meta::BM25_B, 0.0},
        {knowhere::meta::BM25_AVGDL, 1.0},
        {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
        {knowhere::indexparam::SEARCH_ALGO, "SINDI"},
        {"quant_type", "u8"},
    };
    auto explicit_u8 =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, version)
            .value();
    REQUIRE(explicit_u8.Build(train_ds, u8_config) == knowhere::Status::invalid_args);

    // With no overflow in the training data, sealed SINDI would select u8. Growable
    // SINDI must instead resolve auto directly to u16 and continue to support Add.
    auto auto_config = u8_config;
    auto_config["quant_type"] = "auto";
    auto index = knowhere::IndexFactory::Instance()
                     .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, version)
                     .value();
    REQUIRE(index.Build(train_ds, auto_config) == knowhere::Status::success);
    REQUIRE(index.Add(extra_ds, auto_config) == knowhere::Status::success);

    const auto result = index.Search(query_ds, auto_config, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 1);
    const float expected = (k1 + 1.0f) * saturated_tf / (saturated_tf + k1);
    REQUIRE(std::abs(result.value()->GetDistance()[0] - expected) < 1e-5f);
}

TEST_CASE("Test SINDI MPHF Section Uses Version 11 Layout", "[sparse][sindi]") {
    const auto version = GENERATE(10, 11);
    const auto metric = GENERATE(knowhere::metric::IP, knowhere::metric::BM25);
    constexpr auto dim = 300;
    auto train_ds = metric == knowhere::metric::BM25 ? GenSparseDataSetWithMaxVal(500, dim, 0.97, 256, true)
                                                     : GenSparseDataSet(500, dim, 0.97);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::meta::BM25_K1] = 1.2;
    build_json[knowhere::meta::BM25_B] = 0.75;
    build_json[knowhere::meta::BM25_AVGDL] = 100;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";

    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                   .value();
    CAPTURE(version, metric);
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    knowhere::BinarySet bs;
    REQUIRE(idx.Serialize(bs) == knowhere::Status::success);

    const auto sections = ReadSparseIndexSections(bs.GetByName(idx.Type()));
    const auto* reverse_section =
        FindSection(sections, knowhere::sparse::inverted::InvertedIndexSectionType::DIM_MAP_REVERSE);
    const auto* mphf_section =
        FindSection(sections, knowhere::sparse::inverted::InvertedIndexSectionType::DIM_MAP_MPHF);
    REQUIRE(reverse_section != nullptr);

    const auto reverse_bytes = static_cast<uint64_t>(sections.nr_inner_dims) * sizeof(uint32_t);
    if (version == 10) {
        REQUIRE(mphf_section == nullptr);
        REQUIRE(reverse_section->size > reverse_bytes);
    } else {
        REQUIRE(mphf_section != nullptr);
        REQUIRE(mphf_section->size > 0);
        REQUIRE(reverse_section->size == reverse_bytes);
    }
}

TEST_CASE("Test Sparse Index Rejects Unsupported Inverted Index Algo", "[sparse]") {
    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    auto dim = 16;
    auto train_ds = GenSparseDataSet(100, dim, 0.8);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "NOT_A_REAL_ALGO";

    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                   .value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::invalid_args);

    constexpr int32_t non_sindi_version = 9;
    knowhere::Json valid_build_json = build_json;
    valid_build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "daat_maxscore";

    auto built_idx =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, non_sindi_version)
            .value();
    REQUIRE(built_idx.Build(train_ds, valid_build_json) == knowhere::Status::success);

    knowhere::BinarySet bs;
    REQUIRE(built_idx.Serialize(bs) == knowhere::Status::success);

    auto invalid_load_json = valid_build_json;
    invalid_load_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "NOT_A_REAL_ALGO";

    auto deserialized_idx =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, non_sindi_version)
            .value();
    REQUIRE(deserialized_idx.Deserialize(bs, invalid_load_json) == knowhere::Status::invalid_args);

    const auto tmp_file = "/tmp/knowhere_sparse_invalid_algo_test";
    WriteBinaryToFile(tmp_file, bs.GetByName(built_idx.Type()));

    auto file_deserialized_idx =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, non_sindi_version)
            .value();
    REQUIRE(file_deserialized_idx.DeserializeFromFile(tmp_file, invalid_load_json) == knowhere::Status::invalid_args);
    REQUIRE(std::remove(tmp_file) == 0);
}

TEST_CASE("Test Sparse Index Rejects Invalid Inverted Index Build Params", "[sparse]") {
    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    constexpr auto dim = 16;
    auto train_ds = GenSparseDataSet(100, dim, 0.8);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    SECTION("reject invalid inverted index codec") {
        knowhere::Json build_json;
        build_json[knowhere::meta::DIM] = dim;
        build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "DAAT_MAXSCORE";
        build_json["inverted_index_codec"] = "invalid_codec";

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::invalid_args);
    }

    SECTION("reject non-positive block max block size") {
        auto block_size = GENERATE(0, -1);
        CAPTURE(block_size);

        knowhere::Json build_json;
        build_json[knowhere::meta::DIM] = dim;
        build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "BLOCK_MAX_WAND";
        build_json["block_max_block_size"] = block_size;

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::out_of_range_in_json);
    }
}

TEST_CASE("Test SINDI Index Window Size", "[sparse][sindi]") {
    auto nb = 2000;
    auto dim = 1000;
    auto topk = 10;
    int64_t nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;

    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    knowhere::Json gt_conf;
    gt_conf[knowhere::meta::DIM] = dim;
    gt_conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    gt_conf[knowhere::meta::TOPK] = topk;
    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, gt_conf, nullptr);
    REQUIRE(gt.has_value());

    auto window_size = GENERATE(1024, 4096, 65535);
    CAPTURE(window_size);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";
    build_json["sindi_window_size"] = window_size;

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);
    REQUIRE(idx.Size() > 0);
    REQUIRE(idx.Count() == nb);

    auto results = idx.Search(query_ds, search_json, nullptr);
    REQUIRE(results.has_value());
    float recall = GetKNNRecall(*gt.value(), *results.value());
    REQUIRE(recall >= 0.85);
}

TEST_CASE("Test sealed SINDI direct mixed window encoding", "[sparse][sindi]") {
    constexpr int32_t window_size = 1024;
    constexpr int32_t nr_windows = 10;
    constexpr int32_t nb = window_size * nr_windows;
    constexpr int32_t dim = 4;
    constexpr int32_t sparse_id_0 = 17;
    constexpr int32_t sparse_id_1 = 5 * window_size + 23;

    std::vector<std::map<int32_t, float>> base_data(nb);
    // Dimension 0 occurs in every window and uses the dense encoding. Dimension 1 occurs in only two windows and
    // uses the sparse encoding. Search and serialization must see the same posting lists for both formats.
    for (int32_t window_id = 0; window_id < nr_windows; ++window_id) {
        base_data[window_id * window_size][0] = 1.0f;
    }
    base_data[sparse_id_0][1] = 3.0f;
    base_data[sparse_id_1][1] = 2.0f;
    auto train_ds = GenSparseDataSet(base_data, dim);

    std::vector<std::map<int32_t, float>> query_data(1);
    query_data[0][1] = 1.0f;
    auto query_ds = GenSparseDataSet(query_data, dim);

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    json[knowhere::meta::TOPK] = 2;
    json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";
    json[knowhere::indexparam::SEARCH_ALGO] = "SINDI";
    json["sindi_window_size"] = window_size;

    const auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    const auto create_index = [&] {
        return knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
            .value();
    };
    auto check_results = [&](const auto& index) {
        auto results = index.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        const auto* ids = results.value()->GetIds();
        REQUIRE(ids[0] == sparse_id_0);
        REQUIRE(ids[1] == sparse_id_1);
    };

    auto index = create_index();
    REQUIRE(index.Build(train_ds, json) == knowhere::Status::success);
    check_results(index);

    knowhere::BinarySet binary_set;
    REQUIRE(index.Serialize(binary_set) == knowhere::Status::success);
    auto restored = create_index();
    REQUIRE(restored.Deserialize(binary_set, json) == knowhere::Status::success);
    check_results(restored);
}

TEST_CASE("Test SINDI Index Search with Window Filter Skip", "[sparse][sindi]") {
    auto nb = 3000;
    auto dim = 500;
    auto topk = 10;
    int64_t nq = 5;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;
    constexpr int32_t window_size = 1024;

    auto metric = GENERATE(knowhere::metric::IP, knowhere::metric::BM25);

    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    auto sparse_dataset_gen = [&](int nr, float sparsity) -> knowhere::DataSetPtr {
        if (metric == knowhere::metric::BM25) {
            return GenSparseDataSetWithMaxVal(nr, dim, sparsity, 256, true);
        }
        return GenSparseDataSet(nr, dim, sparsity);
    };
    auto train_ds = sparse_dataset_gen(nb, doc_sparsity);
    auto query_ds = sparse_dataset_gen(nq, query_sparsity);

    // Filter out the leading `filtered_docs` documents so that one or more whole windows
    // are skipped. Skipping leading windows exercises the posting-cursor sync path.
    auto filtered_docs = GENERATE(1024, 2048);
    CAPTURE(filtered_docs);
    auto bitset_data = GenerateBitsetWithFirstTbitsSet(nb, filtered_docs);
    knowhere::BitsetView bitset(bitset_data.data(), nb);

    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = metric;
    build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";
    build_json["sindi_window_size"] = window_size;
    build_json[knowhere::meta::BM25_K1] = 1.2;
    build_json[knowhere::meta::BM25_B] = 0.75;
    build_json[knowhere::meta::BM25_AVGDL] = 100;

    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = metric;
    search_json[knowhere::meta::BM25_K1] = 1.2;
    search_json[knowhere::meta::BM25_B] = 0.75;
    search_json[knowhere::meta::BM25_AVGDL] = 100;

    auto expected = knowhere::BruteForce::SearchSparse(train_ds, query_ds, search_json, bitset);
    REQUIRE(expected.has_value());

    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                   .value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    auto results = idx.Search(query_ds, search_json, bitset);
    REQUIRE(results.has_value());
    REQUIRE(GetKNNRecall(*expected.value(), *results.value()) >= 0.99f);

    auto* ids = results.value()->GetIds();
    auto k = results.value()->GetDim();
    for (int64_t i = 0; i < nq; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            if (ids[i * k + j] == -1) {
                break;
            }
            REQUIRE(!bitset.test(ids[i * k + j]));
        }
    }
}

TEST_CASE("Test SINDI Index Search Algo Mismatch", "[sparse][sindi]") {
    auto nb = 500;
    auto dim = 300;
    auto topk = 5;
    int64_t nq = 3;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;

    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    SECTION("SINDI index rejects non-SINDI search algos") {
        knowhere::Json build_json;
        build_json[knowhere::meta::DIM] = dim;
        build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "SINDI";

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        // Searching with DAAT_WAND on a SINDI-built index should fail
        auto bad_search_algo =
            GENERATE(std::string("DAAT_WAND"), std::string("DAAT_MAXSCORE"), std::string("TAAT_NAIVE"));
        CAPTURE(bad_search_algo);

        knowhere::Json search_json;
        search_json[knowhere::meta::TOPK] = topk;
        search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        search_json[knowhere::indexparam::SEARCH_ALGO] = bad_search_algo;

        auto results = idx.Search(query_ds, search_json, nullptr);
        REQUIRE(!results.has_value());
        REQUIRE(results.error() == knowhere::Status::invalid_args);
    }

    SECTION("Non-SINDI index rejects SINDI search algo") {
        knowhere::Json build_json;
        build_json[knowhere::meta::DIM] = dim;
        build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        build_json[knowhere::indexparam::INVERTED_INDEX_ALGO] = "DAAT_MAXSCORE";

        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
        REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

        auto bad_search_algo = GENERATE(std::string("SINDI"));
        CAPTURE(bad_search_algo);

        knowhere::Json search_json;
        search_json[knowhere::meta::TOPK] = topk;
        search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
        search_json[knowhere::indexparam::SEARCH_ALGO] = bad_search_algo;

        auto results = idx.Search(query_ds, search_json, nullptr);
        REQUIRE(!results.has_value());
        REQUIRE(results.error() == knowhere::Status::invalid_args);
    }
}

TEST_CASE("Test SINDI Index Default Algo for Version 10", "[sparse][sindi]") {
    auto nb = 500;
    auto dim = 300;
    auto topk = 5;
    int64_t nq = 3;
    auto doc_sparsity = 0.97f;
    auto query_sparsity = 0.99f;

    auto version = knowhere::Version::GetMaximumVersion().VersionNumber();
    auto train_ds = GenSparseDataSet(nb, dim, doc_sparsity);
    auto query_ds = GenSparseDataSet(nq, dim, query_sparsity);

    const std::string name = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    // For version >= 10 with IP metric, default algo should be SINDI
    // Build without specifying inverted_index_algo
    knowhere::Json build_json;
    build_json[knowhere::meta::DIM] = dim;
    build_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, build_json) == knowhere::Status::success);

    knowhere::Json gt_conf;
    gt_conf[knowhere::meta::DIM] = dim;
    gt_conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;
    gt_conf[knowhere::meta::TOPK] = topk;
    auto gt = knowhere::BruteForce::SearchSparse(train_ds, query_ds, gt_conf, nullptr);
    REQUIRE(gt.has_value());

    // Default search (INHERIT) should work and use SINDI
    knowhere::Json search_json;
    search_json[knowhere::meta::TOPK] = topk;
    search_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::IP;

    auto results = idx.Search(query_ds, search_json, nullptr);
    REQUIRE(results.has_value());
    float recall = GetKNNRecall(*gt.value(), *results.value());
    REQUIRE(recall >= 0.85);

    // Explicitly using SINDI search algo should also work
    search_json[knowhere::indexparam::SEARCH_ALGO] = "SINDI";
    results = idx.Search(query_ds, search_json, nullptr);
    REQUIRE(results.has_value());
    recall = GetKNNRecall(*gt.value(), *results.value());
    REQUIRE(recall >= 0.85);

    // Non-SINDI search algos should be rejected
    search_json[knowhere::indexparam::SEARCH_ALGO] = "DAAT_WAND";
    results = idx.Search(query_ds, search_json, nullptr);
    REQUIRE(!results.has_value());
}

#include "index/sparse/inverted_index.h"
#include "index/sparse/sindi_refinement.h"

namespace {
using RefineRow = knowhere::sparse::SparseRow<float>;
RefineRow
RefineTestRow(std::initializer_list<std::pair<uint32_t, float>> values) {
    RefineRow row(values.size());
    size_t i = 0;
    for (auto [id, value] : values) row.set_at(i++, id, value);
    return row;
}
knowhere::DataSetPtr
RefineDataset(const std::vector<RefineRow>& rows) {
    auto data = knowhere::GenDataSet(rows.size(), 100001, rows.data());
    data->SetIsSparse(true);
    return data;
}
knowhere::Json
RefineBuild(bool enabled = true) {
    return {{"metric_type", "IP"},
            {"inverted_index_algo", "SINDI"},
            {"refine", enabled},
            {"sindi_window_size", 4096},
            {"quant_type", "fp16"}};
}
knowhere::Json
RefineSearch() {
    return {{"metric_type", "IP"}, {"k", 1}, {"refine_k", 2.0}, {"refine_query_mass_percentage", 0.6}};
}
}  // namespace

TEST_CASE("SINDI mass and legacy count selection contracts", "[sparse][sindi][refinement]") {
    using namespace knowhere::sparse::inverted;
    auto q = RefineTestRow({{0, 50}, {1, 20}, {2, 10}, {3, 8}, {4, 5}, {5, 3}, {6, 2}, {7, 1}, {8, .6f}, {9, .4f}});
    auto selected = sindi::retain_query_mass(q, .7f);
    REQUIRE(selected.size() == 2);
    REQUIRE(selected[1].id == 1);
    std::vector<float> weights;
    for (size_t i = 0; i < q.size(); ++i) weights.push_back(q[i].val);
    REQUIRE(get_query_drop_threshold(weights, .3f) == 2);
    auto tied = RefineTestRow({{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    REQUIRE(sindi::retain_query_mass(tied, .5f).size() == 2);
    REQUIRE(sindi::retain_query_mass(tied, 1).size() == 4);
    auto eligible = sindi::filter_query_dimensions(RefineTestRow({{0, 100}, {1, 1}, {2, 1}}),
                                                   [](uint32_t dim) { return dim != 0; });
    auto filtered_tie = sindi::retain_query_mass(eligible, .5f);
    REQUIRE(filtered_tie.size() == 1);
    REQUIRE(filtered_tie[0].id == 1);  // weight ties still use external IDs

    REQUIRE(sindi::retain_query_mass(RefineTestRow({{0, 0}}), .5f).size() == 0);
    REQUIRE_FALSE(sindi::valid_refinement_row(RefineTestRow({{1, 1}, {0, 1}})));
    REQUIRE_FALSE(sindi::valid_refinement_row(RefineTestRow({{0, -1}})));
    REQUIRE(sindi::refinement_pool_size(3, 1.5f, 100) == 5);
    REQUIRE(sindi::refinement_pool_size(10, std::numeric_limits<float>::max(), 100) == 100);
    REQUIRE_THROWS(sindi::refinement_pool_size(10, std::numeric_limits<float>::infinity(), 100));
}

TEST_CASE("SINDI full-query refinement changes rank and persists", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    std::vector<RefineRow> base;
    base.push_back(RefineTestRow({{0, 10}}));
    base.push_back(RefineTestRow({{0, 9}, {100000, 9}}));
    std::vector<RefineRow> queries;
    queries.push_back(RefineTestRow({{0, 2}, {100000, 1}}));
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(index.Build(RefineDataset(base), RefineBuild()) == Status::success);
    const auto search = RefineSearch();
    auto check = [&](auto& idx) {
        auto result = idx.Search(RefineDataset(queries), search, nullptr);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == 1);
        REQUIRE(result.value()->GetDistance()[0] == 27);
    };
    check(index);
    auto one = search;
    one["refine_k"] = 1;
    auto result = index.Search(RefineDataset(queries), one, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 0);  // reranking cannot recover an absent candidate
    REQUIRE(result.value()->GetDistance()[0] == 20);
    BinarySet binary;
    REQUIRE(index.Serialize(binary) == Status::success);
    auto restored = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(restored.Deserialize(binary, Json{{"metric_type", "IP"}}) == Status::success);
    check(restored);
    SparseQuantIndexFile file(binary.GetByName(IndexEnum::INDEX_SPARSE_INVERTED_INDEX));
    auto mapped = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(mapped.DeserializeFromFile(file.path, Json{{"metric_type", "IP"}, {"enable_mmap", true}}) ==
            Status::success);
    check(mapped);
    for (auto field : {"drop_ratio_search", "refine_factor"}) {
        auto invalid = search;
        invalid[field] = field == std::string("refine_factor") ? 2.0 : .2;
        REQUIRE_FALSE(index.Search(RefineDataset(queries), invalid, nullptr).has_value());
    }
    for (auto field : {"refine_query_mass_percentage", "refine_k"}) {
        auto invalid = search;
        invalid[field] = 0;
        REQUIRE_FALSE(index.Search(RefineDataset(queries), invalid, nullptr).has_value());
    }
    auto legacy = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(legacy.Build(RefineDataset(base), RefineBuild(false)) == Status::success);
    REQUIRE_FALSE(legacy.Search(RefineDataset(queries), search, nullptr).has_value());
    auto legacy_search = Json{{"metric_type", "IP"}, {"k", 1}, {"drop_ratio_search", .5}, {"refine_factor", 1}};
    auto a = legacy.Search(RefineDataset(queries), legacy_search, nullptr);
    legacy_search["refine_factor"] = 10;
    auto b = legacy.Search(RefineDataset(queries), legacy_search, nullptr);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    REQUIRE(a.value()->GetIds()[0] == 0);
    REQUIRE(b.value()->GetIds()[0] == 0);
    REQUIRE(a.value()->GetDistance()[0] == b.value()->GetDistance()[0]);
}

TEST_CASE("SINDI refinement filters absent dimensions before mass pruning", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    const bool growable = GENERATE(false, true);
    const auto quant_type = "fp16";
    const auto type = growable ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    std::vector<RefineRow> base;
    base.push_back(RefineTestRow({{1, 1}}));
    base.push_back(RefineTestRow({{2, 2}}));
    std::vector<RefineRow> queries;
    // The absent weight alone used to satisfy the raw-query mass target.
    queries.push_back(RefineTestRow({{0, 100}, {1, .9f}, {2, .8f}, {3, 0}}));
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    auto build = RefineBuild();
    build["quant_type"] = quant_type;
    REQUIRE(index.Build(RefineDataset(base), build) == Status::success);
    auto search = RefineSearch();
    search["refine_k"] = 1;
    auto check = [&](auto& idx) {
        for (float mass : {.9f, 1.f}) {
            search["refine_query_mass_percentage"] = mass;
            auto result = idx.Search(RefineDataset(queries), search, nullptr);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetIds()[0] == 1);
            REQUIRE(result.value()->GetDistance()[0] == 1.6f);
        }
        std::vector<uint8_t> mask(1, 2);
        auto filtered = idx.Search(RefineDataset(queries), search, BitsetView(mask.data(), base.size()));
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetIds()[0] == 0);
        REQUIRE(filtered.value()->GetDistance()[0] == .9f);
        std::vector<RefineRow> unknown;
        unknown.push_back(RefineTestRow({{0, 100}, {3, 0}}));
        auto empty = idx.Search(RefineDataset(unknown), search, nullptr);
        REQUIRE(empty.has_value());
        REQUIRE(empty.value()->GetIds()[0] == -1);
        std::vector<RefineRow> tied;
        tied.push_back(RefineTestRow({{0, 100}, {1, 1}, {2, 1}}));
        auto tie_search = search;
        tie_search["refine_query_mass_percentage"] = .5;
        auto tie = idx.Search(RefineDataset(tied), tie_search, nullptr);
        REQUIRE(tie.has_value());
        REQUIRE(tie.value()->GetIds()[0] == 0);  // select the lower external dimension ID
        REQUIRE(tie.value()->GetDistance()[0] == 1);
    };
    check(index);
    if (!growable) {
        BinarySet binary;
        REQUIRE(index.Serialize(binary) == Status::success);
        auto restored = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
        REQUIRE(restored.Deserialize(binary, Json{{"metric_type", "IP"}}) == Status::success);
        check(restored);
        SparseQuantIndexFile file(binary.GetByName(type));
        auto mapped = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
        REQUIRE(mapped.DeserializeFromFile(file.path, Json{{"metric_type", "IP"}, {"enable_mmap", true}}) ==
                Status::success);
        check(mapped);
    }
    if (growable) {
        std::vector<RefineRow> added;
        added.push_back(RefineTestRow({{0, 1}}));
        REQUIRE(index.Add(RefineDataset(added), build) == Status::success);
        search["refine_query_mass_percentage"] = .9;
        auto result = index.Search(RefineDataset(queries), search, nullptr);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == 2);
        REQUIRE(result.value()->GetDistance()[0] == 100);
    }
}

TEST_CASE("SINDI refinement windows filters and growable Add", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    const auto window = GENERATE(1024, 4096, 65535);
    const bool growable = GENERATE(false, true);
    std::vector<RefineRow> base(70001);
    std::vector<uint32_t> ids = {0, 4095, 4096, 65534, 65535, 70000};
    for (size_t i = 0; i < ids.size(); ++i) base[ids[i]] = RefineTestRow({{0, float(10 - i)}, {100000, float(i * 4)}});
    std::vector<RefineRow> queries;
    queries.push_back(RefineTestRow({{0, 2}, {100000, 1}}));
    auto build = RefineBuild();
    build["sindi_window_size"] = window;
    auto type = growable ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    if (growable) {
        std::vector<RefineRow> first(base.begin(), base.begin() + 4096);
        std::vector<RefineRow> rest(base.begin() + 4096, base.end());
        REQUIRE(idx.Build(RefineDataset(first), build) == Status::success);
        REQUIRE(idx.Add(RefineDataset(rest), build) == Status::success);
    } else
        REQUIRE(idx.Build(RefineDataset(base), build) == Status::success);
    auto search = RefineSearch();
    search["refine_k"] = 10;
    auto result = idx.Search(RefineDataset(queries), search, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 70000);
    REQUIRE(result.value()->GetDistance()[0] == 30);
    std::vector<uint8_t> mask((base.size() + 7) / 8, 0);
    mask[70000 / 8] |= 1u << (70000 % 8);
    BitsetView bitset(mask.data(), base.size());
    result = idx.Search(RefineDataset(queries), search, bitset);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 65535);
    REQUIRE(result.value()->GetDistance()[0] == 28);
}

TEST_CASE("SINDI growing refinement keeps seek ranges across repeated Adds", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    const auto window = GENERATE(1024, 4096, 65535);
    const bool initially_empty = GENERATE(false, true);
    CAPTURE(window, initially_empty);
    std::vector<RefineRow> base(window - 1);
    if (!initially_empty) {
        base[0] = RefineTestRow({{0, 1}, {9, 2}});
        base.back() = RefineTestRow({{0, 3}, {9, 5}});
    }
    auto build = RefineBuild();
    build["sindi_window_size"] = window;
    auto growing =
        IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, 11).value();
    REQUIRE(growing.Build(RefineDataset(base), build) == Status::success);

    std::vector<RefineRow> queries{RefineTestRow({{0, 2}, {9, 1}, {100000, 3}}), RefineTestRow({{9, 2}})};
    auto check = [&] {
        auto sealed =
            IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        REQUIRE(sealed.Build(RefineDataset(base), build) == Status::success);
        auto search = RefineSearch();
        search["k"] = 4;
        search["refine_k"] = 16;
        for (const float mass : {1.f, .6f}) {
            search["refine_query_mass_percentage"] = mass;
            for (const bool filtered : {false, true}) {
                std::vector<uint8_t> mask((base.size() + 7) / 8, 0);
                if (filtered) {
                    mask[0] |= 1;
                    mask[(base.size() - 1) / 8] |= 1u << ((base.size() - 1) % 8);
                }
                const BitsetView bitset(mask.data(), base.size());
                auto expected = sealed.Search(RefineDataset(queries), search, bitset);
                auto actual = growing.Search(RefineDataset(queries), search, bitset);
                REQUIRE(expected.has_value());
                REQUIRE(actual.has_value());
                for (size_t q = 0; q < queries.size(); ++q) {
                    std::set<int64_t> seen;
                    for (size_t rank = 0; rank < 4; ++rank) {
                        const auto pos = q * 4 + rank;
                        const auto id = actual.value()->GetIds()[pos];
                        REQUIRE((id < 0) == (expected.value()->GetIds()[pos] < 0));
                        if (id < 0)
                            continue;
                        REQUIRE(id < int64_t(base.size()));
                        REQUIRE(seen.insert(id).second);
                        REQUIRE_FALSE(bitset.test(id));
                        float score = 0;
                        for (size_t i = 0; i < queries[q].size(); ++i)
                            for (size_t j = 0; j < base[id].size(); ++j)
                                if (queries[q][i].id == base[id][j].id)
                                    score += queries[q][i].val * float(fp16(base[id][j].val));
                        REQUIRE(actual.value()->GetDistance()[pos] == score);
                        REQUIRE(actual.value()->GetDistance()[pos] == expected.value()->GetDistance()[pos]);
                    }
                }
            }
        }
        REQUIRE(growing.Count() == base.size());
    };
    auto append = [&](const std::vector<RefineRow>& batch) {
        REQUIRE(growing.Add(RefineDataset(batch), build) == Status::success);
        base.insert(base.end(), batch.begin(), batch.end());
        check();
    };
    check();
    append({});
    append({RefineTestRow({{0, 7}, {9, 11}})});  // Finish the current window.
    append({RefineTestRow({{0, 13}, {100000, 17}}), RefineTestRow({{9, 19}, {100000, 23}})});
    std::vector<RefineRow> gap(2 * window + 1);
    gap.back() = RefineTestRow({{0, 29}, {100000, 31}});
    append(gap);  // Skip empty windows in the existing dimensions.
    append({RefineTestRow({{9, 37}, {100000, 41}})});
    const std::vector<RefineRow> invalid{RefineTestRow({{123, 1}}), RefineTestRow({{100000, -1}})};
    REQUIRE(growing.Add(RefineDataset(invalid), build) != Status::success);
    check();
    append({RefineTestRow({{0, 43}, {100000, 47}})});
}

TEST_CASE("SINDI refinement represented-value oracle and validation", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    std::vector<RefineRow> base;
    for (size_t i = 0; i < 1500; ++i)
        base.push_back(RefineTestRow({{0, 1.003f + float(i % 7) * .0007f}, {7, .5f}, {100000, float(i) / 1500}}));
    std::vector<RefineRow> queries;
    queries.push_back(RefineTestRow({{0, 2}, {7, .5f}, {100000, 1}}));
    auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(idx.Build(RefineDataset(base), RefineBuild()) == Status::success);
    auto search = RefineSearch();
    search["k"] = 2000;
    search["refine_k"] = 1.5;
    search["refine_query_mass_percentage"] = .7;
    auto result = idx.Search(RefineDataset(queries), search, nullptr);
    REQUIRE(result.has_value());
    for (size_t i = 0; i < 1500; ++i) {
        const auto id = result.value()->GetIds()[i];
        REQUIRE(id >= 0);
        REQUIRE(id < 1500);
        float reference = 0;
        for (auto term : {0, 2, 1})
            reference = std::fma(queries[0][term].val, float(fp16(base[id][term].val)), reference);
        REQUIRE(std::abs(result.value()->GetDistance()[i] - reference) < 1e-6f);
    }
    for (size_t i = 1500; i < 2000; ++i) REQUIRE(result.value()->GetIds()[i] == -1);
    auto invalid = RefineBuild();
    invalid["inverted_index_algo"] = "DAAT_WAND";
    auto bad = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(bad.Build(RefineDataset(base), invalid) != Status::success);
    auto v10 = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 10).value();
    REQUIRE(v10.Build(RefineDataset(base), RefineBuild()) != Status::success);
    std::vector<RefineRow> negative;
    negative.push_back(RefineTestRow({{0, -1}}));
    REQUIRE_FALSE(idx.Search(RefineDataset(negative), RefineSearch(), nullptr).has_value());
    auto range = RefineSearch();
    range["radius"] = 1;
    REQUIRE_FALSE(idx.RangeSearch(RefineDataset(queries), range, nullptr).has_value());
    BinarySet bytes;
    REQUIRE(idx.Serialize(bytes) == Status::success);
    auto binary = bytes.GetByName(IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
    using namespace sparse::inverted;
    uint32_t sections = 0;
    std::memcpy(&sections, binary->data.get() + kInvertedIndexFileHeaderSize, 4);
    bool corrupted = false;
    for (uint32_t i = 0; i < sections; ++i) {
        InvertedIndexSectionHeader header;
        std::memcpy(&header, binary->data.get() + kInvertedIndexFileHeaderSize + 4 + i * sizeof(header),
                    sizeof(header));
        if (header.type == InvertedIndexSectionType::SINDI_REFINEMENT) {
            uint32_t unsupported_version = 99;
            std::memcpy(binary->data.get() + header.offset, &unsupported_version, 4);
            corrupted = true;
        }
    }
    REQUIRE(corrupted);
    REQUIRE(bad.Deserialize(bytes, Json{{"metric_type", "IP"}}) != Status::success);
}

TEST_CASE("SINDI count threshold agrees with sorted reference", "[sparse][sindi][refinement]") {
    using namespace knowhere::sparse::inverted;
    for (size_t n : {0, 1, 2, 3, 10, 101})
        for (float ratio : {0.f, .1f, .3f, .7f, .99f}) {
            std::vector<float> values(n);
            for (size_t i = 0; i < n; ++i) values[i] = float((i * 17) % 11);  // zeros and ties
            auto sorted = values;
            std::sort(sorted.begin(), sorted.end());
            const auto count = static_cast<size_t>(ratio * n);
            const float threshold = count ? sorted[count] : 0;
            REQUIRE(get_query_drop_threshold(values, ratio) == threshold);
            REQUIRE(std::count_if(values.begin(), values.end(), [&](float v) { return v < threshold; }) <= count);
        }
}

TEST_CASE("Historical candidate-filter refinement agrees with direct lookup", "[sparse][sindi][refinement]") {
    // Port of the pre-eb69fcc1 algorithm's control flow, using current FP16 SINDI
    // for both passes. This is not a build of the historical FP32/WAND backend.
    using namespace knowhere;
    std::vector<RefineRow> base;
    base.push_back(RefineTestRow({{0, 10}}));
    base.push_back(RefineTestRow({{0, 9}, {100000, 9}}));
    base.push_back(RefineTestRow({{0, .1f}, {100000, 100}}));
    std::vector<RefineRow> queries;
    queries.push_back(RefineTestRow({{0, 2}, {100000, 1}}));
    auto make = [] {
        return IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    };
    auto legacy = make(), refined = make();
    REQUIRE(legacy.Build(RefineDataset(base), RefineBuild(false)) == Status::success);
    REQUIRE(refined.Build(RefineDataset(base), RefineBuild(true)) == Status::success);
    Json coarse_cfg = {{"metric_type", "IP"}, {"k", 2}, {"drop_ratio_search", .5}, {"dim_max_score_ratio", 1.05}};
    auto coarse = legacy.Search(RefineDataset(queries), coarse_cfg, nullptr);
    REQUIRE(coarse.has_value());
    uint8_t mask = 0xff;
    for (size_t i = 0; i < 2; ++i) mask &= ~(1u << coarse.value()->GetIds()[i]);
    auto full_cfg = coarse_cfg;
    full_cfg["k"] = 1;
    full_cfg["drop_ratio_search"] = 0;
    BitsetView allowed(&mask, base.size());
    auto filtered = legacy.Search(RefineDataset(queries), full_cfg, allowed);
    auto direct = refined.Search(RefineDataset(queries), RefineSearch(), nullptr);
    REQUIRE(filtered.has_value());
    REQUIRE(direct.has_value());
    REQUIRE(filtered.value()->GetIds()[0] == 1);
    REQUIRE(filtered.value()->GetIds()[0] == direct.value()->GetIds()[0]);
    REQUIRE(filtered.value()->GetDistance()[0] == direct.value()->GetDistance()[0]);
    auto unfiltered = legacy.Search(RefineDataset(queries), full_cfg, nullptr);
    REQUIRE(unfiltered.has_value());
    REQUIRE(unfiltered.value()->GetIds()[0] == 2);
}

TEST_CASE("SINDI refinement empty candidates and fractional API pool", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    std::vector<RefineRow> base;
    base.push_back(RefineTestRow({{0, 10}}));
    base.push_back(RefineTestRow({{0, 9}, {100000, 9}}));
    auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(idx.Build(RefineDataset(base), RefineBuild()) == Status::success);
    std::vector<RefineRow> query;
    query.push_back(RefineTestRow({{0, 2}, {100000, 1}}));
    auto search = RefineSearch();
    search["refine_k"] = 1.01;  // ceil(1 * 1.01) must retrieve two candidates.
    auto result = idx.Search(RefineDataset(query), search, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 1);
    REQUIRE(result.value()->GetDistance()[0] == 27);
    uint8_t mask = 0xff;
    result = idx.Search(RefineDataset(query), search, BitsetView(&mask, base.size()));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == -1);
    for (auto row : {RefineTestRow({}), RefineTestRow({{0, 0}}), RefineTestRow({{1, 10}})}) {
        std::vector<RefineRow> empty_coarse;
        empty_coarse.push_back(std::move(row));
        result = idx.Search(RefineDataset(empty_coarse), search, nullptr);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == -1);
    }
    std::vector<RefineRow> mixed;
    mixed.push_back(RefineTestRow({{1, 10}, {100000, 1}}));
    result = idx.Search(RefineDataset(mixed), search, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 1);
    REQUIRE(result.value()->GetDistance()[0] == 9);
    auto unsupported = RefineBuild();
    unsupported["metric_type"] = "BM25";
    auto other = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(other.Build(RefineDataset(base), unsupported) != Status::success);
    unsupported = RefineBuild();
    unsupported["quant_type"] = "fp32";
    REQUIRE(other.Build(RefineDataset(base), unsupported) != Status::success);
}

#include "index/sparse/sindi_packed12.h"
#include "index/sparse/sindi_simd.h"
TEST_CASE("SINDI U12 document ID packing", "[sparse][sindi][u4_u12]") {
    using namespace knowhere::sparse::inverted::sindi;
    std::vector<uint8_t> bytes(packed12_bytes(4097), 0);
    for (size_t i = 0; i < 4097; ++i) pack12(bytes.data(), i, i & 4095);
    for (size_t i = 0; i < 4097; ++i) REQUIRE(unpack12(bytes.data(), i) == (i & 4095));
    REQUIRE((bytes.back() & 0xf0) == 0);
    REQUIRE_THROWS(pack12(bytes.data(), 0, 4096));
    REQUIRE_THROWS(packed12_bytes(std::numeric_limits<size_t>::max()));
}

TEST_CASE("SINDI BM25 U12 LUT fitting and exact byte kernels", "[sparse][sindi][u4_u12]") {
    using namespace knowhere::sparse::inverted::sindi;
    std::array<uint64_t, 256> histogram{};
    for (size_t t = 1; t < 256; ++t) histogram[t] = t < 16 ? 1000000 : 1;
    const auto lut = fit_bm25_u4_lut(histogram, 1.2f);
    REQUIRE(lut.fingerprint() == fit_bm25_u4_lut(histogram, 1.2f).fingerprint());
    REQUIRE(lut.encode[0] == 0);
    REQUIRE(lut.decode[lut.encode[1]] == 1);
    for (size_t t = 1; t < 256; ++t) {
        REQUIRE(lut.encode[t] > 0);
        REQUIRE(lut.encode[t] < 16);
        REQUIRE(lut.ends[lut.encode[t]] >= t);
        REQUIRE(lut.encode[t] >= lut.encode[t - 1]);
    }
    REQUIRE_NOTHROW(fit_bm25_u4_lut({}, 0));
    REQUIRE_THROWS(fit_bm25_u4_lut({}, -1));
    std::vector<packed_bm25_accumulate_fn_t> kernels{bm25_accumulate_scalar_u12_u4_lut, get_packed_bm25_kernel()};
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
        kernels.push_back(bm25_accumulate_avx2_u12_u4_lut);
    }
#endif
    std::vector<float> lengths(4096), oracle(4096), actual(4096);
    for (size_t i = 0; i < 4096; ++i) lengths[i] = 1 + i % 211;
    for (size_t start : {0u, 1u, 2u, 3u}) {
        for (size_t n :
             {0u, 1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u, 23u, 24u, 25u, 31u, 32u, 33u, 63u, 64u, 129u, 4096u}) {
            const size_t count = start + n;
            std::vector<uint8_t> ids(packed12_bytes(count), 0), values(count / 2 + count % 2, 0);
            for (size_t i = 0; i < count; ++i) {
                const auto id = (i * 17) % 4096;
                pack12(ids.data(), i, id);
                values[i / 2] |= uint8_t(i % 16) << (4 * (i & 1));
            }
            std::fill(oracle.begin(), oracle.end(), .125f);
            for (size_t i = start; i < count; ++i) {
                const auto id = (i * 17) % 4096;
                const double tf = lut.decode[i % 16];
                oracle[id] += float(.7 * 2.2 * tf / (tf + 1.2 * (1 - .75) + 1.2 * .75 / 57 * lengths[id]));
            }
            for (auto fn : kernels) {
                std::fill(actual.begin(), actual.end(), .125f);
                const auto maximum = fn(.7f, values.data(), ids.data(), start, n, actual.data(), 1.2f, .75f, 57.f,
                                        lengths.data(), lut.decode.data());
                REQUIRE(std::abs(maximum - (n ? *std::max_element(oracle.begin(), oracle.end()) : 0.f)) < 2e-6f);
                for (size_t i = 0; i < 4096; ++i) REQUIRE(std::abs(actual[i] - oracle[i]) < 2e-6f);
            }
        }
    }
}

TEST_CASE("SINDI BM25 U12 LUT compact public lifecycle and decoded oracle", "[sparse][sindi][u4_u12]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    milvus::OpContext op_context;
    for (const std::string quant : {"u4_lut", "u4_lut_u12", "u4_lut_u16"}) {
        const bool u16_ids = quant == "u4_lut_u16";
        for (uint32_t window :
             (u16_ids ? std::vector<uint32_t>{1024, 4096, 8192, 65535} : std::vector<uint32_t>{1024, 4096})) {
            std::vector<RefineRow> rows(9001);
            std::array<uint64_t, 256> histogram{};
            for (size_t i = 0; i < rows.size(); ++i) {
                const float tf = i == 9000 ? 65535 : 1 + i % 255;
                rows[i] = RefineTestRow({{0, tf}, {7, float(1 + i % 13)}, {100000, float(1 + i % 17)}});
                for (size_t j = 0; j < rows[i].size(); ++j) ++histogram[std::min<unsigned>(rows[i][j].val, 255)];
            }
            const auto lut = sindi::fit_bm25_u4_lut(histogram, 1.2f);
            Json build{{"metric_type", "BM25"}, {"inverted_index_algo", "SINDI"},
                       {"quant_type", quant},   {"sindi_window_size", window},
                       {"refine", false},       {"bm25_k1", 1.2f},
                       {"bm25_b", .75f},        {"bm25_avgdl", 200.f}};
            auto idx =
                IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
            REQUIRE(idx.Build(RefineDataset(rows), build, true, {}, &op_context) == Status::success);
            auto original = build;
            original["quant_type"] = "u8";
            auto baseline =
                IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
            REQUIRE(baseline.Build(RefineDataset(rows), original, true, {}, &op_context) == Status::success);
            REQUIRE(idx.Size() < baseline.Size());
            std::vector<RefineRow> queries{RefineTestRow({{0, .7f}, {7, 1.3f}, {100000, .2f}})};
            Json search{{"metric_type", "BM25"}, {"k", 100},
                        {"bm25_k1", 1.2f},       {"bm25_b", .75f},
                        {"bm25_avgdl", 200.f},   {"dim_max_score_ratio", 1.05f}};
            auto make_oracle = [&](float avgdl) {
                std::vector<float> oracle(rows.size());
                for (size_t i = 0; i < rows.size(); ++i) {
                    double dl = 0, score = 0;
                    for (size_t j = 0; j < rows[i].size(); ++j) dl += rows[i][j].val;
                    for (size_t j = 0; j < rows[i].size(); ++j) {
                        const double tf = lut.decode[lut.encode[std::min<unsigned>(rows[i][j].val, 255)]];
                        score += queries[0][j].val * 2.2 * tf / (tf + 1.2 * (1 - .75 + .75 * dl / avgdl));
                    }
                    oracle[i] = score;
                }
                return oracle;
            };
            REQUIRE(make_oracle(201.f)[0] > make_oracle(200.f)[0]);
            REQUIRE(make_oracle(199.f)[0] < make_oracle(200.f)[0]);
            auto check = [&](auto& index, float avgdl = 200.f) {
                CAPTURE(quant, window, avgdl);
                const auto oracle = make_oracle(avgdl);
                auto sorted = oracle;
                std::sort(sorted.begin(), sorted.end(), std::greater<float>());
                auto requested = search;
                requested["bm25_avgdl"] = avgdl;
                auto result = index.Search(RefineDataset(queries), requested, nullptr);
                REQUIRE(result.has_value());
                std::set<int64_t> seen;
                for (size_t j = 0; j < 100; ++j) {
                    const auto id = result.value()->GetIds()[j];
                    REQUIRE(id >= 0);
                    REQUIRE(id < int64_t(rows.size()));
                    REQUIRE(seen.insert(id).second);
                    REQUIRE(std::abs(result.value()->GetDistance()[j] - oracle[id]) < 3e-6f);
                    REQUIRE(oracle[id] >= sorted[99] - 3e-6f);
                }
                if (avgdl != 200.f) {
                    // Iterator scoring is deferred: consume every result to check that
                    // both APIs use the requested statistic with the persisted LUT.
                    auto iterators = index.AnnIterator(RefineDataset(queries), requested, nullptr);
                    REQUIRE(iterators.has_value());
                    REQUIRE(iterators.value().size() == 1);
                    auto& iterator = iterators.value()[0];
                    seen.clear();
                    float previous = std::numeric_limits<float>::infinity();
                    while (true) {
                        auto has_next = iterator->HasNext();
                        REQUIRE(has_next.has_value());
                        if (!has_next.value()) {
                            break;
                        }
                        auto next = iterator->Next();
                        REQUIRE(next.has_value());
                        const auto [id, score] = next.value();
                        REQUIRE(id >= 0);
                        REQUIRE(id < int64_t(rows.size()));
                        REQUIRE(seen.insert(id).second);
                        REQUIRE(std::abs(score - oracle[id]) < 3e-6f);
                        REQUIRE(score <= previous + 3e-6f);
                        previous = score;
                    }
                    REQUIRE(seen.size() == rows.size());
                }
                std::vector<uint8_t> mask((rows.size() + 7) / 8, 255);
                auto none = index.Search(RefineDataset(queries), requested, BitsetView(mask.data(), rows.size()));
                REQUIRE(none.has_value());
                REQUIRE(none.value()->GetIds()[0] == -1);
                std::fill(mask.begin(), mask.end(), 0);
                std::fill(mask.begin(), mask.begin() + std::min<size_t>(window / 8, mask.size()), 255);
                auto filtered = index.Search(RefineDataset(queries), requested, BitsetView(mask.data(), rows.size()));
                REQUIRE(filtered.has_value());
                for (size_t j = 0; j < 100; ++j) {
                    if (window < rows.size())
                        REQUIRE(filtered.value()->GetIds()[j] >= window);
                    else
                        REQUIRE(filtered.value()->GetIds()[j] == -1);
                }
            };
            check(idx);
            std::vector<RefineRow> invalid_rebuild{RefineTestRow({{0, -1}})};
            REQUIRE(idx.Build(RefineDataset(invalid_rebuild), build) != Status::success);
            check(idx);
            check(idx, 201.f);
            check(idx, 199.f);
            for (const auto& mismatch : {Json{{"bm25_k1", 1.3f}}, Json{{"bm25_b", .8f}}}) {
                auto mismatched_search = search;
                mismatched_search.update(mismatch);
                REQUIRE_FALSE(idx.Search(RefineDataset(queries), mismatched_search, nullptr).has_value());
                REQUIRE_FALSE(idx.AnnIterator(RefineDataset(queries), mismatched_search, nullptr).has_value());
            }
            BinarySet bytes;
            REQUIRE(idx.Serialize(bytes) == Status::success);
            auto blob = bytes.GetByName(IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
            const auto sections = ReadSparseIndexSections(blob);
            REQUIRE(FindSection(sections, InvertedIndexSectionType::BM25_U8_OVERFLOWS) == nullptr);
            REQUIRE(FindSection(sections, InvertedIndexSectionType::SINDI_REFINEMENT) == nullptr);
            const auto* h = FindSection(sections, InvertedIndexSectionType::POSTING_LISTS);
            REQUIRE(h != nullptr);
            // Three dense terms, each with an odd number of postings. Canonical
            // concatenation pays a single odd tail, not one per term/window.
            const size_t windows = (rows.size() + window - 1) / window, n = rows.size() * 3;
            REQUIRE(h->size ==
                    68 + 1 + 3 * (4 + windows * 2) + 4 * 4 + (u16_ids ? 2 * n + n / 2 + n % 2 : 2 * n + n % 2));
            uint32_t serialized_quant;
            std::memcpy(&serialized_quant, blob->data.get() + 16, 4);
            REQUIRE(serialized_quant == static_cast<uint32_t>(u16_ids ? InvertedIndexQuantType::BM25_U4_LUT_U16
                                                                      : InvertedIndexQuantType::BM25_U4_LUT_U12));
            REQUIRE(std::memcmp(blob->data.get() + h->offset + 24, lut.decode.data(), 16) == 0);
            REQUIRE(std::memcmp(blob->data.get() + h->offset + 40, lut.ends.data(), 16) == 0);
            auto load = build;
            load.erase("quant_type");
            load.erase("sindi_window_size");
            auto restored =
                IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
            REQUIRE(restored.Deserialize(bytes, load) == Status::success);
            check(restored);
            check(restored, 201.f);
            check(restored, 199.f);
            auto conflict = load;
            conflict["quant_type"] = u16_ids ? "u4_lut_u12" : "u4_lut_u16";
            REQUIRE(restored.Deserialize(bytes, conflict) != Status::success);
            check(restored);
            SparseQuantIndexFile file(blob);
            auto mapped =
                IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
            REQUIRE(mapped.DeserializeFromFile(file.path, load) == Status::success);
            check(mapped);
            check(mapped, 201.f);
            check(mapped, 199.f);
            auto original_bytes = std::vector<uint8_t>(blob->data.get(), blob->data.get() + blob->size);
            for (size_t pos : {size_t(h->offset + 12), size_t(h->offset + 16), size_t(h->offset + 20),
                               size_t(h->offset + 24), size_t(h->offset + 40), size_t(h->offset + h->size - 1)}) {
                blob->data[pos] = 255;
                REQUIRE(restored.Deserialize(bytes, load) != Status::success);
                check(restored);
                std::memcpy(blob->data.get(), original_bytes.data(), original_bytes.size());
            }
            auto invalid_search = search;
            invalid_search["refine_k"] = 2;
            REQUIRE_FALSE(idx.Search(RefineDataset(queries), invalid_search, nullptr).has_value());
        }
    }
}

TEST_CASE("SINDI BM25 U12 LUT unsupported requests and invalid input", "[sparse][sindi][u4_u12]") {
    using namespace knowhere;
    Json build{{"metric_type", "BM25"},  {"inverted_index_algo", "SINDI"},
               {"quant_type", "u4_lut"}, {"sindi_window_size", 4096},
               {"refine", false},        {"bm25_k1", 1.2},
               {"bm25_b", .75},          {"bm25_avgdl", 20}};
    std::vector<RefineRow> rows{RefineTestRow({{0, 1}})};
    for (auto change :
         {Json{{"refine", true}}, Json{{"metric_type", "IP"}}, Json{{"sindi_window_size", 8192}},
          Json{{"inverted_index_algo", "DAAT_WAND"}}, Json{{"inverted_index_codec", "block_streamvbyte"}}}) {
        auto cfg = build;
        cfg.update(change);
        auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        REQUIRE(idx.Build(RefineDataset(rows), cfg) != Status::success);
    }
    for (float tf :
         {-1.f, -0.f, .5f, 65536.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        std::vector<RefineRow> invalid{RefineTestRow({{0, tf}})};
        REQUIRE(idx.Build(RefineDataset(invalid), build) != Status::success);
    }
    auto growable =
        IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, 11).value();
    REQUIRE(growable.Build(RefineDataset(rows), build) != Status::success);
}

TEST_CASE("SINDI rejects unsupported serialized posting formats", "[sparse][sindi][u4_u12]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    const auto quant = GENERATE("fp16", "fp32", "u4_lut_u12", "u4_lut_u16");
    const bool bm25 = std::string(quant).find("u4_lut") == 0;
    Json build{{"metric_type", bm25 ? "BM25" : "IP"},
               {"inverted_index_algo", "SINDI"},
               {"quant_type", quant},
               {"sindi_window_size", 4096},
               {"refine", false},
               {"bm25_k1", 1.2f},
               {"bm25_b", .75f},
               {"bm25_avgdl", 1.f}};
    std::vector<RefineRow> rows{RefineTestRow({{0, 1}})}, queries{RefineTestRow({{0, 1}})};
    auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(idx.Build(RefineDataset(rows), build) == Status::success);
    auto search = build;
    search["k"] = 1;
    auto check = [&] {
        auto hits = idx.Search(RefineDataset(queries), search, nullptr);
        REQUIRE(hits.has_value());
        REQUIRE(hits.value()->GetIds()[0] == 0);
        REQUIRE(std::abs(hits.value()->GetDistance()[0] - 1.f) < 2e-6f);
    };
    check();
    BinarySet bytes;
    REQUIRE(idx.Serialize(bytes) == Status::success);
    auto blob = bytes.GetByName(IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
    // Test unsupported serialized identities, without defining E5M7 hint behavior.
    // Reserved identities must fail before any payload is loaded or the old index replaced.
    const uint32_t reserved_quant = 6, reserved_encoding = 5;
    const auto sections = ReadSparseIndexSections(blob);
    const auto* postings = FindSection(sections, InvertedIndexSectionType::POSTING_LISTS);
    REQUIRE(postings != nullptr);
    const size_t encoding_offset = postings->offset;
    std::memcpy(blob->data.get() + 16, &reserved_quant, sizeof(reserved_quant));
    std::memcpy(blob->data.get() + encoding_offset, &reserved_encoding, sizeof(reserved_encoding));
    auto load = build;
    load["metric_type"] = "IP";
    load.erase("quant_type");
    REQUIRE(idx.Deserialize(bytes, load) != Status::success);
    check();
    SparseQuantIndexFile file(blob);
    for (bool mmap : {false, true}) {
        load["enable_mmap"] = mmap;
        REQUIRE(idx.DeserializeFromFile(file.path, load) != Status::success);
        check();
    }
}

TEST_CASE("SINDI BM25 U16 LUT kernels and full U16 window", "[sparse][sindi][u4_u16]") {
    using namespace knowhere;
    using namespace knowhere::sparse::inverted;
    using namespace knowhere::sparse::inverted::sindi;
    std::array<uint64_t, 256> hist{};
    for (size_t t = 1; t < 256; ++t) hist[t] = 256 - t;
    const auto lut = fit_bm25_u4_lut(hist, 1.2f);
    std::vector<packed_bm25_accumulate_fn_t> kernels{bm25_accumulate_scalar_u16_u4_lut, get_packed_bm25_kernel(true)};
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c"))
        kernels.push_back(bm25_accumulate_avx2_u16_u4_lut);
#endif
    std::vector<float> lengths(65535), oracle(65535), actual(65535);
    for (size_t i = 0; i < lengths.size(); ++i) lengths[i] = 1 + i % 211;
    for (size_t start : {0u, 1u, 2u, 3u}) {
        for (size_t n : {0u, 1u, 7u, 8u, 9u, 15u, 16u, 17u, 23u, 24u, 25u, 31u, 32u, 33u, 129u, 4096u, 65535u}) {
            const size_t count = start + n;
            // Deliberately unaligned U16 streams model canonical mapped sections.
            std::vector<uint8_t> storage(2 * count + 1), values(count / 2 + count % 2);
            auto* ids = storage.data() + 1;
            for (size_t i = 0; i < count; ++i) {
                const uint16_t id = (i * 31) % 65535;
                std::memcpy(ids + 2 * i, &id, 2);
                values[i / 2] |= uint8_t(i % 16) << (4 * (i & 1));
            }
            std::fill(oracle.begin(), oracle.end(), .125f);
            for (size_t i = start; i < count; ++i) {
                const size_t id = (i * 31) % 65535;
                const double tf = lut.decode[i % 16];
                oracle[id] += float(.7 * 2.2 * tf / (tf + 1.2 * (1 - .75) + 1.2 * .75 / 57 * lengths[id]));
            }
            for (auto fn : kernels) {
                std::fill(actual.begin(), actual.end(), .125f);
                const auto maximum = fn(.7f, values.data(), ids, start, n, actual.data(), 1.2f, .75f, 57,
                                        lengths.data(), lut.decode.data());
                REQUIRE(std::equal(actual.begin(), actual.end(), oracle.begin(),
                                   [](float a, float b) { return std::abs(a - b) < 2e-6f; }));
                REQUIRE(std::abs(maximum - (n ? *std::max_element(oracle.begin(), oracle.end()) : 0.f)) < 2e-6f);
            }
        }
    }
    // A dense 65535-posting window exercises the U16 count and highest valid ID.
    std::vector<RefineRow> rows(65535);
    for (auto& r : rows) r = RefineTestRow({{0, 1}});
    Json build{{"metric_type", "BM25"},
               {"inverted_index_algo", "SINDI"},
               {"quant_type", "u4_lut_u16"},
               {"sindi_window_size", 65535},
               {"refine", false},
               {"bm25_k1", 1.2f},
               {"bm25_b", .75f},
               {"bm25_avgdl", 1.f}};
    auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(idx.Build(RefineDataset(rows), build) == Status::success);
    BinarySet bytes;
    REQUIRE(idx.Serialize(bytes) == Status::success);
    auto blob = bytes.GetByName(IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
    const auto sections = ReadSparseIndexSections(blob);
    const auto* h = FindSection(sections, InvertedIndexSectionType::POSTING_LISTS);
    REQUIRE(h != nullptr);
    REQUIRE(h->size == 68 + 1 + 4 + 2 + 8 + 2 * rows.size() + (rows.size() + 1) / 2);
    auto cfg = build;
    cfg.erase("quant_type");
    cfg.erase("sindi_window_size");
    auto loaded = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(loaded.Deserialize(bytes, cfg) == Status::success);
    std::vector<RefineRow> queries{RefineTestRow({{0, 1}})};
    Json search{{"metric_type", "BM25"}, {"k", 10}, {"bm25_k1", 1.2f}, {"bm25_b", .75f}, {"bm25_avgdl", 1.f}};
    std::vector<uint8_t> mask((rows.size() + 7) / 8, 255);
    mask[65534 / 8] &= ~(1u << (65534 % 8));
    auto result = loaded.Search(RefineDataset(queries), search, BitsetView(mask.data(), rows.size()));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 65534);
    REQUIRE(std::abs(result.value()->GetDistance()[0] - 1.f) < 2e-6f);
    for (size_t j = 1; j < 10; ++j) REQUIRE(result.value()->GetIds()[j] == -1);
    for (auto change :
         {Json{{"sindi_window_size", 65536}}, Json{{"refine", true}}, Json{{"metric_type", "IP"}},
          Json{{"inverted_index_algo", "DAAT_WAND"}}, Json{{"inverted_index_codec", "block_streamvbyte"}}}) {
        auto bad = build;
        bad.update(change);
        REQUIRE(idx.Build(RefineDataset(rows), bad) != Status::success);
    }
    auto growable =
        IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, 11).value();
    REQUIRE(growable.Build(RefineDataset(rows), build) != Status::success);
}

namespace {

float
E5Oracle(uint16_t code) {
    const int exponent = code >> 7, fraction = code & 127;
    return exponent == 0 ? std::ldexp(float(fraction), -21) : std::ldexp(1.0f + float(fraction) / 128, exponent - 15);
}

float
E5Represented(float value) {
    knowhere::fp16 half(value);
    uint16_t bits;
    std::memcpy(&bits, &half, 2);
    return E5Oracle(bits >> 3);
}

}  // namespace

TEST_CASE("SINDI U12 E5M7 exhaustive codecs", "[sparse][sindi][u12]") {
    using namespace knowhere::sparse::inverted::sindi;
    std::vector<uint8_t> bytes(packed12_bytes(4097), 0);
    for (size_t i = 0; i < 4097; ++i) pack12(bytes.data(), i, i & 4095);
    for (size_t i = 0; i < 4097; ++i) REQUIRE(unpack12(bytes.data(), i) == (i & 4095));
    REQUIRE((bytes.back() & 0xf0) == 0);
    for (uint16_t c = 0; c < 4096; ++c) {
        if (c < 3968)
            REQUIRE(decode_e5m7(c) == E5Oracle(c));
        else
            REQUIRE_THROWS(decode_e5m7(c));
    }
    for (uint32_t b = 0; b < 65536; ++b) {
        uint16_t bits = b;
        knowhere::fp16 half;
        std::memcpy(&half, &bits, 2);
        if ((b & 0x8000) || (b & 0x7c00) == 0x7c00)
            REQUIRE_THROWS(encode_e5m7(half));
        else
            REQUIRE(encode_e5m7(half) == (b >> 3));
    }
    REQUIRE_THROWS(packed12_bytes(std::numeric_limits<size_t>::max()));
}

TEST_CASE("SINDI U12 E5M7 dispatched kernel tails and unroll", "[sparse][sindi][u12]") {
    using namespace knowhere::sparse::inverted::sindi;
    std::vector<packed_ip_accumulate_fn_t> kernels = {ip_accumulate_scalar_u12_e5m7, get_packed_ip_kernel()};
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma"))
        kernels.push_back(ip_accumulate_avx2_u12_e5m7);
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("f16c") &&
        __builtin_cpu_supports("fma"))
        kernels.push_back(ip_accumulate_avx512_u12_e5m7);
#endif
    std::vector<size_t> lengths = {0};
    for (size_t i = 1; i <= 129; ++i) lengths.push_back(i);
    for (auto i : {255, 256, 257, 511, 512, 513, 4095, 4096}) lengths.push_back(i);
    for (size_t start = 0; start < 4; ++start)
        for (size_t n : lengths) {
            // Deliberately unaligned byte bases; allocation ends exactly at stream end.
            std::vector<uint8_t> ids(packed12_bytes(start + n) + 1), vals(ids.size());
            for (size_t j = 0; j < start + n; ++j) {
                pack12(ids.data() + 1, j, (j * 17) % 4096);
                pack12(vals.data() + 1, j, (j * 37) % 3968);
            }
            std::vector<float> scores(4096, .25f), expected = scores;
            float maximum = 0;
            for (size_t j = start; j < start + n; ++j) {
                const auto id = (j * 17) % 4096;
                expected[id] = std::fma(.75f, E5Oracle((j * 37) % 3968), expected[id]);
                maximum = std::max(maximum, expected[id]);
            }
            for (auto kernel : kernels) {
                std::fill(scores.begin(), scores.end(), .25f);
                REQUIRE(kernel(.75f, vals.data() + 1, ids.data() + 1, start, n, scores.data()) == maximum);
                REQUIRE(scores == expected);
            }
        }
}

TEST_CASE("SINDI U12 E5M7 API oracle Add and persistence", "[sparse][sindi][u12]") {
    using namespace knowhere;
    const bool refine = GENERATE(false, true);
    const bool growable = GENERATE(false, true);
    std::vector<RefineRow> base;
    for (size_t i = 0; i < 8203; ++i) {
        if (i % 4095 == 0)
            base.push_back(RefineTestRow({{0, 1.003f + float(i % 97) / 100}, {7, .1257f}, {100000, 2.019f}}));
        else
            base.push_back(RefineTestRow({{0, 1.003f + float(i % 97) / 100}}));
    }
    auto build = RefineBuild(refine);
    build["quant_type"] = "e5m7";
    const auto type = growable ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    if (growable) {
        std::vector<RefineRow> first(base.begin(), base.begin() + 4095), rest(base.begin() + 4095, base.end());
        REQUIRE(idx.Build(RefineDataset(first), build) == Status::success);
        REQUIRE(idx.Add(RefineDataset(rest), build) == Status::success);
        std::vector<RefineRow> invalid{RefineTestRow({{0, -0.0f}})};
        REQUIRE(idx.Add(RefineDataset(invalid), build) != Status::success);
        REQUIRE(idx.Count() == base.size());
    } else
        REQUIRE(idx.Build(RefineDataset(base), build) == Status::success);
    std::vector<RefineRow> query{RefineTestRow({{0, 2}, {7, .5f}, {100000, 1}})};
    Json search{{"metric_type", "IP"}, {"k", base.size() + 3}};
    if (refine) {
        search["refine_query_mass_percentage"] = .5f;
        search["refine_k"] = 1.5f;
    }
    auto check = [&](auto& index) {
        auto result = index.Search(RefineDataset(query), search, nullptr);
        REQUIRE(result.has_value());
        std::set<int64_t> seen;
        for (size_t j = 0; j < base.size(); ++j) {
            auto id = result.value()->GetIds()[j];
            REQUIRE(id >= 0);
            REQUIRE(id < int64_t(base.size()));
            REQUIRE(seen.insert(id).second);
            float score = 2 * E5Represented(base[id][0].val);
            if (base[id].size() > 1) {
                score = std::fma(1.0f, E5Represented(base[id][2].val), score);
                score = std::fma(.5f, E5Represented(base[id][1].val), score);
            }
            REQUIRE(std::abs(result.value()->GetDistance()[j] - score) < 1e-6f);
        }
        REQUIRE(result.value()->GetIds()[base.size()] == -1);
        std::vector<uint8_t> mask((base.size() + 7) / 8, 255);
        auto empty = index.Search(RefineDataset(query), search, BitsetView(mask.data(), base.size()));
        REQUIRE(empty.has_value());
        REQUIRE(empty.value()->GetIds()[0] == -1);
    };
    check(idx);
    if (!growable) {
        BinarySet bytes;
        REQUIRE(idx.Serialize(bytes) == Status::success);
        auto restored = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
        REQUIRE(restored.Deserialize(bytes, Json{{"metric_type", "IP"}}) == Status::success);
        check(restored);
        SparseQuantIndexFile file(bytes.GetByName(type));
        auto mapped = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
        REQUIRE(mapped.DeserializeFromFile(file.path, Json{{"metric_type", "IP"}, {"enable_mmap", true}}) ==
                Status::success);
        check(mapped);
        auto blob = bytes.GetByName(type);
        using namespace sparse::inverted;
        uint32_t count;
        std::memcpy(&count, blob->data.get() + 32, 4);
        for (size_t i = 0; i < count; ++i) {
            InvertedIndexSectionHeader h;
            std::memcpy(&h, blob->data.get() + 36 + i * sizeof(h), sizeof(h));
            if (h.type == InvertedIndexSectionType::POSTING_LISTS) {
                uint32_t unsupported = 99;
                std::memcpy(blob->data.get() + h.offset + 12, &unsupported, 4);
            }
        }
        REQUIRE(restored.Deserialize(bytes, Json{{"metric_type", "IP"}}) != Status::success);
    }
}

TEST_CASE("SINDI U12 E5M7 invalid build contracts", "[sparse][sindi][u12]") {
    using namespace knowhere;
    std::vector<RefineRow> rows{RefineTestRow({{0, 1}})};
    auto build = RefineBuild(false);
    build["quant_type"] = "e5m7";
    for (auto change : {Json{{"metric_type", "BM25"}}, Json{{"inverted_index_algo", "DAAT_WAND"}},
                        Json{{"sindi_window_size", 1024}}, Json{{"inverted_index_codec", "block_streamvbyte"}}}) {
        auto cfg = build;
        cfg.update(change);
        auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        REQUIRE(idx.Build(RefineDataset(rows), cfg) != Status::success);
    }
    for (float value :
         {-1.f, -0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), 1e10f}) {
        auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        std::vector<RefineRow> invalid{RefineTestRow({{0, value}})};
        REQUIRE(idx.Build(RefineDataset(invalid), build) != Status::success);
    }
}

TEST_CASE("SINDI refined coordinate validation preserves build and Add contracts", "[sparse][sindi][refinement]") {
    using namespace knowhere;
    const bool growable = GENERATE(false, true);
    const auto quant = GENERATE(std::string("fp16"), std::string("e5m7"));
    const auto type = growable ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto build = RefineBuild();
    build["quant_type"] = quant;
    const auto create = [&] { return IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value(); };
    const std::vector<RefineRow> invalid_rows{RefineTestRow({{0, -1e-9f}}),
                                              RefineTestRow({{0, 0}, {0, 0}}),
                                              RefineTestRow({{7, 0}, {0, 0}}),
                                              RefineTestRow({{0, std::numeric_limits<float>::quiet_NaN()}}),
                                              RefineTestRow({{0, std::numeric_limits<float>::infinity()}}),
                                              RefineTestRow({{0, 1e10f}})};
    for (const auto& row : invalid_rows) {
        auto index = create();
        std::vector<RefineRow> invalid{row};
        REQUIRE(index.Build(RefineDataset(invalid), build) != Status::success);
    }
    std::vector<RefineRow> negative_zero{RefineTestRow({{0, -0.f}})};
    auto zero_index = create();
    REQUIRE((zero_index.Build(RefineDataset(negative_zero), build) == Status::success) == (quant == "fp16"));
    if (growable) {
        auto index = create();
        std::vector<RefineRow> valid{RefineTestRow({{0, 1}})};
        REQUIRE(index.Build(RefineDataset(valid), build) == Status::success);
        for (const auto& row : invalid_rows) {
            std::vector<RefineRow> invalid{row};
            REQUIRE(index.Add(RefineDataset(invalid), build) != Status::success);
            REQUIRE(index.Count() == 1);
        }
        const bool accepts_negative_zero = quant == "fp16";
        REQUIRE((index.Add(RefineDataset(negative_zero), build) == Status::success) == accepts_negative_zero);
        REQUIRE(index.Count() == (accepts_negative_zero ? 2 : 1));
        REQUIRE(index.Add(RefineDataset(valid), build) == Status::success);
        REQUIRE(index.Count() == (accepts_negative_zero ? 3 : 2));
    }
}

TEST_CASE("SINDI U12 E5M7 sparse windows new dimensions and failure isolation", "[sparse][sindi][u12]") {
    using namespace knowhere;
    for (bool growable : {false, true}) {
        const auto type = growable ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
        std::vector<RefineRow> base(70001);
        base[0] = RefineTestRow({{0, 10}});
        base[4095] = RefineTestRow({{0, 9}});
        base[4096] = RefineTestRow({{0, 8}, {100000, 20}});
        base[70000] = RefineTestRow({{0, 7}, {100000, 30}});
        auto cfg = RefineBuild();
        cfg["quant_type"] = "e5m7";
        auto idx = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
        if (growable) {
            std::vector<RefineRow> first(base.begin(), base.begin() + 4096), last(base.begin() + 4096, base.end());
            REQUIRE(idx.Build(RefineDataset(first), cfg) == Status::success);
            REQUIRE(idx.Add(RefineDataset(last), cfg) == Status::success);
        } else
            REQUIRE(idx.Build(RefineDataset(base), cfg) == Status::success);
        std::vector<RefineRow> query{RefineTestRow({{0, 2}, {100000, 1}})};
        auto search = RefineSearch();
        search["refine_k"] = 4;
        auto result = idx.Search(RefineDataset(query), search, nullptr);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == 70000);
        REQUIRE(result.value()->GetDistance()[0] == 44);
        std::vector<uint8_t> mask((base.size() + 7) / 8, 0);
        std::fill(mask.begin(), mask.begin() + 4096 / 8, 255);
        mask[70000 / 8] |= 1u << (70000 % 8);
        auto filtered = idx.Search(RefineDataset(query), search, BitsetView(mask.data(), base.size()));
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetIds()[0] == 4096);
        REQUIRE(filtered.value()->GetDistance()[0] == 36);
        Json range{{"metric_type", "IP"}, {"radius", 30}};
        auto ranged = idx.RangeSearch(RefineDataset(query), range, nullptr);
        REQUIRE(ranged.has_value());
        REQUIRE(ranged.value()->GetLims()[1] == 2);
        if (!growable) {
            BinarySet bytes;
            REQUIRE(idx.Serialize(bytes) == Status::success);
            auto blob = bytes.GetByName(type);
            auto original = std::vector<uint8_t>(blob->data.get(), blob->data.get() + blob->size);
            using namespace sparse::inverted;
            InvertedIndexSectionHeader h;
            std::memcpy(&h, blob->data.get() + 36, sizeof(h));
            const std::vector<size_t> corrupt_positions = {size_t(h.offset + 12), size_t(h.offset + 16),
                                                           size_t(h.offset + h.size - 1)};
            for (auto position : corrupt_positions) {
                blob->data[position] = 255;
                REQUIRE(idx.Deserialize(bytes, Json{{"metric_type", "IP"}}) != Status::success);
                auto after = idx.Search(RefineDataset(query), search, nullptr);
                REQUIRE(after.has_value());
                REQUIRE(after.value()->GetIds()[0] == 70000);
                std::memcpy(blob->data.get(), original.data(), original.size());
            }
        }
    }
}

TEST_CASE("SINDI growing E5M7 packed tails survive repeated Adds", "[sparse][sindi][u12]") {
    using namespace knowhere;
    const bool refine = GENERATE(false, true);
    auto build = RefineBuild(refine);
    build["quant_type"] = "e5m7";
    auto growing =
        IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, 11).value();
    std::vector<RefineRow> base;
    auto append_rows = [&](size_t count) {
        std::vector<RefineRow> batch;
        for (size_t i = base.size(); i < base.size() + count; ++i) {
            std::vector<std::pair<uint32_t, float>> entries;
            if (i % 2 == 0)
                entries.emplace_back(0, 1.0077999830245972f + float(i % 17));
            if (i % 3 == 0)
                entries.emplace_back(7, .1257f + float(i % 11));
            if (i >= 8192 && i % 5 == 0)
                entries.emplace_back(100000, 31.019f + float(i % 23));
            RefineRow row(entries.size());
            for (size_t j = 0; j < entries.size(); ++j) row.set_at(j, entries[j].first, entries[j].second);
            batch.push_back(std::move(row));
        }
        return batch;
    };
    auto first = append_rows(4093);
    REQUIRE(growing.Build(RefineDataset(first), build) == Status::success);
    base.insert(base.end(), first.begin(), first.end());
    std::vector<RefineRow> queries{RefineTestRow({{0, 2}, {7, .5f}, {100000, 1}}), RefineTestRow({{0, 1}}),
                                   RefineTestRow({{7, 1}}), RefineTestRow({{100000, 1}})};
    for (size_t count : {0, 1, 1, 1, 1, 3, 4097, 8193, 1, 2}) {
        CAPTURE(refine, count, base.size());
        auto batch = append_rows(count);
        REQUIRE(growing.Add(RefineDataset(batch), build) == Status::success);
        base.insert(base.end(), batch.begin(), batch.end());
        REQUIRE(growing.Count() == int64_t(base.size()));
        auto sealed =
            IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        REQUIRE(sealed.Build(RefineDataset(base), build) == Status::success);
        for (int filter : {0, 1, 2}) {
            std::vector<uint8_t> mask((base.size() + 7) / 8, filter == 2 ? 255 : 0);
            if (filter == 1) {
                // Skip a whole window, then filter individual documents in later windows.
                std::fill_n(mask.begin(), std::min<size_t>(512, mask.size()), 255);
                for (size_t i = 4096; i < base.size(); i += 7) mask[i / 8] |= 1u << (i % 8);
            }
            BitsetView bitset(mask.data(), base.size());
            Json search{{"metric_type", "IP"},
                        {"k", 17},
                        {"dim_max_score_ratio", 1.0},
                        {"refine_query_mass_percentage", 1.0},
                        {"refine_k", refine ? 2 : 1}};
            auto result = growing.Search(RefineDataset(queries), search, bitset);
            auto reference = sealed.Search(RefineDataset(queries), search, bitset);
            REQUIRE(result.has_value());
            REQUIRE(reference.has_value());
            for (size_t q = 0; q < queries.size(); ++q) {
                std::vector<float> scores(base.size(), 0), ranked;
                for (size_t d = 0; d < base.size(); ++d) {
                    if (bitset.test(d))
                        continue;
                    for (size_t j = 0; j < queries[q].size(); ++j)
                        for (size_t t = 0; t < base[d].size(); ++t)
                            if (queries[q][j].id == base[d][t].id)
                                scores[d] = std::fma(queries[q][j].val, E5Represented(base[d][t].val), scores[d]);
                    if (scores[d] > 0)
                        ranked.push_back(scores[d]);
                }
                std::sort(ranked.begin(), ranked.end(), std::greater<>());
                std::set<int64_t> seen;
                for (size_t j = 0; j < 17; ++j) {
                    const size_t pos = q * 17 + j;
                    const auto id = result.value()->GetIds()[pos];
                    if (j >= ranked.size()) {
                        REQUIRE(id == -1);
                        REQUIRE(reference.value()->GetIds()[pos] == -1);
                        continue;
                    }
                    REQUIRE(id >= 0);
                    REQUIRE(id < int64_t(base.size()));
                    REQUIRE(seen.insert(id).second);
                    REQUIRE_FALSE(bitset.test(id));
                    REQUIRE(std::abs(result.value()->GetDistance()[pos] - scores[id]) < 2e-5f);
                    REQUIRE(std::abs(result.value()->GetDistance()[pos] - ranked[j]) < 2e-5f);
                    REQUIRE(std::abs(reference.value()->GetDistance()[pos] - ranked[j]) < 2e-5f);
                }
                if (!refine) {
                    std::vector<RefineRow> query{queries[q]};
                    Json range{{"metric_type", "IP"}, {"radius", 20.0f}};
                    auto ranged = growing.RangeSearch(RefineDataset(query), range, bitset);
                    REQUIRE(ranged.has_value());
                    std::set<int64_t> expected;
                    for (size_t d = 0; d < scores.size(); ++d)
                        if (scores[d] > 20)
                            expected.insert(d);
                    REQUIRE(ranged.value()->GetLims()[1] == expected.size());
                    for (size_t j = 0; j < ranged.value()->GetLims()[1]; ++j) {
                        const auto id = ranged.value()->GetIds()[j];
                        REQUIRE(expected.erase(id) == 1);
                        REQUIRE(std::abs(ranged.value()->GetDistance()[j] - scores[id]) < 2e-5f);
                    }
                    REQUIRE(expected.empty());
                }
            }
        }
        std::vector<RefineRow> invalid{RefineTestRow({{0, 2}}), RefineTestRow({{999999, -1}})};
        const auto bytes = growing.Size();
        REQUIRE(growing.Add(RefineDataset(invalid), build) != Status::success);
        REQUIRE(growing.Count() == int64_t(base.size()));
        REQUIRE(growing.Size() == bytes);
    }
    BinarySet bytes;
    REQUIRE(growing.Serialize(bytes) == Status::not_implemented);
}

TEST_CASE("SINDI growing E5M7 pruning bounds include upward rounding", "[sparse][sindi][u12]") {
    using namespace knowhere;
    auto build = RefineBuild(false);
    build["quant_type"] = "e5m7";
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC, 11).value();
    std::vector<RefineRow> first(4096);
    first[0] = RefineTestRow({{7, 1}});
    REQUIRE(index.Build(RefineDataset(first), build) == Status::success);
    // The input is below the first window's score, but its FP16 -> E5M7
    // representation rounds up above it. A raw-input maximum prunes the winner.
    std::vector<RefineRow> next{RefineTestRow({{0, 1.0077999830245972f}})};
    REQUIRE(index.Add(RefineDataset(next), build) == Status::success);
    std::vector<RefineRow> query{RefineTestRow({{0, 1}, {7, 1.007805f}})};
    Json search{{"metric_type", "IP"}, {"k", 1}, {"dim_max_score_ratio", 1.0}};
    auto result = index.Search(RefineDataset(query), search, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 4096);
    REQUIRE(result.value()->GetDistance()[0] == E5Represented(next[0][0].val));
}

TEST_CASE("SINDI growing E5M7 retains compression with append capacity", "[sparse][sindi][u12]") {
    using namespace knowhere;
    auto build = RefineBuild(false);
    auto packed_build = build;
    packed_build["quant_type"] = "e5m7";
    const auto type = IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC;
    auto packed = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    auto typed = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    RefineRow row(32);
    for (size_t d = 0; d < 32; ++d) row.set_at(d, d, 1.0078f + float(d) / 100);
    std::vector<RefineRow> initial(8191, row);
    REQUIRE(packed.Build(RefineDataset(initial), packed_build) == Status::success);
    REQUIRE(typed.Build(RefineDataset(initial), build) == Status::success);
    REQUIRE(packed.Size() < typed.Size());
    for (size_t count : {1, 32, 1, 2}) {
        std::vector<RefineRow> batch(count, row);
        REQUIRE(packed.Add(RefineDataset(batch), packed_build) == Status::success);
        REQUIRE(typed.Add(RefineDataset(batch), build) == Status::success);
        REQUIRE(packed.Count() == typed.Count());
        REQUIRE(packed.Size() < typed.Size());
    }
}

TEST_CASE("Sparse parallel build scan validates coordinates and aggregate posting limits", "[sparse][build]") {
    using namespace knowhere;
    using namespace sparse::inverted;
    const bool nested = GENERATE(false, true);
    KnowhereConfig::SetBuildThreadPoolSize(8);
    const auto pool = ThreadPool::GetGlobalBuildThreadPool();
    const auto run = [&](auto&& function) {
        if (nested)
            return pool->push([&] { return function(); }).get();
        return function();
    };
    REQUIRE(run([&] { return GetParallelBuildConcurrency(803); }) ==
            (nested ? size_t{1} : std::min<size_t>(8, pool->size())));
    std::vector<RefineRow> rows(803, RefineTestRow({{0, 1}, {7, 1e-9f}, {20, 0}}));
    const auto validate = [](const RefineRow& row, size_t j) {
        return std::isfinite(row[j].val) && row[j].val >= 0 && (j == 0 || row[j - 1].id < row[j].id);
    };
    std::vector<uint32_t> nnzs(rows.size());
    std::vector<float> sums(rows.size());
    auto scan = run([&] { return scan_rows_for_build(rows.data(), rows.size(), &nnzs, &sums, validate, rows.size()); });
    REQUIRE(scan.valid);
    REQUIRE(scan.total_postings == rows.size());
    REQUIRE(scan.external_dims == DimensionSet{0});
    auto unbounded = run([&] { return scan_rows_for_build(rows.data(), rows.size(), nullptr, nullptr, validate); });
    REQUIRE(unbounded.valid);
    REQUIRE(unbounded.total_postings == rows.size());
    auto ordinary = run([&] { return scan_rows_for_build(rows.data(), rows.size()); });
    REQUIRE(ordinary.valid);
    REQUIRE(ordinary.total_postings == rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        REQUIRE(nnzs[i] == 3);
        REQUIRE(sums[i] == 1);
    }
    for (size_t limit : {size_t{1}, rows.size() - 1}) {
        auto limited =
            run([&] { return scan_rows_for_build(rows.data(), rows.size(), nullptr, nullptr, validate, limit); });
        REQUIRE_FALSE(limited.valid);
        REQUIRE(limited.external_dims.empty());
    }
    for (size_t position : {size_t{0}, size_t{100}, rows.size() - 1}) {
        for (const auto& invalid : {RefineTestRow({{0, 1}, {7, -1e-9f}}), RefineTestRow({{0, 0}, {0, 0}}),
                                    RefineTestRow({{0, std::numeric_limits<float>::quiet_NaN()}})}) {
            auto bad = rows;
            bad[position] = invalid;
            REQUIRE_FALSE(
                run([&] { return scan_rows_for_build(bad.data(), bad.size(), nullptr, nullptr, validate); }).valid);
        }
    }
    const auto throwing = [](const RefineRow&, size_t) -> bool { throw std::runtime_error("scan failure"); };
    REQUIRE_THROWS_AS(run([&] { return scan_rows_for_build(rows.data(), rows.size(), nullptr, nullptr, throwing); }),
                      std::runtime_error);
    REQUIRE(run([&] { return scan_rows_for_build(rows.data(), 0, nullptr, nullptr, validate, 0); }).valid);
    REQUIRE_FALSE(
        run([&] { return scan_rows_for_build(rows.data(), rows.size(), nullptr, nullptr, validate, 0); }).valid);
}

TEST_CASE("SINDI sealed E5M7 parallel packing preserves cross-dimension pairs and maxima",
          "[sparse][sindi][u12][build]") {
    using namespace knowhere;
    using namespace sparse::inverted;
    const bool nested = GENERATE(false, true);
    const bool refine = GENERATE(false, true);
    KnowhereConfig::SetBuildThreadPoolSize(8);
    const auto pool = ThreadPool::GetGlobalBuildThreadPool();
    constexpr size_t dimensions = 33, row_count = 4113;
    const auto count_for_dim = [](size_t dim) { return 4097 + 2 * (dim % 9); };
    const auto value_at = [](size_t row, size_t dim) { return 1.0077999830245972f + float((row + dim) % 31) * .017f; };
    std::vector<RefineRow> rows;
    for (size_t row = 0; row < row_count; ++row) {
        size_t count = 0;
        for (size_t dim = 0; dim < dimensions; ++dim) count += row < count_for_dim(dim);
        RefineRow values(count);
        size_t next = 0;
        for (size_t dim = 0; dim < dimensions; ++dim)
            if (row < count_for_dim(dim))
                values.set_at(next++, dim, value_at(row, dim));
        rows.push_back(std::move(values));
    }
    auto build = RefineBuild(refine);
    build["quant_type"] = "e5m7";
    const auto type = IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    const auto construct = [&] { return index.Build(RefineDataset(rows), build); };
    REQUIRE((nested ? pool->push(construct).get() : construct()) == Status::success);
    BinarySet bytes;
    REQUIRE(index.Serialize(bytes) == Status::success);
    auto blob = bytes.GetByName(type);
    const auto read32 = [&](size_t offset) {
        REQUIRE(offset + 4 <= size_t(blob->size));
        uint32_t value;
        std::memcpy(&value, blob->data.get() + offset, 4);
        return value;
    };
    const auto sections = ReadSparseIndexSections(blob);
    const auto* postings = FindSection(sections, InvertedIndexSectionType::POSTING_LISTS);
    const auto* reverse = FindSection(sections, InvertedIndexSectionType::DIM_MAP_REVERSE);
    const auto* maxima = FindSection(sections, InvertedIndexSectionType::MAX_SCORES_PER_DIM);
    REQUIRE(postings != nullptr);
    REQUIRE(reverse != nullptr);
    REQUIRE(maxima != nullptr);
    size_t offset = postings->offset + 24 + (dimensions + 7) / 8;
    for (size_t dim = 0; dim < dimensions; ++dim) {
        const size_t length = read32(offset);
        offset += 4 + length;
    }
    std::vector<uint32_t> starts;
    for (size_t dim = 0; dim <= dimensions; ++dim) starts.push_back(read32(offset + 4 * dim));
    offset += 4 * (dimensions + 1);
    const size_t packed_bytes = sindi::packed12_bytes(starts.back());
    REQUIRE(starts.back() % 2 == 1);
    REQUIRE(offset + 2 * packed_bytes == postings->offset + postings->size);
    for (size_t dim = 0; dim < dimensions; ++dim) {
        const auto external = read32(reverse->offset + 4 * dim);
        REQUIRE(external < dimensions);
        REQUIRE(starts[dim + 1] - starts[dim] == count_for_dim(external));
        float maximum = 0;
        for (size_t row = 0; row < count_for_dim(external); ++row) {
            const size_t position = starts[dim] + row;
            REQUIRE(sindi::unpack12(blob->data.get() + offset, position) == row % 4096);
            const float represented = E5Represented(value_at(row, external));
            REQUIRE(sindi::decode_e5m7(sindi::unpack12(blob->data.get() + offset + packed_bytes, position)) ==
                    represented);
            maximum = std::max(maximum, represented);
        }
        float stored_maximum;
        std::memcpy(&stored_maximum, blob->data.get() + maxima->offset + 4 * dim, 4);
        REQUIRE(stored_maximum == maximum);
    }
    REQUIRE((blob->data[offset + packed_bytes - 1] & 0xf0) == 0);
    REQUIRE((blob->data[offset + 2 * packed_bytes - 1] & 0xf0) == 0);
    auto restored = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    REQUIRE(restored.Deserialize(bytes, Json{{"metric_type", "IP"}}) == Status::success);
}

TEST_CASE("Sparse index search stops for a cancelled request", "[sparse][cancellation]") {
    const auto nb = 500;
    const auto dim = 500;
    const auto topk = 5;
    const auto nq = 16;
    const auto version = GenTestVersionList();

    const auto name = GENERATE(std::string(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX),
                               std::string(knowhere::IndexEnum::INDEX_SPARSE_WAND),
                               std::string(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC),
                               std::string(knowhere::IndexEnum::INDEX_SPARSE_WAND_CC));
    const auto metric = GENERATE(std::string(knowhere::metric::IP), std::string(knowhere::metric::BM25));
    CAPTURE(name, metric);

    const bool bm25 = metric == knowhere::metric::BM25;
    const auto train_ds =
        bm25 ? GenSparseDataSetWithMaxVal(nb, dim, 0.97f, 256, true) : GenSparseDataSet(nb, dim, 0.97f);
    const auto query_ds =
        bm25 ? GenSparseDataSetWithMaxVal(nq, dim, 0.99f, 256, true) : GenSparseDataSet(nq, dim, 0.99f);

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = metric;
    json[knowhere::meta::TOPK] = topk;
    json[knowhere::meta::BM25_K1] = 1.2;
    json[knowhere::meta::BM25_B] = 0.75;
    json[knowhere::meta::BM25_AVGDL] = 100;

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(name, version).value();
    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

    folly::CancellationSource source;
    milvus::OpContext op_context(source.getToken());

    // Neither a missing context nor one that is not cancelled changes a search.
    REQUIRE(idx.Search(query_ds, json, nullptr, nullptr).has_value());
    REQUIRE(idx.Search(query_ds, json, nullptr, &op_context).has_value());

    source.requestCancellation();
    const auto cancelled = idx.Search(query_ds, json, nullptr, &op_context);
    REQUIRE_FALSE(cancelled.has_value());
    REQUIRE(cancelled.error() == knowhere::Status::cancelled);

    // The index is unaffected: a later request without the token still runs.
    REQUIRE(idx.Search(query_ds, json, nullptr, nullptr).has_value());
}
