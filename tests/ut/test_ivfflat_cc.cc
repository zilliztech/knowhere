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

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <thread>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/cppcontrib/knowhere/IndexFlat.h"
#include "faiss/cppcontrib/knowhere/IndexIVFFlat.h"
#include "faiss/cppcontrib/knowhere/invlists/InvertedLists.h"
#include "knowhere/bitsetview.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/utils.h"
#include "simd/hook.h"
#include "test_countdown_latch.h"
#include "utils.h"

TEST_CASE("Test Build Search Concurrency", "[Concurrency]") {
    using Catch::Approx;

    auto metric = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::COSINE);
    auto version = GenTestVersionList();

    int64_t nb = 10000, nq = 1000;
    int64_t dim = 128;
    int64_t seed = 42;
    int64_t times = 5;
    int64_t top_k = 100;
    int64_t build_task_num = 1;
    int64_t search_task_num = 10;

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = top_k;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.99;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto ivf_gen = [base_gen]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 128;
        json[knowhere::indexparam::NPROBE] = 16;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = false;
        return json;
    };

    auto ivf_cc_gen = [ivf_gen]() {
        knowhere::Json json = ivf_gen();
        json[knowhere::meta::NUM_BUILD_THREAD] = 1;
        json[knowhere::indexparam::SSIZE] = 48;
        return json;
    };

    auto ivf_sq_8_cc_gen = [ivf_cc_gen]() {
        knowhere::Json json = ivf_cc_gen();
        json[knowhere::indexparam::CODE_SIZE] = 8;
        return json;
    };

    SECTION("Test Concurrent Invlists ") {
        size_t nlist = 128;
        size_t code_size = 512;
        size_t segment_size = 1024;

        auto invList = std::make_unique<faiss::cppcontrib::knowhere::ConcurrentArrayInvertedLists>(nlist, code_size,
                                                                                                   segment_size, true);

        for (size_t i = 0; i < nlist; i++) {
            REQUIRE(invList->list_size(i) == 0);
        }

        size_t dim = code_size / sizeof(float);
        std::vector<size_t> list_size_count(nlist, 0);
        for (int cnt = 0; cnt < times; cnt++) {
            {
                // small batch append
                std::uniform_int_distribution<int> distribution(0, segment_size);
                for (size_t i = 0; i < nlist; i++) {
                    std::mt19937_64 rng(i);
                    int64_t add_size = distribution(rng);
                    std::vector<faiss::idx_t> ids(add_size, i);
                    float value = i;
                    std::vector<float> codes(add_size * dim, value);
                    std::vector<float> code_normals = knowhere::NormalizeVecs(codes.data(), add_size, dim);
                    std::vector<float> origin_codes(add_size * dim, value);
                    invList->add_entries(i, add_size, ids.data(), reinterpret_cast<uint8_t*>(origin_codes.data()),
                                         code_normals.data());
                    list_size_count[i] += add_size;
                    CHECK(invList->list_size(i) == list_size_count[i]);
                }
            }
            {
                // large batch append
                std::uniform_int_distribution<int> distribution(1, 5 * segment_size);
                for (size_t i = 0; i < nlist; i++) {
                    std::mt19937_64 rng(i * i);
                    int64_t add_size = distribution(rng);
                    std::vector<faiss::idx_t> ids(add_size, i);
                    float value = i;
                    std::vector<float> codes(add_size * dim, value);
                    std::vector<float> code_normals = knowhere::NormalizeVecs(codes.data(), add_size, dim);
                    std::vector<float> origin_codes(add_size * dim, value);
                    invList->add_entries(i, add_size, ids.data(), reinterpret_cast<uint8_t*>(origin_codes.data()),
                                         code_normals.data());
                    list_size_count[i] += add_size;
                    CHECK(invList->list_size(i) == list_size_count[i]);
                }
            }
        }
        {
            for (size_t i = 0; i < nlist; i++) {
                auto list_size = list_size_count[i];
                CHECK(invList->get_segment_num(i) == ((list_size / segment_size) + (list_size % segment_size != 0)));
                CHECK(invList->get_segment_size(i, invList->get_segment_num(i) - 1) ==
                      (list_size % segment_size == 0 ? segment_size : list_size % segment_size));
                CHECK(invList->get_segment_offset(i, 0) == 0);

                for (size_t j = 0; j < list_size; j++) {
                    CHECK(*(invList->get_ids(i, j)) == static_cast<int64_t>(i));
                }

                for (size_t j = 0; j < list_size; j++) {
                    for (size_t k = 0; k < code_size; k += sizeof(float)) {
                        float* float_x = (float*)(invList->get_codes(i, j) + k);
                        CHECK(*float_x == (float)(i));

                        float* normal = (float*)(invList->get_code_norms(i, j));
                        if (i == 0) {
                            CHECK(std::abs(*normal - 1.0) < 0.0000001);
                        } else {
                            CHECK(std::abs(*normal - i * std::sqrt(dim)) < 0.001);
                        }
                    }
                }
            }
        }
    }

    SECTION("Test Add & Search & RangeSearch Serialized ") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivf_cc_gen),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivf_sq_8_cc_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto train_ds = GenDataSet(nb, dim, seed);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.Type() == name);
        REQUIRE(idx.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(name, version, json));

        auto& build_ds = train_ds;
        auto query_ds = GenDataSet(nq, dim, seed);

        for (int i = 1; i <= times; i++) {
            idx.Add(build_ds, json);
            {
                auto results = idx.Search(query_ds, json, nullptr);
                REQUIRE(results.has_value());
                auto ids = results.value()->GetIds();
                for (int j = 0; j < nq; ++j) {
                    // duplicate result
                    for (int k = 0; k <= i; k++) {
                        CHECK(ids[j * top_k + k] % nb == j);
                    }
                }
            }
            {
                auto results = idx.RangeSearch(query_ds, json, nullptr);
                REQUIRE(results.has_value());
                auto ids = results.value()->GetIds();
                auto lims = results.value()->GetLims();
                for (int j = 0; j < nq; ++j) {
                    for (int k = 0; k <= i; k++) {
                        CHECK(ids[lims[j] + k] % nb == j);
                    }
                }
            }
        }
    }

    SECTION("Test Build & Search Correctness") {
        using std::make_tuple;
        auto [index_name, cc_index_name] = GENERATE_REF(table<std::string, std::string>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC),
        }));
        auto ivf = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_name, version).value();
        auto ivf_cc = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(cc_index_name, version).value();

        knowhere::Json ivf_json = knowhere::Json::parse(ivf_gen().dump());
        knowhere::Json ivf_cc_json = knowhere::Json::parse(ivf_cc_gen().dump());

        auto train_ds = GenDataSet(nb, dim, seed);
        auto query_ds = GenDataSet(nq, dim, seed);

        auto flat_res = ivf.Build(train_ds, ivf_json);
        REQUIRE(flat_res == knowhere::Status::success);
        auto cc_res = ivf_cc.Build(train_ds, ivf_json);
        REQUIRE(cc_res == knowhere::Status::success);

        // test search
        {
            auto flat_results = ivf.Search(query_ds, ivf_json, nullptr);
            REQUIRE(flat_results.has_value());

            auto cc_results = ivf_cc.Search(query_ds, ivf_json, nullptr);
            REQUIRE(cc_results.has_value());

            auto flat_ids = flat_results.value()->GetIds();
            auto cc_ids = cc_results.value()->GetIds();
            for (int i = 0; i < nq; i++) {
                for (int j = 0; j < top_k; j++) {
                    auto id = i * top_k + j;
                    CHECK(flat_ids[id] == cc_ids[id]);
                }
            }
        }
        // test range_search
        {
            auto flat_results = ivf.RangeSearch(query_ds, ivf_json, nullptr);
            REQUIRE(flat_results.has_value());

            auto cc_results = ivf_cc.RangeSearch(query_ds, ivf_json, nullptr);
            REQUIRE(cc_results.has_value());

            auto flat_ids = flat_results.value()->GetIds();
            auto flat_limits = flat_results.value()->GetLims();
            auto cc_ids = cc_results.value()->GetIds();
            auto cc_limits = cc_results.value()->GetLims();
            for (int i = 0; i < nq; i++) {
                CHECK(flat_limits[i] == cc_limits[i]);
                CHECK(flat_limits[i + 1] == cc_limits[i + 1]);
                for (size_t offset = flat_limits[i]; offset < flat_limits[i + 1]; offset++) {
                    CHECK(flat_ids[offset] == cc_ids[offset]);
                }
            }
        }
    }

    SECTION("Test Add & Search & RangeSearch ConCurrent") {
        using std::make_tuple;
        auto [name, gen] = GENERATE_REF(table<std::string, std::function<knowhere::Json()>>({
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, ivf_cc_gen),
            make_tuple(knowhere::IndexEnum::INDEX_FAISS_IVFSQ_CC, ivf_sq_8_cc_gen),
        }));
        auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(name, version).value();
        auto cfg_json = gen().dump();
        CAPTURE(name, cfg_json);
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        json[knowhere::indexparam::RAW_DATA_STORE_PREFIX] = std::filesystem::current_path().string() + "/";
        auto train_ds = GenDataSet(nb, dim, seed);
        auto res = idx.Build(train_ds, json);
        REQUIRE(res == knowhere::Status::success);
        REQUIRE(idx.Type() == name);

        auto& build_ds = train_ds;
        std::vector<knowhere::DataSetPtr> search_list;
        std::vector<knowhere::DataSetPtr> range_search_list;
        std::vector<knowhere::DataSetPtr> retrieve_search_list;
        for (int i = 0; i < search_task_num; i++) {
            search_list.push_back(GenDataSet(nq, dim, seed));
            range_search_list.push_back(GenDataSet(nq, dim, seed));
        }

        for (int i = 1; i <= times; i++) {
            std::vector<std::future<knowhere::Status>> add_task_list;
            std::vector<std::future<knowhere::expected<knowhere::DataSetPtr>>> search_task_list;
            std::vector<std::future<knowhere::expected<knowhere::DataSetPtr>>> range_search_task_list;
            std::vector<std::future<knowhere::expected<knowhere::DataSetPtr>>> retrieve_task_list;

            retrieve_search_list.reserve(search_task_num);
            for (int j = 0; j < search_task_num; j++) {
                retrieve_search_list.push_back(GenIdsDataSet(nb * i, nq));
            }
            add_task_list.reserve(build_task_num);
            for (int j = 0; j < build_task_num; j++) {
                add_task_list.push_back(std::async(
                    std::launch::async, [&idx, &build_ds, &json] { return idx.Add(build_ds, json, false); }));
            }
            search_task_list.reserve(search_task_num);
            for (int j = 0; j < search_task_num; j++) {
                auto& query_set = search_list[j];
                search_task_list.push_back(std::async(
                    std::launch::async, [&idx, &query_set, &json] { return idx.Search(query_set, json, nullptr); }));
            }
            range_search_task_list.reserve(search_task_num);
            for (int j = 0; j < search_task_num; j++) {
                auto& range_query_set = range_search_list[j];
                range_search_task_list.push_back(std::async(std::launch::async, [&idx, &range_query_set, &json] {
                    return idx.RangeSearch(range_query_set, json, nullptr);
                }));
            }
            retrieve_task_list.reserve(search_task_num);
            for (int j = 0; j < search_task_num; j++) {
                auto& retrieve_ids_set = retrieve_search_list[j];
                retrieve_task_list.push_back(std::async(
                    std::launch::async, [&idx, &retrieve_ids_set] { return idx.GetVectorByIds(retrieve_ids_set); }));
            }

            for (auto& task : add_task_list) {
                REQUIRE(task.get() == knowhere::Status::success);
            }

            for (auto& task : search_task_list) {
                auto results = task.get();
                REQUIRE(results.has_value());
                auto ids = results.value()->GetIds();
                for (int j = 0; j < nq; ++j) {
                    // duplicate result
                    for (int k = 0; k < i; k++) {
                        CHECK(ids[j * top_k + k] % nb == j);
                    }
                }
            }
            for (auto& task : range_search_task_list) {
                auto results = task.get();
                REQUIRE(results.has_value());
                auto ids = results.value()->GetIds();
                auto lims = results.value()->GetLims();
                for (int j = 0; j < nq; ++j) {
                    // duplicate result
                    for (int k = 0; k < i; k++) {
                        CHECK(ids[lims[j] + k] % nb == j);
                    }
                }
            }
            for (size_t nt = 0; nt < retrieve_task_list.size(); nt++) {
                auto& task = retrieve_task_list[nt];
                auto results = task.get();
                REQUIRE(results.has_value());
                auto xb = (float*)build_ds->GetTensor();
                auto res_rows = results.value()->GetRows();
                auto res_dim = results.value()->GetDim();
                auto res_data = (float*)results.value()->GetTensor();
                REQUIRE(res_rows == nq);
                REQUIRE(res_dim == dim);
                for (int i = 0; i < nq; ++i) {
                    const auto id = retrieve_search_list[nt]->GetIds()[i];
                    for (int j = 0; j < dim; ++j) {
                        REQUIRE(res_data[i * dim + j] == xb[id * dim + j]);
                    }
                }
            }
        }
    }
}

TEST_CASE("Test IVFFLAT_CC DeserializeFromFile", "[ivfflat_cc][mmap][serde]") {
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::COSINE);
    auto load_with_mmap = GENERATE(as<bool>{}, true, false);
    auto version = GenTestVersionList();

    constexpr int64_t nb = 1000;
    constexpr int64_t nq = 10;
    constexpr int64_t dim = 64;
    constexpr int64_t top_k = 10;
    constexpr int64_t seed = 42;

    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = metric;
    json[knowhere::meta::TOPK] = top_k;
    json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.99;
    json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
    json[knowhere::indexparam::NLIST] = 16;
    json[knowhere::indexparam::NPROBE] = 16;
    json[knowhere::indexparam::SSIZE] = 48;
    json[knowhere::meta::NUM_BUILD_THREAD] = 1;

    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, version)
                   .value();
    auto train_ds = GenDataSet(nb, dim, seed);
    auto query_ds = GenDataSet(nq, dim, seed);
    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);

    auto expected_search = idx.Search(query_ds, json, nullptr);
    REQUIRE(expected_search.has_value());
    auto expected_range = idx.RangeSearch(query_ds, json, nullptr);
    REQUIRE(expected_range.has_value());

    knowhere::BinarySet bs;
    REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
    auto binary = bs.GetByName(idx.Type());
    REQUIRE(binary != nullptr);

    const auto path = std::filesystem::temp_directory_path() / ("knowhere_ivfflat_cc_deserialize_from_file_" + metric +
                                                                "_" + std::to_string(load_with_mmap) + ".index");
    std::filesystem::remove(path);
    {
        std::ofstream out(path, std::ios::binary);
        REQUIRE(out.is_open());
        out.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
    }

    auto loaded = knowhere::IndexFactory::Instance()
                      .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT_CC, version)
                      .value();
    auto load_json = json;
    load_json["enable_mmap"] = load_with_mmap;
    REQUIRE(loaded.DeserializeFromFile(path.string(), load_json) == knowhere::Status::success);

    auto loaded_search = loaded.Search(query_ds, json, nullptr);
    REQUIRE(loaded_search.has_value());
    REQUIRE(loaded_search.value()->GetRows() == expected_search.value()->GetRows());
    REQUIRE(loaded_search.value()->GetDim() == expected_search.value()->GetDim());
    for (int64_t i = 0; i < nq * top_k; ++i) {
        CHECK(loaded_search.value()->GetIds()[i] == expected_search.value()->GetIds()[i]);
        CHECK(loaded_search.value()->GetDistance()[i] == Catch::Approx(expected_search.value()->GetDistance()[i]));
    }

    auto loaded_range = loaded.RangeSearch(query_ds, json, nullptr);
    REQUIRE(loaded_range.has_value());
    for (int64_t i = 0; i <= nq; ++i) {
        CHECK(loaded_range.value()->GetLims()[i] == expected_range.value()->GetLims()[i]);
    }
    const auto range_count = expected_range.value()->GetLims()[nq];
    for (size_t i = 0; i < range_count; ++i) {
        CHECK(loaded_range.value()->GetIds()[i] == expected_range.value()->GetIds()[i]);
        CHECK(loaded_range.value()->GetDistance()[i] == Catch::Approx(expected_range.value()->GetDistance()[i]));
    }

    auto ids_ds = GenIdsDataSet(nb, nq);
    auto vectors = loaded.GetVectorByIds(ids_ds);
    REQUIRE(vectors.has_value());
    REQUIRE(vectors.value()->GetRows() == nq);
    REQUIRE(vectors.value()->GetDim() == dim);
    auto xb = static_cast<const float*>(train_ds->GetTensor());
    auto got = static_cast<const float*>(vectors.value()->GetTensor());
    for (int64_t i = 0; i < nq; ++i) {
        const auto id = ids_ds->GetIds()[i];
        for (int64_t j = 0; j < dim; ++j) {
            CHECK(got[i * dim + j] == Catch::Approx(xb[id * dim + j]));
        }
    }

    std::filesystem::remove(path);
}

TEST_CASE("Test IVFFLAT_CC ensure topk with restrictive bitset", "[ivfflat_cc]") {
    constexpr int64_t nb = 256;
    constexpr int64_t dim = 4;
    constexpr int64_t topk = 10;
    constexpr int64_t allow_begin = 191;
    constexpr int64_t allow_end = allow_begin + topk;

    std::vector<float> xb(nb * dim);
    for (int64_t i = 0; i < nb; ++i) {
        xb[i * dim] = static_cast<float>(i);
        xb[i * dim + 1] = static_cast<float>(i % 7);
        xb[i * dim + 2] = static_cast<float>(i % 11);
        xb[i * dim + 3] = static_cast<float>(i % 13);
    }
    const float xq[dim] = {195.0f, 195.0f / 7.0f, 195.0f / 11.0f, 195.0f / 13.0f};

    auto quantizer = std::make_unique<faiss::cppcontrib::knowhere::IndexFlat>(dim, faiss::METRIC_L2);
    faiss::cppcontrib::knowhere::IndexIVFFlatCC index(quantizer.release(), dim, 1, 48, faiss::METRIC_L2);
    index.own_fields = true;
    index.train(nb, xb.data());
    index.add(nb, xb.data());

    std::vector<uint8_t> bitset((nb + 7) / 8, 0xff);
    for (int64_t id = allow_begin; id < allow_end; ++id) {
        bitset[id >> 3] &= ~(0x1 << (id & 0x7));
    }

    knowhere::BitsetView bitset_view(bitset.data(), nb, nb - topk);
    knowhere::BitsetViewIDSelector selector(bitset_view);

    faiss::IVFSearchParameters params;
    params.nprobe = 1;
    params.max_codes = topk;
    params.ensure_topk_full = true;
    params.sel = &selector;

    std::vector<float> distances(topk);
    std::vector<faiss::idx_t> labels(topk);
    index.search(1, xq, topk, distances.data(), labels.data(), &params);

    std::vector<bool> found(topk, false);
    for (const auto label : labels) {
        REQUIRE(label >= allow_begin);
        REQUIRE(label < allow_end);
        found[label - allow_begin] = true;
    }
    for (const bool is_found : found) {
        CHECK(is_found);
    }
}

TEST_CASE("Growing EmbList Add validates inputs before mutating IdMap and offsets", "[ivf][emblist][validate_add]") {
    using namespace knowhere;
    const auto version = Version::GetCurrentVersion().VersionNumber();
    constexpr int64_t kDim = 16;
    constexpr int64_t kNb = 128;
    const BuildOptions kGrowingOpts{.growing = true};

    auto make_ivf_cfg = [=](const std::string& metric_type) {
        return Json{{meta::METRIC_TYPE, metric_type}, {meta::DIM, kDim},       {meta::TOPK, 1},
                    {indexparam::NLIST, 4},           {indexparam::NPROBE, 4}, {indexparam::SSIZE, 48}};
    };
    auto make_dvr_cfg = [=](const std::string& metric_type) {
        return Json{{meta::METRIC_TYPE, metric_type}, {meta::DIM, kDim},       {meta::TOPK, 1},
                    {indexparam::NLIST, 4},           {indexparam::NPROBE, 4}, {indexparam::SUB_DIM, 2},
                    {indexparam::REFINE_RATIO, 2.0f}};
    };
    auto make_index = [&](const std::string& index_type, bool use_view_pack, const float* raw) {
        ViewDataOp view = [raw](size_t id) -> const void* { return raw == nullptr ? nullptr : raw + id * kDim; };
        return use_view_pack ? IndexFactory::Instance().Create<fp32>(index_type, version, Pack(view)).value()
                             : IndexFactory::Instance().Create<fp32>(index_type, version).value();
    };
    auto make_emb_ds = [](int64_t rows, int64_t dim, const float* data, const std::vector<size_t>* lims,
                          const std::vector<int32_t>* doc_ids = nullptr, size_t out_count = 0) {
        auto ds = GenDataSet(rows, dim, data);
        if (lims != nullptr && lims->size() >= 2) {
            const auto num_el = static_cast<int64_t>(lims->size() - 1);
            ds->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(lims->data()));
            ds->Set(meta::EMB_LIST_COUNT, num_el);
            ds->Set(meta::NQ, num_el);
        }
        if (doc_ids != nullptr) {
            const auto logical_count = out_count == 0 ? doc_ids->size() : out_count;
            ds->SetIdMapData(
                IdMapData::FromIds(doc_ids->empty() ? nullptr : doc_ids->data(), doc_ids->size(), logical_count));
        }
        return ds;
    };

    auto run_growing_emblist_retry = [&](const std::string& index_type, const Json& cfg, bool use_view_pack) {
        constexpr int64_t append_n = 2;
        auto all_ds = GenDataSet(kNb + append_n, kDim, 707);
        const auto* raw = static_cast<const float*>(all_ds->GetTensor());
        auto index = make_index(index_type, use_view_pack, raw);

        std::vector<size_t> build_lims = {0, 64, 128};
        std::vector<int32_t> build_doc_ids = {0, 1};
        auto build_ds = make_emb_ds(kNb, kDim, raw, &build_lims, &build_doc_ids);
        REQUIRE(index.Build(build_ds, cfg, false, kGrowingOpts) == Status::success);
        REQUIRE(index.Count() == kNb);
        REQUIRE(index.LogicalCount().value() == 2);
        REQUIRE(index.ValidCount().value() == 2);

        std::vector<size_t> append_lims = {128, 130};
        std::vector<int32_t> append_doc_ids = {0};

        // Wrong dim must fail BEFORE mutating IdMap or emb_list_offset_.
        auto bad_append_ds = make_emb_ds(append_n, kDim - 1, raw + kNb * kDim, &append_lims, &append_doc_ids);
        REQUIRE(index.Add(bad_append_ds, cfg, false) == Status::invalid_args);
        REQUIRE(index.Count() == kNb);
        REQUIRE(index.LogicalCount().value() == 2);
        REQUIRE(index.ValidCount().value() == 2);

        // Missing lims must return emb_list_inner_error without throwing or mutating IdMap.
        auto missing_lims_ds = make_emb_ds(append_n, kDim, raw + kNb * kDim, nullptr, &append_doc_ids);
        REQUIRE(index.Add(missing_lims_ds, cfg, false) == Status::emb_list_inner_error);
        REQUIRE(index.Count() == kNb);
        REQUIRE(index.LogicalCount().value() == 2);
        REQUIRE(index.ValidCount().value() == 2);

        // IdMapData valid count mismatch with EMB_LIST_COUNT must fail before mutating IdMap.
        std::vector<int32_t> wrong_doc_ids = {0, 1};
        auto bad_idmap_ds = make_emb_ds(append_n, kDim, raw + kNb * kDim, &append_lims, &wrong_doc_ids);
        REQUIRE(index.Add(bad_idmap_ds, cfg, false) == Status::invalid_args);
        REQUIRE(index.Count() == kNb);
        REQUIRE(index.LogicalCount().value() == 2);
        REQUIRE(index.ValidCount().value() == 2);

        // Malformed IdMapData (out-of-range id) must fail before mutating backend vectors or IdMap.
        std::vector<int32_t> out_of_range_ids = {2};
        auto malformed_idmap_ds = make_emb_ds(append_n, kDim, raw + kNb * kDim, &append_lims, &out_of_range_ids, 1);
        REQUIRE(index.Add(malformed_idmap_ds, cfg, false) == Status::invalid_args);
        REQUIRE(index.Count() == kNb);
        REQUIRE(index.LogicalCount().value() == 2);
        REQUIRE(index.ValidCount().value() == 2);

        // Retry with fixed dim and the same append_lims [128, 130] must succeed cleanly.
        auto good_append_ds = make_emb_ds(append_n, kDim, raw + kNb * kDim, &append_lims, &append_doc_ids);
        REQUIRE(index.Add(good_append_ds, cfg, false) == Status::success);
        REQUIRE(index.Count() == kNb + append_n);
        REQUIRE(index.LogicalCount().value() == 3);
        REQUIRE(index.ValidCount().value() == 3);

        std::vector<size_t> query_lims = {0, 1};
        auto q129 = make_emb_ds(1, kDim, raw + (kNb + 1) * kDim, &query_lims);
        auto res = index.Search(q129, cfg, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetIds()[0] == 2);
    };

    SECTION("IVF_FLAT_CC growing EmbList preserves IdMap and offset on dim mismatch") {
        run_growing_emblist_retry(IndexEnum::INDEX_FAISS_IVFFLAT_CC, make_ivf_cfg(metric::MAX_SIM_L2), false);
    }

    SECTION("SCANN_DVR growing EmbList preserves IdMap and offset on dim mismatch") {
        if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            return;
        }
        run_growing_emblist_retry(IndexEnum::INDEX_FAISS_SCANN_DVR, make_dvr_cfg(metric::MAX_SIM_L2), true);
    }

    SECTION("All-null growing Build followed by all-null Add succeeds for IVF_FLAT_CC and SCANN_DVR") {
        std::vector<int32_t> empty_ids;
        auto run_all_null = [&](const std::string& index_type, const Json& cfg, bool use_view_pack) {
            auto index = make_index(index_type, use_view_pack, nullptr);
            auto build_null = make_emb_ds(0, kDim, nullptr, nullptr, &empty_ids, 4);
            REQUIRE(index.Build(build_null, cfg, false, kGrowingOpts) == Status::success);
            REQUIRE(index.LogicalCount().value() == 4);
            REQUIRE(index.ValidCount().value() == 0);

            auto add_null = make_emb_ds(0, kDim, nullptr, nullptr, &empty_ids, 3);
            REQUIRE(index.Add(add_null, cfg, false) == Status::success);
            REQUIRE(index.LogicalCount().value() == 7);
            REQUIRE(index.ValidCount().value() == 0);
        };

        run_all_null(IndexEnum::INDEX_FAISS_IVFFLAT_CC, make_ivf_cfg(metric::L2), false);
        run_all_null(IndexEnum::INDEX_FAISS_IVFFLAT_CC, make_ivf_cfg(metric::MAX_SIM_L2), false);
        if (faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            run_all_null(IndexEnum::INDEX_FAISS_SCANN_DVR, make_dvr_cfg(metric::L2), true);
            run_all_null(IndexEnum::INDEX_FAISS_SCANN_DVR, make_dvr_cfg(metric::MAX_SIM_L2), true);
        }

        // Non-empty growing EmbList Build -> all-null EmbList Add -> non-null EmbList Add preserves public list ids.
        constexpr int64_t append_n = 2;
        auto all_ds = GenDataSet(kNb + append_n, kDim, 713);
        const auto* raw = static_cast<const float*>(all_ds->GetTensor());

        auto run_emblist_all_null_middle_batch = [&](const std::string& index_type, const Json& cfg,
                                                     bool use_view_pack) {
            auto index = make_index(index_type, use_view_pack, raw);
            std::vector<size_t> build_lims = {0, 64, 128};
            std::vector<int32_t> build_doc_ids = {0, 1};
            auto build_ds = make_emb_ds(kNb, kDim, raw, &build_lims, &build_doc_ids);
            REQUIRE(index.Build(build_ds, cfg, false, kGrowingOpts) == Status::success);

            // Missing lims with a non-zero valid count must still be rejected before mutating IdMap.
            std::vector<int32_t> bad_valid_ids = {0};
            auto bad_zero_row_add = make_emb_ds(0, kDim, nullptr, nullptr, &bad_valid_ids, 1);
            REQUIRE(index.Add(bad_zero_row_add, cfg, false) == Status::emb_list_inner_error);
            REQUIRE(index.LogicalCount().value() == 2);
            REQUIRE(index.ValidCount().value() == 2);

            // All-null EmbList Add (0 vectors, 0 valid docs, 3 null docs) must succeed and advance LogicalCount.
            auto all_null_add = make_emb_ds(0, kDim, nullptr, nullptr, &empty_ids, 3);
            REQUIRE(index.Add(all_null_add, cfg, false) == Status::success);
            REQUIRE(index.Count() == kNb);
            REQUIRE(index.LogicalCount().value() == 5);
            REQUIRE(index.ValidCount().value() == 2);

            // Next valid doc at local offset 1 of 2 maps to public doc id 5 + 1 = 6.
            std::vector<size_t> append_lims = {128, 130};
            std::vector<int32_t> append_doc_ids = {1};
            auto next_add = make_emb_ds(append_n, kDim, raw + kNb * kDim, &append_lims, &append_doc_ids, 2);
            REQUIRE(index.Add(next_add, cfg, false) == Status::success);
            REQUIRE(index.Count() == kNb + append_n);
            REQUIRE(index.LogicalCount().value() == 7);
            REQUIRE(index.ValidCount().value() == 3);

            std::vector<size_t> q_lims = {0, 1};
            auto q = make_emb_ds(1, kDim, raw + (kNb + 1) * kDim, &q_lims);
            auto res = index.Search(q, cfg, nullptr);
            REQUIRE(res.has_value());
            REQUIRE(res.value()->GetIds()[0] == 6);
        };

        run_emblist_all_null_middle_batch(IndexEnum::INDEX_FAISS_IVFFLAT_CC, make_ivf_cfg(metric::MAX_SIM_L2), false);
        if (faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            run_emblist_all_null_middle_batch(IndexEnum::INDEX_FAISS_SCANN_DVR, make_dvr_cfg(metric::MAX_SIM_L2), true);
        }
    }

    SECTION("Rejected Build does not mutate IdMap or clobber existing EmbList state") {
        auto data = GenDataSet(kNb, kDim, 709);
        const auto* raw = static_cast<const float*>(data->GetTensor());
        std::vector<int32_t> doc_ids = {0, 1};

        // Missing lims on EmbList Build must fail before mutating IdMap.
        {
            auto index = make_index(IndexEnum::INDEX_FAISS_IVFFLAT_CC, false, raw);
            const auto cfg = make_ivf_cfg(metric::MAX_SIM_L2);
            auto bad_build = make_emb_ds(kNb, kDim, raw, nullptr, &doc_ids);
            REQUIRE(index.Build(bad_build, cfg, false, kGrowingOpts) == Status::emb_list_inner_error);
            REQUIRE(index.LogicalCount().value() == 0);
            REQUIRE(index.ValidCount().value() == 0);

            std::vector<size_t> good_lims = {0, 64, 128};
            auto good_build = make_emb_ds(kNb, kDim, raw, &good_lims, &doc_ids);
            REQUIRE(index.Build(good_build, cfg, false, kGrowingOpts) == Status::success);
            REQUIRE(index.LogicalCount().value() == 2);
            REQUIRE(index.ValidCount().value() == 2);
        }

        // Duplicate Build on SCANN_DVR with different grouping must not overwrite existing EmbList or IdMap.
        if (faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            auto index = make_index(IndexEnum::INDEX_FAISS_SCANN_DVR, true, raw);
            const auto cfg = make_dvr_cfg(metric::MAX_SIM_L2);
            std::vector<size_t> lims1 = {0, 64, 128};
            REQUIRE(index.Build(make_emb_ds(kNb, kDim, raw, &lims1, &doc_ids), cfg, false, kGrowingOpts) ==
                    Status::success);

            std::vector<size_t> lims2 = {0, 32, 128};
            REQUIRE(index.Build(make_emb_ds(kNb, kDim, raw, &lims2, &doc_ids), cfg, false, kGrowingOpts) ==
                    Status::not_implemented);
            REQUIRE(index.LogicalCount().value() == 2);
            REQUIRE(index.ValidCount().value() == 2);

            // Vector 40 must still belong to doc 0 (from [0, 64, 128]), not doc 1.
            std::vector<size_t> q_lims = {0, 1};
            auto res = index.Search(make_emb_ds(1, kDim, raw + 40 * kDim, &q_lims), cfg, nullptr);
            REQUIRE(res.has_value());
            REQUIRE(res.value()->GetIds()[0] == 0);

            // Non-EmbList zero-row Add with dim=0 on node directly must succeed.
            auto empty_ds = GenDataSet(0, 0, nullptr);
            auto plain_cfg = index.Node()->CreateConfig();
            Json plain_json = {
                {meta::METRIC_TYPE, metric::L2}, {meta::DIM, kDim}, {indexparam::NLIST, 4}, {indexparam::SUB_DIM, 2}};
            REQUIRE(Config::FormatAndCheck(*plain_cfg, plain_json) == Status::success);
            REQUIRE(Config::Load(*plain_cfg, plain_json, knowhere::TRAIN) == Status::success);
            REQUIRE(index.Node()->Add(empty_ds, std::move(plain_cfg), false) == Status::success);
        }
    }

    SECTION("Plain Add dim mismatch rejects without modifying index count and supports retry") {
        constexpr int64_t append_n = 2;
        auto all_ds = GenDataSet(kNb + append_n, kDim, 711);
        const auto* raw = static_cast<const float*>(all_ds->GetTensor());

        auto run_plain_retry = [&](const std::string& index_type, const Json& cfg, bool use_view_pack) {
            auto index = make_index(index_type, use_view_pack, raw);
            REQUIRE(index.Build(GenDataSet(kNb, kDim, raw), cfg, false) == Status::success);
            REQUIRE(index.Add(GenDataSet(append_n, kDim - 1, raw + kNb * kDim), cfg, false) == Status::invalid_args);
            REQUIRE(index.Count() == kNb);
            REQUIRE(index.Add(GenDataSet(append_n, kDim, raw + kNb * kDim), cfg, false) == Status::success);
            REQUIRE(index.Count() == kNb + append_n);
        };

        run_plain_retry(IndexEnum::INDEX_FAISS_IVFFLAT_CC, make_ivf_cfg(metric::L2), false);
        if (faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            run_plain_retry(IndexEnum::INDEX_FAISS_SCANN_DVR, make_dvr_cfg(metric::L2), true);
        }
    }

    SECTION("SCANN_DVR failed Train leaves index untrained for EmbList Add and retry") {
        if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            return;
        }
        auto data = GenDataSet(kNb, kDim, 715);
        const auto* raw = static_cast<const float*>(data->GetTensor());
        auto index = make_index(IndexEnum::INDEX_FAISS_SCANN_DVR, true, raw);
        const auto cfg = make_dvr_cfg(metric::L2);
        const auto el_cfg = make_dvr_cfg(metric::MAX_SIM_L2);

        // SCANN requires at least 16 rows to train; a failed first Train must not leave refine_offset_index_ published.
        REQUIRE(index.Train(GenDataSet(8, kDim, raw), cfg, false) == Status::faiss_inner_error);

        // EmbList Add must reject with index_not_trained without mutating IdMap.
        std::vector<size_t> add_lims = {0, 2};
        std::vector<int32_t> add_ids = {0};
        REQUIRE(index.Add(make_emb_ds(2, kDim, raw, &add_lims, &add_ids), el_cfg, false) == Status::index_not_trained);
        REQUIRE(index.LogicalCount().value() == 0);
        REQUIRE(index.ValidCount().value() == 0);

        // Plain Add must also observe index_not_trained.
        REQUIRE(index.Add(GenDataSet(2, kDim, raw), cfg, false) == Status::index_not_trained);

        // Retrying Build with valid data on the same instance must succeed.
        REQUIRE(index.Build(data, cfg, false) == Status::success);
        REQUIRE(index.Count() == kNb);
        auto res = index.Search(GenDataSet(1, kDim, raw + 7 * kDim), cfg, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetIds()[0] == 7);
    }

    SECTION("Concurrent EmbList search and retrieval during Add") {
        const bool dvr = GENERATE(false, true);
        if (dvr && !faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            return;
        }
        constexpr int64_t append_batches = 24;
        constexpr int64_t batch_vecs = 2;
        constexpr int64_t total_nb = kNb + append_batches * batch_vecs;
        auto all_ds = GenDataSet(total_nb, kDim, 717);
        const auto* raw = static_cast<const float*>(all_ds->GetTensor());
        auto index = make_index(dvr ? IndexEnum::INDEX_FAISS_SCANN_DVR : IndexEnum::INDEX_FAISS_IVFFLAT_CC, dvr, raw);
        const auto cfg = dvr ? make_dvr_cfg(metric::MAX_SIM_L2) : make_ivf_cfg(metric::MAX_SIM_L2);

        std::vector<size_t> build_lims = {0, 64, 128};
        std::vector<int32_t> build_doc_ids = {0, 1};
        REQUIRE(index.Build(make_emb_ds(kNb, kDim, raw, &build_lims, &build_doc_ids), cfg, false, kGrowingOpts) ==
                Status::success);

        // Regression for FairRWLock reader-reentrancy deadlock and concurrent PrepareBitset/GetEmbListByIds reads
        // while AddEmbList reallocates emb_list_offset_.
        std::atomic<bool> writer_done{false};
        std::atomic<bool> search_ok{true};

        // Pin the public prefix before any append. A zero filter count must still keep its id boundary.
        const uint8_t visible = 0;
        auto prefix = index.Node()->PrepareBitset(BitsetView(&visible, 2));
        REQUIRE(prefix.has_value());
        REQUIRE(prefix.value().bitset.count() == 0);
        REQUIRE_FALSE(prefix.value().bitset.empty());

        knowhere::test::CountdownLatch ready(3);
        std::vector<std::thread> readers;
        for (int r = 0; r < 2; ++r) {
            readers.emplace_back([&, r]() {
                std::vector<size_t> q_lims = {0, 1};
                // Reader 0 queries a future vector. Reader 1 excludes the exact match in list 0.
                auto q = make_emb_ds(1, kDim, r == 0 ? raw + (total_nb - 1) * kDim : raw, &q_lims);
                const uint8_t bits = r == 0 ? 0 : 1;
                const BitsetView filter(&bits, 2);
                const int64_t id = r;
                auto ids = GenIdsDataSet(1, &id);
                int search_iters = 0;
                ready.arrive_and_wait();
                while (!writer_done.load(std::memory_order_acquire) || search_iters < 20) {
                    if (!dvr) {
                        auto lists = index.GetEmbListByIds(ids, metric::MAX_SIM_L2);
                        const auto* offsets =
                            lists.has_value() ? lists.value()->Get<const size_t*>(meta::EMB_LIST_OFFSET) : nullptr;
                        if (!offsets || lists.value()->GetRows() != 1 || offsets[1] != 64 ||
                            !lists.value()->GetTensor() ||
                            std::memcmp(lists.value()->GetTensor(), raw + r * 64 * kDim, 64 * kDim * sizeof(float))) {
                            search_ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                    }
                    auto res = index.Search(q, cfg, filter);
                    if (!res.has_value() || res.value()->GetIds()[0] < r || res.value()->GetIds()[0] >= 2) {
                        search_ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                    ++search_iters;
                }
            });
        }

        Status add_status = Status::success;
        std::vector<int32_t> append_doc_ids = {0};
        ready.arrive_and_wait();
        for (int64_t b = 0; b < append_batches; ++b) {
            const size_t start = static_cast<size_t>(kNb + b * batch_vecs);
            std::vector<size_t> append_lims = {start, start + static_cast<size_t>(batch_vecs)};
            auto append_ds = make_emb_ds(batch_vecs, kDim, raw + start * kDim, &append_lims, &append_doc_ids);
            add_status = index.Add(append_ds, cfg, false);
            if (add_status != Status::success) {
                break;
            }
        }
        writer_done.store(true, std::memory_order_release);
        for (auto& t : readers) {
            t.join();
        }
        REQUIRE(add_status == Status::success);
        REQUIRE(search_ok.load());
        REQUIRE(index.Count() == total_nb);
        REQUIRE(prefix.value().bitset.test(kNb));

        std::vector<size_t> q_lims = {0, 1};
        auto res = index.Search(make_emb_ds(1, kDim, raw + (total_nb - 1) * kDim, &q_lims), cfg, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetIds()[0] == 2 + append_batches - 1);
    }
}
