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
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>
#include <vector>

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
#include "knowhere/comp/rw_lock.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/object.h"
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

TEST_CASE("FairRWLock wakes queued writers and readers", "[Concurrency][rw_lock]") {
    knowhere::FairRWLock lock;
    knowhere::test::CountdownLatch ready(8);
    std::vector<std::thread> workers;
    constexpr int rounds = 100;
    int writes = 0;
    std::atomic<int> reads{0};
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&] {
            ready.arrive_and_wait();
            for (int j = 0; j < rounds; ++j) {
                knowhere::FairWriteLockGuard guard(lock);
                ++writes;
                std::this_thread::yield();
            }
        });
        workers.emplace_back([&] {
            ready.arrive_and_wait();
            for (int j = 0; j < rounds; ++j) {
                knowhere::FairReadLockGuard guard(lock);
                ++reads;
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    REQUIRE(writes == 4 * rounds);
    REQUIRE(reads.load() == 4 * rounds);
}

TEST_CASE("Growing EmbList searches keep their filter while lists are appended", "[Concurrency][emblist]") {
    using namespace knowhere;
    const auto type = GENERATE(as<std::string>{}, IndexEnum::INDEX_FAISS_IVFFLAT_CC, IndexEnum::INDEX_FAISS_SCANN_DVR);
    const bool nullable = GENERATE(false, true);
    CAPTURE(type, nullable);
    const bool dvr = type == IndexEnum::INDEX_FAISS_SCANN_DVR;
    if (dvr && !faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }

    constexpr int dim = 16;
    constexpr int list_size = 64;
    constexpr int batches = 12;
    constexpr int rows = batches * 2 * list_size;
    // Keep the backing vectors and absolute offsets stable for every batch and DVR callback.
    auto data = GenEmbListDataSet(rows, dim, 717, list_size);
    auto parts = SplitEmbListDataSet<fp32>(data, batches, list_size);
    const auto* raw = static_cast<const float*>(data->GetTensor());
    ViewDataOp view = [raw](size_t id) { return raw + id * dim; };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto created = IndexFactory::Instance().Create<fp32>(type, version, Pack(view));
    REQUIRE(created.has_value());
    auto index = std::move(created.value());
    Json json = {{meta::METRIC_TYPE, metric::MAX_SIM_L2},
                 {meta::DIM, dim},
                 {meta::TOPK, 1},
                 {indexparam::NLIST, 1},
                 {indexparam::NPROBE, 1},
                 {meta::NUM_BUILD_THREAD, 1}};
    if (dvr) {
        json[indexparam::SUB_DIM] = 2;
        json[indexparam::REFINE_RATIO] = 4.0f;
    } else {
        json[indexparam::SSIZE] = 48;
    }
    const int32_t ids[] = {1, 3};
    const size_t public_count = nullable ? 4 : 2;
    if (nullable) {
        for (auto& part : parts) {
            part->SetIdMapData(IdMapData::FromIds(ids, 2, public_count));
        }
    }
    REQUIRE(index.Build(parts.front(), json, false, BuildOptions{.growing = true}) == Status::success);
    REQUIRE(index.Node()->GetIdMap().type() == (nullable ? IdMap::Type::GROWING : IdMap::Type::DISABLED));

    const uint8_t visible = 0;
    auto prefix = index.Node()->PrepareBitset(BitsetView(&visible, public_count));
    REQUIRE(prefix.has_value());
    REQUIRE(prefix.value().bitset.count() == 0);
    REQUIRE_FALSE(prefix.value().bitset.empty());

    const size_t query_lims[] = {0, 1};
    auto query = knowhere::GenDataSet(1, dim, raw + (rows - 1) * dim);
    query->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(query_lims));
    query->Set(meta::EMB_LIST_COUNT, int64_t{1});
    const int64_t first = nullable ? 1 : 0;
    const int64_t second = nullable ? 3 : 1;
    knowhere::test::CountdownLatch start(3);
    auto read = [&](uint8_t bits, int64_t expected_id) {
        const BitsetView filter(&bits, public_count);
        auto selected = GenIdsDataSet(1, &expected_id);
        start.arrive_and_wait();
        for (int i = 0; i < 20; ++i) {
            auto result = index.Search(query, json, filter);
            if (!result.has_value() || result.value()->GetIds()[0] != expected_id) {
                return false;
            }
            auto lists = index.GetEmbListByIds(selected, metric::MAX_SIM_L2);
            if (dvr) {
                if (lists.has_value() || lists.error() != Status::not_implemented) {
                    return false;
                }
            } else {
                const auto* lims =
                    lists.has_value() ? lists.value()->Get<const size_t*>(meta::EMB_LIST_OFFSET) : nullptr;
                if (!lims || lists.value()->GetRows() != 1 || lims[1] != list_size) {
                    return false;
                }
            }
        }
        return true;
    };
    auto reader1 = std::async(std::launch::async, read, 1 << second, first);
    auto reader2 = std::async(std::launch::async, read, 1 << first, second);
    start.arrive_and_wait();
    for (size_t i = 1; i < parts.size(); ++i) {
        REQUIRE(index.Add(parts[i], json, false) == Status::success);
    }
    REQUIRE(reader1.get());
    REQUIRE(reader2.get());
    REQUIRE(index.Count() == rows);

    // Replay prepare -> append -> search without preparing a fresh filter. The exact match is in the last list.
    if (dvr) {
        json[indexparam::RETRIEVAL_ANN_RATIO] = 1.0f;
        json[indexparam::REFINE_RATIO] = static_cast<float>(rows);
    }
    auto cfg = index.Node()->CreateConfig();
    REQUIRE(Config::FormatAndCheck(*cfg, json) == Status::success);
    cfg->CaptureRawJson(json);
    REQUIRE(Config::Load(*cfg, json, SEARCH) == Status::success);
    auto bounded = index.Node()->SearchEmbListIfNeed(query, std::move(cfg), prefix.value().bitset);
    REQUIRE(bounded.has_value());
    const auto id = bounded.value()->GetIds()[0];
    REQUIRE((id == first || id == second));
    auto unfiltered = index.Search(query, json, nullptr);
    REQUIRE(unfiltered.has_value());
    REQUIRE(unfiltered.value()->GetIds()[0] == static_cast<int64_t>(batches * public_count - 1));
}

TEST_CASE("IVF_FLAT_CC rejects invalid EmbList offsets before adding vectors", "[ivf][emblist]") {
    using namespace knowhere;
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto created = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_IVFFLAT_CC, version);
    REQUIRE(created.has_value());
    auto index = std::move(created.value());
    const Json json = {
        {meta::METRIC_TYPE, metric::MAX_SIM_L2}, {meta::DIM, 16}, {indexparam::NLIST, 1}, {indexparam::SSIZE, 48}};
    auto data = GenEmbListDataSet(256, 16, 42, 64);
    auto parts = SplitEmbListDataSet<fp32>(data, 2, 64);
    REQUIRE(index.Build(parts[0], json, false) == Status::success);
    const int64_t ids[] = {0, 1, 2, 3};
    auto check_offsets = [&](int64_t count) {
        REQUIRE(index.Count() == count * 64);
        auto result = index.GetEmbListByIds(GenIdsDataSet(4, ids), metric::MAX_SIM_L2);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetRows() == count);
        const auto* offsets = result.value()->Get<const size_t*>(meta::EMB_LIST_OFFSET);
        REQUIRE(offsets != nullptr);
        for (int64_t i = 0; i <= count; ++i) {
            REQUIRE(offsets[i] == static_cast<size_t>(i * 64));
        }
    };
    parts[1]->Set(meta::EMB_LIST_COUNT, int64_t{0});
    REQUIRE(index.Add(parts[1], json, false) == Status::invalid_args);
    check_offsets(2);
    parts[1]->Set(meta::EMB_LIST_COUNT, int64_t{2});
    const auto* valid = parts[1]->Get<const size_t*>(meta::EMB_LIST_OFFSET);
    const size_t invalid[][3] = {{127, 192, 256}, {128, 127, 256}, {128, 192, 255}};
    for (const auto& lims : invalid) {
        parts[1]->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(lims));
        REQUIRE(index.Add(parts[1], json, false) == Status::emb_list_inner_error);
        check_offsets(2);
    }
    parts[1]->Set(meta::EMB_LIST_OFFSET, valid);
    REQUIRE(index.Add(parts[1], json, false) == Status::success);
    check_offsets(4);
}

TEST_CASE("Growing IVF_FLAT_CC rejects EmbList batches with too few valid IDs", "[ivf][emblist]") {
    using namespace knowhere;
    const bool empty_lists = GENERATE(false, true);
    CAPTURE(empty_lists);
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto created = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_IVFFLAT_CC, version);
    REQUIRE(created.has_value());
    auto index = std::move(created.value());
    const Json json = {
        {meta::METRIC_TYPE, metric::MAX_SIM_L2}, {meta::DIM, 16}, {indexparam::NLIST, 1}, {indexparam::SSIZE, 48}};
    auto data = GenEmbListDataSet(256, 16, 42, 64);
    auto parts = SplitEmbListDataSet<fp32>(data, 2, 64);
    const int32_t ids[] = {1, 3};
    parts[0]->SetIdMapData(IdMapData::FromIds(ids, 2, 4));
    REQUIRE(index.Build(parts[0], json, false, BuildOptions{.growing = true}) == Status::success);
    REQUIRE(index.Count() == 128);

    const size_t empty_lims[] = {128, 128, 128};
    if (empty_lists) {
        parts[1]->SetRows(0);
        parts[1]->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(empty_lims));
    }
    parts[1]->SetIdMapData(IdMapData::FromIds(ids, 1, 2));
    REQUIRE(index.Add(parts[1], json, false) == Status::invalid_args);
    REQUIRE(index.Count() == 128);
}

TEST_CASE("Plain HNSW TokenANN treats an all-visible EmbList bitmap as empty", "[hnsw][emblist]") {
    using namespace knowhere;
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto created = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_HNSW, version);
    REQUIRE(created.has_value());
    auto index = std::move(created.value());
    const Json json = {{meta::METRIC_TYPE, metric::MAX_SIM_L2},
                       {meta::DIM, 16},
                       {indexparam::HNSW_M, 16},
                       {indexparam::EFCONSTRUCTION, 96}};
    auto data = GenEmbListDataSet(128, 16, 42, 64);
    REQUIRE(index.Build(data, json, false) == Status::success);

    const uint8_t visible = 0;
    auto prepared = index.Node()->PrepareBitset(BitsetView(&visible, 2));
    REQUIRE(prepared.has_value());
    REQUIRE(prepared.value().bitset.has_out_ids());
    REQUIRE(prepared.value().bitset.empty());
}
