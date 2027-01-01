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

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/data_view_dense_index/data_view_index_config.h"
#include "index/flat/flat_config.h"
#include "index/hnsw/hnsw_config.h"
#include "index/ivf/ivf_config.h"
#include "index/sparse/sparse_index_config.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/config.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"
#include "simd/hook.h"
#ifdef KNOWHERE_WITH_DISKANN
#include "index/diskann/aisaq_config.h"
#include "index/diskann/diskann_config.h"
#endif
#ifdef KNOWHERE_WITH_CUVS
#include "index/gpu_cuvs/gpu_cuvs_cagra_config.h"
#endif

void
checkBuildConfig(knowhere::IndexType indexType, const knowhere::Json& json) {
    const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    if (knowhere::IndexFactory::Instance().FeatureCheck(indexType, knowhere::feature::BINARY)) {
        auto binary_json = json;
        binary_json[knowhere::meta::METRIC_TYPE] = knowhere::metric::HAMMING;
        std::string msg;
        CHECK(knowhere::IndexStaticFaced<knowhere::bin1>::ConfigCheck(indexType, version, binary_json, msg) ==
              knowhere::Status::success);
        CHECK(msg.empty());
    }
    if (knowhere::IndexFactory::Instance().FeatureCheck(indexType, knowhere::feature::FLOAT32)) {
        std::string msg;
        CHECK(knowhere::IndexStaticFaced<float>::ConfigCheck(indexType, version, json, msg) ==
              knowhere::Status::success);
        CHECK(msg.empty());
    }
    if (knowhere::IndexFactory::Instance().FeatureCheck(indexType, knowhere::feature::BF16)) {
        std::string msg;
        CHECK(knowhere::IndexStaticFaced<knowhere::bf16>::ConfigCheck(indexType, version, json, msg) ==
              knowhere::Status::success);
        CHECK(msg.empty());
    }
    if (knowhere::IndexFactory::Instance().FeatureCheck(indexType, knowhere::feature::FP16)) {
        std::string msg;
        CHECK(knowhere::IndexStaticFaced<knowhere::fp16>::ConfigCheck(indexType, version, json, msg) ==
              knowhere::Status::success);
        CHECK(msg.empty());
    }
    if (knowhere::IndexFactory::Instance().FeatureCheck(indexType, knowhere::feature::SPARSE_U32_F32)) {
        std::string msg;
        CHECK(knowhere::IndexStaticFaced<float>::ConfigCheck(indexType, version, json, msg) ==
              knowhere::Status::success);
        CHECK(msg.empty());
    }
#ifndef KNOWHERE_WITH_CARDINAL
    if (knowhere::IndexFactory::Instance().FeatureCheck(indexType, knowhere::feature::INT8)) {
        std::string msg;
        CHECK(knowhere::IndexStaticFaced<knowhere::int8>::ConfigCheck(indexType, version, json, msg) ==
              knowhere::Status::success);
        CHECK(msg.empty());
    }
#endif
}

TEST_CASE("Test config json parse", "[config]") {
    knowhere::Status s;
    std::string err_msg;
    SECTION("check invalid json keys") {
        auto invalid_json_str = GENERATE(as<std::string>{},
                                         R"({
                "metric_type": "L2",
                "invalid_key": 100
            })",
                                         R"({
                "collection_id": 100,
                "segments_id": 101
            })",
                                         R"({
                "": 0
            })",
                                         R"({
                " ": 0
            })",
                                         R"({
                "topk": 100.1
            })",
                                         R"({
                "metric": "L2"
            })",
                                         R"({
                "12-s": 19878
            })");
        knowhere::BaseConfig test_config;
        knowhere::Json test_json = knowhere::Json::parse(invalid_json_str);
        s = knowhere::Config::FormatAndCheck(test_config, test_json);
        CHECK(s == knowhere::Status::success);
    }

    SECTION("check int64 json values") {
        auto long_int_json_str = GENERATE(as<std::string>{},
                                          R"({
                "dim": 10000000000
            })",
                                          R"({
                "dim": "10000000000"
            })");
        knowhere::BaseConfig test_config;
        knowhere::Json test_json = knowhere::Json::parse(long_int_json_str);
        s = knowhere::Config::FormatAndCheck(test_config, test_json);
        CHECK(s == knowhere::Status::success);
        s = knowhere::Config::Load(test_config, test_json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);
        CHECK(test_config.dim.value() == 10000000000L);
    }

    SECTION("check range data values") {
        auto sparse_valid = GENERATE(as<std::string>{},
                                     R"({
                "drop_ratio_build": 0.0
            })");
        knowhere::BaseConfig test_config;
        knowhere::Json test_json = knowhere::Json::parse(sparse_valid);
        s = knowhere::Config::FormatAndCheck(test_config, test_json);
        CHECK(s == knowhere::Status::success);
        s = knowhere::Config::Load(test_config, test_json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);

        auto sparse_invalid = GENERATE(as<std::string>{},
                                       R"({
                "drop_ratio_build": 1.0
            })");

        knowhere::SparseInvertedIndexConfig test_invalid_config;
        knowhere::Json test_invalid_json = knowhere::Json::parse(sparse_invalid);
        s = knowhere::Config::FormatAndCheck(test_invalid_config, test_invalid_json);
        CHECK(s == knowhere::Status::success);
        s = knowhere::Config::Load(test_invalid_config, test_invalid_json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::out_of_range_in_json);
    }

    SECTION("check sparse inverted index invalid build params") {
        auto invalid_sparse_param = GENERATE(table<knowhere::Json, knowhere::Status, std::string>({
            {knowhere::Json({{knowhere::meta::DIM, 16},
                             {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
                             {knowhere::indexparam::INVERTED_INDEX_ALGO, "DAAT_MAXSCORE"},
                             {"inverted_index_codec", "invalid_codec"}}),
             knowhere::Status::invalid_args, "inverted_index_codec"},
            {knowhere::Json({{knowhere::meta::DIM, 16},
                             {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
                             {knowhere::indexparam::INVERTED_INDEX_ALGO, "BLOCK_MAX_WAND"},
                             {"block_max_block_size", 0}}),
             knowhere::Status::out_of_range_in_json, "block_max_block_size"},
            {knowhere::Json({{knowhere::meta::DIM, 16},
                             {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
                             {knowhere::indexparam::INVERTED_INDEX_ALGO, "NOT_A_REAL_ALGO"}}),
             knowhere::Status::invalid_args, knowhere::indexparam::INVERTED_INDEX_ALGO},
        }));
        const auto& [params, expected_status, expected_msg] = invalid_sparse_param;

        std::string msg;
        s = knowhere::IndexStaticFaced<knowhere::sparse_u32_f32>::ConfigCheck(
            knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, knowhere::Version::GetCurrentVersion().VersionNumber(),
            params, msg);
        CHECK(s == expected_status);
        CHECK(msg.find(expected_msg) != std::string::npos);
    }

    SECTION("check invalid json values") {
        auto invalid_json_str = GENERATE(as<std::string>{},
                                         R"({
                "k": "100.12"
            })");
        knowhere::BaseConfig test_config;
        knowhere::Json test_json = knowhere::Json::parse(invalid_json_str);
        s = knowhere::Config::FormatAndCheck(test_config, test_json);
        CHECK(s == knowhere::Status::invalid_value_in_json);
    }

    SECTION("check refine type in json") {
        knowhere::Json build_json1 = knowhere::Json::parse(R"({
            "dim": 128,
            "metric_type": "L2",
            "nlist": 1024,
            "refine_type": "sq8"
        })");
        knowhere::Json build_json2 = knowhere::Json::parse(R"({
            "dim": 128,
            "metric_type": "L2",
            "nlist": 1024,
            "refine_type": 2,
            "refine_with_quant": true
        })");
        // check in index without refine type
        knowhere::IvfFlatConfig ivf_flat_config;
        s = knowhere::Config::FormatAndCheck(ivf_flat_config, build_json1);
        checkBuildConfig(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, build_json1);
        CHECK(s == knowhere::Status::success);

        s = knowhere::Config::FormatAndCheck(ivf_flat_config, build_json2);
        checkBuildConfig(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, build_json2);
        CHECK(s == knowhere::Status::success);

        // check in index with string refine type
        knowhere::IvfRaBitQConfig ivf_rabitq_config;
        s = knowhere::Config::FormatAndCheck(ivf_rabitq_config, build_json1);
        checkBuildConfig(knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, build_json1);
        CHECK(s == knowhere::Status::success);

        // check in index with int refine type
        knowhere::ScannWithDataViewRefinerConfig scann_dvr_config;
        s = knowhere::Config::FormatAndCheck(scann_dvr_config, build_json1);
        CHECK(s == knowhere::Status::invalid_value_in_json);

        s = knowhere::Config::FormatAndCheck(scann_dvr_config, build_json2);
        if (faiss::cppcontrib::knowhere::support_pq_fast_scan) {
            checkBuildConfig(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, build_json2);
        } else {
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<float>::ConfigCheck(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR,
                                                                 knowhere::Version::GetCurrentVersion().VersionNumber(),
                                                                 build_json2,
                                                                 msg) == knowhere::Status::invalid_instruction_set);
        }
        CHECK(s == knowhere::Status::success);
    }

    SECTION("check IVFRaBitQ rbq_bits config") {
        knowhere::Json build_json = knowhere::Json::parse(R"({
            "dim": 128,
            "metric_type": "L2",
            "nlist": 1024
        })");

        knowhere::IvfRaBitQConfig ivf_rabitq_config;
        s = knowhere::Config::Load(ivf_rabitq_config, build_json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);
        REQUIRE(ivf_rabitq_config.rbq_bits.has_value());
        CHECK(ivf_rabitq_config.rbq_bits.value() == 1);

        for (int rbq_bits = 1; rbq_bits <= 9; ++rbq_bits) {
            auto valid_json = build_json;
            valid_json[knowhere::indexparam::RABITQ_BITS] = rbq_bits;
            knowhere::IvfRaBitQConfig valid_config;
            s = knowhere::Config::Load(valid_config, valid_json, knowhere::TRAIN);
            CHECK(s == knowhere::Status::success);
            CHECK(valid_config.rbq_bits.value() == rbq_bits);
        }

        for (int rbq_bits : {0, 10}) {
            auto invalid_json = build_json;
            invalid_json[knowhere::indexparam::RABITQ_BITS] = rbq_bits;
            knowhere::IvfRaBitQConfig invalid_config;
            s = knowhere::Config::Load(invalid_config, invalid_json, knowhere::TRAIN);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }

        auto search_json = build_json;
        search_json[knowhere::indexparam::RABITQ_QUERY_BITS] = 8;
        knowhere::IvfRaBitQConfig search_config;
        s = knowhere::Config::Load(search_config, search_json, knowhere::SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(search_config.rbq_bits_query.value() == 8);

        search_json[knowhere::indexparam::RABITQ_QUERY_BITS] = 9;
        s = knowhere::Config::Load(search_config, search_json, knowhere::SEARCH);
        CHECK(s == knowhere::Status::out_of_range_in_json);

        auto range_json = build_json;
        range_json[knowhere::meta::RADIUS] = 1000.0f;
        range_json[knowhere::meta::RANGE_FILTER] = 0.0f;
        range_json[knowhere::indexparam::NPROBE] = 8;
        range_json[knowhere::indexparam::RABITQ_BITS] = 4;
        range_json[knowhere::indexparam::RABITQ_QUERY_BITS] = 8;

        knowhere::IvfRaBitQConfig range_config;
        s = knowhere::Config::Load(range_config, range_json, knowhere::RANGE_SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(range_config.rbq_bits.value() == 4);
        CHECK(range_config.rbq_bits_query.value() == 8);

        range_json[knowhere::indexparam::RABITQ_QUERY_BITS] = 9;
        s = knowhere::Config::Load(range_config, range_json, knowhere::RANGE_SEARCH);
        CHECK(s == knowhere::Status::out_of_range_in_json);
    }

    SECTION("Check the json for the specific index") {
        knowhere::Json large_build_json = knowhere::Json::parse(R"({
            "beamwidth_ratio":"4.000000",
            "build_dram_budget_gb":4.38,
            "collection_id":"438538303581716485",
            "data_path":"temp",
            "dim":128,
            "disk_pq_dims":0,
            "field_id":"102",
            "index_build_id":"438538303582116508",
            "index_id":"0",
            "index_prefix":"temp",
            "index_type":"DISKANN",
            "index_version":"1",
            "max_degree":56,
            "metric_type":"L2",
            "num_build_thread":2,
            "num_build_thread_ratio":"1.000000",
            "num_load_thread":8,
            "num_load_thread_ratio":"8.000000",
            "partition_id":"438538303581716486",
            "pq_code_budget_gb":0.011920999735593796,
            "pq_code_budget_gb_ratio":"0.125000",
            "search_cache_budget_gb_ratio":"0.100000",
            "search_list_size":100,
            "segment_id":"438538303581916493"
        })");
        knowhere::HnswConfig hnsw_config;
        s = knowhere::Config::FormatAndCheck(hnsw_config, large_build_json);

        checkBuildConfig(knowhere::IndexEnum::INDEX_HNSW, large_build_json);

        CHECK(s == knowhere::Status::success);
#ifdef KNOWHERE_WITH_DISKANN
        knowhere::DiskANNConfig diskann_config;

        checkBuildConfig(knowhere::IndexEnum::INDEX_DISKANN, large_build_json);

        s = knowhere::Config::FormatAndCheck(diskann_config, large_build_json);
        CHECK(s == knowhere::Status::success);
#endif
    }

    SECTION("check materialized view config") {
        knowhere::Json json = knowhere::Json::parse(R"({
            "opt_fields_path": "/tmp/test",
            "materialized_view_search_info": {
                "field_id_to_touched_categories_cnt": [[1,2]],
                "is_pure_and": false,
                "has_not": true
            }
        })");
        knowhere::Status s;
        knowhere::BaseConfig train_cfg;
        s = knowhere::Config::Load(train_cfg, json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);
        CHECK(train_cfg.opt_fields_path.value() == "/tmp/test");
        CHECK(train_cfg.materialized_view_search_info.has_value() == false);

        knowhere::BaseConfig search_config;
        s = knowhere::Config::Load(search_config, json, knowhere::SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(search_config.opt_fields_path.has_value() == false);
        auto mv = search_config.materialized_view_search_info.value();
        CHECK(mv.field_id_to_touched_categories_cnt.size() == 1);
        CHECK(mv.field_id_to_touched_categories_cnt[1] == 2);
        CHECK(mv.is_pure_and == false);
        CHECK(mv.has_not == true);
    }

    SECTION("check flat index config") {
        knowhere::Json json = knowhere::Json::parse(R"({
            "metric_type": "L2",
            "k": 100
        })");

        checkBuildConfig(knowhere::IndexEnum::INDEX_FAISS_IDMAP, json);
        knowhere::FlatConfig train_cfg;
        s = knowhere::Config::Load(train_cfg, json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);
        CHECK(train_cfg.metric_type.value() == "L2");

        knowhere::FlatConfig search_cfg;
        s = knowhere::Config::Load(search_cfg, json, knowhere::SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(search_cfg.metric_type.value() == "L2");
        CHECK(search_cfg.k.value() == 100);
    }

    SECTION("check ivf index config") {
        knowhere::Json json = knowhere::Json::parse(R"({
            "metric_type": "L2",
            "k": 100,
            "nlist": 128,
            "nprobe": 16,
            "radius": 1000.0,
            "range_filter": 1.0,
            "trace_visit": true
        })");
        knowhere::IvfFlatConfig train_cfg;
        checkBuildConfig(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, json);
        s = knowhere::Config::Load(train_cfg, json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);
        CHECK(train_cfg.metric_type.value() == "L2");
        CHECK(train_cfg.nlist.value() == 128);

        knowhere::IvfFlatConfig search_cfg;
        s = knowhere::Config::Load(search_cfg, json, knowhere::SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(search_cfg.metric_type.value() == "L2");
        CHECK(search_cfg.k.value() == 100);
        CHECK(search_cfg.nprobe.value() == 16);

        knowhere::IvfFlatConfig range_cfg;
        s = knowhere::Config::Load(range_cfg, json, knowhere::RANGE_SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(range_cfg.metric_type.value() == "L2");
        CHECK(range_cfg.radius.value() == 1000.0);
        CHECK(range_cfg.range_filter.value() == 1.0);

        knowhere::IvfFlatConfig feder_cfg;
        s = knowhere::Config::Load(feder_cfg, json, knowhere::FEDER);
        CHECK(s == knowhere::Status::success);
        CHECK(range_cfg.trace_visit.value() == true);
    }

    SECTION("check hnsw index config") {
        knowhere::Json json = knowhere::Json::parse(R"({
            "metric_type": "L2",
            "k": 100,
            "M": 32,
            "efConstruction": 100,
            "ef": 116,
            "range_filter": 1.0,
            "radius": 1000.0,
            "trace_visit": true
        })");

        // invalid value check
        {
            knowhere::HnswConfig wrong_cfg;
            auto invalid_value_json = json;
            invalid_value_json["efConstruction"] = 100.10;
            checkBuildConfig(knowhere::IndexEnum::INDEX_HNSW, json);
            s = knowhere::Config::Load(wrong_cfg, invalid_value_json, knowhere::TRAIN);
            CHECK(s == knowhere::Status::type_conflict_in_json);

            invalid_value_json = json;
            invalid_value_json["ef"] = -1;
            s = knowhere::Config::Load(wrong_cfg, invalid_value_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::out_of_range_in_json);

            invalid_value_json = json;
            invalid_value_json["ef"] = nlohmann::json::array({20, 30, 40});
            s = knowhere::Config::Load(wrong_cfg, invalid_value_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::type_conflict_in_json);

            invalid_value_json = json;
            invalid_value_json["ef"] = 99;
            s = knowhere::Config::Load(wrong_cfg, invalid_value_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }

        knowhere::HnswConfig train_cfg;
        s = knowhere::Config::Load(train_cfg, json, knowhere::TRAIN);
        CHECK(s == knowhere::Status::success);
        CHECK(train_cfg.metric_type.value() == "L2");
        CHECK(train_cfg.M.value() == 32);
        CHECK(train_cfg.efConstruction.value() == 100);

        {
            knowhere::HnswConfig search_cfg;
            s = knowhere::Config::Load(search_cfg, json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            knowhere::HnswConfig search_cfg;
            auto search_json = json;
            search_json.erase("ef");
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK_EQ(100, search_cfg.ef.value());
        }

        {
            knowhere::HnswConfig search_cfg;
            auto search_json = json;
            search_json.erase("ef");
            search_json["k"] = 10;
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK_EQ(16, search_cfg.ef.value());
        }

        knowhere::HnswConfig range_cfg;
        s = knowhere::Config::Load(range_cfg, json, knowhere::RANGE_SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(range_cfg.metric_type.value() == "L2");
        CHECK(range_cfg.radius.value() == 1000);
        CHECK(range_cfg.range_filter.value() == 1.0);

        knowhere::HnswConfig feder_cfg;
        s = knowhere::Config::Load(feder_cfg, json, knowhere::FEDER);
        CHECK(s == knowhere::Status::success);
        CHECK(range_cfg.trace_visit.value() == true);
        CHECK(range_cfg.overview_levels.value() == 3);
    }

    SECTION("static ConfigCheck rejects metric/data-type mismatch") {
        // Regression for the IndexStaticFaced::ConfigCheck dispatch path: prior to the fix the
        // staticConfigCheckMap was never populated (the InternalConfigCheck SFINAE prototype used
        // IndexVersion while real StaticConfigCheck implementations use PARAM_TYPE), so per-index
        // metric/data-type validation was silently bypassed. These cases pin the dispatch and
        // verify that float-only / binary-only metric whitelists are now enforced.
        const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();

        // ---- IVF_FLAT (fp32): float metric whitelist is enforced ----
        // (IvfFlatConfig has no metric check in CheckAndAdjust, so the only line of defence
        //  before this fix would have been IvfIndexNode::StaticConfigCheck — which never ran.)
        {
            knowhere::Json valid_json = knowhere::Json::parse(R"({
                "metric_type": "L2",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::fp32>::ConfigCheck(
                      knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version, valid_json, msg) == knowhere::Status::success);
            CHECK(msg.empty());
        }
        {
            knowhere::Json bad_json = knowhere::Json::parse(R"({
                "metric_type": "HAMMING",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::fp32>::ConfigCheck(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT,
                                                                          version, bad_json, msg) ==
                  knowhere::Status::invalid_metric_type);
            CHECK_FALSE(msg.empty());
        }

        // ---- BIN_IVF_FLAT (bin1): binary metric whitelist is enforced ----
        // (IvfBinConfig::CheckAndAdjust also rejects non-binary metrics, so a successful
        //  rejection here may come from either layer; the positive case still proves the
        //  static dispatch is wired up correctly for bin1.)
        {
            knowhere::Json valid_json = knowhere::Json::parse(R"({
                "metric_type": "HAMMING",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::bin1>::ConfigCheck(knowhere::IndexEnum::INDEX_FAISS_BIN_IVFFLAT,
                                                                          version, valid_json,
                                                                          msg) == knowhere::Status::success);
            CHECK(msg.empty());
        }

        // ---- HNSW (bin1): binary metric whitelist is enforced ----
        {
            knowhere::Json bad_json = knowhere::Json::parse(R"({
                "metric_type": "L2",
                "M": 16,
                "efConstruction": 96
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::bin1>::ConfigCheck(knowhere::IndexEnum::INDEX_HNSW, version,
                                                                          bad_json, msg) ==
                  knowhere::Status::invalid_metric_type);
            CHECK_FALSE(msg.empty());
        }

        // ---- IVF_FLAT (int8): int8 is mocked to fp32 at runtime, so float metrics must pass ----
        // (Without the companion fix to IvfIndexNode::StaticConfigCheck, dispatching to it for
        //  int8 would wrongly fall into the binary branch and reject L2.)
        {
            knowhere::Json valid_json = knowhere::Json::parse(R"({
                "metric_type": "L2",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::int8>::ConfigCheck(
                      knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version, valid_json, msg) == knowhere::Status::success);
            CHECK(msg.empty());
        }
        {
            knowhere::Json bad_json = knowhere::Json::parse(R"({
                "metric_type": "JACCARD",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::int8>::ConfigCheck(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT,
                                                                          version, bad_json, msg) ==
                  knowhere::Status::invalid_metric_type);
            CHECK_FALSE(msg.empty());
        }

        // ---- IVF_FLAT (fp32) + emb-list compound metric: MAX_SIM_IP must pass ----
        // IVFFLAT/IVF_FLAT/IVFFLATCC/IVF_FLAT_CC/SCANN_DVR are registered with the EMB_LIST
        // feature flag and exercise MAX_SIM_*/DTW_* metrics in production. The static check
        // must accept them by decomposing them to their underlying base metric.
        {
            knowhere::Json valid_json = knowhere::Json::parse(R"({
                "metric_type": "MAX_SIM_IP",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::fp32>::ConfigCheck(
                      knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version, valid_json, msg) == knowhere::Status::success);
            CHECK(msg.empty());
        }
        // ---- IVF_FLAT (fp32) + invalid compound metric: MAX_SIM_HAMMING decomposes to HAMMING ----
        // which is not in the float whitelist, so it should still be rejected.
        {
            knowhere::Json bad_json = knowhere::Json::parse(R"({
                "metric_type": "MAX_SIM_HAMMING",
                "nlist": 128
            })");
            std::string msg;
            CHECK(knowhere::IndexStaticFaced<knowhere::fp32>::ConfigCheck(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT,
                                                                          version, bad_json, msg) ==
                  knowhere::Status::invalid_metric_type);
            CHECK_FALSE(msg.empty());
        }
    }

#ifdef KNOWHERE_WITH_DISKANN
    SECTION("check diskann index config") {
        knowhere::Json json = knowhere::Json::parse(R"({
            "metric_type": "L2",
            "k": 100,
            "index_prefix": "tmp",
            "data_path": "/tmp",
            "pq_code_budget_gb": 1.0,
            "build_dram_budget_gb": 1.0,
            "radius": 1000.0 ,
            "range_filter": 1.0,
            "trace_visit": true
        })");
        {
            knowhere::DiskANNConfig train_cfg;
            checkBuildConfig(knowhere::IndexEnum::INDEX_DISKANN, json);
            s = knowhere::Config::Load(train_cfg, json, knowhere::TRAIN);
            CHECK(s == knowhere::Status::success);
            CHECK_EQ(128, train_cfg.search_list_size.value());
            CHECK_EQ("L2", train_cfg.metric_type.value());
        }

        {
            knowhere::DiskANNConfig search_cfg;
            s = knowhere::Config::Load(search_cfg, json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK_EQ("L2", search_cfg.metric_type.value());
            CHECK_EQ(100, search_cfg.k.value());
            CHECK_EQ(100, search_cfg.search_list_size.value());
        }

        {
            knowhere::DiskANNConfig search_cfg;
            auto search_json = json;
            search_json["k"] = 2;
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK_EQ(16, search_cfg.search_list_size.value());
        }

        {
            knowhere::DiskANNConfig search_cfg;
            auto search_json = json;
            search_json["search_list_size"] = 99;
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }

        knowhere::DiskANNConfig range_cfg;
        s = knowhere::Config::Load(range_cfg, json, knowhere::RANGE_SEARCH);
        CHECK(s == knowhere::Status::success);
        CHECK(range_cfg.metric_type.value() == "L2");
        CHECK(range_cfg.radius.value() == 1000.0);
        CHECK(range_cfg.range_filter.value() == 1.0);

        knowhere::DiskANNConfig feder_cfg;
        s = knowhere::Config::Load(feder_cfg, json, knowhere::FEDER);
        CHECK(s == knowhere::Status::success);
        CHECK(range_cfg.trace_visit.value() == true);

        // search_list alias for SEARCH, RANGE_SEARCH, and ITERATOR
        {
            knowhere::DiskANNConfig search_cfg;
            auto search_json = json;
            search_json["search_list"] = 120;
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK(search_cfg.search_list_size.value() == 120);
        }

        {
            // search_list overrides search_list_size when both are supplied
            knowhere::DiskANNConfig search_cfg;
            auto search_json = json;
            search_json["search_list_size"] = 120;
            search_json["search_list"] = 150;
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK(search_cfg.search_list_size.value() == 150);
        }

        {
            // string-encoded search_list is formatted and aliased
            knowhere::DiskANNConfig search_cfg;
            auto search_json = json;
            search_json["search_list"] = "128";
            s = knowhere::Config::FormatAndCheck(search_cfg, search_json);
            CHECK(s == knowhere::Status::success);
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK(search_cfg.search_list_size.value() == 128);
        }

        {
            // search_list < k in SEARCH is rejected
            knowhere::DiskANNConfig search_cfg;
            auto search_json = json;
            search_json["search_list"] = 99;
            s = knowhere::Config::Load(search_cfg, search_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }

        {
            // search_list is ignored during TRAIN
            knowhere::DiskANNConfig train_cfg;
            auto train_json = json;
            train_json["search_list"] = 64;
            s = knowhere::Config::Load(train_cfg, train_json, knowhere::TRAIN);
            CHECK(s == knowhere::Status::success);
            CHECK(train_cfg.search_list_size.value() == 128);
        }

        for (const auto phase : {knowhere::SEARCH, knowhere::RANGE_SEARCH, knowhere::ITERATOR}) {
            knowhere::DiskANNConfig cfg;
            auto req = json;
            req["search_list"] = 120;
            s = knowhere::Config::Load(cfg, req, phase);
            CHECK(s == knowhere::Status::success);
            CHECK(cfg.search_list_size.value() == 120);
            CHECK_FALSE(cfg.beamwidth.has_value());

            knowhere::DiskANNConfig bad_cfg;
            auto bad_req = json;
            bad_req["search_list"] = 0;
            s = knowhere::Config::Load(bad_cfg, bad_req, phase);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }

        // beamwidth is optional in DESERIALIZE/SEARCH/RANGE_SEARCH/ITERATOR on DiskANNConfig
        {
            knowhere::DiskANNConfig deser_cfg;
            s = knowhere::Config::Load(deser_cfg, json, knowhere::DESERIALIZE);
            CHECK(s == knowhere::Status::success);
            CHECK_FALSE(deser_cfg.beamwidth.has_value());
        }

        {
            knowhere::DiskANNConfig deser_cfg;
            auto deser_json = json;
            deser_json["beamwidth"] = "16";
            s = knowhere::Config::FormatAndCheck(deser_cfg, deser_json);
            CHECK(s == knowhere::Status::success);
            s = knowhere::Config::Load(deser_cfg, deser_json, knowhere::DESERIALIZE);
            CHECK(s == knowhere::Status::success);
            CHECK(deser_cfg.beamwidth.value() == 16);
        }

        for (const auto phase : {knowhere::DESERIALIZE, knowhere::SEARCH, knowhere::RANGE_SEARCH, knowhere::ITERATOR}) {
            for (const int invalid_bw : {0, 129}) {
                knowhere::DiskANNConfig cfg;
                auto req = json;
                req["beamwidth"] = invalid_bw;
                s = knowhere::Config::Load(cfg, req, phase);
                CHECK(s == knowhere::Status::out_of_range_in_json);
            }
        }

        // DiskANNSSDConfig retains its default beamwidth and does not declare search_list
        {
            knowhere::DiskANNSSDConfig ssd_cfg;
            CHECK(ssd_cfg.__DICT__.count("search_list") == 0);
            s = knowhere::Config::Load(ssd_cfg, json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK(ssd_cfg.beamwidth.value() == static_cast<int32_t>(diskann::defaults::DEFAULT_DISKANN_BEAMWIDTH));
        }

        // AisaqConfig retains its own default beamwidth and inherits search_list
        {
            knowhere::AisaqConfig aisaq_cfg;
            auto req = json;
            req["search_list"] = 120;
            s = knowhere::Config::Load(aisaq_cfg, req, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
            CHECK(aisaq_cfg.search_list_size.value() == 120);
            CHECK(aisaq_cfg.beamwidth.value() == static_cast<int32_t>(diskann::defaults::DEFAULT_AISAQ_BEAMWIDTH));

            knowhere::AisaqConfig aisaq_deser_cfg;
            auto deser_req = json;
            deser_req["beamwidth"] = 0;
            s = knowhere::Config::Load(aisaq_deser_cfg, deser_req, knowhere::DESERIALIZE);
            CHECK(s == knowhere::Status::success);
        }
    }
#endif
#ifdef KNOWHERE_WITH_CUVS
    SECTION("check cagra index config") {
        knowhere::Json json = knowhere::Json::parse(R"({
            "metric_type": "L2",
            "k": 100
        })");

        {
            // search without params
            knowhere::GpuCuvsCagraConfig cagra_config;
            s = knowhere::Config::Load(cagra_config, json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search only with legal search_width
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["search_width"] = 4;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search only with illegal search_width with default itopk
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["search_width"] = 2;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search only with legal itopk
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["itopk_size"] = 120;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search only with illegal itopk and default search_width
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["itopk_size"] = 30;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search only with illegal itopk and search width
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["itopk_size"] = 30;
            tmp_json["search_width"] = 3;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }

        {
            // search only with legal itopk and search width
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["itopk_size"] = 97;
            tmp_json["search_width"] = 2;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search only with legal itopk and search width
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["itopk_size"] = 30;
            tmp_json["search_width"] = 4;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search with legal num_random_samplings
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["num_random_samplings"] = 32;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::success);
        }

        {
            // search with illegal num_random_samplings
            knowhere::GpuCuvsCagraConfig cagra_config;
            auto tmp_json = json;
            tmp_json["num_random_samplings"] = 0;
            s = knowhere::Config::Load(cagra_config, tmp_json, knowhere::SEARCH);
            CHECK(s == knowhere::Status::out_of_range_in_json);
        }
    }

#endif
}

TEST_CASE("Test config load", "[BOOL]") {
    knowhere::Status s;
    std::string err_msg;

    SECTION("check bool") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_BOOL bool_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(bool_val).description("bool field for test").for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::invalid_param_in_json);

        json = knowhere::Json::parse(R"({
            "bool_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "bool_val": true
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.bool_val.value() == true);
    }

    SECTION("check bool allow empty") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_BOOL bool_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(bool_val)
                    .description("bool field for test")
                    .allow_empty_without_default()
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);

        json = knowhere::Json::parse(R"({
            "bool_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "bool_val": true
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.bool_val.value() == true);
    }

    SECTION("check bool with default") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_BOOL bool_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(bool_val)
                    .description("bool field for test")
                    .set_default(true)
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.bool_val.value() == true);

        json = knowhere::Json::parse(R"({
            "bool_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "bool_val": false
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.bool_val.value() == false);
    }
}

TEST_CASE("Test config load", "[INT]") {
    knowhere::Status s;
    std::string err_msg;

    SECTION("check int") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_INT int_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(int_val).description("int field for test").for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::invalid_param_in_json);

        json = knowhere::Json::parse(R"({
            "int_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "int_val": 10
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.int_val.value() == 10);
    }

    SECTION("check int allow empty") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_INT int_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(int_val)
                    .description("int field for test")
                    .allow_empty_without_default()
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);

        json = knowhere::Json::parse(R"({
            "int_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "int_val": 10
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.int_val.value() == 10);
    }

    SECTION("check int in range") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_INT int_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(int_val)
                    .description("int field for test")
                    .set_default(2)
                    .for_train_and_search()
                    .set_range(1, 100);
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.int_val.value() == 2);

        json = knowhere::Json::parse(R"({
            "int_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "int_val": 4294967296
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::arithmetic_overflow);

        json = knowhere::Json::parse(R"({
            "int_val": 123
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::out_of_range_in_json);

        json = knowhere::Json::parse(R"({
            "int_val": 10
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.int_val.value() == 10);
    }
}

TEST_CASE("Test config load", "[FLOAT]") {
    knowhere::Status s;
    std::string err_msg;

    SECTION("check float") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_FLOAT float_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(float_val).description("float field for test").for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::invalid_param_in_json);

        json = knowhere::Json::parse(R"({
            "float_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "float_val": 10
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.float_val.value() == 10.0);
    }

    SECTION("check float allow empty") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_FLOAT float_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(float_val)
                    .description("float field for test")
                    .allow_empty_without_default()
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);

        json = knowhere::Json::parse(R"({
            "float_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "float_val": 10
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.float_val.value() == 10.0);
    }

    SECTION("check float in range") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_FLOAT float_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(float_val)
                    .description("float field for test")
                    .set_default(2.0)
                    .for_train_and_search()
                    .set_range(1.0, 100.0);
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.float_val.value() == 2.0);

        json = knowhere::Json::parse(R"({
            "float_val": "a"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "float_val": 1e+40
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::arithmetic_overflow);

        json = knowhere::Json::parse(R"({
            "float_val": 123
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::out_of_range_in_json);

        json = knowhere::Json::parse(R"({
            "float_val": 10
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.float_val.value() == 10);
    }
}

TEST_CASE("Test config load", "[STRING]") {
    knowhere::Status s;
    std::string err_msg;

    SECTION("check string") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_STRING str_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(str_val).description("string field for test").for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::invalid_param_in_json);

        json = knowhere::Json::parse(R"({
            "str_val": 1
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "str_val": "abc"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.str_val.value() == "abc");
    }

    SECTION("check string allow empty") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_STRING str_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(str_val)
                    .description("string field for test")
                    .allow_empty_without_default()
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);

        json = knowhere::Json::parse(R"({
            "str_val": 1
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "str_val": "abc"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.str_val.value() == "abc");
    }

    SECTION("check string with default") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_STRING str_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(str_val)
                    .description("string field for test")
                    .set_default("knowhere")
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.str_val.value() == "knowhere");

        json = knowhere::Json::parse(R"({
            "str_val": 1
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::type_conflict_in_json);

        json = knowhere::Json::parse(R"({
            "str_val": "abc"
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.str_val.value() == "abc");
    }
}

TEST_CASE("Test config load", "[MATERIALIZED_VIEW_SEARCH_INFO]") {
    knowhere::Status s;
    std::string err_msg;

    SECTION("check string") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_MATERIALIZED_VIEW_SEARCH_INFO_TYPE info_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(info_val).description("info field for test").for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::invalid_param_in_json);

        json = knowhere::Json::parse(R"({
            "info_val": ""
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
    }

    SECTION("check string allow empty") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_MATERIALIZED_VIEW_SEARCH_INFO_TYPE info_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(info_val)
                    .description("info field for test")
                    .allow_empty_without_default()
                    .for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({})");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);

        json = knowhere::Json::parse(R"({
            "info_val": ""
        })");
        s = knowhere::Config::Load(test_cfg, json, knowhere::TRAIN, &err_msg);
        CHECK(s == knowhere::Status::success);
    }
}

TEST_CASE("Test config", "[FormatAndCheck]") {
    knowhere::Status s;
    std::string err_msg;

    SECTION("check config with string type values") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_INT int_val;
            CFG_FLOAT float_val;
            CFG_BOOL true_val;
            CFG_BOOL false_val;
            CFG_BOOL True_val;
            CFG_BOOL False_val;
            CFG_BOOL TRUE_val;
            CFG_BOOL FALSE_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(int_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(float_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(true_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(false_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(True_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(False_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(TRUE_val).for_train_and_search();
                KNOWHERE_CONFIG_DECLARE_FIELD(FALSE_val).for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({
            "int_val": "123",
            "float_val": "1.23",
            "true_val": "true",
            "false_val": "false",
            "True_val": "True",
            "False_val": "False",
            "TRUE_val": "TRUE",
            "FALSE_val": "FALSE"
        })");
        s = knowhere::Config::FormatAndCheck(test_cfg, json, &err_msg);
        CHECK(s == knowhere::Status::success);
        s = knowhere::Config::Load(test_cfg, json, knowhere::SEARCH, &err_msg);
        CHECK(s == knowhere::Status::success);
        CHECK(test_cfg.int_val.value() == 123);
        CHECK_LT(std::abs(test_cfg.float_val.value() - 1.23), 0.00001);
        CHECK(test_cfg.true_val.value() == true);
        CHECK(test_cfg.false_val.value() == false);
        CHECK(test_cfg.True_val.value() == true);
        CHECK(test_cfg.False_val.value() == false);
        CHECK(test_cfg.TRUE_val.value() == true);
        CHECK(test_cfg.FALSE_val.value() == false);
    }

    SECTION("check config with invalid string type int value") {
        class TestConfig : public knowhere::Config {
         public:
            CFG_INT int_val;
            KNOWHERE_DECLARE_CONFIG(TestConfig) {
                KNOWHERE_CONFIG_DECLARE_FIELD(int_val).for_train_and_search();
            }
        };

        TestConfig test_cfg;
        knowhere::Json json;

        json = knowhere::Json::parse(R"({
            "int_val": "12.3"
        })");
        s = knowhere::Config::FormatAndCheck(test_cfg, json, &err_msg);
        CHECK(s == knowhere::Status::invalid_value_in_json);
    }
}
