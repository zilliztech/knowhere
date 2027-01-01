// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

// Recall vs. memory vs. QPS of the quantized IVF index types (IVF_TIEREDQ, IVF_RABITQ, IVF_RABITQ_FASTSCAN, IVF_SQ8)
// on one ann-benchmarks HDF5 dataset. Every index uses the same nlist and clustering settings, so all of them train
// the same coarse partition from the same rows; they differ only in how lists store and score vectors.
// Prints one CSV row per (config, nprobe):
//   index,params,build_s,serialized_bytes,bytes_per_row,nprobe,recall,qps
// Environment: BENCH_DATASET (default sift-128-euclidean), BENCH_NLIST (1024), BENCH_TOPK (10), BENCH_NQ (all),
// NUM_SEARCH_THREADS (1), NUM_BUILD_THREADS (hardware threads), BENCH_ONLY (substring filter on index type),
// BENCH_TQ_BITS (comma-separated TieredQ bits per dimension; default spans RaBitQ 1-bit up to SQ8 bytes/row),
// BENCH_TQ_MANIFOLDS (comma-separated TieredQ manifold settings; default 0, automatic).
#include <gtest/gtest.h>

#include <cstdlib>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "benchmark_knowhere.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"

namespace {
int32_t
env_int(const char* name, int32_t fallback) {
    const char* value = std::getenv(name);
    return (value == nullptr || value[0] == '\0') ? fallback : std::stoi(value);
}

// A comma-separated list of numbers from the environment, or fallback when unset.
std::vector<float>
env_list(const char* name, std::vector<float> fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    std::vector<float> items;
    std::stringstream list(value);
    for (std::string item; std::getline(list, item, ',');) {
        items.push_back(std::stof(item));
    }
    return items;
}

struct QuantizedConfig {
    std::string index_type;
    std::string params;
    knowhere::Json json;
};

std::vector<QuantizedConfig>
quantized_configs() {
    std::vector<QuantizedConfig> configs;
    const auto tieredq_bits = env_list("BENCH_TQ_BITS", {1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f});
    const auto tieredq_manifolds = env_list("BENCH_TQ_MANIFOLDS", {0.0f});
    for (float manifolds : tieredq_manifolds) {
        for (float bits : tieredq_bits) {
            knowhere::Json json;
            json[knowhere::indexparam::TIEREDQ_BITS] = bits;
            json[knowhere::indexparam::TIEREDQ_MANIFOLDS] = int(manifolds);
            configs.push_back({knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ,
                               "tq_bits=" + std::to_string(bits) + "+manifolds=" + std::to_string(int(manifolds)),
                               json});
        }
    }
    for (int bits : {1, 2, 4}) {
        knowhere::Json json;
        json[knowhere::indexparam::RABITQ_BITS] = bits;
        configs.push_back({knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, "rbq_bits=" + std::to_string(bits), json});
    }
    {
        // Milvus's suggested RaBitQ setup: 1-bit codes, 8-bit query, SQ8 refine.
        knowhere::Json json;
        json[knowhere::indexparam::RABITQ_BITS] = 1;
        json[knowhere::indexparam::RABITQ_QUERY_BITS] = 8;
        json["refine"] = true;
        json["refine_type"] = "SQ8";
        json["refine_k"] = 4.0f;
        configs.push_back({knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ, "rbq_bits=1+sq8_refine_k=4", json});
    }
    configs.push_back({knowhere::IndexEnum::INDEX_FAISS_IVFRABITQ_FASTSCAN, "rbq_bits=1", knowhere::Json{}});
    configs.push_back({knowhere::IndexEnum::INDEX_FAISS_IVFSQ8, "sq8", knowhere::Json{}});
    return configs;
}
}  // namespace

class Benchmark_ivf_quantized : public Benchmark_knowhere, public ::testing::Test {
 protected:
    void
    SetUp() override {
        T0_ = elapsed();
        const char* dataset = std::getenv("BENCH_DATASET");
        set_ann_test_name(dataset == nullptr || dataset[0] == '\0' ? "sift-128-euclidean" : dataset);
        parse_ann_test_name();
        load_hdf5_data<knowhere::fp32>();
        nq_ = std::min(nq_, env_int("BENCH_NQ", nq_));
        topk_ = std::min(env_int("BENCH_TOPK", 10), gt_k_);
        nlist_ = env_int("BENCH_NLIST", 1024);
        knowhere::KnowhereConfig::SetBuildThreadPoolSize(
            env_int("NUM_BUILD_THREADS", static_cast<int32_t>(std::thread::hardware_concurrency())));
        knowhere::KnowhereConfig::SetSearchThreadPoolSize(env_int("NUM_SEARCH_THREADS", 1));
    }

    void
    TearDown() override {
        free_all();
    }

    void
    run(const QuantizedConfig& config) {
        knowhere::Json json = config.json;
        json[knowhere::meta::METRIC_TYPE] = metric_type_;
        json[knowhere::meta::DIM] = dim_;
        json[knowhere::meta::TOPK] = topk_;
        json[knowhere::indexparam::NLIST] = nlist_;

        auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(config.index_type, version).value();
        // COSINE normalizes the base in place, which later builds repeat without effect.
        auto base = knowhere::GenDataSet(nb_, dim_, xb_);
        CALC_TIME_SPAN(ASSERT_EQ(index.Build(base, json), knowhere::Status::success));
        const double build_seconds = TDIFF_;

        knowhere::BinarySet binary_set;
        ASSERT_EQ(index.Serialize(binary_set), knowhere::Status::success);
        const auto serialized_bytes = binary_set.GetByName(index.Type())->size;

        auto query = knowhere::GenDataSet(nq_, dim_, xq_);
        for (int32_t nprobe : {4, 8, 16, 32, 64, 128, 256}) {
            if (nprobe > nlist_) {
                break;
            }
            json[knowhere::indexparam::NPROBE] = nprobe;
            knowhere::expected<knowhere::DataSetPtr> result;
            CALC_TIME_SPAN(result = index.Search(query, json, nullptr));
            ASSERT_TRUE(result.has_value());
            const float recall = CalcRecall(result.value()->GetIds(), nq_, topk_);
            printf("%s,%s,%.3f,%zu,%.2f,%d,%.4f,%.1f\n", config.index_type.c_str(), config.params.c_str(),
                   build_seconds, static_cast<size_t>(serialized_bytes), double(serialized_bytes) / nb_, nprobe, recall,
                   nq_ / TDIFF_);
            std::fflush(stdout);
        }
    }

    int32_t topk_ = 10;
    int32_t nlist_ = 1024;
};

TEST_F(Benchmark_ivf_quantized, TEST_RECALL_MEMORY_QPS) {
    const char* only = std::getenv("BENCH_ONLY");
    printf("# %s nb=%d nq=%d dim=%d metric=%s k=%d nlist=%d\n", ann_test_name_.c_str(), nb_, nq_, dim_,
           metric_type_.c_str(), topk_, nlist_);
    printf("index,params,build_s,serialized_bytes,bytes_per_row,nprobe,recall,qps\n");
    for (const auto& config : quantized_configs()) {
        if (only != nullptr && config.index_type.find(only) == std::string::npos) {
            continue;
        }
        run(config);
    }
}
