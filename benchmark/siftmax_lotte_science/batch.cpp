// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "index/emb_list/emb_list_strategy_siftmax.h"
#include "index/emb_list/siftmax/store_header.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"

extern "C" void
openblas_set_num_threads(int threads);
extern "C" int
openblas_get_num_threads();

namespace {
namespace fs = std::filesystem;
namespace sm = knowhere::siftmax;
constexpr std::string_view kUsage =
    "Usage: benchmark_siftmax_lotte_batch DATA TOKEN_META BITS FROZEN.u64|- OUTPUT DENSE_OMP REPEATS [--stock-only] "
    "[--shared-only]";
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
constexpr size_t kQueries = 538;
constexpr size_t kDocuments = 343642;
constexpr size_t kQueryTokens = 32;
constexpr size_t kDimension = 128;
constexpr size_t kDenseDimension = 384;
constexpr size_t kTop = 10;

void
Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

template <typename T>
std::vector<T>
Read(const fs::path& path, size_t count) {
    Require(fs::file_size(path) == count * sizeof(T), "Unexpected size for " + path.string());
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<T> data(count);
    file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T));
    return data;
}

template <typename T>
void
Save(const fs::path& path, const std::vector<T>& values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    file.close();
}

void
Run(const fs::path& directory, const fs::path& meta_path, int bits, const fs::path& frozen_path, const fs::path& output,
    int dense_threads, int repeats, bool stock_only, bool shared_only) {
    using namespace knowhere;
    constexpr size_t budget = 1000;
    KnowhereConfig::SetSimdType(KnowhereConfig::SimdType::AUTO);
    KnowhereConfig::SetSearchThreadPoolSize(8);

    auto created = IndexFactory::Instance().Create<fp32>(meta::EMB_LIST_STRATEGY_SIFTMAX, kEmbListMetaV2MinVersion);
    Require(created.has_value(), "Could not create SiftMax");
    auto& index = created.value();

    std::ifstream metadata_file(directory / "metadata.json");
    const Json metadata = Json::parse(metadata_file);
    const auto ids = metadata.at("doc_ids").get<std::vector<std::string>>();
    const auto truth = metadata.at("exact_top10").get<std::vector<std::vector<size_t>>>();
    const auto offsets = metadata.at("query_offsets").get<std::vector<size_t>>();
    Require(ids.size() == kDocuments && truth.size() == kQueries && offsets.size() == kQueries + 1 &&
                metadata.at("dimension") == kDimension,
            "Unexpected Science geometry");
    for (size_t q = 0; q < kQueries; ++q) {
        Require(offsets[q] == q * kQueryTokens && truth[q].size() == kTop, "Unexpected reference row");
    }
    Require(offsets.back() == kQueries * kQueryTokens, "Unexpected query offsets");

    const auto index_bytes = fs::file_size(meta_path);
    {
        std::ifstream input(meta_path, std::ios::binary);
        input.exceptions(std::ios::badbit | std::ios::failbit);
        auto bytes = std::make_shared_for_overwrite<uint8_t[]>(index_bytes);
        input.read(reinterpret_cast<char*>(bytes.get()), index_bytes);
        sm::StoreHeader header;
        constexpr size_t prefix_bytes = 2 * sizeof(uint64_t) + std::string_view("siftmax").size();
        Require(index_bytes >= prefix_bytes + sizeof(header), "Truncated store header");
        std::memcpy(&header, bytes.get() + prefix_bytes, sizeof(header));
        Require(header.bits == static_cast<size_t>(bits) && header.version == 1 && header.docs == kDocuments &&
                    header.tokens == 51727492 && header.centers == 16384 && header.dim == kDimension &&
                    header.has_dense_index == 0,
                "Unexpected native Science store");
        BinarySet set;
        set.Append(meta::EMB_LIST_META, bytes, index_bytes);
        Require(index.Deserialize(set, Json::object()) == Status::success, "Could not deserialize native store");
    }
    std::shared_ptr<faiss::Index> dense = faiss::read_index_up((directory / "minilm.faiss").c_str());
    Require(dynamic_cast<const faiss::IndexFlat*>(dense.get()) && dense->ntotal == kDocuments &&
                dense->d == kDenseDimension && dense->metric_type == faiss::METRIC_INNER_PRODUCT &&
                assign_external_dense_index_for_siftmax(*index.Node(), dense),
            "Expected the Science MiniLM FlatIP");
    auto tokens = Read<float>(directory / "queries.f32", offsets.back() * kDimension);
    auto dense_rows = Read<float>(directory / "minilm-queries.f32", kQueries * kDenseDimension);
    auto data = GenDataSet(offsets.back(), kDimension, tokens.data());
    data->Set<const size_t*>(meta::EMB_LIST_OFFSET, offsets.data());
    data->Set(meta::EMB_LIST_COUNT, int64_t{kQueries});
    data->SetEmbListDenseVectors(dense_rows.data(), kQueries, kDenseDimension);
    std::vector<faiss::idx_t> labels(kQueries * budget);
    std::vector<float> distances(labels.size());
    auto retrieve = [&] {
        omp_set_num_threads(dense_threads);
        openblas_set_num_threads(8);
        Require(openblas_get_num_threads() == 8, "Expected eight MiniLM BLAS threads");
        dense->search(kQueries, dense_rows.data(), budget, distances.data(), labels.data());
    };

    std::vector<size_t> frozen;
    if (!shared_only) {
        if (frozen_path == "-") {
            retrieve();
            frozen.assign(labels.begin(), labels.end());
        } else {
            frozen = Read<size_t>(frozen_path, labels.size());
        }
        Require(*std::max_element(frozen.begin(), frozen.end()) < kDocuments, "Frozen candidate out of range");
    }
    auto set_candidates = [&](const auto& flat) {
        EmbListCandidates candidates;
        candidates.rows.resize(kQueries);
        for (size_t q = 0; q < kQueries; ++q) {
            candidates.rows[q].assign(flat.begin() + q * budget, flat.begin() + (q + 1) * budget);
        }
        data->SetEmbListCandidates(std::move(candidates));
    };
    for (const std::string policy : {"0.19", "0.10", "stock"}) {
        if (stock_only && policy != "stock") {
            continue;
        }
        Json config{{meta::METRIC_TYPE, metric::MAX_SIM_IP},
                    {meta::TOPK, kTop},
                    {"siftmax_candidate_count", budget},
                    {"siftmax_pair_refinement", "reference"}};
        if (policy != "stock") {
            config["siftmax_geometry_alpha"] = std::stof(policy);
            config["siftmax_document_refinement"] = "batch64";
        }
        for (const std::string mode : {"frozen", "shared", "native"}) {
            if (shared_only && mode != "shared") {
                continue;
            }
            const auto out = output / (std::to_string(bits) + "-" + policy + "-" + mode);
            fs::create_directories(out);
            if (mode == "frozen") {
                set_candidates(frozen);
            } else {
                data->ClearEmbListCandidates();
            }
            Json trials = Json::array();
            std::vector<double> times;
            std::vector<size_t> first, ranked(kQueries * kTop);
            std::vector<std::string> original_ids(ranked.size());
            for (int pass = 0; pass <= repeats; ++pass) {
                openblas_set_num_threads(1);
                auto start = Clock::now();
                if (mode == "shared") {
                    retrieve();
                    set_candidates(labels);
                    openblas_set_num_threads(1);
                }
                auto search_start = Clock::now();
                auto result = index.Search(data, config, nullptr);
                if (!result.has_value()) {
                    throw std::runtime_error(result.what());
                }
                const auto* row_ids = result.value()->GetIds();
                const auto* scores = result.value()->GetDistance();
                for (size_t i = 0; i < ranked.size(); ++i) {
                    ranked[i] = row_ids[i];
                    original_ids[i] = ids.at(ranked[i]);
                }
                auto end = Clock::now();
                size_t hits = 0;
                for (size_t i = 0; i < ranked.size(); ++i) {
                    const size_t q = i / kTop;
                    const auto begin = ranked.begin() + q * kTop;
                    Require(std::isfinite(scores[i]) && (i % kTop == 0 || scores[i] <= scores[i - 1]) &&
                                std::find(begin, ranked.begin() + i, ranked[i]) == ranked.begin() + i,
                            "Invalid top ten");
                    const auto candidates = data->GetEmbListCandidates();
                    if (candidates != nullptr) {
                        const auto& row = candidates->rows[q];
                        Require(std::find(row.begin(), row.end(), ranked[i]) != row.end(), "Outside shortlist");
                    }
                    hits += std::find(truth[q].begin(), truth[q].end(), ranked[i]) != truth[q].end();
                }
                if (pass == 0) {
                    first = ranked;
                } else {
                    Require(ranked == first, "Rankings changed between passes");
                    times.push_back(std::chrono::duration<double>(end - start).count());
                    trials.push_back(
                        {{"exact_hits", hits},
                         {"seconds", std::chrono::duration<double>(end - start).count()},
                         {"external_dense_seconds", std::chrono::duration<double>(search_start - start).count()}});
                }
            }
            Save(out / "rankings.u64", ranked);
            if (mode == "shared") {
                Save(out / "candidates.u64", labels);
            }
            Json report{{"bits", bits}, {"bytes", index_bytes}, {"mode", mode}, {"policy", policy}, {"trials", trials}};
            std::sort(times.begin(), times.end());
            const double median_seconds = (times[times.size() / 2] + times[(times.size() - 1) / 2]) / 2;
            report["median_qps"] = kQueries / median_seconds;
            report["recall_at_10"] = trials.back().at("exact_hits").get<double>() / ranked.size();
            std::ofstream file(out / "results.json");
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << report.dump(2) << '\n';
            std::cout << report.dump() << std::endl;
        }
    }
}
}  // namespace

int
main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << kUsage << '\n';
        return 0;
    }
    Require(argc >= 8 && argc <= 10, std::string(kUsage));
    bool stock_only = false, shared_only = false;
    for (int i = 8; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--stock-only") {
            stock_only = true;
        } else {
            Require(option == "--shared-only", "Unknown benchmark option");
            shared_only = true;
        }
    }
    const int threads = std::stoi(argv[6]), repeats = std::stoi(argv[7]);
    Require(threads > 0 && repeats > 0, "Expected positive threads and repeats");
    Run(argv[1], argv[2], std::stoi(argv[3]), argv[4], argv[5], threads, repeats, stock_only, shared_only);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
