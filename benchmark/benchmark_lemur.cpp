// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "knowhere/comp/knowhere_config.h"
#include "knowhere/config.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"

namespace {

using Clock = std::chrono::steady_clock;
using knowhere::Json;
using std::filesystem::path;

constexpr int kThreads = 8;
constexpr int kTopK = 10;
constexpr int kDimension = 128;
// LoTTE Science training sizes that fit the default 4 GiB training-buffer budget.
constexpr int kDefaultTrainingSamples = 50000;
constexpr int kDefaultTrainingDocuments = 8192;
constexpr int kDefaultFitSamples = 16384;
constexpr std::array kCandidateCounts{200, 500, 1000, 1500, 2000, 3000, 4000};

struct BenchmarkOptions {
    // Number of corpus tokens sampled for encoder training.
    int training_samples = kDefaultTrainingSamples;

    // Candidate budgets to evaluate on the same trained index.
    std::vector<int> candidate_counts{kCandidateCounts.begin(), kCandidateCounts.end()};

    // Number of document targets for encoder training. "all" selects the entire corpus.
    std::optional<int> training_documents = kDefaultTrainingDocuments;

    // Size of the token sample for fitting document weights. "reuse" uses the encoder tokens.
    std::optional<int> fit_samples = kDefaultFitSamples;

    // Upper limit in GiB for the estimated training buffers. Omission uses Knowhere's default.
    std::optional<float> training_limit_gb;

    // Build with the maximum index version and measure BinarySet serialization.
    bool measure_save = false;
};

void
Require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

int
ParseCount(std::string_view value, std::string_view name, int minimum) {
    int count = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, count);
    Require(parsed.ec == std::errc{} && parsed.ptr == end && count >= minimum,
            std::string(name) + " must be an integer >= " + std::to_string(minimum));
    return count;
}

BenchmarkOptions
ParseOptions(int argc, char** argv) {
    BenchmarkOptions options;
    int pos = 3;
    const auto has_positional = [&] { return pos < argc && !std::string_view(argv[pos]).starts_with("--"); };

    if (has_positional()) {
        options.training_samples = ParseCount(argv[pos++], "training-samples", 1000);
    }
    if (has_positional()) {
        options.candidate_counts = {ParseCount(argv[pos++], "candidate-count", kTopK)};
    }
    if (has_positional()) {
        const std::string_view value = argv[pos++];
        if (value == "all") {
            options.training_documents.reset();
        } else {
            options.training_documents = ParseCount(value, "training-documents", 1);
        }
    }
    if (has_positional()) {
        const std::string_view value = argv[pos++];
        if (value == "reuse") {
            options.fit_samples.reset();
        } else {
            options.fit_samples = ParseCount(value, "fit-samples", 1);
        }
    }

    while (pos < argc) {
        const std::string_view flag = argv[pos++];
        if (flag == "--measure-save") {
            options.measure_save = true;
        } else if (flag == "--training-memory-limit-gb") {
            Require(pos < argc, "Expected a value after --training-memory-limit-gb");
            const std::string value = argv[pos++];
            size_t parsed = 0;
            const auto limit = std::stof(value, &parsed);
            Require(parsed == value.size() && std::isfinite(limit) && limit > 0.0f,
                    "--training-memory-limit-gb must be a positive finite number");
            options.training_limit_gb = limit;
        } else {
            throw std::runtime_error("Unknown benchmark option: " + std::string(flag));
        }
    }

    return options;
}

double
SecondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double
PeakRssGiB() {
    rusage usage{};
    Require(getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
#ifdef __APPLE__
    return static_cast<double>(usage.ru_maxrss) / (1ULL << 30);
#else
    return static_cast<double>(usage.ru_maxrss) / (1ULL << 20);
#endif
}

class MappedVectors {
 public:
    MappedVectors(const path& file, size_t rows) {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
        Require(rows > 0 && rows <= std::numeric_limits<size_t>::max() / (kDimension * sizeof(float)),
                "Invalid tensor row count");
        size_ = rows * kDimension * sizeof(float);
        Require(std::filesystem::file_size(file) == size_, "Tensor size differs from the offsets: " + file.string());

        const int fd = open(file.c_str(), O_RDONLY);
        Require(fd >= 0, "Cannot open " + file.string());
        void* data = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        Require(data != MAP_FAILED, "Cannot mmap " + file.string());
        data_ = static_cast<const float*>(data);
    }

    ~MappedVectors() {
        munmap(const_cast<float*>(data_), size_);
    }

    MappedVectors(const MappedVectors&) = delete;
    MappedVectors&
    operator=(const MappedVectors&) = delete;

    const float*
    Data() const {
        return data_;
    }

 private:
    // Address of the first FP32 coordinate in the mapped file.
    const float* data_ = nullptr;

    // Length of the mapping in bytes, used to release it on destruction.
    size_t size_ = 0;
};

struct InputMetadata {
    explicit InputMetadata(const path& directory) {
        std::ifstream file(directory / "metadata.json");
        Require(file.good(), "Cannot open metadata.json");
        Json metadata;
        file >> metadata;

        Require(metadata.at("dimension") == kDimension, "Expected 128-dimensional ColBERT vectors");
        doc_ids = metadata.at("doc_ids").get<std::vector<std::string>>();
        query_ids = metadata.at("query_ids").get<std::vector<std::string>>();
        doc_offsets = metadata.at("doc_offsets").get<std::vector<size_t>>();
        query_offsets = metadata.at("query_offsets").get<std::vector<size_t>>();
        exact_top10 = metadata.at("exact_top10").get<std::vector<std::vector<int64_t>>>();

        ValidateOffsets(doc_offsets, doc_ids.size(), 256);
        ValidateOffsets(query_offsets, query_ids.size(), 32);
        Require(std::unordered_set(doc_ids.begin(), doc_ids.end()).size() == doc_ids.size() &&
                    std::unordered_set(query_ids.begin(), query_ids.end()).size() == query_ids.size(),
                "Duplicate input IDs");
        Require(doc_ids.size() >= kTopK && exact_top10.size() == query_ids.size(), "Invalid reference shape");
        for (const auto& row : exact_top10) {
            Require(row.size() == kTopK && std::unordered_set(row.begin(), row.end()).size() == kTopK,
                    "Invalid exact MaxSim top-10 row");
            for (int64_t id : row) {
                Require(id >= 0 && static_cast<size_t>(id) < doc_ids.size(), "Invalid exact MaxSim top-10 row");
            }
        }
    }

    // External document IDs in the order used by the index.
    std::vector<std::string> doc_ids;

    // External query IDs in the order of the batched search results.
    std::vector<std::string> query_ids;

    // Document boundaries in documents.f32, measured in token rows.
    std::vector<size_t> doc_offsets;

    // Query boundaries in queries.f32, measured in token rows.
    std::vector<size_t> query_offsets;

    // Exact MaxSim top ten for each query, expressed as positions in doc_ids.
    std::vector<std::vector<int64_t>> exact_top10;

 private:
    static void
    ValidateOffsets(const std::vector<size_t>& offsets, size_t groups, size_t max_group_size) {
        Require(groups > 0 && offsets.size() == groups + 1 && offsets.front() == 0, "Invalid embedding list offsets");
        for (size_t i = 0; i < groups; ++i) {
            Require(offsets[i + 1] > offsets[i] && offsets[i + 1] - offsets[i] <= max_group_size,
                    "Invalid embedding list length");
        }
        Require(offsets.back() <= std::numeric_limits<int32_t>::max(), "Too many embedding rows for LEMUR");
    }
};

knowhere::DataSetPtr
MakeDataSet(const float* data, const size_t* offsets, size_t groups) {
    auto ds = knowhere::GenDataSet(offsets[groups], kDimension, data);
    ds->Set(knowhere::meta::EMB_LIST_OFFSET, std::move(offsets));
    ds->Set(knowhere::meta::EMB_LIST_COUNT, static_cast<int64_t>(groups));
    return ds;
}

void
WriteJson(const path& file, const Json& data) {
    std::ofstream stream(file);
    stream << data.dump(2) << '\n';
    Require(stream.good(), "Cannot write " + file.string());
}

double
EvaluateRankings(const knowhere::DataSetPtr& result, const InputMetadata& input, Json& query_rankings) {
    const auto query_count = input.query_ids.size();
    Require(result->GetRows() == static_cast<int64_t>(query_count) && result->GetDim() == kTopK,
            "Invalid batched result shape");
    const auto* ids = result->GetIds();
    const auto* scores = result->GetDistance();

    size_t hits = 0;
    for (size_t q = 0; q < query_count; ++q) {
        const auto row = q * kTopK;
        const auto& truth = input.exact_top10[q];
        std::unordered_set<int64_t> seen;
        std::vector<std::string> ranked_doc_ids;

        for (int rank = 0; rank < kTopK; ++rank) {
            const auto id = ids[row + rank];
            Require(id >= 0 && static_cast<size_t>(id) < input.doc_ids.size() && seen.insert(id).second &&
                        std::isfinite(scores[row + rank]),
                    "Invalid or duplicate LEMUR result for query " + input.query_ids[q]);
            if (std::find(truth.begin(), truth.end(), id) != truth.end()) {
                ++hits;
            }
            ranked_doc_ids.push_back(input.doc_ids[id]);
        }
        query_rankings[input.query_ids[q]] = std::move(ranked_doc_ids);
    }

    return static_cast<double>(hits) / (query_count * kTopK);
}

void
Run(const path& input_path, const path& output_path, const BenchmarkOptions& options) {
    const InputMetadata input(input_path);
    const MappedVectors queries(input_path / "queries.f32", input.query_offsets.back());

    knowhere::KnowhereConfig::SetBuildThreadPoolSize(kThreads);
    knowhere::KnowhereConfig::SetSearchThreadPoolSize(kThreads);
    const auto version =
        (options.measure_save ? knowhere::Version::GetMaximumVersion() : knowhere::Version::GetCurrentVersion())
            .VersionNumber();
    auto created =
        knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFFLAT, version);
    Require(created.has_value(), created.what());
    auto index = std::move(created.value());

    // A single IVF list with one probe scans every learned document vector.
    Json build_config = {{knowhere::meta::METRIC_TYPE, knowhere::metric::MAX_SIM_IP},
                         {"emb_list_strategy", "lemur"},
                         {"lemur_hidden_dim", 2048},
                         {"lemur_num_layers", 1},
                         {"lemur_num_train_samples", options.training_samples},
                         {"lemur_num_epochs", 10},
                         {"lemur_batch_size", 512},
                         {"lemur_learning_rate", 0.003},
                         {"lemur_seed", 42},
                         {"nlist", 1}};
    if (options.training_documents.has_value()) {
        build_config["lemur_num_train_documents"] = *options.training_documents;
    }
    if (options.fit_samples.has_value()) {
        build_config["lemur_num_fit_samples"] = *options.fit_samples;
    }
    if (options.training_limit_gb.has_value()) {
        build_config["lemur_training_memory_limit_gb"] = *options.training_limit_gb;
    }

    std::cout << "Building on " << input.doc_ids.size() << " documents and " << input.doc_offsets.back()
              << " tokens using " << build_config.dump() << std::endl;
    double build_seconds;
    double build_peak_rss;
    {
        const MappedVectors docs(input_path / "documents.f32", input.doc_offsets.back());
        const auto dataset = MakeDataSet(docs.Data(), input.doc_offsets.data(), input.doc_ids.size());

        const auto start = Clock::now();
        const auto status = index.Build(dataset, build_config);
        build_seconds = SecondsSince(start);
        build_peak_rss = PeakRssGiB();
        Require(status == knowhere::Status::success, "LEMUR build failed: " + knowhere::Status2String(status));
    }
    std::cout << "Build completed in " << build_seconds << " s. Peak RSS " << build_peak_rss << " GiB." << std::endl;

    const Json search_config = {{knowhere::meta::METRIC_TYPE, knowhere::metric::MAX_SIM_IP},
                                {knowhere::meta::TOPK, kTopK},
                                {"nprobe", 1},
                                {"emb_list_rerank", true}};

    std::filesystem::create_directories(output_path);
    std::ofstream summary(output_path / "knowhere_lemur_summary.csv");
    Require(summary.good(), "Cannot open summary CSV");
    summary << "method,n_candidate,top_k,queries,build_s,build_peak_rss_gib,recall_maxsim@k,avg_query_time_ms,QPS\n";
    summary << std::setprecision(12);

    Json rankings = Json::object();
    Json batch_search_seconds = Json::object();
    const auto query_count = input.query_ids.size();
    const auto query_batch = MakeDataSet(queries.Data(), input.query_offsets.data(), query_count);

    for (const auto candidates : options.candidate_counts) {
        auto config = search_config;
        config["retrieval_ann_ratio"] = static_cast<float>(candidates) / kTopK;

        const auto start = Clock::now();
        const auto result = index.Search(query_batch, config, nullptr);
        const auto search_seconds = SecondsSince(start);

        Require(result.has_value(), result.what());
        Json query_rankings = Json::object();
        const auto recall = EvaluateRankings(result.value(), input, query_rankings);
        const auto qps = query_count / search_seconds;
        summary << "Knowhere LEMUR," << candidates << ',' << kTopK << ',' << query_count << ',' << build_seconds << ','
                << build_peak_rss << ',' << recall << ',' << 1000.0 * search_seconds / query_count << ',' << qps
                << std::endl;
        const auto candidate_key = std::to_string(candidates);
        rankings[candidate_key] = std::move(query_rankings);
        batch_search_seconds[candidate_key] = search_seconds;
        std::cout << candidates << " candidates: MaxSim recall@" << kTopK << '=' << recall << ", " << qps << " QPS"
                  << std::endl;
    }

    Require(summary.good(), "Cannot write summary CSV");
    WriteJson(output_path / "knowhere_lemur_rankings.json", rankings);

    const auto training_limit_gb =
        options.training_limit_gb.value_or(knowhere::BaseConfig{}.lemur_training_memory_limit_gb.value());
    Json metadata = {{"backend", knowhere::IndexEnum::INDEX_FAISS_IVFFLAT},
                     {"index_version", version},
                     {"training_memory_limit_gb", training_limit_gb},
                     {"build_config", build_config},
                     {"search_config", search_config},
                     {"candidate_counts", options.candidate_counts},
                     {"input_path", input_path.string()},
                     {"documents", input.doc_ids.size()},
                     {"document_tokens", input.doc_offsets.back()},
                     {"queries", query_count},
                     {"query_batch_size", query_count},
                     {"batch_search_seconds", std::move(batch_search_seconds)},
                     {"cpu_threads", kThreads},
                     {"build_s", build_seconds},
                     {"build_peak_rss_gib", build_peak_rss},
                     {"latency_boundary", "One batched Index::Search per candidate count, including query features"},
                     {"avg_query_time_ms_semantics", "Batch wall time divided by query count"}};

    if (options.measure_save) {
        metadata["pre_save_peak_rss_gib"] = PeakRssGiB();
        knowhere::BinarySet serialized;

        const auto start = Clock::now();
        const auto status = index.Serialize(serialized);
        Require(status == knowhere::Status::success, "LEMUR save failed: " + knowhere::Status2String(status));
        metadata["binaryset_save_s"] = SecondsSince(start);
        metadata["post_save_peak_rss_gib"] = PeakRssGiB();
        metadata["binaryset_bytes"] = serialized.Size();
        std::cout << "Post-save peak RSS " << metadata["post_save_peak_rss_gib"] << " GiB." << std::endl;
    }

    WriteJson(output_path / "knowhere_lemur_metadata.json", metadata);
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: benchmark_lemur <prepared-input-directory> <output-directory> "
                     "[training-samples [candidate-count [training-documents|all [fit-samples|reuse]]]] "
                     "[--training-memory-limit-gb GIB] [--measure-save]\n"
                  << "LoTTE Science defaults: " << kDefaultTrainingSamples << " encoder tokens, "
                  << kDefaultTrainingDocuments << " document targets, " << kDefaultFitSamples << " fit tokens.\n";
        return 2;
    }
    try {
        Run(argv[1], argv[2], ParseOptions(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
