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

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "index/emb_list/siftmax/builder.h"
#include "index/emb_list/siftmax/store_header.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/index/emb_list_strategy.h"

namespace {

constexpr size_t kDimension = 128;
constexpr size_t kCentroidCount = 16'384;
constexpr int kMaxPointsPerCentroid = 256;
constexpr int kRotationSeed = 42;
constexpr std::string_view kStrategy = "siftmax";
static_assert(sizeof(size_t) == sizeof(uint64_t));

using File = std::unique_ptr<FILE, void (*)(FILE*)>;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

File
OpenFile(const fs::path& path, const char* mode) {
    File file(std::fopen(path.c_str(), mode), [](FILE* handle) { std::fclose(handle); });
    if (file == nullptr) {
        throw std::system_error(errno, std::generic_category(), path.string());
    }
    return file;
}

struct stat
FileInfo(FILE* file) {
    struct stat info {};
    if (fstat(fileno(file), &info) != 0) {
        throw std::system_error(errno, std::generic_category(), "fstat");
    }
    if (!S_ISREG(info.st_mode) || info.st_size <= 0) {
        throw std::invalid_argument("Expected a nonempty regular input file");
    }
    return info;
}

template <typename T>
std::vector<T>
ReadArray(FILE* file, size_t bytes) {
    if (bytes % sizeof(T) != 0) {
        throw std::invalid_argument("Input file contains an incomplete element");
    }
    std::vector<T> data(bytes / sizeof(T));
    if (std::fread(data.data(), sizeof(T), data.size(), file) != data.size()) {
        throw std::runtime_error("Could not read input array");
    }
    return data;
}

template <typename Write>
void
PublishFile(const fs::path& path, Write write) {
    auto temporary = path;
    temporary += ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    write(out);
    out.close();
    fs::rename(temporary, path);
}

void
WriteSettings(std::ostream& out, const faiss::ClusteringParameters& params) {
    out << "centroids=" << kCentroidCount << " max_points_per_centroid=" << params.max_points_per_centroid
        << " sample_cap=" << kCentroidCount * params.max_points_per_centroid << " kmeans_iterations=" << params.niter
        << " seed=" << params.seed << " dimension=" << kDimension << " rotation_seed=" << kRotationSeed << '\n';
}

void
WriteFileIdentity(std::ostream& out, const struct stat& info) {
    out << info.st_dev << ' ' << info.st_ino << ' ' << info.st_size << ' ' << info.st_mtim.tv_sec << ' '
        << info.st_mtim.tv_nsec << ' ' << info.st_ctim.tv_sec << ' ' << info.st_ctim.tv_nsec << '\n';
}

std::string
CacheInputIdentity(const faiss::ClusteringParameters& params, const struct stat& tokens, const struct stat& offsets) {
    std::ostringstream current;
    current << "benchmark_siftmax_cache v1 rotation_version=" << knowhere::siftmax::kRotationVersion << '\n';
    WriteSettings(current, params);
    for (const auto& info : {tokens, offsets}) {
        WriteFileIdentity(current, info);
    }

    return current.str();
}

std::vector<float>
LoadOrTrainCentroids(const fs::path& cache, const knowhere::siftmax::CorpusView& corpus,
                     const faiss::ClusteringParameters& params, faiss::IndexFlatL2& index) {
    if (fs::exists(cache)) {
        auto file = OpenFile(cache, "rb");
        constexpr size_t bytes = kCentroidCount * kDimension * sizeof(float);
        if (static_cast<size_t>(FileInfo(file.get()).st_size) != bytes) {
            throw std::runtime_error("Invalid cached centroid matrix size");
        }
        auto centroids = ReadArray<float>(file.get(), bytes);
        if (!std::all_of(centroids.begin(), centroids.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("Invalid cached centroid matrix");
        }
        index.add(kCentroidCount, centroids.data());
        std::cout << "Loaded " << cache << std::endl;
        return centroids;
    }

    const auto start = Clock::now();
    faiss::Clustering trainer(kDimension, kCentroidCount, params);
    trainer.train(corpus.tokens.size() / kDimension, corpus.tokens.data(), index);
    PublishFile(cache, [&](std::ostream& out) {
        out.write(reinterpret_cast<const char*>(trainer.centroids.data()), trainer.centroids.size() * sizeof(float));
    });
    std::cout << "Saved " << cache << " after " << std::chrono::duration<double>(Clock::now() - start).count() << " s"
              << std::endl;
    return std::move(trainer.centroids);
}

void
SaveEncodedStore(const fs::path& path, const knowhere::siftmax::TokenStore& store, bool has_dense_index) {
    // Match the native EmbList metadata format for replay with the existing MiniLM index.
    PublishFile(path, [&](std::ostream& out) {
        const auto append = [&](const auto& rows) {
            out.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(rows[0]));
        };
        append(std::array<uint64_t, 2>{knowhere::kEmbListMetaMagic, kStrategy.size()});
        append(kStrategy);
        const auto header = knowhere::siftmax::MakeStoreHeader(store, has_dense_index);
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));

        faiss::VectorIOWriter transform;
        knowhere::siftmax::WriteRotation(*store.rotation, transform);
        append(transform.data);

        append(store.rotated_centroids);
        append(store.doc_token_offsets);
        append(store.centroid_ids);
        append(store.sign_blocks);
        append(store.refinement_records);
    });
}

template <typename T>
std::vector<T>
ReadReleaseArray(const fs::path& path, size_t count) {
    auto file = OpenFile(path, "rb");
    if (FileInfo(file.get()).st_size != static_cast<off_t>(count * sizeof(T))) {
        throw std::invalid_argument("Unexpected release array size: " + path.string());
    }
    return ReadArray<T>(file.get(), count * sizeof(T));
}

knowhere::siftmax::ClusteringResult
TrainClusters(const knowhere::siftmax::CorpusView& corpus, const fs::path& base,
              const faiss::ClusteringParameters& params) {
    const auto offsets = corpus.doc_token_offsets;
    faiss::IndexFlatL2 index(kDimension);
    knowhere::siftmax::ClusteringResult clusters;
    clusters.centroids = LoadOrTrainCentroids(base, corpus, params, index);

    const auto assign_start = Clock::now();
    clusters.token_centroid_ids.resize(offsets.back());
    std::array<faiss::idx_t, 4096> labels;
    for (size_t first = 0; first < offsets.back(); first += labels.size()) {
        const size_t count = std::min(labels.size(), offsets.back() - first);
        index.assign(count, corpus.tokens.data() + first * kDimension, labels.data());
        std::copy_n(labels.begin(), count, clusters.token_centroid_ids.begin() + first);
    }
    std::cout << "Assigned " << offsets.back() << " tokens in "
              << std::chrono::duration<double>(Clock::now() - assign_start).count() << " s" << std::endl;

    knowhere::siftmax::RefineCentroids(corpus, clusters);
    return clusters;
}

void
BuildCache(const fs::path& token_path, const fs::path& offset_path, const fs::path& directory,
           const faiss::ClusteringParameters& params, size_t bits, const fs::path& released) {
    fs::create_directories(directory);
    auto lock = OpenFile(directory / "benchmark.lock", "a");
    if (flock(fileno(lock.get()), LOCK_EX) != 0) {
        throw std::system_error(errno, std::generic_category(), "Cannot lock the SiftMax cache");
    }

    auto tokens = OpenFile(token_path, "rb");
    auto offset_file = OpenFile(offset_path, "rb");
    const auto tokens_info = FileInfo(tokens.get());
    const auto offsets_info = FileInfo(offset_file.get());

    const auto manifest = directory / "inputs.txt";
    const auto base = directory / "base-centroids.f32";
    const auto encoded = directory / "native-EMB_LIST_META.bin";
    const auto legacy_inputs = CacheInputIdentity(params, tokens_info, offsets_info);
    std::string inputs = legacy_inputs + "rabitq_bits=" + std::to_string(bits) + "\n";
    if (!released.empty()) {
        std::ostringstream identity;
        identity << "released iso_squared codebook, token-only store\n";
        for (const auto* name : {"centers.f32", "assignments.u16", "rotation.f32"}) {
            auto file = OpenFile(released / name, "rb");
            identity << name << ' ';
            WriteFileIdentity(identity, FileInfo(file.get()));
        }
        inputs += identity.str();
    }
    const bool has_manifest = fs::exists(manifest);
    if (has_manifest) {
        std::ifstream saved(manifest, std::ios::binary);
        const std::string recorded{std::istreambuf_iterator<char>(saved), std::istreambuf_iterator<char>()};
        const bool legacy_four_bit = recorded == legacy_inputs && bits == 4 && released.empty();
        if (recorded != inputs && !legacy_four_bit) {
            throw std::runtime_error("Cache inputs or settings changed. Use a fresh cache directory.");
        }
    } else if (fs::exists(base) || fs::exists(encoded)) {
        throw std::runtime_error("Cache files are missing their input manifest. Use a fresh cache directory.");
    }
    if (fs::exists(encoded)) {
        auto cached = OpenFile(encoded, "rb");
        FileInfo(cached.get());
        std::cout << "Reusing " << encoded << '\n';
        return;
    }

    const auto offsets = ReadArray<size_t>(offset_file.get(), offsets_info.st_size);
    const size_t bytes = tokens_info.st_size;
    constexpr size_t row_bytes = kDimension * sizeof(float);
    if (offsets.size() < 2 || bytes % row_bytes != 0 || offsets.back() != bytes / row_bytes ||
        offsets.back() < kCentroidCount) {
        throw std::invalid_argument(
            "Expected complete 128D FP32 token rows, document offsets, and at least 16384 tokens");
    }
    void* mapped = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fileno(tokens.get()), 0);
    if (mapped == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), token_path.string());
    }
    const auto unmap = [bytes](void* address) { munmap(address, bytes); };
    const std::unique_ptr<void, decltype(unmap)> mapping(mapped, unmap);
    const knowhere::siftmax::CorpusView corpus{
        {static_cast<const float*>(mapping.get()), bytes / sizeof(float)}, offsets, kDimension};
    corpus.Validate();
    if (!has_manifest) {
        PublishFile(manifest, [&](std::ostream& out) { out << inputs; });
    }

    auto rotation = std::make_unique<faiss::RandomRotationMatrix>(kDimension, kDimension);
    knowhere::siftmax::ClusteringResult clusters;
    if (released.empty()) {
        clusters = TrainClusters(corpus, base, params);
        rotation->init(kRotationSeed);
    } else {
        // Keep the release's original token assignments after its iso_squared centroid update.
        clusters.centroids = ReadReleaseArray<float>(released / "centers.f32", kCentroidCount * kDimension);
        auto ids = ReadReleaseArray<uint16_t>(released / "assignments.u16", offsets.back());
        clusters.token_centroid_ids.assign(ids.begin(), ids.end());
        const auto matrix = ReadReleaseArray<float>(released / "rotation.f32", kDimension * kDimension);
        rotation->A.resize(matrix.size());
        // NumPy multiplies row vectors on the right. Faiss stores each output coordinate as a row.
        for (size_t i = 0; i < kDimension; ++i) {
            for (size_t j = 0; j < kDimension; ++j) {
                rotation->A[i * kDimension + j] = matrix[j * kDimension + i];
            }
        }
        rotation->is_trained = true;
        rotation->set_is_orthonormal();
    }
    const auto encode_start = Clock::now();
    const auto store = knowhere::siftmax::EncodeTokenStore(corpus, clusters, std::move(rotation), bits);
    std::cout << "Encoded " << store.centroid_ids.size() << " tokens in "
              << std::chrono::duration<double>(Clock::now() - encode_start).count() << " s" << std::endl;
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        std::cout << "Peak build RSS KiB " << usage.ru_maxrss << '\n';
    }

    SaveEncodedStore(encoded, store, released.empty());
    std::cout << "Saved " << encoded << '\n';
}

}  // namespace

int
main(int argc, char** argv) {
    faiss::ClusteringParameters params;
    params.max_points_per_centroid = kMaxPointsPerCentroid;
    params.verbose = true;
    const bool settings = argc >= 2 && std::string_view(argv[1]) == "--settings";
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    const int required = settings ? 2 : 4;
    if (help || argc < required || argc > required + (settings ? 1 : 2)) {
        std::cerr << "Usage: benchmark_siftmax_cache <tokens.f32> <document_offsets.u64> <cache-directory> [bits "
                     "[released-codebook-directory]]\n"
                     "       benchmark_siftmax_cache --settings [bits]\n"
                     "Inputs are unit-normalized 128D FP32 ColBERT token rows and uint64 document offsets.\n"
                     "Total RaBitQ bits per coordinate: 2 through 9, default 4. Use a separate cache per width.\n";
        return help ? 0 : 2;
    }

    try {
        size_t bits = knowhere::siftmax::kDefaultRaBitQBits;
        if (argc > required) {
            const std::string_view arg(argv[required]);
            const auto end = arg.data() + arg.size();
            const auto parsed = std::from_chars(arg.data(), end, bits);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                throw std::invalid_argument("Expected an integer RaBitQ bit width");
            }
            knowhere::siftmax::ValidateRaBitQBits(bits);
        }
        if (argc == 6) {
            knowhere::KnowhereConfig::SetSimdType(knowhere::KnowhereConfig::SimdType::AUTO);
            std::cout << "Using released centroids, token assignments and rotation\n";
        } else {
            WriteSettings(std::cout, params);
        }
        std::cout << "rabitq_bits=" << bits << '\n';
        if (!settings) {
            BuildCache(argv[1], argv[2], argv[3], params, bits, argc == 6 ? argv[5] : fs::path{});
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "SiftMax cache: " << error.what() << '\n';
        return 1;
    }
}
