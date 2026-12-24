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

#include <faiss/IndexFlat.h>
#include <folly/ScopeGuard.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <limits>
#include <thread>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/emb_list/emb_list_strategy_siftmax.h"
#include "index/emb_list/siftmax/builder.h"
#include "index/emb_list/siftmax/reranker.h"
#include "index/emb_list/siftmax/store_header.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/context.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/thread_pool.h"
#include "knowhere/version.h"
#include "test_countdown_latch.h"

namespace knowhere {
namespace {

template <typename T = fp32>
auto
NewIndex() {
    return IndexFactory::Instance().Create<T>(meta::EMB_LIST_STRATEGY_SIFTMAX, kEmbListMetaV2MinVersion);
}

DataSetPtr
Lists(const void* vectors, size_t dim, std::span<const size_t> offsets) {
    auto data = GenDataSet(offsets.back(), dim, vectors);
    data->Set<const size_t*>(meta::EMB_LIST_OFFSET, offsets.data());
    data->Set(meta::EMB_LIST_COUNT, static_cast<int64_t>(offsets.size() - 1));
    return data;
}

const Json config{{"emb_list_strategy", "siftmax"},
                  {meta::METRIC_TYPE, metric::MAX_SIM_IP},
                  {"siftmax_centroid_count", 1},
                  {meta::TOPK, 2}};

TEST_CASE("SiftMax rejects versions with TokenANN-only metadata", "[emb_list][siftmax][public]") {
    for (const int32_t version : {8, kEmbListMetaV2MinVersion - 1}) {
        const auto index = IndexFactory::Instance().Create<fp32>(meta::EMB_LIST_STRATEGY_SIFTMAX, version);
        REQUIRE_FALSE(index.has_value());
        REQUIRE(index.error() == Status::invalid_args);
    }
}

TEST_CASE("SiftMax public reranking matches the core before and after reload", "[emb_list][siftmax][public]") {
    // Compact document 1 is empty. Document 0 and 3 tie for the single-token x query.
    const std::array<float, 12> corpus{1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 1};
    const std::array<size_t, 5> offsets{0, 2, 2, 4, 6};
    const std::array<int32_t, 4> public_ids{1, 3, 4, 6};
    const uint8_t valid = 0b01011010;
    const LoadOptions load{.validity = ValidityView{&valid, 1, 7}};
    auto data = Lists(corpus.data(), 2, offsets);
    data->SetIdMapData(IdMapData::FromIds(public_ids.data(), public_ids.size(), 7));

    // The MiniLM dimension and rankings are independent of ColBERT token rows.
    // Empty document 1 wins the dense x query. At budget one the shortlist must still select document 0.
    const std::array<float, 12> dense_docs{3, 0, 0, 4, 0, 1, 0, 3, 0, 2, 0, 0};
    data->SetEmbListDenseVectors(dense_docs.data(), 4, 3);

    const std::array<float, 6> queries{1, 0, -1, 0, 0, -1};
    const std::array<size_t, 4> query_offsets{0, 1, 3, 3};
    auto query = Lists(queries.data(), 2, query_offsets);
    const std::array<float, 9> dense_queries{1, 0, 0, 0, 1, 0, 0, 0, 1};
    query->SetEmbListDenseVectors(dense_queries.data(), 3, 3);

    const EmbListCandidates candidates{.rows = {{3, 0, 3, 1, 2}, {2}, {}}};
    query->SetEmbListCandidates(candidates);

    auto rot = std::make_unique<faiss::RandomRotationMatrix>(2, 2);
    rot->init(42);
    auto core = siftmax::BuildTokenStore({corpus, offsets, 2}, 1, std::move(rot));

    auto built = NewIndex();
    REQUIRE(built.has_value());
    REQUIRE(built.value().Build(data, config) == Status::success);

    auto verify = [&](auto& index) {
        REQUIRE(index.Count() == 4);
        REQUIRE(index.Dim() == 2);
        REQUIRE(index.Size() > 0);
        REQUIRE_FALSE(index.HasRawData(metric::MAX_SIM_IP));

        for (uint8_t mask : {0, 1 << 6, 0x7f}) {
            const BitsetView filter = mask != 0 ? BitsetView(&mask, 7) : BitsetView{};
            auto found = index.Search(query, config, filter);
            INFO(found.what());
            REQUIRE(found.has_value());
            REQUIRE(found.value()->GetRows() == 3);
            REQUIRE(found.value()->GetDim() == 2);

            for (size_t q = 0; q < candidates.rows.size(); ++q) {
                std::vector<siftmax::RankedDocument> expected;
                std::vector<size_t> visible;
                for (size_t id : candidates.rows[q]) {
                    if ((mask & (1 << public_ids[id])) == 0) {
                        visible.push_back(id);
                    }
                }

                if (query_offsets[q + 1] > query_offsets[q]) {
                    siftmax::PreparedQuery prepared;
                    siftmax::PrepareProgressiveQuery(
                        std::span(queries).subspan(2 * query_offsets[q], 2 * (query_offsets[q + 1] - query_offsets[q])),
                        core, prepared);
                    siftmax::RerankProgressive(core, prepared, visible, 2, expected);
                }

                for (size_t i = 0; i < 2; ++i) {
                    REQUIRE(found.value()->GetIds()[q * 2 + i] ==
                            (i < expected.size() ? public_ids[expected[i].doc_id] : -1));
                    REQUIRE(found.value()->GetDistance()[q * 2 + i] ==
                            (i < expected.size() ? expected[i].maxsim : std::numeric_limits<float>::lowest()));
                }
            }
        }

        query->ClearEmbListCandidates();
        auto native_config = config;
        native_config["siftmax_candidate_count"] = 1;
        auto native = index.Search(query, native_config, nullptr);
        REQUIRE(native.has_value());
        REQUIRE(native.value()->GetIds()[0] == public_ids[0]);
        REQUIRE(native.value()->GetIds()[1] == -1);
        REQUIRE(native.value()->GetIds()[2] == public_ids[2]);
        REQUIRE(native.value()->GetIds()[4] == -1);

        // Mask the best nonempty hit as well. Compact document 3 must now win the only slot.
        uint8_t mask = 1 << public_ids[0];
        auto filtered = index.Search(query, native_config, BitsetView(&mask, 7));
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetIds()[0] == public_ids[3]);

        // Only the empty document is visible to the dense search.
        const uint8_t only_empty = (1 << public_ids[0]) | (1 << public_ids[2]) | (1 << public_ids[3]);
        auto none = index.Search(query, native_config, BitsetView(&only_empty, 7));
        REQUIRE(none.has_value());
        REQUIRE(none.value()->GetIds()[0] == -1);

        // An explicit empty document or empty candidate row must produce no hits for a nonempty query.
        query->SetEmbListCandidates({.rows = {{1}, {}, {}}});
        auto explicit_empty = index.Search(query, native_config, nullptr);
        REQUIRE(explicit_empty.has_value());
        REQUIRE(explicit_empty.value()->GetIds()[0] == -1);
        REQUIRE(explicit_empty.value()->GetIds()[2] == -1);

        query->SetEmbListCandidates({.rows = {{3}, {2}, {}}});
        auto replay = index.Search(query, native_config, BitsetView(&mask, 7));
        REQUIRE(replay.has_value());
        for (int i = 0; i < 6; ++i) {
            REQUIRE(replay.value()->GetIds()[i] == filtered.value()->GetIds()[i]);
            REQUIRE(replay.value()->GetDistance()[i] == filtered.value()->GetDistance()[i]);
        }
        query->SetEmbListCandidates(candidates);
    };

    verify(built.value());

    BinarySet binary;
    REQUIRE(built.value().Serialize(binary) == Status::success);
    auto meta = binary.GetByName(meta::EMB_LIST_META);
    REQUIRE(meta != nullptr);
    auto flat = binary.GetByName(meta::EMB_LIST_STRATEGY_SIFTMAX);
    REQUIRE(flat != nullptr);
    REQUIRE(binary.Size() == meta->size + flat->size);

    SECTION("BinarySet") {
        auto restored = NewIndex();
        // As with other EmbList indexes, the stored header selects the strategy on reload.
        auto options = config;
        options["emb_list_strategy"] = "tokenann";
        REQUIRE(restored.value().Deserialize(binary, options, load) == Status::success);
        verify(restored.value());
    }
    SECTION("Version zero also round-trips a square Hadamard transform") {
        // Encode the same corpus with a compact rotation.
        core = siftmax::BuildTokenStore({corpus, offsets, 2}, 1, std::make_unique<faiss::HadamardRotation>(2, 42));

        const size_t header_bytes =
            sizeof(int64_t) + sizeof(size_t) + built.value().Type().size() + sizeof(siftmax::StoreHeader);
        faiss::VectorIOWriter writer;
        writer(meta->data.get(), 1, header_bytes);

        // Write the version-0 format independently of the production serializer.
        constexpr uint32_t version = 0;
        writer(&version, sizeof(version), 1);
        faiss::write_VectorTransform(core.rotation.get(), &writer);

        auto append = [&](const auto& array) { writer(array.data(), sizeof(array[0]), array.size()); };
        append(core.rotated_centroids);
        append(core.doc_token_offsets);
        append(core.centroid_ids);
        append(core.sign_blocks);
        append(core.refinement_records);

        auto bytes = std::shared_ptr<uint8_t[]>(new uint8_t[writer.data.size()]);
        std::memcpy(bytes.get(), writer.data.data(), writer.data.size());
        BinarySet encoded = binary;
        encoded.Append(meta::EMB_LIST_META, bytes, writer.data.size());

        auto restored = NewIndex();
        REQUIRE(restored.value().Deserialize(encoded, config, load) == Status::success);
        verify(restored.value());

        BinarySet saved;
        REQUIRE(restored.value().Serialize(saved) == Status::success);

        const auto blob = saved.GetByName(meta::EMB_LIST_META);
        REQUIRE(blob != nullptr);
        REQUIRE(blob->size == static_cast<int64_t>(writer.data.size()));
        REQUIRE(std::memcmp(blob->data.get(), bytes.get(), writer.data.size()) == 0);
    }
    SECTION("File") {
        char path[] = "/tmp/knowhere-siftmax-XXXXXX";
        int fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
        auto cleanup = folly::makeGuard([&] { unlink(path); });
        std::ofstream file(path, std::ios::binary);
        REQUIRE(file.write(reinterpret_cast<const char*>(meta->data.get()), meta->size).good());
        file.close();

        std::string dense_path = std::string(path) + ".flat";
        auto remove_dense = folly::makeGuard([&] { unlink(dense_path.c_str()); });
        std::ofstream dense_file(dense_path, std::ios::binary);
        REQUIRE(dense_file.write(reinterpret_cast<const char*>(flat->data.get()), flat->size).good());
        dense_file.close();

        auto options = config;
        options["emb_list_meta_file_path"] = path;
        auto restored = NewIndex();
        REQUIRE(restored.value().DeserializeFromFile(dense_path, options, load) == Status::success);
        verify(restored.value());
    }
    SECTION("Reject a foreign strategy or malformed dense data without replacing the live index") {
        char path[] = "/tmp/knowhere-siftmax-reload-XXXXXX";
        const int fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
        const std::string dense_path = std::string(path) + ".flat";
        auto cleanup = folly::makeGuard([&] {
            unlink(path);
            unlink(dense_path.c_str());
        });

        BinarySet damaged = binary;
        SECTION("Valid TokenANN offsets") {
            // Legacy TokenANN metadata consists of the offset count followed by the offsets.
            const auto lists = std::make_shared<EmbListOffset>(std::vector<size_t>{0, 2, 2, 4, 6});
            const size_t size = EmbListOffsetByteSize(lists);
            auto bytes = std::shared_ptr<uint8_t[]>(new uint8_t[size]{});
            SerializeEmbListOffsetToBytes(lists, bytes.get());
            damaged.Append(meta::EMB_LIST_META, bytes, size);
        }
        SECTION("Valid SiftMax payload with the wrong strategy name") {
            auto bytes = std::shared_ptr<uint8_t[]>(CopyBinary(meta));
            // Change only the outer tag so the inner payload would otherwise load successfully.
            std::memcpy(bytes.get() + sizeof(int64_t) + sizeof(size_t), "foreign", 7);
            damaged.Append(meta::EMB_LIST_META, bytes, meta->size);
        }
        SECTION("Trailing dense byte") {
            auto bytes = std::shared_ptr<uint8_t[]>(new uint8_t[flat->size + 1]{});
            std::memcpy(bytes.get(), flat->data.get(), flat->size);
            damaged.Append(built.value().Type(), bytes, flat->size + 1);
        }
        SECTION("Truncated Flat codes") {
            damaged.Append(built.value().Type(), flat->data, flat->size - 1);
        }
        SECTION("Nonfinite MiniLM vector") {
            auto bytes = std::shared_ptr<uint8_t[]>(CopyBinary(flat));
            const float nan = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(bytes.get() + flat->size - sizeof(nan), &nan, sizeof(nan));
            damaged.Append(built.value().Type(), bytes, flat->size);
        }

        const auto write = [](const std::string& filename, const BinaryPtr& blob) {
            std::ofstream file(filename, std::ios::binary);
            REQUIRE(file.write(reinterpret_cast<const char*>(blob->data.get()), blob->size).good());
        };
        write(path, damaged.GetByName(meta::EMB_LIST_META));
        write(dense_path, damaged.GetByName(built.value().Type()));
        auto file_config = config;
        file_config["emb_list_meta_file_path"] = path;

        const uint8_t replacement_validity = 0x0f;
        const LoadOptions replacement{.validity = ValidityView{&replacement_validity, 1, 7}};
        REQUIRE(built.value().Deserialize(damaged, config, replacement) == Status::invalid_binary_set);
        REQUIRE(built.value().ExportValidity().value()->packed_bits.at(0) == valid);
        verify(built.value());
        REQUIRE(built.value().DeserializeFromFile(dense_path, file_config, replacement) == Status::invalid_binary_set);
        REQUIRE(built.value().ExportValidity().value()->packed_bits.at(0) == valid);
        verify(built.value());
    }
    SECTION("Missing and empty files have distinct load errors") {
        char path[] = "/tmp/knowhere-siftmax-empty-XXXXXX";
        const int fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
        auto cleanup = folly::makeGuard([&] { unlink(path); });
        const std::string missing = std::string(path) + ".missing";

        REQUIRE(built.value().DeserializeFromFile(missing, config) == Status::disk_file_error);
        REQUIRE(built.value().DeserializeFromFile(path, config) == Status::invalid_binary_set);
        std::ofstream file(path, std::ios::binary);
        REQUIRE(file.write(reinterpret_cast<const char*>(meta->data.get()), meta->size).good());
        file.close();
        auto paired = config;
        paired["emb_list_meta_file_path"] = path;
        REQUIRE(built.value().DeserializeFromFile(missing, paired) == Status::disk_file_error);
    }
    SECTION("Reject damaged payloads") {
        // Both blobs are valid on their own, but describe different document sets.
        const std::array<size_t, 2> one_doc_offsets{0, 2};
        auto one_doc = Lists(corpus.data(), 2, one_doc_offsets);
        one_doc->SetEmbListDenseVectors(dense_docs.data(), 1, 3);
        auto one_index = NewIndex();
        REQUIRE(one_index.value().Build(one_doc, config) == Status::success);

        BinarySet mixed;
        REQUIRE(one_index.value().Serialize(mixed) == Status::success);
        mixed.Append(meta::EMB_LIST_META, meta);

        auto target = NewIndex();
        REQUIRE(target.value().Deserialize(mixed, config) == Status::invalid_binary_set);
        REQUIRE(target.value().Deserialize(binary, config, load) == Status::success);

        BinarySet missing_flat;
        missing_flat.Append(meta::EMB_LIST_META, meta);
        REQUIRE(NewIndex().value().Deserialize(missing_flat, config) != Status::success);

        auto ordinary = config;
        ordinary[meta::METRIC_TYPE] = metric::IP;
        REQUIRE(NewIndex().value().Deserialize(binary, ordinary) != Status::success);

        const size_t header = sizeof(int64_t) + sizeof(size_t) + std::string("siftmax").size();
        auto reject = [&](size_t position, auto value) {
            BinarySet damaged = binary;
            std::shared_ptr<uint8_t[]> copy(CopyBinary(meta));
            std::memcpy(copy.get() + position, &value, sizeof(value));
            damaged.Append(meta::EMB_LIST_META, copy, meta->size);
            REQUIRE(NewIndex().value().Deserialize(damaged, config) != Status::success);
        };

        reject(sizeof(int64_t), UINT64_MAX);  // Outer strategy name length.
        reject(header + offsetof(siftmax::StoreHeader, has_dense_index), 2);
        reject(header + offsetof(siftmax::StoreHeader, bits), UINT64_MAX);
        reject(header + offsetof(siftmax::StoreHeader, bits), uint64_t{1});
        reject(header + offsetof(siftmax::StoreHeader, bits), uint64_t{9});  // Longer than stored records.
        reject(header, 2);                                                   // Strategy version.
        reject(header + 4 * sizeof(uint64_t), UINT64_MAX);                   // Document count.

        const size_t rotation = header + sizeof(siftmax::StoreHeader);
        reject(rotation, uint32_t{1});                    // Unsupported rotation encoding.
        reject(rotation, faiss::fourcc("rrot"));          // Legacy payload without a version prefix.
        reject(rotation + sizeof(uint32_t), UINT32_MAX);  // Invalid Faiss transform.

        BinarySet truncated = binary;
        truncated.Append(meta::EMB_LIST_META, meta->data, rotation + sizeof(uint32_t) - 1);
        REQUIRE(NewIndex().value().Deserialize(truncated, config) == Status::invalid_binary_set);

        // Locate the trailing arrays from the end; Faiss owns the rotation format.
        size_t arrays = meta->size - core.refinement_records.size() - core.sign_blocks.size() -
                        core.centroid_ids.size() * sizeof(uint32_t) - offsets.size() * sizeof(size_t);
        reject(arrays, 1);                                             // First document offset.
        reject(arrays + offsets.size() * sizeof(size_t), UINT64_MAX);  // Centroid IDs.

        BinarySet short_blob = binary;
        short_blob.Append(meta::EMB_LIST_META, meta->data, meta->size - 1);
        REQUIRE(NewIndex().value().Deserialize(short_blob, config) != Status::success);
    }
    SECTION("Candidate and metric validation") {
        query->SetEmbListCandidates({.rows = {{0}}});
        REQUIRE_FALSE(built.value().Search(query, config, nullptr).has_value());
        query->SetEmbListCandidates({.rows = {{4}, {}, {}}});
        REQUIRE_FALSE(built.value().Search(query, config, nullptr).has_value());

        query->ClearEmbListCandidates();
        auto found = built.value().Search(query, config, nullptr);
        REQUIRE(found.has_value());
        REQUIRE(found.value()->GetIds()[0] == public_ids[0]);
        query->SetEmbListDenseVectors(dense_queries.data(), 3, 2);
        REQUIRE_FALSE(built.value().Search(query, config, nullptr).has_value());

        auto mismatched = Lists(corpus.data(), 2, offsets);
        mismatched->SetEmbListDenseVectors(dense_docs.data(), 3, 3);
        REQUIRE(NewIndex().value().Build(mismatched, config) == Status::invalid_args);

        for (const int bits : {-1, 0, 1, 10}) {
            auto invalid = config;
            invalid["siftmax_rabitq_bits"] = bits;
            REQUIRE(NewIndex().value().Build(data, invalid) != Status::success);
        }

        auto wrong = config;
        wrong["emb_list_strategy"] = "tokenann";
        REQUIRE(NewIndex().value().Build(data, wrong) == Status::invalid_args);

        wrong = config;
        wrong[meta::METRIC_TYPE] = metric::MAX_SIM_L2;
        REQUIRE_FALSE(built.value().Search(query, wrong, nullptr).has_value());
        REQUIRE(NewIndex().value().Build(data, wrong) != Status::success);
    }
}

TEST_CASE("SiftMax search relaxes the propagated bound per call", "[emb_list][siftmax][public]") {
    const std::array docs{0.4f, std::sqrt(0.84f), 0.5f, std::sqrt(0.75f)};
    const std::array<size_t, 3> offsets{0, 1, 2};
    auto options = config;
    options["siftmax_centroid_count"] = 2;
    options[meta::TOPK] = 1;
    auto index = NewIndex().value();
    REQUIRE(index.Build(Lists(docs.data(), 2, offsets), options) == Status::success);

    const std::array tokens{1.f, 0.f, 0.6f, 0.8f};
    const std::array<size_t, 2> query_offsets{0, 2};
    auto query = Lists(tokens.data(), 2, query_offsets);
    query->SetEmbListCandidates({.rows = {{0, 1}}});
    auto check_winner = [&](int64_t expected) {
        auto result = index.Search(query, options, nullptr);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == expected);
    };

    // Document 1 has the higher MaxSim. Relaxing its propagated bound lets document 0 prune it.
    check_winner(1);
    for (float alpha : {0.19f, 0.f}) {
        options["siftmax_geometry_alpha"] = alpha;
        check_winner(0);
    }
    options["siftmax_geometry_alpha"] = 1.f;
    check_winner(1);

    for (float alpha : {-0.01f, 1.01f, std::numeric_limits<float>::quiet_NaN()}) {
        options["siftmax_geometry_alpha"] = alpha;
        REQUIRE_FALSE(index.Search(query, options, nullptr).has_value());
    }
}

TEST_CASE("SiftMax validates public config in the relevant phase", "[emb_list][siftmax][public]") {
    const auto name = meta::EMB_LIST_STRATEGY_SIFTMAX;
    const auto version = kEmbListMetaV2MinVersion;
    std::string error;

    for (const auto metric : {metric::IP, metric::MAX_SIM_L2, metric::MAX_SIM_COSINE}) {
        auto options = config;
        options[meta::METRIC_TYPE] = metric;
        REQUIRE(IndexStaticFaced<fp32>::ConfigCheck(name, version, options, error) == Status::invalid_args);
    }

    auto options = config;
    options["siftmax_pair_refinement"] = "unknown";
    REQUIRE(IndexStaticFaced<fp32>::ConfigCheck(name, version, options, error) == Status::success);
    auto cfg = IndexStaticFaced<fp32>::CreateConfig(name, version);
    REQUIRE(Config::Load(*cfg, options, SEARCH, &error) == Status::invalid_args);

    options = config;
    options["siftmax_document_refinement"] = "unknown";
    REQUIRE(IndexStaticFaced<fp32>::ConfigCheck(name, version, options, error) == Status::success);
    REQUIRE(Config::Load(*cfg, options, SEARCH, &error) == Status::invalid_args);

    REQUIRE_FALSE(KnowhereCheck::SupportMmapIndexTypeCheck(name));
    options = config;
    options["enable_mmap"] = false;
    auto resource = IndexStaticFaced<fp32>::EstimateLoadResource(name, version, 4096, 2, 2, options);
    REQUIRE(resource.has_value());
    REQUIRE(resource.value().memoryCost == 4096);
    REQUIRE(resource.value().diskCost == 0);

    options["enable_mmap"] = true;
    const auto unsupported = IndexStaticFaced<fp32>::EstimateLoadResource(name, version, 4096, 2, 2, options);
    REQUIRE_FALSE(unsupported.has_value());
    REQUIRE(unsupported.error() == Status::invalid_args);
    auto index = NewIndex();
    REQUIRE(index.value().Deserialize(BinarySet{}, options) == Status::invalid_args);
    REQUIRE(index.value().DeserializeFromFile("", options) == Status::invalid_args);
}

TEST_CASE("SiftMax searches dense and token rows on the search pool", "[emb_list][siftmax][public]") {
    const std::array<float, 6> tokens{1, 0, 0, 1, -1, 0};
    const std::array<size_t, 4> offsets{0, 1, 2, 3};
    const std::array<size_t, 2> single{0, 1};
    auto data = Lists(tokens.data(), 2, offsets);
    data->SetEmbListDenseVectors(tokens.data(), 3, 2);
    auto index = NewIndex().value();
    REQUIRE(index.Build(data, config) == Status::success);

    auto pool = ThreadPool::GetGlobalSearchThreadPool();
    const size_t previous = pool->size();
    const auto restore = folly::makeGuard([&] { pool->SetNumThreads(previous); });
    pool->SetNumThreads(2);

    // Independently searched rows provide the expected public IDs and scores.
    std::vector<int64_t> ids;
    std::vector<float> scores;
    for (size_t row = 0; row < offsets.size() - 1; ++row) {
        auto query = Lists(tokens.data() + row * 2, 2, single);
        query->SetEmbListDenseVectors(tokens.data() + row * 2, 1, 2);
        auto result = index.Search(query, config, nullptr);
        REQUIRE(result.has_value());
        ids.insert(ids.end(), result.value()->GetIds(), result.value()->GetIds() + 2);
        scores.insert(scores.end(), result.value()->GetDistance(), result.value()->GetDistance() + 2);
    }

    auto check_batch = [&](const expected<DataSetPtr>& result) {
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetRows() == 3);
        REQUIRE(std::equal(ids.begin(), ids.end(), result.value()->GetIds()));
        REQUIRE(std::equal(scores.begin(), scores.end(), result.value()->GetDistance()));
    };
    check_batch(index.Search(data, config, nullptr));

    // Two concurrent callers submit batches to the same two-worker search pool.
    test::CountdownLatch ready(2);
    auto search_batch = [&] {
        ready.arrive_and_wait();
        return index.Search(data, config, nullptr);
    };
    auto first = std::async(std::launch::async, search_batch);
    const auto second = search_batch();
    check_batch(first.get());
    check_batch(second);

    // With the only worker occupied, even a single invalid dense row must wait for worker-side validation.
    pool->SetNumThreads(1);
    const std::array<float, 2> invalid_dense{std::numeric_limits<float>::quiet_NaN(), 0};
    auto single_query = Lists(tokens.data(), 2, single);
    single_query->SetEmbListDenseVectors(invalid_dense.data(), 1, 2);

    test::CountdownLatch occupied(1);
    test::CountdownLatch release(1);
    auto blocker = pool->push([&] {
        occupied.count_down();
        release.wait();
    });
    std::future<expected<DataSetPtr>> submitted;
    auto unblock = [&] {
        release.count_down();
        blocker.wait();
    };
    auto cleanup = folly::makeGuard(unblock);
    occupied.wait();

    submitted = std::async(std::launch::async, [&] { return index.Search(single_query, config, nullptr); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (pool->GetPendingTaskCount() == 0 &&
           submitted.wait_for(std::chrono::seconds(0)) != std::future_status::ready &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    const bool queued = pool->GetPendingTaskCount() > 0;
    unblock();
    cleanup.dismiss();
    const auto rejected = submitted.get();
    REQUIRE(queued);
    REQUIRE_FALSE(rejected.has_value());
    REQUIRE(rejected.error() == Status::invalid_args);

    // An error in a worker must reach the caller with its original status.
    auto query = Lists(tokens.data(), 2, offsets);
    query->SetEmbListCandidates({.rows = {{0}, {tokens.size()}, {2}}});
    const auto invalid = index.Search(query, config, nullptr);
    REQUIRE_FALSE(invalid.has_value());
    REQUIRE(invalid.error() == Status::invalid_args);

    query->SetEmbListCandidates({.rows = {{0}, {1}, {2}}});
    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    source.requestCancellation();
    const auto cancelled = index.Search(query, config, nullptr, &context);
    REQUIRE_FALSE(cancelled.has_value());
    REQUIRE(cancelled.error() == Status::cancelled);
    check_batch(index.Search(data, config, nullptr));
}

TEST_CASE("SiftMax optional dense index follows the candidate source across reload", "[emb_list][siftmax][public]") {
    const std::array<float, 6> tokens{1, 0, 0, 1, -1, 0};
    const std::array<size_t, 4> offsets{0, 1, 2, 3};
    const std::array<size_t, 3> query_offsets{0, 1, 2};
    auto data = Lists(tokens.data(), 2, offsets);
    auto query = Lists(tokens.data(), 2, query_offsets);
    auto dense_query = Lists(tokens.data(), 2, query_offsets);
    const std::array<float, 2> dense_queries{1, 1};
    dense_query->SetEmbListDenseVectors(dense_queries.data(), 2, 1);

    const int bits = GENERATE(2, 4, 8, 9);
    CAPTURE(bits);
    auto build_options = config;
    build_options["siftmax_rabitq_bits"] = bits;
    auto options = config;
    options["siftmax_candidate_count"] = 1;
    const uint8_t mask = 1 << 1;
    const BitsetView filter(&mask, 3);
    auto built = NewIndex();
    REQUIRE(built.has_value());
    auto& index = built.value();
    auto assign = [&](const std::shared_ptr<faiss::Index>& dense) {
        return assign_external_dense_index_for_siftmax(*index.Node(), dense);
    };

    auto empty = std::make_shared<faiss::IndexFlatIP>(1);
    REQUIRE_FALSE(assign(empty));
    REQUIRE(index.Build(data, build_options) == Status::success);
    auto wrong_node = IndexFactory::Instance().Create<fp32>("FLAT", kEmbListMetaV2MinVersion);
    REQUIRE(wrong_node.has_value());
    REQUIRE_FALSE(assign_external_dense_index_for_siftmax(*wrong_node.value().Node(), empty));

    auto search = [&](auto& target, const DataSetPtr& queries) {
        auto found = target.Search(queries, options, filter);
        REQUIRE(found.has_value());
        return found.value();
    };
    auto compare = [](const DataSetPtr& actual, const DataSetPtr& expected) {
        REQUIRE(actual->GetRows() == expected->GetRows());
        REQUIRE(actual->GetDim() == expected->GetDim());
        for (int64_t i = 0; i < expected->GetRows() * expected->GetDim(); ++i) {
            REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
            REQUIRE(actual->GetDistance()[i] == expected->GetDistance()[i]);
        }
    };

    // An explicit exhaustive list provides the reference for a token-only scan with a filter and a shortlist cap.
    query->SetEmbListCandidates({.rows = {{0, 1, 2}, {0, 1, 2}}});
    auto all = search(index, query);
    query->SetEmbListCandidates({.rows = {{2}, {}}});
    auto explicit_rows = search(index, query);
    REQUIRE(explicit_rows->GetIds()[0] == 2);
    REQUIRE(explicit_rows->GetIds()[2] == -1);
    query->ClearEmbListCandidates();
    compare(search(index, query), all);
    REQUIRE(all->GetIds()[1] >= 0);

    char path[] = "/tmp/knowhere-siftmax-state-XXXXXX";
    const int fd = mkstemp(path);
    REQUIRE(fd >= 0);
    close(fd);
    const std::string dense_path = std::string(path) + ".flat";
    auto cleanup = folly::makeGuard([&] {
        unlink(path);
        unlink(dense_path.c_str());
    });
    auto write_blob = [](const std::string& filename, const BinaryPtr& blob) {
        std::ofstream stream(filename, std::ios::binary | std::ios::trunc);
        REQUIRE(stream.write(reinterpret_cast<const char*>(blob->data.get()), blob->size).good());
    };

    BinarySet saved;
    const size_t outer_bytes = sizeof(int64_t) + sizeof(size_t) + index.Type().size();
    const int64_t token_bytes = index.Size();
    auto round_trip = [&](bool has_dense, const DataSetPtr& queries, const DataSetPtr& expected) {
        REQUIRE(index.Serialize(saved) == Status::success);
        const auto meta_blob = saved.GetByName(meta::EMB_LIST_META);
        REQUIRE(meta_blob != nullptr);
        const auto dense_blob = saved.GetByName(index.Type());
        REQUIRE((dense_blob != nullptr) == has_dense);
        REQUIRE(index.Size() == token_bytes + (has_dense ? dense_blob->size : 0));

        siftmax::StoreHeader header;
        REQUIRE(meta_blob->size >= outer_bytes + sizeof(header));
        std::memcpy(&header, meta_blob->data.get() + outer_bytes, sizeof(header));
        REQUIRE(header.version == 1);
        REQUIRE(header.bits == static_cast<uint64_t>(bits));
        REQUIRE(header.has_dense_index == static_cast<uint64_t>(has_dense));
        // Centroid norms count toward resident size and are recomputed on reload.
        REQUIRE(meta_blob->size + header.centers * sizeof(siftmax::VectorNorm) == token_bytes + outer_bytes);

        auto from_binary = NewIndex();
        REQUIRE(from_binary.value().Deserialize(saved, options) == Status::success);
        compare(search(from_binary.value(), queries), expected);

        auto from_file = NewIndex();
        auto file_options = options;
        write_blob(path, meta_blob);
        if (has_dense) {
            file_options["emb_list_meta_file_path"] = path;
            write_blob(dense_path, dense_blob);
        }
        const std::string primary = has_dense ? dense_path : path;
        REQUIRE(from_file.value().DeserializeFromFile(primary, file_options) == Status::success);
        compare(search(from_file.value(), queries), expected);

        query->SetEmbListCandidates({.rows = {{2}, {}}});
        compare(search(from_binary.value(), query), explicit_rows);
        compare(search(from_file.value(), query), explicit_rows);
        query->ClearEmbListCandidates();
    };

    // A plain IndexFlat with IP uses compact row order. Mask out row 1, whose dense score is highest.
    auto populated = std::make_shared<faiss::IndexFlat>(1, faiss::METRIC_INNER_PRODUCT);
    const std::array<float, 3> values{1, 3, 2};
    populated->add(3, values.data());
    REQUIRE(assign(populated));
    REQUIRE_FALSE(index.Search(query, options, filter).has_value());
    auto shortlist = search(index, dense_query);
    REQUIRE(shortlist->GetIds()[0] == 2);
    REQUIRE(shortlist->GetIds()[1] == -1);
    REQUIRE_FALSE(assign(std::make_shared<faiss::IndexFlatL2>(1)));
    auto partial = std::make_shared<faiss::IndexFlatIP>(1);
    partial->add(1, values.data());
    REQUIRE_FALSE(assign(partial));
    compare(search(index, dense_query), shortlist);
    round_trip(true, dense_query, shortlist);

    REQUIRE(assign(empty));
    auto no_hits = search(index, query);
    for (int64_t i = 0; i < 4; ++i) {
        REQUIRE(no_hits->GetIds()[i] == -1);
        REQUIRE(no_hits->GetDistance()[i] == std::numeric_limits<float>::lowest());
    }
    round_trip(true, query, no_hits);

    // Both readers must reject a missing required component, even when the saved Faiss index has zero rows.
    const auto empty_blob = saved.Erase(index.Type());
    REQUIRE(index.Deserialize(saved, options) != Status::success);
    REQUIRE(unlink(dense_path.c_str()) == 0);
    auto file_options = options;
    file_options["emb_list_meta_file_path"] = path;
    REQUIRE(index.DeserializeFromFile(dense_path, file_options) != Status::success);
    compare(search(index, query), no_hits);
    saved.Append(index.Type(), empty_blob);

    REQUIRE(assign(nullptr));
    REQUIRE(assign(nullptr));
    round_trip(false, query, all);
    saved.Append(index.Type(), empty_blob);
    REQUIRE(index.Deserialize(saved, options) != Status::success);
    saved.Erase(index.Type());

    const auto meta_blob = saved.GetByName(meta::EMB_LIST_META);
    auto reject_header = [&](size_t offset) {
        std::shared_ptr<uint8_t[]> copy(CopyBinary(meta_blob));
        const uint64_t invalid = 2;
        std::memcpy(copy.get() + outer_bytes + offset, &invalid, sizeof(invalid));
        saved.Append(meta::EMB_LIST_META, copy, meta_blob->size);
        REQUIRE(index.Deserialize(saved, options) != Status::success);
        write_blob(path, saved.GetByName(meta::EMB_LIST_META));
        REQUIRE(index.DeserializeFromFile(path, options) != Status::success);
    };
    reject_header(offsetof(siftmax::StoreHeader, version));
    reject_header(offsetof(siftmax::StoreHeader, has_dense_index));
    compare(search(index, query), all);
}

TEST_CASE("SiftMax public pair settings match multi-block core scores", "[emb_list][siftmax][public]") {
    constexpr size_t dim = 9, k = 2;
    const std::array<size_t, 6> offsets{0, 31, 64, 64, 98, 139};
    std::vector<float> tokens(offsets.back() * dim);
    for (size_t i = 0; i < offsets.back(); ++i) {
        float norm = 0;
        for (size_t j = 0; j < dim; ++j) {
            float x = std::sin(static_cast<float>((i + 1) * (j + 3)));
            tokens[i * dim + j] = x;
            norm += x * x;
        }
        for (size_t j = 0; j < dim; ++j) {
            tokens[i * dim + j] /= std::sqrt(norm);
        }
    }

    auto options = config;
    options["siftmax_centroid_count"] = 3;
    const auto [document_mode, traversal, stop] =
        GENERATE(table<std::string, siftmax::DocumentRefinement, siftmax::CrossDocumentStop>({
            {"candidate_order", siftmax::DocumentRefinement::CandidateOrder, siftmax::CrossDocumentStop::Disabled},
            {"batch64", siftmax::DocumentRefinement::WithinDocumentStopBatch64, siftmax::CrossDocumentStop::Batch64},
        }));
    CAPTURE(document_mode);
    options["siftmax_document_refinement"] = document_mode;
    auto index = NewIndex();
    auto docs = Lists(tokens.data(), dim, offsets);
    docs->SetEmbListDenseVectors(tokens.data(), offsets.size() - 1, dim);
    REQUIRE(index.value().Build(docs, options) == Status::success);

    BinarySet binary;
    REQUIRE(index.value().Serialize(binary) == Status::success);

    auto loaded = NewIndex();
    REQUIRE(loaded.value().Deserialize(binary, options) == Status::success);

    auto rotation = std::make_unique<faiss::RandomRotationMatrix>(dim, dim);
    rotation->init(42);
    auto store = siftmax::BuildTokenStore({tokens, offsets, dim}, 3, std::move(rotation));

    constexpr size_t query_length = 128;
    const std::array<size_t, 2> query_offsets{0, query_length};
    const auto rows = std::span(tokens).first(query_length * dim);
    auto query = Lists(rows.data(), dim, query_offsets);
    siftmax::PreparedQuery progressive;
    siftmax::PrepareProgressiveQuery(rows, store, progressive);

    // Each row has zero, one, two or three distinct nonempty documents. Document 2 is empty.
    const std::array<std::vector<size_t>, 4> shortlists{{{2}, {4, 2, 4}, {4, 1, 2, 4}, {4, 1, 2, 4, 3}}};
    const uint8_t mask = 1;  // Also supply document 0 to the public search and mask it out.
    const BitsetView filter(&mask, offsets.size() - 1);
    using Mode = siftmax::PairRefinement;
    for (const auto& [name, mode] : {std::pair{"full", Mode::Full},
                                     {"article", Mode::ArticleGate},
                                     {"reference", Mode::ReferenceGate},
                                     {"rounding_aware", Mode::RoundingAwareGate}}) {
        options["siftmax_pair_refinement"] = name;
        siftmax::PreparedQuery prepared;
        std::vector<siftmax::RankedDocument> ranked;
        for (size_t count = shortlists.size(); count-- > 0;) {
            CAPTURE(name, count);
            const auto& candidates = shortlists[count];
            std::vector<siftmax::RankedDocument> expected;
            siftmax::RerankProgressive(store, progressive, candidates, k, expected, true, mode, traversal, stop);
            REQUIRE(expected.size() == std::min(count, k));

            siftmax::PrepareAndRerank(store, rows, candidates, k, mode, prepared, ranked, 1.f, traversal);
            REQUIRE(ranked.size() == expected.size());
            REQUIRE(prepared.angles.size() == (count > k ? query_length * query_length : 0));
            REQUIRE(prepared.scan_order.size() == (count > k ? query_length : 0));
            REQUIRE(prepared.tokens.size() == (count == 0 ? 0 : query_length));
            if (count > 0 && count <= k) {
                REQUIRE((prepared.tokens.front().packed_lut.size() != 0) == (mode != Mode::Full));
            }

            auto supplied = candidates;
            supplied.push_back(0);
            query->SetEmbListCandidates({.rows = {supplied}});
            for (auto* handle : {&index.value(), &loaded.value()}) {
                auto found = handle->Search(query, options, filter);
                REQUIRE(found.has_value());
                for (size_t i = 0; i < expected.size(); ++i) {
                    REQUIRE(found.value()->GetIds()[i] == static_cast<int64_t>(expected[i].doc_id));
                    REQUIRE(found.value()->GetDistance()[i] == expected[i].maxsim);
                }
                for (size_t i = expected.size(); i < k; ++i) {
                    REQUIRE(found.value()->GetIds()[i] == -1);
                }
            }
        }
    }

    // Validate the last token even when no candidates were supplied or all are ineligible.
    auto invalid_rows = std::vector<float>(rows.begin(), rows.end());
    auto invalid = Lists(invalid_rows.data(), dim, query_offsets);
    for (const float bad : {2.f, std::numeric_limits<float>::quiet_NaN()}) {
        invalid_rows.back() = bad;
        for (const auto& ids : {std::vector<size_t>{}, std::vector<size_t>{0, 2}}) {
            invalid->SetEmbListCandidates({.rows = {ids}});
            const auto found = index.value().Search(invalid, options, filter);
            REQUIRE_FALSE(found.has_value());
            REQUIRE(found.error() == Status::invalid_args);
        }
    }

    options["siftmax_pair_refinement"] = "unknown";
    REQUIRE_FALSE(index.value().Search(query, options, nullptr).has_value());
}

TEST_CASE("SiftMax accepts only FP32 document and query tokens", "[emb_list][siftmax][public]") {
    const auto name = meta::EMB_LIST_STRATEGY_SIFTMAX;
    REQUIRE(KnowhereCheck::IndexTypeAndDataTypeCheck(name, VecType::VECTOR_FLOAT));
    REQUIRE(KnowhereCheck::IndexTypeAndDataTypeCheck(name, VecType::VECTOR_FLOAT, true));
    REQUIRE_FALSE(KnowhereCheck::IndexTypeAndDataTypeCheck(name, VecType::VECTOR_FLOAT16, true));
    REQUIRE_FALSE(KnowhereCheck::IndexTypeAndDataTypeCheck(name, VecType::VECTOR_BFLOAT16, true));
    REQUIRE(IndexFactory::GetIndexFeatures().at(name) == (feature::FLOAT32 | feature::EMB_LIST));

    REQUIRE_FALSE(NewIndex<bin1>().has_value());
    REQUIRE_FALSE(NewIndex<fp16>().has_value());
    REQUIRE_FALSE(NewIndex<bf16>().has_value());

    const Json options{{"siftmax_centroid_count", 1}, {meta::TOPK, 2}};
    std::string error;
    REQUIRE(IndexStaticFaced<fp32>::ConfigCheck(meta::EMB_LIST_STRATEGY_SIFTMAX, kEmbListMetaV2MinVersion, options,
                                                error) == Status::success);
    REQUIRE(IndexStaticFaced<fp16>::ConfigCheck(meta::EMB_LIST_STRATEGY_SIFTMAX, kEmbListMetaV2MinVersion, options,
                                                error) == Status::invalid_args);
    REQUIRE(IndexStaticFaced<bf16>::ConfigCheck(meta::EMB_LIST_STRATEGY_SIFTMAX, kEmbListMetaV2MinVersion, options,
                                                error) == Status::invalid_args);
    REQUIRE(IndexStaticFaced<bf16>::ConfigCheck("FLAT", kEmbListMetaV2MinVersion, config, error) ==
            Status::invalid_args);

    const std::array<float, 4> tokens{1, 0, -1, 0};
    const std::array<size_t, 3> offsets{0, 1, 2};
    auto data = Lists(tokens.data(), 2, offsets);
    const std::array<float, 4> dense{1, 0, 0, 1};
    data->SetEmbListDenseVectors(dense.data(), 2, 2);

    auto index = NewIndex<fp32>();
    REQUIRE(index.has_value());
    REQUIRE(index.value().Build(data, options) == Status::success);

    data->SetEmbListCandidates({.rows = {{0}, {}}});
    auto result = index.value().Search(data, options, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 0);
    REQUIRE(result.value()->GetIds()[2] == -1);

    BinarySet saved;
    REQUIRE(index.value().Serialize(saved) == Status::success);
    auto restored = NewIndex<fp32>();
    REQUIRE(restored.value().Deserialize(saved, options) == Status::success);
    auto restored_result = restored.value().Search(data, options, nullptr);
    REQUIRE(restored_result.has_value());
    REQUIRE(restored_result.value()->GetDistance()[0] == result.value()->GetDistance()[0]);

    const std::array<float, 4> invalid{2, 0, -1, 0};
    auto bad = Lists(invalid.data(), 2, offsets);
    bad->SetEmbListDenseVectors(dense.data(), 2, 2);
    REQUIRE(NewIndex<fp32>().value().Build(bad, options) == Status::invalid_args);
}
}  // namespace
}  // namespace knowhere
