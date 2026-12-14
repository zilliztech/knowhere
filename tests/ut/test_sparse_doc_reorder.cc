// Copyright (C) 2026 Zilliz. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "folly/ScopeGuard.h"
#include "index/sparse/doc_reorder.h"
#include "index/sparse/inverted_index_format.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/index/index_factory.h"
#include "utils.h"

namespace {

using knowhere::sparse::inverted::InvertedIndexSectionType;

constexpr int32_t kVersion = 11;

std::optional<knowhere::sparse::inverted::InvertedIndexSectionHeader>
FindSection(const knowhere::BinaryPtr& binary, InvertedIndexSectionType type) {
    knowhere::MemoryIOReader reader(binary->data.get(), binary->size);
    reader.advance(knowhere::sparse::inverted::kInvertedIndexFileHeaderSize);
    uint32_t nr_sections = 0;
    reader.read(&nr_sections, sizeof(uint32_t));
    const auto headers = knowhere::sparse::inverted::read_section_headers(reader, nr_sections);
    const auto* header = knowhere::sparse::inverted::find_section_header(headers, type);
    return header ? std::optional{*header} : std::nullopt;
}

bool
HasSection(const knowhere::BinaryPtr& binary, InvertedIndexSectionType type) {
    return FindSection(binary, type).has_value();
}

// Four topics with disjoint vocabularies, documents interleaved by topic. Each document
// also carries two rare noise terms that fall below the feature document-frequency cut.
knowhere::DataSetPtr
GenTopicDataSet(int32_t docs_per_topic, std::vector<int>& topic_of, int seed = 7) {
    constexpr int kTopics = 4;
    constexpr int kTopicTerms = 64;
    constexpr int kTermsPerDoc = 12;
    constexpr int kNoiseTerms = 100;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> topic_term(0, kTopicTerms - 1);
    std::uniform_int_distribution<int> noise_term(0, kNoiseTerms - 1);
    std::uniform_int_distribution<int> tf(1, 5);
    const int32_t rows = kTopics * docs_per_topic;
    std::vector<std::map<int32_t, float>> data(rows);
    topic_of.resize(rows);
    for (int32_t i = 0; i < rows; ++i) {
        const int topic = i % kTopics;
        topic_of[i] = topic;
        while (data[i].size() < kTermsPerDoc) {
            data[i][kNoiseTerms + topic * kTopicTerms + topic_term(rng)] = tf(rng);
        }
        for (int j = 0; j < 2; ++j) {
            data[i][noise_term(rng)] = tf(rng);
        }
    }
    return GenSparseDataSet(data, kNoiseTerms + kTopics * kTopicTerms);
}

const knowhere::sparse::SparseRow<float>*
Rows(const knowhere::DataSetPtr& ds) {
    return static_cast<const knowhere::sparse::SparseRow<float>*>(ds->GetTensor());
}

uint32_t
FormatVersion(const knowhere::BinaryPtr& binary) {
    uint32_t version = 0;
    std::memcpy(&version, binary->data.get(), sizeof(version));
    return version;
}

// Every nonzero score per query from an index's iterator, keyed by row id.
std::vector<std::map<int64_t, float>>
AllScores(const knowhere::Index<knowhere::IndexNode>& index, const knowhere::DataSetPtr& queries,
          const knowhere::Json& search, const knowhere::BitsetView& bitset) {
    auto iterators = index.AnnIterator(queries, search, bitset);
    REQUIRE(iterators.has_value());
    std::vector<std::map<int64_t, float>> scores(iterators.value().size());
    for (size_t q = 0; q < scores.size(); ++q) {
        auto& it = iterators.value()[q];
        while (it->HasNext().value()) {
            auto [id, dist] = it->Next().value();
            scores[q][id] = dist;
        }
    }
    return scores;
}

bool
Close(float a, float b) {
    return std::abs(a - b) <= 1e-4f * std::max(1.0f, std::abs(a));
}

// Equal scores may come back as different row ids, so the reordered result must have the
// baseline's score at every rank, and each returned row id must have that score in the
// baseline index (oracle). Row ids must be valid, unique and not filtered.
void
RequireSameResults(const knowhere::DataSet& expected, const knowhere::DataSet& actual,
                   const std::vector<std::map<int64_t, float>>& oracle, const knowhere::BitsetView& bitset,
                   int64_t rows) {
    REQUIRE(expected.GetRows() == actual.GetRows());
    REQUIRE(expected.GetDim() == actual.GetDim());
    const auto nq = expected.GetRows();
    const auto k = expected.GetDim();
    size_t returned = 0;
    for (int64_t q = 0; q < nq; ++q) {
        std::set<int64_t> seen;
        for (int64_t j = 0; j < k; ++j) {
            const auto e_id = expected.GetIds()[q * k + j];
            const auto a_id = actual.GetIds()[q * k + j];
            REQUIRE((e_id < 0) == (a_id < 0));
            if (a_id < 0) {
                continue;
            }
            ++returned;
            const auto a_dist = actual.GetDistance()[q * k + j];
            CAPTURE(q, j, e_id, a_id, a_dist);
            REQUIRE(Close(expected.GetDistance()[q * k + j], a_dist));
            REQUIRE(a_id < rows);
            REQUIRE(seen.insert(a_id).second);
            if (!bitset.empty()) {
                REQUIRE(!bitset.test(a_id));
            }
            const auto it = oracle[q].find(a_id);
            REQUIRE(it != oracle[q].end());
            REQUIRE(Close(it->second, a_dist));
        }
    }
    REQUIRE(returned > 0);
}

}  // namespace

TEST_CASE("BP_kmeans document order", "[sparse][sindi][reorder]") {
    using knowhere::sparse::inverted::reorder::bp_kmeans_order;
    using knowhere::sparse::inverted::reorder::BpKmeansOptions;
    using knowhere::sparse::inverted::reorder::BpKmeansStats;

    SECTION("is a deterministic permutation") {
        auto ds = GenSparseDataSet(3000, 400, 0.95);
        BpKmeansStats stats;
        const auto order = bp_kmeans_order(Rows(ds), 3000, BpKmeansOptions{}, &stats);
        REQUIRE(order.size() == 3000);
        REQUIRE(stats.features > 0);
        REQUIRE(stats.swaps > 0);
        auto sorted = order;
        std::sort(sorted.begin(), sorted.end());
        for (uint32_t i = 0; i < sorted.size(); ++i) {
            REQUIRE(sorted[i] == i);
        }
        bool identity = true;
        for (uint32_t i = 0; i < order.size(); ++i) {
            identity &= order[i] == i;
        }
        REQUIRE_FALSE(identity);
        REQUIRE(bp_kmeans_order(Rows(ds), 3000, BpKmeansOptions{}) == order);
    }

    SECTION("groups documents of the same topic") {
        std::vector<int> topic_of;
        constexpr int32_t kDocsPerTopic = 512;
        auto ds = GenTopicDataSet(kDocsPerTopic, topic_of);
        const auto n = topic_of.size();
        const auto order = bp_kmeans_order(Rows(ds), n, BpKmeansOptions{});
        // Before reordering every block of 512 documents mixes all four topics evenly.
        for (size_t block = 0; block < 4; ++block) {
            std::array<int, 4> counts{};
            for (size_t i = block * kDocsPerTopic; i < (block + 1) * kDocsPerTopic; ++i) {
                ++counts[topic_of[order[i]]];
            }
            const int majority = *std::max_element(counts.begin(), counts.end());
            CAPTURE(block, counts[0], counts[1], counts[2], counts[3]);
            REQUIRE(majority >= 0.9 * kDocsPerTopic);
        }
    }

    SECTION("keeps the input order when nothing qualifies") {
        auto ds = GenSparseDataSet(10, 50, 0.5);
        const auto tiny = bp_kmeans_order(Rows(ds), 10, BpKmeansOptions{});
        for (uint32_t i = 0; i < tiny.size(); ++i) {
            REQUIRE(tiny[i] == i);
        }
        BpKmeansOptions no_features;
        no_features.min_df = 1000000;
        auto big = GenSparseDataSet(2000, 300, 0.95);
        const auto order = bp_kmeans_order(Rows(big), 2000, no_features);
        for (uint32_t i = 0; i < order.size(); ++i) {
            REQUIRE(order[i] == i);
        }
    }
}

TEST_CASE("SINDI doc reorder keeps results and row ids", "[sparse][sindi][reorder]") {
    const int32_t nb = 5000;
    const int32_t dim = 400;
    const int32_t nq = 20;
    auto [metric, quant, h2, refine, nullable] = GENERATE(table<std::string, std::string, bool, bool, bool>({
        {knowhere::metric::IP, "", false, false, false},
        {knowhere::metric::BM25, "", false, false, false},
        {knowhere::metric::BM25, "u8", false, false, false},
        {knowhere::metric::BM25, "u4_lut", false, false, false},
        {knowhere::metric::IP, "fp16", true, false, false},
        {knowhere::metric::IP, "fp16", true, true, false},
        {knowhere::metric::BM25, "u8", true, false, false},
        {knowhere::metric::IP, "fp16", true, false, true},
        {knowhere::metric::IP, "e5m7", false, true, true},
        {knowhere::metric::BM25, "u8", true, false, true},
        {knowhere::metric::BM25, "u4_lut", false, false, true},
    }));
    const bool bm25 = metric == knowhere::metric::BM25;
    auto train_ds = bm25 ? GenSparseDataSetWithMaxVal(nb, dim, 0.95, 20, true) : GenSparseDataSet(nb, dim, 0.95);
    const int32_t public_rows = nullable ? 2 * nb + 5 : nb;
    const size_t logical_count = nullable ? public_rows : 0;
    std::vector<uint8_t> valid_bitmap;
    if (nullable) {
        valid_bitmap.assign((public_rows + 7) / 8, 0);
        for (int32_t i = 0; i < nb; ++i) {
            const int32_t out_id = 2 * i;
            valid_bitmap[out_id / 8] |= static_cast<uint8_t>(1u << (out_id % 8));
        }
        train_ds->SetIdMapData(knowhere::IdMapData::FromValidBitmap(valid_bitmap.data(), public_rows));
    }
    auto query_ds =
        bm25 ? GenSparseDataSetWithMaxVal(nq, dim, 0.97, 3, false, 99) : GenSparseDataSet(nq, dim, 0.97, 99);
    const auto topk = GENERATE(10, 100);

    knowhere::Json build{{knowhere::meta::DIM, dim},
                         {knowhere::meta::METRIC_TYPE, metric},
                         {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
                         {knowhere::meta::BM25_K1, 1.2},
                         {knowhere::meta::BM25_B, 0.75},
                         {knowhere::meta::BM25_AVGDL, 100},
                         {"sindi_window_size", quant == "e5m7" ? 4096 : 1024}};
    if (!quant.empty()) {
        build["quant_type"] = quant;
    }
    build["refine"] = refine;
    knowhere::Json search{{knowhere::meta::TOPK, topk},      {knowhere::meta::METRIC_TYPE, metric},
                          {knowhere::meta::BM25_K1, 1.2},    {knowhere::meta::BM25_B, 0.75},
                          {knowhere::meta::BM25_AVGDL, 100}, {"drop_ratio_search", 0}};
    auto reordered_build = build;
    reordered_build["sindi_doc_reorder"] = "bp_kmeans";
    reordered_build["sindi_h2"] = h2;
    CAPTURE(metric, quant, topk, h2, refine, nullable);

    const auto type = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto base = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(base.Build(train_ds, build) == knowhere::Status::success);
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(idx.Build(train_ds, reordered_build) == knowhere::Status::success);
    REQUIRE(idx.Count() == nb);
    REQUIRE(idx.LogicalCount().value() == logical_count);
    REQUIRE(idx.HasValidity().value() == nullable);
    const auto exported = idx.ExportValidity().value();
    REQUIRE(exported.has_value() == nullable);
    if (nullable) {
        REQUIRE(exported->packed_bits == base.ExportValidity().value()->packed_bits);
        REQUIRE(exported->logical_row_count == public_rows);
    }

    knowhere::BinarySet base_bs;
    knowhere::BinarySet bs;
    REQUIRE(base.Serialize(base_bs) == knowhere::Status::success);
    REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
    REQUIRE_FALSE(HasSection(base_bs.GetByName(type), InvertedIndexSectionType::SINDI_DOC_ORDER));
    REQUIRE(HasSection(bs.GetByName(type), InvertedIndexSectionType::SINDI_DOC_ORDER));
    REQUIRE(FormatVersion(base_bs.GetByName(type)) == knowhere::sparse::inverted::kInvertedIndexFileFormatVersion);
    REQUIRE(FormatVersion(bs.GetByName(type)) == knowhere::sparse::inverted::kInvertedIndexFileFormatVersion);

    const knowhere::BitsetView no_filter;
    auto expected = base.Search(query_ds, search, nullptr);
    REQUIRE(expected.has_value());
    const auto oracle = AllScores(base, query_ds, search, no_filter);

    SECTION("search") {
        auto actual = idx.Search(query_ds, search, nullptr);
        REQUIRE(actual.has_value());
        RequireSameResults(*expected.value(), *actual.value(), oracle, no_filter, public_rows);
    }

    SECTION("search with bitset") {
        const auto filtered = GENERATE(0.1f, 0.5f, 0.9f);
        // A threshold of 1 always takes the posting prefilter, packed U4 included.
        const auto prefilter = GENERATE(false, true);
        CAPTURE(filtered, prefilter);
        auto filtered_search = search;
        if (prefilter) {
            filtered_search["sindi_bm25_filter_threshold"] = 1.0;
            filtered_search["sindi_ip_filter_threshold"] = 1.0;
        }
        auto bitset_data = GenerateBitsetWithRandomTbitsSet(public_rows, filtered * public_rows);
        knowhere::BitsetView bitset(bitset_data.data(), public_rows, static_cast<size_t>(filtered * public_rows));
        auto filtered_expected = base.Search(query_ds, filtered_search, bitset);
        auto actual = idx.Search(query_ds, filtered_search, bitset);
        REQUIRE(filtered_expected.has_value());
        REQUIRE(actual.has_value());
        RequireSameResults(*filtered_expected.value(), *actual.value(), AllScores(base, query_ds, search, bitset),
                           bitset, public_rows);
    }

    SECTION("a bitmap shorter than the index filters the trailing rows") {
        const int64_t bits = public_rows - 1000;
        std::vector<uint8_t> bitset_data((bits + 7) / 8, 0);
        knowhere::BitsetView bitset(bitset_data.data(), bits, 0);
        if (!nullable) {
            bitset.set_vector_count(nb);
            REQUIRE_FALSE(bitset.empty());
        }
        auto filtered_expected = base.Search(query_ds, search, bitset);
        auto actual = idx.Search(query_ds, search, bitset);
        REQUIRE(filtered_expected.has_value());
        REQUIRE(actual.has_value());
        RequireSameResults(*filtered_expected.value(), *actual.value(), oracle, bitset, bits);
    }

    SECTION("deserialize and deserialize from file") {
        auto load = build;
        load["sindi_h2"] = h2;
        knowhere::LoadOptions options;
        if (exported) {
            options.validity = knowhere::ValidityView{exported->packed_bits.data(), exported->packed_bits.size(),
                                                      exported->logical_row_count};
        }
        auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(loaded.Deserialize(bs, load, options) == knowhere::Status::success);
        REQUIRE(loaded.LogicalCount().value() == logical_count);
        auto actual = loaded.Search(query_ds, search, nullptr);
        REQUIRE(actual.has_value());
        RequireSameResults(*expected.value(), *actual.value(), oracle, no_filter, public_rows);

        char path[] = "/tmp/knowhere_sindi_reorder_XXXXXX";
        const auto fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
        {
            auto binary = bs.GetByName(type);
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
        }
        auto mapped = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(mapped.DeserializeFromFile(path, load, options) == knowhere::Status::success);
        REQUIRE(mapped.LogicalCount().value() == logical_count);
        auto mapped_result = mapped.Search(query_ds, search, nullptr);
        REQUIRE(mapped_result.has_value());
        RequireSameResults(*expected.value(), *mapped_result.value(), oracle, no_filter, public_rows);
        std::remove(path);
    }

    SECTION("range search returns public row ids") {
        auto range = search;
        range[knowhere::meta::RADIUS] = 0.0;
        auto result = idx.RangeSearch(query_ds, range, no_filter);
        REQUIRE(result.has_value());
        const auto* lims = result.value()->GetLims();
        for (int32_t q = 0; q < nq; ++q) {
            auto remaining = oracle[q];
            for (size_t i = lims[q]; i < lims[q + 1]; ++i) {
                const auto id = result.value()->GetIds()[i];
                REQUIRE(Close(remaining.at(id), result.value()->GetDistance()[i]));
                remaining.erase(id);
            }
            REQUIRE(remaining.empty());
        }
    }

    SECTION("iterator scores are returned by row id") {
        auto bitset_data = GenerateBitsetWithRandomTbitsSet(public_rows, public_rows / 2);
        knowhere::BitsetView bitset(bitset_data.data(), public_rows, public_rows / 2);
        auto base_its = base.AnnIterator(query_ds, search, bitset);
        auto its = idx.AnnIterator(query_ds, search, bitset);
        REQUIRE(base_its.has_value());
        REQUIRE(its.has_value());
        for (int32_t q = 0; q < nq; ++q) {
            std::map<int64_t, float> base_scores;
            std::map<int64_t, float> scores;
            auto& base_it = base_its.value()[q];
            auto& it = its.value()[q];
            while (base_it->HasNext().value()) {
                auto [id, dist] = base_it->Next().value();
                base_scores[id] = dist;
            }
            while (it->HasNext().value()) {
                auto [id, dist] = it->Next().value();
                REQUIRE(!bitset.test(id));
                scores[id] = dist;
            }
            REQUIRE(scores.size() == base_scores.size());
            for (const auto& [id, dist] : base_scores) {
                REQUIRE(scores.count(id) == 1);
                REQUIRE(std::abs(scores[id] - dist) <= 1e-5f * std::max(1.0f, std::abs(dist)));
            }
        }
    }
}

TEST_CASE("SINDI doc reorder corrupt order section is rejected", "[sparse][sindi][reorder]") {
    const int32_t nb = 3000;
    const int32_t dim = 300;
    auto train_ds = GenSparseDataSetWithMaxVal(nb, dim, 0.95, 20, true);
    knowhere::Json build{{knowhere::meta::DIM, dim},
                         {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
                         {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
                         {knowhere::meta::BM25_K1, 1.2},
                         {knowhere::meta::BM25_B, 0.75},
                         {knowhere::meta::BM25_AVGDL, 100},
                         {"sindi_doc_reorder", "bp_kmeans"}};
    const auto type = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(idx.Build(train_ds, build) == knowhere::Status::success);
    knowhere::BinarySet bs;
    REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
    auto binary = bs.GetByName(type);

    knowhere::MemoryIOReader reader(binary->data.get(), binary->size);
    reader.advance(knowhere::sparse::inverted::kInvertedIndexFileHeaderSize);
    uint32_t nr_sections = 0;
    reader.read(&nr_sections, sizeof(uint32_t));
    const auto headers = knowhere::sparse::inverted::read_section_headers(reader, nr_sections);
    const auto* order =
        knowhere::sparse::inverted::find_section_header(headers, InvertedIndexSectionType::SINDI_DOC_ORDER);
    REQUIRE(order != nullptr);

    auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(loaded.Deserialize(bs, build) == knowhere::Status::success);

    SECTION("an unsupported file version") {
        const uint32_t unknown_version = 99;
        std::memcpy(binary->data.get(), &unknown_version, sizeof(unknown_version));
        auto rejected = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(rejected.Deserialize(bs, build) != knowhere::Status::success);
    }

    SECTION("an order that is not a permutation") {
        auto* ids = reinterpret_cast<int32_t*>(binary->data.get() + order->offset + 2 * sizeof(uint32_t));
        ids[1] = ids[0];
        auto rejected = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(rejected.Deserialize(bs, build) != knowhere::Status::success);
    }
}

TEST_CASE("SINDI doc reorder parameter validation", "[sparse][sindi][reorder]") {
    const int32_t nb = 1000;
    const int32_t dim = 100;
    auto train_ds = GenSparseDataSet(nb, dim, 0.9);
    knowhere::Json build{{knowhere::meta::DIM, dim},
                         {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
                         {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
                         {"sindi_doc_reorder", "bp_kmeans"}};
    const auto type = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;

    auto wrong_value = build;
    wrong_value["sindi_doc_reorder"] = "random";
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(idx.Build(train_ds, wrong_value) != knowhere::Status::success);

    auto not_sindi = build;
    not_sindi[knowhere::indexparam::INVERTED_INDEX_ALGO] = "DAAT_MAXSCORE";
    auto idx2 = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(idx2.Build(train_ds, not_sindi) != knowhere::Status::success);

    auto old = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, 10).value();
    REQUIRE(old.Build(train_ds, build) != knowhere::Status::success);

    // IP indexes default to SINDI, so the algorithm may be omitted.
    auto implicit_sindi = build;
    implicit_sindi.erase(knowhere::indexparam::INVERTED_INDEX_ALGO);
    auto idx3 = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(idx3.Build(train_ds, implicit_sindi) == knowhere::Status::success);
}

TEST_CASE("SINDI nullable doc reorder composes IdMap cleanly", "[sparse][sindi][reorder][nullable]") {
    std::vector<int> topics;
    auto train = GenTopicDataSet(512, topics);
    const size_t rows = train->GetRows();
    const size_t logical_rows = 2 * rows + 5;
    std::vector<uint8_t> bitmap((logical_rows + 7) / 8, 0);
    for (size_t i = 0; i < rows; ++i) {
        bitmap[2 * i / 8] |= static_cast<uint8_t>(1u << (2 * i % 8));
    }
    const knowhere::ValidityView validity{bitmap.data(), bitmap.size(), logical_rows};
    const auto type = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    const knowhere::Json cfg{{knowhere::meta::METRIC_TYPE, knowhere::metric::IP}, {"sindi_doc_reorder", "bp_kmeans"}};

    // Build a compact reordered index and inspect its serialized SINDI_DOC_ORDER permutation.
    auto compact_idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(compact_idx.Build(train, cfg) == knowhere::Status::success);
    knowhere::BinarySet compact;
    REQUIRE(compact_idx.Serialize(compact) == knowhere::Status::success);
    const auto compact_binary = compact.GetByName(type);
    const auto section = FindSection(compact_binary, InvertedIndexSectionType::SINDI_DOC_ORDER).value();
    const auto* order =
        reinterpret_cast<const int32_t*>(compact_binary->data.get() + section.offset + 2 * sizeof(uint32_t));

    // Deserialize with validity + mmap: both forward and reverse mmap files should be created.
    char directory[] = "/tmp/knowhere_sindi_mapping_XXXXXX";
    REQUIRE(mkdtemp(directory) != nullptr);
    const auto cleanup = folly::makeGuard([&] { std::filesystem::remove_all(directory); });
    const knowhere::MappingMmapOptions mmap{.search_ids = true, .retrieval_ids = true, .directory = directory};

    auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(loaded.Deserialize(compact, cfg, {.validity = validity, .mmap = mmap}) == knowhere::Status::success);
    REQUIRE(loaded.IsRowValid(0).value());
    REQUIRE_FALSE(loaded.IsRowValid(1).value());
    REQUIRE(loaded.LogicalCount().value() == logical_rows);
    REQUIRE(loaded.ValidCount().value() == rows);

    const knowhere::BitsetView filter(bitmap.data(), logical_rows);
    const auto composed = loaded.Node()->PrepareBitset(filter).value().bitset.get_out_ids();
    REQUIRE(composed.size() == rows);
    for (size_t i = 0; i < rows; ++i) {
        REQUIRE(composed[i] == 2 * order[i]);
        REQUIRE(loaded.Node()->MapOutToIn(composed[i]) == static_cast<int64_t>(i));
    }
    REQUIRE(loaded.Node()->MapOutToIn(1) == -1);
    REQUIRE(loaded.Node()->MapOutToIn(-1) == -1);
    REQUIRE(loaded.Node()->MapOutToIn(static_cast<int64_t>(logical_rows)) == -1);

    // FinalizeIdMap() must be idempotent (no double permutation).
    REQUIRE(loaded.Node()->FinalizeIdMap() == knowhere::Status::success);
    const auto composed_again = loaded.Node()->PrepareBitset(filter).value().bitset.get_out_ids();
    REQUIRE(std::equal(composed.data(), composed.data() + rows, composed_again.data()));

    std::vector<std::string> mapping_files;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        mapping_files.push_back(entry.path().filename().string());
    }
    std::sort(mapping_files.begin(), mapping_files.end());
    REQUIRE(mapping_files.size() == 2);
    REQUIRE(mapping_files[0].starts_with("in_to_out_ids."));
    REQUIRE(mapping_files[1].starts_with("out_to_in_ids."));

    const int64_t requested[] = {composed[7], -1, composed[0], 1, composed[7], static_cast<int64_t>(logical_rows)};
    std::vector<int64_t> storage_ids;
    REQUIRE(loaded.Node()->CompactOutToIn(requested, 6, storage_ids) == knowhere::Status::success);
    REQUIRE(storage_ids == std::vector<int64_t>{7, 0, 7});

    // ImportValidity on a compact reordered index composes cleanly and handles updates without double permutation.
    auto imported = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(imported.Deserialize(compact, cfg) == knowhere::Status::success);
    REQUIRE(imported.ImportValidity(validity, mmap) == knowhere::Status::success);
    const auto imported_ids = imported.Node()->PrepareBitset(filter).value().bitset.get_out_ids();
    REQUIRE(std::equal(composed.data(), composed.data() + rows, imported_ids.data()));

    std::vector<uint8_t> odd_bitmap = bitmap;
    for (auto& byte : odd_bitmap) {
        byte <<= 1;
    }
    const knowhere::ValidityView odd_validity{odd_bitmap.data(), odd_bitmap.size(), logical_rows};
    REQUIRE(imported.ImportValidity(odd_validity) == knowhere::Status::success);
    const auto odd_ids = imported.Node()->PrepareBitset(filter).value().bitset.get_out_ids();
    for (size_t i = 0; i < rows; ++i) {
        REQUIRE(odd_ids[i] == 2 * order[i] + 1);
    }

    const auto query = GenSparseDataSet(1, train->GetDim(), 0.90, 99);
    const knowhere::Json search{{knowhere::meta::METRIC_TYPE, knowhere::metric::IP}, {knowhere::meta::TOPK, 10}};
    const auto before = imported.Search(query, search, filter);
    REQUIRE(before.has_value());
    REQUIRE(before.value()->GetIds()[0] >= 0);

    // Rejecting a replacement must preserve both ID directions, validity, and filtered search results.
    std::vector<uint8_t> bad_bitmap = bitmap;
    bad_bitmap[0] |= 2;
    const knowhere::ValidityView bad_validity{bad_bitmap.data(), bad_bitmap.size(), logical_rows};
    REQUIRE(imported.ImportValidity(bad_validity) == knowhere::Status::invalid_args);
    REQUIRE(imported.ImportValidity({}) == knowhere::Status::invalid_args);

    REQUIRE(imported.ValidCount().value() == rows);
    REQUIRE(imported.ExportValidity().value()->packed_bits == odd_bitmap);
    REQUIRE(imported.Node()->MapOutToIn(odd_ids[7]) == 7);
    const auto after = imported.Search(query, search, filter);
    REQUIRE(after.has_value());
    REQUIRE(std::equal(before.value()->GetIds(), before.value()->GetIds() + 10, after.value()->GetIds()));

    // Explicit non-monotonic FromIds during Build composes without mutating retained input snapshots.
    std::vector<int32_t> explicit_ids(rows);
    for (size_t i = 0; i < rows; ++i) {
        explicit_ids[i] = static_cast<int32_t>(16 * (rows - 1 - i));
    }
    train->SetIdMapData(knowhere::IdMapData::FromIds(explicit_ids.data(), rows, 16 * rows));
    auto explicit_idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(explicit_idx.Build(train, cfg) == knowhere::Status::success);
    const auto& explicit_map = explicit_idx.Node()->GetIdMap();
    REQUIRE(explicit_map.InToOutIds().size() == rows);
    for (size_t i = 0; i < rows; ++i) {
        REQUIRE(explicit_map.InToOutIds()[i] == explicit_ids[order[i]]);
    }
    REQUIRE(explicit_idx.Node()->MapOutToIn(explicit_ids[order[7]]) == 7);

    // Reuse the node and its explicit public IDs with a different backend layout.
    const bool reordered = GENERATE(false, true);
    const bool from_file = GENERATE(false, true);
    CAPTURE(reordered, from_file);
    auto next_train = GenTopicDataSet(512, topics, 19);
    next_train->SetIdMapData(knowhere::IdMapData::FromIds(explicit_ids.data(), rows, 16 * rows));
    auto next_cfg = cfg;
    next_cfg["sindi_doc_reorder"] = reordered ? "bp_kmeans" : "none";
    auto reference = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(reference.Build(next_train, next_cfg) == knowhere::Status::success);
    const auto expected_ids = reference.Node()->GetIdMap().InToOutIds();
    REQUIRE_FALSE(std::equal(expected_ids.data(), expected_ids.data() + rows, explicit_map.InToOutIds().data()));
    knowhere::BinarySet next;
    REQUIRE(reference.Serialize(next) == knowhere::Status::success);
    if (from_file) {
        const auto path = std::filesystem::path(directory) / "sindi.idx";
        const auto binary = next.GetByName(type);
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
        REQUIRE(explicit_idx.DeserializeFromFile(path.string(), next_cfg) == knowhere::Status::success);
    } else {
        REQUIRE(explicit_idx.Deserialize(next, next_cfg) == knowhere::Status::success);
    }

    const auto actual_ids = explicit_idx.Node()->GetIdMap().InToOutIds();
    REQUIRE(actual_ids.size() == rows);
    REQUIRE(std::equal(expected_ids.data(), expected_ids.data() + rows, actual_ids.data()));
    for (size_t i = 0; i < rows; ++i) {
        REQUIRE(explicit_idx.Node()->MapOutToIn(expected_ids[i]) == static_cast<int64_t>(i));
    }
    const auto expected_hits = reference.Search(query, search, nullptr);
    const auto actual_hits = explicit_idx.Search(query, search, nullptr);
    REQUIRE(expected_hits.has_value());
    REQUIRE(actual_hits.has_value());
    REQUIRE(expected_hits.value()->GetIds()[0] >= 0);
    REQUIRE(std::equal(expected_hits.value()->GetIds(), expected_hits.value()->GetIds() + 10,
                       actual_hits.value()->GetIds()));

    // The bitmap-only map must also be recomposed when reloading without a new validity payload.
    REQUIRE(imported.Deserialize(next, next_cfg) == knowhere::Status::success);
    REQUIRE(reference.ImportValidity(odd_validity) == knowhere::Status::success);
    const auto bitmap_expected = reference.Node()->GetIdMap().InToOutIds();
    const auto bitmap_actual = imported.Node()->GetIdMap().InToOutIds();
    REQUIRE(bitmap_actual.size() == rows);
    REQUIRE(std::equal(bitmap_expected.data(), bitmap_expected.data() + rows, bitmap_actual.data()));
}
