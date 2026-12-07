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

// Four topics with disjoint vocabularies, documents interleaved by topic. Each document
// also carries two rare noise terms that fall below the feature document-frequency cut.
knowhere::DataSetPtr
GenTopicDataSet(int32_t docs_per_topic, std::vector<int>& topic_of) {
    constexpr int kTopics = 4;
    constexpr int kTopicTerms = 64;
    constexpr int kTermsPerDoc = 12;
    constexpr int kNoiseTerms = 100;
    std::mt19937 rng(7);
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
ReadU32(const knowhere::BinaryPtr& binary, size_t offset = 0) {
    uint32_t word;
    std::memcpy(&word, binary->data.get() + offset, sizeof(word));
    return word;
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
    auto [metric, quant, h2, refine] = GENERATE(table<std::string, std::string, bool, bool>({
        {knowhere::metric::IP, "", false, false},
        {knowhere::metric::BM25, "", false, false},
        {knowhere::metric::BM25, "u8", false, false},
        {knowhere::metric::BM25, "u4_lut", false, false},
        {knowhere::metric::IP, "fp16", true, false},
        {knowhere::metric::IP, "fp16", true, true},
        {knowhere::metric::BM25, "u8", true, false},
    }));
    const bool bm25 = metric == knowhere::metric::BM25;
    auto train_ds = bm25 ? GenSparseDataSetWithMaxVal(nb, dim, 0.95, 20, true) : GenSparseDataSet(nb, dim, 0.95);
    auto query_ds =
        bm25 ? GenSparseDataSetWithMaxVal(nq, dim, 0.97, 3, false, 99) : GenSparseDataSet(nq, dim, 0.97, 99);
    const auto topk = GENERATE(10, 100);

    knowhere::Json build{{knowhere::meta::DIM, dim},
                         {knowhere::meta::METRIC_TYPE, metric},
                         {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
                         {knowhere::meta::BM25_K1, 1.2},
                         {knowhere::meta::BM25_B, 0.75},
                         {knowhere::meta::BM25_AVGDL, 100},
                         {"sindi_window_size", 1024}};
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
    CAPTURE(metric, quant, topk, h2, refine);

    const auto type = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto base = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(base.Build(train_ds, build) == knowhere::Status::success);
    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(idx.Build(train_ds, reordered_build) == knowhere::Status::success);
    REQUIRE(idx.Count() == nb);

    knowhere::BinarySet base_bs;
    knowhere::BinarySet bs;
    REQUIRE(base.Serialize(base_bs) == knowhere::Status::success);
    REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
    REQUIRE_FALSE(FindSection(base_bs.GetByName(type), InvertedIndexSectionType::SINDI_DOC_ORDER));
    auto order = FindSection(bs.GetByName(type), InvertedIndexSectionType::SINDI_DOC_ORDER);
    REQUIRE(order);
    REQUIRE(ReadU32(base_bs.GetByName(type)) == 1);
    REQUIRE(ReadU32(bs.GetByName(type)) == 1);
    REQUIRE(ReadU32(bs.GetByName(type), order->offset) == 1);
    REQUIRE(base.InspectLoadRequirements(base_bs, build).value().needs_external_validity);
    REQUIRE(idx.InspectLoadRequirements(bs, build).value().needs_external_validity);

    const knowhere::BitsetView no_filter;
    auto expected = base.Search(query_ds, search, nullptr);
    REQUIRE(expected.has_value());
    const auto oracle = AllScores(base, query_ds, search, no_filter);

    SECTION("search") {
        auto actual = idx.Search(query_ds, search, nullptr);
        REQUIRE(actual.has_value());
        RequireSameResults(*expected.value(), *actual.value(), oracle, no_filter, nb);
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
        auto bitset_data = GenerateBitsetWithRandomTbitsSet(nb, filtered * nb);
        knowhere::BitsetView bitset(bitset_data.data(), nb, static_cast<size_t>(filtered * nb));
        auto filtered_expected = base.Search(query_ds, filtered_search, bitset);
        auto actual = idx.Search(query_ds, filtered_search, bitset);
        REQUIRE(filtered_expected.has_value());
        REQUIRE(actual.has_value());
        RequireSameResults(*filtered_expected.value(), *actual.value(), AllScores(base, query_ds, search, bitset),
                           bitset, nb);
    }

    SECTION("a bitmap shorter than the index filters the trailing rows") {
        const int64_t bits = nb - 1000;
        std::vector<uint8_t> bitset_data((bits + 7) / 8, 0);
        knowhere::BitsetView bitset(bitset_data.data(), bits, 0);
        bitset.set_vector_count(nb);
        REQUIRE_FALSE(bitset.empty());
        auto filtered_expected = base.Search(query_ds, search, bitset);
        auto actual = idx.Search(query_ds, search, bitset);
        REQUIRE(filtered_expected.has_value());
        REQUIRE(actual.has_value());
        RequireSameResults(*filtered_expected.value(), *actual.value(), oracle, bitset, bits);
    }

    SECTION("deserialize and deserialize from file") {
        auto load = build;
        load["sindi_h2"] = h2;
        auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(loaded.Deserialize(bs, load) == knowhere::Status::success);
        auto actual = loaded.Search(query_ds, search, nullptr);
        REQUIRE(actual.has_value());
        RequireSameResults(*expected.value(), *actual.value(), oracle, no_filter, nb);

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
        REQUIRE(mapped.DeserializeFromFile(path, load) == knowhere::Status::success);
        auto mapped_result = mapped.Search(query_ds, search, nullptr);
        REQUIRE(mapped_result.has_value());
        RequireSameResults(*expected.value(), *mapped_result.value(), oracle, no_filter, nb);
        std::remove(path);
    }

    SECTION("iterator scores are returned by row id") {
        auto bitset_data = GenerateBitsetWithRandomTbitsSet(nb, nb / 2);
        knowhere::BitsetView bitset(bitset_data.data(), nb, nb / 2);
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

    SECTION("unmarked postings with a doc-order section") {
        const auto posting = FindSection(binary, InvertedIndexSectionType::POSTING_LISTS).value();
        const auto encoding = ReadU32(binary, posting.offset) & ~knowhere::sparse::inverted::kSindiDocOrderMask;
        std::memcpy(binary->data.get() + posting.offset, &encoding, sizeof(encoding));
        REQUIRE(loaded.Deserialize(bs, build) != knowhere::Status::success);
    }

    SECTION("marked postings require a doc-order section") {
        const size_t header_offset = knowhere::sparse::inverted::kInvertedIndexFileHeaderSize + sizeof(nr_sections) +
                                     (order - headers.data()) * sizeof(*order);
        const uint32_t unknown_type = UINT32_MAX;
        std::memcpy(binary->data.get() + header_offset, &unknown_type, sizeof(unknown_type));
        REQUIRE(loaded.Deserialize(bs, build) != knowhere::Status::success);
    }

    SECTION("an unsupported file version") {
        const uint32_t unknown_version = 99;
        std::memcpy(binary->data.get(), &unknown_version, sizeof(unknown_version));
        REQUIRE_FALSE(loaded.InspectLoadRequirements(bs, build).has_value());
        REQUIRE(loaded.Deserialize(bs, build) != knowhere::Status::success);
    }

    SECTION("engine version 10 also checks the layout when no reorder option is supplied") {
        build.erase("sindi_doc_reorder");
        auto old = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, 10).value();
        REQUIRE(old.Deserialize(bs, build) == knowhere::Status::invalid_serialized_index_type);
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

TEST_CASE("SINDI composes nullable public ids with document order", "[sparse][sindi][reorder][nullable]") {
    auto [metric, quant, h2, refine] = GENERATE(table<std::string, std::string, bool, bool>({
        {knowhere::metric::IP, "", false, false},
        {knowhere::metric::IP, "e5m7", false, true},
        {knowhere::metric::IP, "fp16", true, true},
        {knowhere::metric::BM25, "", false, false},
        {knowhere::metric::BM25, "u8", true, false},
        {knowhere::metric::BM25, "u8", false, false},
        {knowhere::metric::BM25, "u4_lut", false, false},
    }));
    CAPTURE(metric, quant, h2, refine);
    std::vector<int> topics;
    auto train = GenTopicDataSet(512, topics);
    const size_t rows = train->GetRows();
    // Cover both sparse and dense adaptive reverse-map storage.
    const size_t stride = quant.empty() ? 17 : 3;
    const size_t public_rows = stride * rows + 19;
    std::vector<int32_t> public_ids(rows);
    for (size_t i = 0; i < rows; ++i) {
        // Non-monotonic input mapping exercises composition, not bitmap rank.
        public_ids[i] = stride * ((17 * i) % rows) + 2;
    }
    train->SetIdMapData(knowhere::IdMapData::FromIds(public_ids.data(), rows, public_rows));
    auto query = knowhere::GenDataSet(3, train->GetDim(), train->GetTensor());
    query->SetIsSparse(true);
    query->SetIsOwner(false);
    knowhere::Json build{{knowhere::meta::DIM, train->GetDim()},
                         {knowhere::meta::METRIC_TYPE, metric},
                         {knowhere::indexparam::INVERTED_INDEX_ALGO, "SINDI"},
                         {knowhere::meta::BM25_K1, 1.2},
                         {knowhere::meta::BM25_B, 0.75},
                         {knowhere::meta::BM25_AVGDL, 100},
                         {"sindi_window_size", 4096}};
    if (!quant.empty()) {
        build["quant_type"] = quant;
    }
    if (refine) {
        build["refine"] = true;
    }
    auto search = build;
    search[knowhere::meta::TOPK] = 20;
    search["drop_ratio_search"] = 0;
    search["sindi_ip_filter_threshold"] = 1.0;
    search["sindi_bm25_filter_threshold"] = 1.0;
    const auto type = knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto base = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(base.Build(train, build) == knowhere::Status::success);
    build["sindi_doc_reorder"] = "bp_kmeans";
    build["sindi_h2"] = h2;
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
    REQUIRE(index.Build(train, build) == knowhere::Status::success);
    REQUIRE(index.LogicalCount().value() == public_rows);
    REQUIRE(index.ValidCount().value() == rows);
    const auto& map = index.Node()->GetIdMap();
    const auto composed = map.InToOutIds();
    REQUIRE(composed.size() == rows);
    bool changed = false;
    for (size_t i = 0; i < rows; ++i) {
        changed |= composed[i] != public_ids[i];
        REQUIRE(map.MapOutToIn(composed[i]) == static_cast<int64_t>(i));
    }
    REQUIRE(changed);
    REQUIRE_FALSE(index.IsRowValid(public_rows - 1).value());
    // Repeated finalization must not apply the permutation twice.
    REQUIRE(index.Node()->FinalizeIdMap() == knowhere::Status::success);
    REQUIRE(index.Node()->GetIdMap().InToOutIds().data() == composed.data());

    knowhere::BinarySet binary;
    REQUIRE(index.Serialize(binary) == knowhere::Status::success);
    REQUIRE(ReadU32(binary.GetByName(type)) == 1);
    const auto public_order = FindSection(binary.GetByName(type), InvertedIndexSectionType::SINDI_DOC_ORDER);
    REQUIRE(public_order);
    REQUIRE(ReadU32(binary.GetByName(type), public_order->offset) == 1);
    const auto public_ids_offset = public_order->offset + 2 * sizeof(uint32_t) + sizeof(uint64_t);
    REQUIRE_FALSE(index.InspectLoadRequirements(binary, build).value().needs_external_validity);
    auto validity = index.ExportValidity().value().value();
    const knowhere::LoadOptions options{.validity = knowhere::ValidityView{validity.packed_bits.data(),
                                                                           validity.packed_bits.size(),
                                                                           validity.logical_row_count}};

    const auto check = [&](const auto& reference, const auto& actual_index) {
        REQUIRE(actual_index.LogicalCount().value() == public_rows);
        REQUIRE(actual_index.ValidCount().value() == rows);
        // Only public row 2 is visible in the three-bit prefix, even when no bits are set.
        const std::pair<size_t, int> filters[] = {
            {public_rows, 0}, {3, 0}, {public_rows, 50}, {public_rows / 2, 99}, {public_rows, 100}};
        for (const auto& [visible, excluded_percent] : filters) {
            CAPTURE(visible, excluded_percent);
            std::vector<uint8_t> bits((visible + 7) / 8, 0);
            size_t excluded = 0;
            for (size_t i = 0; i < visible; ++i) {
                if ((i * 31) % 100 < static_cast<size_t>(excluded_percent)) {
                    bits[i / 8] |= uint8_t{1} << (i % 8);
                    ++excluded;
                }
            }
            knowhere::BitsetView filter(bits.data(), visible, excluded);
            auto expected = reference.Search(query, search, filter);
            auto actual = actual_index.Search(query, search, filter);
            REQUIRE(expected.has_value());
            REQUIRE(actual.has_value());
            const auto expected_scores = AllScores(reference, query, search, filter);
            if (excluded_percent == 100) {
                for (int64_t i = 0; i < actual.value()->GetRows() * actual.value()->GetDim(); ++i) {
                    REQUIRE(actual.value()->GetIds()[i] == -1);
                }
            } else {
                RequireSameResults(*expected.value(), *actual.value(), expected_scores, filter, visible);
            }
            const auto actual_scores = AllScores(actual_index, query, search, filter);
            REQUIRE(expected_scores.size() == actual_scores.size());
            for (size_t q = 0; q < expected_scores.size(); ++q) {
                REQUIRE(expected_scores[q].size() == actual_scores[q].size());
                for (auto [id, score] : expected_scores[q]) {
                    REQUIRE(id < static_cast<int64_t>(visible));
                    REQUIRE(actual_scores[q].count(id) == 1);
                    REQUIRE(Close(score, actual_scores[q].at(id)));
                }
            }
        }
    };

    SECTION("build and reload with or without external validity") {
        check(base, index);
        for (const bool with_validity : {false, true}) {
            auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
            REQUIRE(loaded.Deserialize(binary, build, with_validity ? options : knowhere::LoadOptions{}) ==
                    knowhere::Status::success);
            auto blob = binary.GetByName(type);
            // The loaded IdMap shares the serialized forward array.
            REQUIRE(loaded.Node()->GetIdMap().InToOutIds().data() ==
                    reinterpret_cast<const int32_t*>(blob->data.get() + public_ids_offset));
            check(base, loaded);
            REQUIRE(loaded.ImportValidity(options.validity.value()) == knowhere::Status::success);
            check(base, loaded);
            knowhere::BinarySet saved_again;
            REQUIRE(loaded.Serialize(saved_again) == knowhere::Status::success);
            auto reloaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
            REQUIRE(reloaded.Deserialize(saved_again, build) == knowhere::Status::success);
            REQUIRE(reloaded.LogicalCount().value() == public_rows);
        }
    }

    SECTION("mmap reload preserves public ids and logical NULL tail") {
        char path[] = "/tmp/knowhere_sindi_public_ids_XXXXXX";
        const auto fd = mkstemp(path);
        REQUIRE(fd >= 0);
        close(fd);
        {
            auto blob = binary.GetByName(type);
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(blob->data.get()), blob->size);
        }
        auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(loaded.DeserializeFromFile(path, build) == knowhere::Status::success);
        std::remove(path);
        check(base, loaded);
    }

    SECTION("an IdMap snapshot keeps its serialized bytes alive") {
        knowhere::IdArray snapshot;
        std::weak_ptr<uint8_t[]> backing;
        {
            knowhere::BinarySet bytes;
            REQUIRE(index.Serialize(bytes) == knowhere::Status::success);
            backing = bytes.GetByName(type)->data;
            auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
            REQUIRE(loaded.Deserialize(bytes, build) == knowhere::Status::success);
            snapshot = loaded.Node()->GetIdMap().InToOutIds();
        }
        REQUIRE_FALSE(backing.expired());
        REQUIRE(std::equal(snapshot.data(), snapshot.data() + snapshot.size(), composed.data()));
        snapshot.Clear();
        REQUIRE(backing.expired());
    }

    SECTION("an appendable IdMap retains compact input order") {
        auto growing_map = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(growing_map.Build(train, build, false, knowhere::BuildOptions{.growing = true}) ==
                knowhere::Status::success);
        const auto ids = growing_map.Node()->GetIdMap().InToOutIds();
        REQUIRE(ids.size() == rows);
        for (size_t i = 0; i < rows; ++i) {
            REQUIRE(ids[i] == public_ids[i]);
        }
        check(base, growing_map);
    }

    SECTION("RangeSearch uses the composed iterator IDs") {
        auto range = search;
        range[knowhere::meta::RADIUS] = 0.1;
        auto expected = base.RangeSearch(query, range, knowhere::BitsetView{});
        auto actual = index.RangeSearch(query, range, knowhere::BitsetView{});
        REQUIRE(expected.has_value());
        REQUIRE(actual.has_value());
        for (int64_t q = 0; q < query->GetRows(); ++q) {
            std::map<int64_t, float> expected_scores;
            std::map<int64_t, float> actual_scores;
            for (size_t i = expected.value()->GetLims()[q]; i < expected.value()->GetLims()[q + 1]; ++i) {
                expected_scores.emplace(expected.value()->GetIds()[i], expected.value()->GetDistance()[i]);
            }
            for (size_t i = actual.value()->GetLims()[q]; i < actual.value()->GetLims()[q + 1]; ++i) {
                actual_scores.emplace(actual.value()->GetIds()[i], actual.value()->GetDistance()[i]);
            }
            REQUIRE(expected_scores.size() == actual_scores.size());
            for (auto [id, score] : expected_scores) {
                REQUIRE(actual_scores.count(id) == 1);
                REQUIRE(Close(score, actual_scores.at(id)));
            }
        }
    }

    SECTION("explicit mapping mmap keeps the composed order") {
        char directory[] = "/tmp/knowhere_sindi_map_XXXXXX";
        REQUIRE(mkdtemp(directory) != nullptr);
        auto mmap_options = options;
        mmap_options.mmap = {.search_ids = true, .retrieval_ids = true, .directory = directory};
        for (const bool with_validity : {true, false}) {
            if (!with_validity) {
                mmap_options.validity.reset();
            }
            auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
            REQUIRE(loaded.Deserialize(binary, build, mmap_options) == knowhere::Status::success);
            REQUIRE_FALSE(std::filesystem::is_empty(directory));
            check(base, loaded);
        }
        REQUIRE(std::filesystem::is_empty(directory));
        std::filesystem::remove(directory);
    }

    SECTION("compact order files compose an external nullable bitmap on load") {
        // A validity bitmap describes compact input rows in increasing public-ID order.
        auto sorted_ids = public_ids;
        std::sort(sorted_ids.begin(), sorted_ids.end());
        train->SetIdMapData(knowhere::IdMapData::FromIds(sorted_ids.data(), rows, public_rows));
        auto expected_index =
            knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        auto plain_build = build;
        plain_build["sindi_doc_reorder"] = "none";
        REQUIRE(expected_index.Build(train, plain_build) == knowhere::Status::success);
        train->SetIdMapData(knowhere::IdMapData::FromValidBitmap(validity.packed_bits.data(), public_rows));
        REQUIRE(index.Build(train, build) == knowhere::Status::success);
        check(expected_index, index);
        train->SetIdMapData({});
        auto compact = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(compact.Build(train, build) == knowhere::Status::success);
        knowhere::BinarySet compact_binary;
        REQUIRE(compact.Serialize(compact_binary) == knowhere::Status::success);
        REQUIRE(ReadU32(compact_binary.GetByName(type)) == 1);
        REQUIRE(compact.InspectLoadRequirements(compact_binary, build).value().needs_external_validity);
        auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(loaded.Deserialize(binary, build) == knowhere::Status::success);
        REQUIRE(loaded.Deserialize(compact_binary, build, options) == knowhere::Status::success);
        check(expected_index, loaded);
        // Loading the same payload without a sidecar restores compact row IDs.
        REQUIRE(loaded.Deserialize(compact_binary, build) == knowhere::Status::success);
        REQUIRE_FALSE(loaded.HasValidity().value());
        const auto expected = compact.Search(query, search, {}).value();
        const auto actual = loaded.Search(query, search, {}).value();
        RequireSameResults(*expected, *actual, AllScores(compact, query, search, {}), {}, rows);
    }

    SECTION("conflicting external validity is rejected") {
        auto invalid = validity;
        // Swap a valid ID for a NULL ID without changing the population count.
        invalid.packed_bits[0] ^= 5;
        auto bad_options = options;
        bad_options.validity->data = invalid.packed_bits.data();
        auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(loaded.Deserialize(binary, build, bad_options) != knowhere::Status::success);
        REQUIRE(index.ImportValidity(bad_options.validity.value()) != knowhere::Status::success);
        REQUIRE(index.ExportValidity().value()->packed_bits == validity.packed_bits);
        check(base, index);
    }

    SECTION("duplicate public ids are rejected") {
        auto blob = binary.GetByName(type);
        auto ids = reinterpret_cast<int32_t*>(blob->data.get() + public_ids_offset);
        ids[1] = ids[0];
        auto loaded = knowhere::IndexFactory::Instance().Create<knowhere::sparse_u32_f32>(type, kVersion).value();
        REQUIRE(loaded.Deserialize(binary, build) != knowhere::Status::success);
    }
}
