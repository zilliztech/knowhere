// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/sparse/block_inverted_index.h"
#include "index/sparse/codec/streamvbyte.h"
#include "index/sparse/inverted_index.h"
#include "index/sparse/inverted_index_format.h"
#include "index/sparse/posting_list_seek.h"
#include "index/sparse/searcher/daat_wand.h"
#include "index/sparse/searcher/shared_filter.h"
#include "index/sparse/sparse_index_config.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/sparse_utils.h"

namespace {
using namespace knowhere;

std::vector<uint8_t>
MakeFilterMask(size_t rows, const std::vector<uint32_t>& ids, size_t offset = 0) {
    std::vector<uint8_t> bits((rows + offset + 7) / 8, 0xff);
    for (auto id : ids) {
        bits[(id + offset) / 8] &= ~(1U << ((id + offset) % 8));
    }
    return bits;
}

TEST_CASE("Unfiltered posting seeks match lower_bound across probe and tail boundaries", "[sparse][maxscore-filter]") {
    using sparse::inverted::SeekUnfilteredPosting;
    // From position zero, the probes end at offsets 16, 48, 112, 240 and 496.
    for (size_t n : {0, 1, 16, 17, 18, 48, 49, 50, 112, 113, 114, 240, 241, 242, 496, 497, 498, 2049}) {
        std::vector<uint32_t> ids(n);
        for (size_t i = 0; i < n; ++i) {
            ids[i] = static_cast<uint32_t>(3 * i + i / 7);
        }
        for (size_t pos : {size_t{0}, n / 3, n}) {
            CAPTURE(n, pos);
            auto check = [&](uint32_t target) {
                CAPTURE(target);
                const auto expected = std::lower_bound(ids.begin() + pos, ids.end(), target);
                REQUIRE(SeekUnfilteredPosting(ids, pos, target) == static_cast<size_t>(expected - ids.begin()));
            };
            check(0);
            for (size_t i = pos; i < n; ++i) {
                check(ids[i]);
                check(ids[i] + 1);
            }
            check(UINT32_MAX);
        }
    }
}

TEST_CASE("Sparse bulk scoring distinguishes an omitted threshold from an explicit default", "[sparse][bulk]") {
    SparseInvertedIndexConfig defaults;
    REQUIRE(Config::Load(defaults, Json::object(), PARAM_TYPE::SEARCH) == Status::success);
    REQUIRE_FALSE(defaults.bulk_query_nnz_threshold.has_value());

    for (int threshold : {0, 20, 1000}) {
        SparseInvertedIndexConfig config;
        Json params{{"bulk_query_nnz_threshold", threshold}};
        REQUIRE(Config::Load(config, params, PARAM_TYPE::SEARCH) == Status::success);
        REQUIRE(config.bulk_query_nnz_threshold == threshold);
    }
}

TEST_CASE("Sparse shared filter threshold is configurable per search", "[sparse][maxscore-filter]") {
    SparseInvertedIndexConfig defaults;
    REQUIRE(Config::Load(defaults, Json::object(), PARAM_TYPE::SEARCH) == Status::success);
    REQUIRE_FALSE(defaults.shared_filter_threshold.has_value());

    constexpr uint32_t n = 1000;
    const auto bits = MakeFilterMask(n, {1, 2});
    const BitsetView mask(bits.data(), n, n - 2);
    auto shares_filter = [&](float threshold) {
        SparseInvertedIndexConfig config;
        Json params{{"shared_filter_threshold", threshold}};
        REQUIRE(Config::Load(config, params, PARAM_TYPE::SEARCH) == Status::success);
        return sparse::inverted::SharedFilter(mask, n, config.shared_filter_threshold.value()).shared;
    };
    REQUIRE(shares_filter(0.998f));
    REQUIRE_FALSE(shares_filter(0.999f));
}

TEST_CASE("A zero shared filter threshold preserves unfiltered sparse searches", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    constexpr uint32_t n = 10;
    std::vector<Row> rows(n);
    rows[0] = Row({{0, 1}});
    rows[8] = Row({{0, 9}});
    Row query({{0, 1}});
    auto data = GenDataSet(n, 1, rows.data());
    auto q = GenDataSet(1, 1, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(index.Build(data, Json{{"metric_type", "IP"}, {"dim", 1}, {"inverted_index_algo", "BLOCK_MAX_WAND"}}) ==
            Status::success);
    BitsetView mask;
    mask.set_vector_count(n);
    REQUIRE(mask.empty());
    REQUIRE_FALSE(sparse::inverted::ShouldUseSharedFilter(mask, n, 0.0f));
    for (const auto* algo : {"DAAT_MAXSCORE", "BLOCK_MAX_MAXSCORE", "DAAT_WAND", "BLOCK_MAX_WAND"}) {
        CAPTURE(algo);
        Json params{{"metric_type", "IP"}, {"k", 1}, {"search_algo", algo}, {"shared_filter_threshold", 0.0f}};
        auto result = index.Search(q, params, mask);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == 8);
    }
}

TEST_CASE("Sparse shared filtering respects the threshold and bitmap layout", "[sparse][maxscore-filter]") {
    using sparse::inverted::ShouldUseSharedFilter;
    constexpr uint32_t n = 10000;
    for (uint32_t valid : {9, 10, 11}) {
        std::vector<uint32_t> ids(valid);
        std::iota(ids.begin(), ids.end(), 0);
        const auto bits = MakeFilterMask(n, ids);
        REQUIRE_FALSE(ShouldUseSharedFilter(BitsetView(bits.data(), n), n));
        BitsetView counted(bits.data(), n, n - valid);
        REQUIRE(ShouldUseSharedFilter(counted, n) == (valid <= 10));
        REQUIRE_FALSE(ShouldUseSharedFilter(counted, n + 1));

        std::vector<int32_t> mapping(n);
        std::iota(mapping.rbegin(), mapping.rend(), 0);
        IdArray out;
        out.SetType(IdArray::Type::ARRAY);
        out.Set(mapping.data(), n);
        counted.set_out_ids(out, n);
        REQUIRE_FALSE(ShouldUseSharedFilter(counted, n, 0.0f));
    }

    // The last survivor disappears when both operands are rounded to float.
    constexpr uint32_t large = (1U << 24) + 1;
    const auto bits = MakeFilterMask(large, {0});
    const BitsetView mask(bits.data(), large, large - 1);
    REQUIRE(mask.filter_ratio() == 1.0f);
    REQUIRE(ShouldUseSharedFilter(mask, large));
    REQUIRE_FALSE(ShouldUseSharedFilter(mask, large, 1.0f));
}

TEST_CASE("Sparse search scopes filtering to the current rows without changing the caller mask",
          "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    const auto type = GENERATE(std::string(IndexEnum::INDEX_SPARSE_INVERTED_INDEX),
                               std::string(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC),
                               std::string(IndexEnum::INDEX_SPARSE_WAND), std::string(IndexEnum::INDEX_SPARSE_WAND_CC));
    CAPTURE(type);
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    REQUIRE_FALSE(index.Node()->NeedBitsetExactCount());
    Row rows[] = {Row({{0, 1}}), Row({{0, 2}}), Row({{0, 3}})};
    Row query({{0, 1}});
    auto data = GenDataSet(3, 1, rows);
    auto q = GenDataSet(1, 1, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    REQUIRE(index.Build(data, Json{{"metric_type", "IP"}, {"dim", 1}}) == Status::success);

    const uint8_t bits = 0x08;
    BitsetView shifted(&bits, 4);
    shifted.set_id_offset(1);
    for (auto mask : {shifted, BitsetView(&bits, 2), BitsetView(&bits, 2, 0)}) {
        const auto prepared = index.Node()->PrepareBitset(mask);
        REQUIRE(prepared.has_value());
        REQUIRE(prepared.value().bitset.has_known_count() == mask.has_known_count());
        for (float threshold : {0.0f, 1.0f}) {
            Json params{{"metric_type", "IP"}, {"k", 1}, {"shared_filter_threshold", threshold}};
            const auto result = index.Search(q, params, mask);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetIds()[0] == 1);
        }
        REQUIRE(mask.size() == mask.num_bits());
        REQUIRE(mask.has_known_count() == prepared.value().bitset.has_known_count());
    }
}

TEST_CASE("Sparse lazy iterators keep exclusions for rows appended before the first read",
          "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    const auto type =
        GENERATE(std::string(IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC), std::string(IndexEnum::INDEX_SPARSE_WAND_CC));
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    Row initial({{0, 1}}), appended({{0, 9}}), query({{0, 1}});
    auto dataset = [](Row& row) {
        auto data = GenDataSet(1, 1, &row);
        data->SetIsSparse(true);
        return data;
    };
    Json params{{"metric_type", "IP"}, {"dim", 1}};
    REQUIRE(index.Build(dataset(initial), params) == Status::success);
    const uint8_t bits = 0x02;
    const BitsetView mask(&bits, 2);
    auto iterators = index.AnnIterator(dataset(query), params, mask, false);
    REQUIRE(iterators.has_value());
    REQUIRE(index.Add(dataset(appended), params) == Status::success);
    auto it = iterators.value().at(0);
    REQUIRE(it->HasNext().value());
    REQUIRE(it->Next().value().first == 0);
    REQUIRE_FALSE(it->HasNext().value());
}

TEST_CASE("Block MaxScore keeps scaled block bounds out of the posting score", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    const auto codec = GENERATE(std::string(""), std::string("block_adaptive"));
    Row rows[] = {Row({{0, 3.0f}}), Row({{0, 1.87500036f}, {1, 1.125f}}), Row({{1, 1.875f}})};
    Row query({{0, 1}, {1, 1}});
    auto data = GenDataSet(3, 2, rows);
    auto q = GenDataSet(1, 2, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    Json build{{"metric_type", "IP"},
               {"dim", 2},
               {"quant_type", "fp32"},
               {"inverted_index_algo", "BLOCK_MAX_MAXSCORE"},
               {"inverted_index_codec", codec}};
    REQUIRE(index.Build(data, build) == Status::success);
    const uint8_t bits = 0x04;
    for (int bulk_threshold : {0, 20}) {
        Json params{{"metric_type", "IP"},
                    {"k", 1},
                    {"dim_max_score_ratio", 1.05f},
                    {"bulk_query_nnz_threshold", bulk_threshold},
                    {"shared_filter_threshold", 0.0f}};
        for (auto mask : {BitsetView{}, BitsetView(&bits, 3)}) {
            CAPTURE(codec, bulk_threshold, mask.num_bits());
            const auto result = index.Search(q, params, mask);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetIds()[0] == 1);
            REQUIRE(result.value()->GetDistance()[0] == 1.87500036f + 1.125f);
        }
    }
}

TEST_CASE("Shared filter advances across empty words and partial tails", "[sparse][maxscore-filter]") {
    const std::vector<uint32_t> ids{0, 1, 7, 8, 63, 64, 65, 127, 511, 512, 513, 4095, 4096, 8193};
    for (size_t n : {1, 63, 64, 65, 512, 513, 4096, 8193, 8194, 16003}) {
        for (size_t offset : {0, 5, 64}) {
            const std::vector<uint32_t> visible(ids.begin(), std::lower_bound(ids.begin(), ids.end(), n));
            auto bits = MakeFilterMask(n, visible, offset);
            // Non-excluded padding bits must never be returned.
            if ((n + offset) % 8 != 0) {
                bits.back() &= (1U << ((n + offset) % 8)) - 1;
            }
            BitsetView mask(bits.data(), n + offset, n - visible.size());
            mask.set_id_offset(offset);
            mask.set_vector_count(n);
            const sparse::inverted::SharedFilter filter(mask, n, 0.0f);
            REQUIRE(filter.bounds.lower_bound == visible.front());
            REQUIRE(filter.bounds.upper_bound == visible.back() + 1);
            for (size_t i = 0; i <= n + 1; ++i) {
                const auto it = std::lower_bound(visible.begin(), visible.end(), i);
                const auto expected = it == visible.end() ? filter.bounds.upper_bound : *it;
                REQUIRE(filter.advance(i) == expected);
            }
        }
    }
    const sparse::inverted::SharedFilter empty({}, 0);
    REQUIRE(empty.advance(0) == 0);
}

TEST_CASE("Shared Block cursors skip posting blocks outside the filter bounds", "[sparse][maxscore-filter]") {
    using namespace sparse::inverted;
    struct CountingCodec : StreamVByteBlockCodec {
        mutable size_t decodes = 0;

        const uint8_t*
        decode(const uint8_t* in, uint32_t* out, size_t n) const override {
            ++decodes;
            return StreamVByteBlockCodec::decode(in, out, n);
        }
    };
    constexpr uint32_t n = 2048;
    using Row = sparse::SparseRow<float>;
    std::vector<Row> rows(n);
    for (uint32_t i = 0; i <= 1002; ++i) {
        rows[i] = Row({{0, 1}});
    }
    const auto codec = std::make_shared<CountingCodec>();
    BlockInvertedIndex<float, float, IndexScorerType::IP> index(codec);
    index.set_build_scorer(IndexScorerConfig{IndexScorerType::IP, {}});
    REQUIRE(index.add(rows.data(), rows.size(), 1) == Status::success);
    codec->decodes = 0;
    const auto tail = MakeFilterMask(n, {n - 1});
    const SharedFilter exhausted(BitsetView(tail.data(), n, n - 1), n);
    REQUIRE(exhausted.shared);
    REQUIRE_FALSE(exhausted.posting_cursor(index, 0).valid());
    REQUIRE(codec->decodes == 0);

    const auto bits = MakeFilterMask(n, {1000, 1002});
    const SharedFilter filter(BitsetView(bits.data(), n, n - 2), n);
    REQUIRE(filter.shared);
    auto cursor = filter.posting_cursor(index, 0);
    REQUIRE(cursor.vec_id() == 1000);
    REQUIRE(codec->decodes == 1);
    cursor.next_unfiltered();
    REQUIRE(cursor.vec_id() == 1001);  // Only the shared iterator checks the mask.

    // WAND must advance the final match before asking the bitmap for another candidate.
    IPIndexScorer scorer;
    std::vector<DaatWandSearcher<decltype(index)>::Cursor> cursors;
    cursors.push_back({filter.posting_cursor(index, 0), scorer.dim_scorer(1.0f), 1.0f, 1.0f});
    SparseHeap topk(2);
    RunSharedWand<IndexScorerType::IP, false>(filter, cursors, BM25ScoringContext({}, scorer), topk);
    REQUIRE(topk.Full());
    REQUIRE_FALSE(cursors.front().valid());

    // Advancing past the last accepted ID at a block boundary must not decode the next block.
    const auto end = static_cast<uint32_t>(codec->block_size());
    const auto prefix = MakeFilterMask(n, {0, end - 1});
    const SharedFilter bounded(BitsetView(prefix.data(), n, n - 2), n);
    REQUIRE(bounded.shared);
    codec->decodes = 0;
    auto bounded_cursor = bounded.posting_cursor(index, 0);
    bounded_cursor.next_geq_unfiltered(end - 1);
    REQUIRE(bounded_cursor.vec_id() == end - 1);
    bounded_cursor.next_unfiltered();
    REQUIRE_FALSE(bounded_cursor.valid());
    REQUIRE(codec->decodes == 1);
}

TEST_CASE("DAAT WAND and MaxScore use the same configured dimension bound", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    constexpr uint32_t n = 3000;
    std::vector<Row> rows(n);
    rows[0] = Row({{0, 1}, {1, 20}});
    rows[1] = Row({{0, 1}, {1, 19}});
    Row query({{0, 1}});
    auto data = GenDataSet(n, 2, rows.data());
    auto q = GenDataSet(1, 2, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    Json build{{"metric_type", "BM25"}, {"dim", 2},           {"bm25_k1", 1.2},
               {"bm25_b", 0.75},        {"bm25_avgdl", 20.0}, {"inverted_index_algo", "DAAT_WAND"}};
    REQUIRE(index.Build(data, build) == Status::success);

    // With a single list, both DAAT algorithms use the same stopping condition.
    // At query avgdl 40 the first hit scores between 1.05 and 1.3 times the stored maximum.
    for (const auto& ids : {std::vector<uint32_t>{0, 1}, std::vector<uint32_t>{0, 1, 2, 3, 4}}) {
        const auto bits = MakeFilterMask(n, ids);
        const BitsetView mask(bits.data(), n);
        for (const auto ratio : {1.05f, 1.3f}) {
            CAPTURE(ids, ratio);
            Json search{{"metric_type", "BM25"},
                        {"k", 1},
                        {"bm25_avgdl", 40.0},
                        {"dim_max_score_ratio", ratio},
                        {"search_algo", "DAAT_MAXSCORE"}};
            const auto maxscore = index.Search(q, search, mask);
            REQUIRE(maxscore.has_value());
            search["search_algo"] = "DAAT_WAND";
            const auto wand = index.Search(q, search, mask);
            REQUIRE(wand.has_value());
            REQUIRE(wand.value()->GetIds()[0] == maxscore.value()->GetIds()[0]);
            REQUIRE(wand.value()->GetDistance()[0] == Catch::Approx(maxscore.value()->GetDistance()[0]));
        }
    }
}

TEST_CASE("BM25 calibrates unweighted maxima before applying query weights", "[sparse][maxscore-filter][avgdl]") {
    using namespace sparse::inverted;
    RowSumsStorage lengths;
    lengths.set_raw({44, 60, 1000});
    for (float k1 : {0.0f, 1.2f, 2.0f}) {
        for (float b : {0.0f, 0.75f, 1.0f}) {
            const BM25IndexScorer build(k1, b, 10.0f, lengths);
            for (float avgdl : {5.0f, 10.0f, 11.0f, 20.0f, 1000.0f}) {
                const BM25IndexScorer search(k1, b, avgdl, lengths);
                const ScoreUpperBound bound(1.0f, search.config(), 10.0f);
                for (float weight : {0.12f, 1.1f, 3.0f}) {
                    const auto score = search.dim_scorer(weight);
                    for (uint32_t id = 0; id < lengths.size(); ++id) {
                        for (float tf : {1.0f, 15.0f, 44.0f}) {
                            CAPTURE(k1, b, avgdl, weight, id, tf);
                            const float m = build.vec_score(id, tf);
                            const float upper = bound(m, weight);
                            REQUIRE(upper >= score(id, tf));
                            const double r = k1 * b > 0 ? std::min(1.0, 10.0 / avgdl) : 1.0;
                            REQUIRE(upper == Catch::Approx(weight * m / (r + (1 - r) * m / (1 + k1))).epsilon(4e-6));
                        }
                    }
                }
            }
        }
    }

    const BM25IndexScorer search(1.2f, 0.75f, 20.0f, lengths);
    const ScoreUpperBound bound(1.0f, search.config(), 10.0f);
    REQUIRE(bound(0.0f, 2.0f) == 0.0f);
    REQUIRE(bound(1.0f, 0.0f) == 0.0f);
    // The configured ratio scales the corrected bound, not the stored maximum.
    for (float ratio : {0.5f, 0.999999f, 1.3f}) {
        REQUIRE(ScoreUpperBound(ratio, search.config(), 10.0f)(0.5f, 2.0f) == ratio * bound(0.5f, 2.0f));
    }
    REQUIRE(ScoreUpperBound(1.05f, IPIndexScorer().config(), 1.0f)(0.5f, 2.0f) == 1.05f);
}

TEST_CASE("BM25 corrects bounds for avgdl before applying dim_max_score_ratio", "[sparse][maxscore-filter][avgdl]") {
    using Row = sparse::SparseRow<float>;
    // Short documents searched with a much longer average raise every score well above its
    // stored maximum. Scaling the stored value alone would prune hits even just below 1.
    constexpr uint32_t n = 6000, terms = 3, k = 10;
    std::mt19937 rng(2077);
    std::vector<Row> rows(n);
    for (auto& row : rows) {
        std::vector<std::pair<uint32_t, float>> values;
        for (uint32_t term = 0; term < terms; ++term) {
            if (rng() % 2 == 0) {
                values.emplace_back(term, 1);
            }
        }
        values.emplace_back(terms, 10 + rng() % 20);
        row = Row(values);
    }
    auto data = GenDataSet(n, terms + 1, rows.data());
    data->SetIsSparse(true);
    const auto make = [&](const std::string& algo) {
        auto index =
            IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
        Json build{{"metric_type", "BM25"}, {"dim", terms + 1}, {"bm25_k1", 1.2}, {"bm25_b", 0.75}};
        // SINDI keeps this configured average, the others replace it with the measured mean.
        build.update(Json{{"bm25_avgdl", 20.0}, {"inverted_index_algo", algo}, {"sindi_window_size", 1024}});
        REQUIRE(index.Build(data, build) == Status::success);
        return index;
    };
    const auto reference = make("DAAT_MAXSCORE");
    const std::string algo = GENERATE("DAAT_MAXSCORE", "DAAT_WAND", "BLOCK_MAX_MAXSCORE", "BLOCK_MAX_WAND", "SINDI");
    const auto index = make(algo);
    for (Row query : {Row({{0, 1}}), Row({{0, 0.7f}, {1, 1.1f}, {2, 1.4f}})}) {
        auto q = GenDataSet(1, terms + 1, &query);
        q->SetIsSparse(true);
        q->SetIsOwner(false);
        Json search{{"metric_type", "BM25"}, {"k", k}, {"bm25_avgdl", 100.0}, {"search_algo", "TAAT_NAIVE"}};
        const auto exact = reference.Search(q, search, nullptr);
        REQUIRE(exact.has_value());
        search["search_algo"] = algo;
        for (float ratio : {0.999999f, 1.0f, 1.3f}) {
            search["dim_max_score_ratio"] = ratio;
            const auto result = index.Search(q, search, nullptr);
            REQUIRE(result.has_value());
            for (uint32_t i = 0; i < k; ++i) {
                CAPTURE(algo, query.size(), ratio, i);
                REQUIRE(result.value()->GetDistance()[i] ==
                        Catch::Approx(exact.value()->GetDistance()[i]).epsilon(1e-5));
            }
        }
    }
}

TEST_CASE("Adaptive BM25 bulk scoring keeps later hits when the query avgdl increases",
          "[sparse][maxscore-filter][avgdl][bulk]") {
    using Row = sparse::SparseRow<float>;
    // The stored maxima use the measured average, about 24. At 100 the first window already
    // scores above their sum, so uncorrected bounds would stop before the last ten rows.
    constexpr uint32_t n = 10000, terms = 4, k = 10;
    std::vector<Row> rows(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float filler = i < n - k ? 10 + i % 21 : 8;
        rows[i] = Row({{0, 1}, {1, 1}, {2, 1}, {3, 1}, {terms, filler}});
    }
    Row query({{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    auto data = GenDataSet(n, terms + 1, rows.data());
    auto q = GenDataSet(1, terms + 1, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    q->SetIsOwner(false);
    const auto codec = GENERATE("block_streamvbyte", "block_adaptive");
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    const Json build{{"metric_type", "BM25"},
                     {"dim", terms + 1},
                     {"bm25_k1", 1.2},
                     {"bm25_b", 0.75},
                     {"bm25_avgdl", 24.0},
                     {"inverted_index_algo", "DAAT_MAXSCORE"},
                     {"inverted_index_codec", codec}};
    REQUIRE(index.Build(data, build) == Status::success);
    for (int threshold : {-1, 0, 20}) {
        CAPTURE(codec, threshold);
        Json search{{"metric_type", "BM25"}, {"k", k}, {"bm25_avgdl", 100.0}, {"search_algo", "DAAT_MAXSCORE"}};
        if (threshold >= 0) {
            search["bulk_query_nnz_threshold"] = threshold;
        }
        const auto hits = index.Search(q, search, nullptr);
        REQUIRE(hits.has_value());
        std::vector<int64_t> ids(hits.value()->GetIds(), hits.value()->GetIds() + k);
        std::sort(ids.begin(), ids.end());
        for (uint32_t i = 0; i < k; ++i) {
            REQUIRE(ids[i] == n - k + i);
        }
    }
}

TEST_CASE("BM25 MaxScore allows for rounding when completing a near-tied hit", "[sparse][maxscore-filter][avgdl]") {
    using Row = sparse::SparseRow<float>;
    // Adding the two small terms to 4 individually rounds up twice. Adding their
    // sum to 4 rounds up only once, which ties the first hit and would prune ID 1.
    std::vector<Row> rows{Row({{0, 1}, {4, 2}}), Row({{1, 1}, {2, 1}, {3, 1}})};
    Row query({{0, std::nextafter(4.0f, 5.0f)}, {1, 4}, {2, 3.5e-7f}, {3, 3.5e-7f}});
    auto data = GenDataSet(2, 5, rows.data());
    auto q = GenDataSet(1, 5, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    Json params{{"metric_type", "BM25"},
                {"dim", 5},
                {"bm25_k1", 1},
                {"bm25_b", 0.5},
                {"bm25_avgdl", 3},
                {"inverted_index_algo", "BLOCK_MAX_MAXSCORE"},
                {"k", 1}};
    REQUIRE(index.Build(data, params) == Status::success);
    for (auto algo : {"TAAT_NAIVE", "DAAT_MAXSCORE", "BLOCK_MAX_MAXSCORE"}) {
        CAPTURE(algo);
        params["search_algo"] = algo;
        const auto hits = index.Search(q, params, BitsetView{});
        REQUIRE(hits.has_value());
        REQUIRE(hits.value()->GetIds()[0] == 1);
    }
}

TEST_CASE("Sparse pruning scales BM25 bounds when the query avgdl increases", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    const auto storage = GENERATE(std::string("Block"), std::string("Flatten"), std::string("Growable"));
    CAPTURE(storage);
    constexpr uint32_t n = 160000;
    std::vector<Row> rows(n);
    Row query;
    Json params{{"metric_type", "BM25"}, {"k", 1}, {"bm25_avgdl", 21.0}};
    SECTION("MaxScore needs a non-essential term after the first batch of 128 eligible rows") {
        rows[0] = Row({{0, 10}, {2, 10}});
        rows[128] = Row({{0, 1}, {1, 1}, {2, 18}});
        query = Row({{0, 1}, {1, 0.94f}});
    }
    SECTION("The later document wins only at the longer search average") {
        // At avgdl 20 the second term contributes at most 1.10. At 40 it scores
        // 1.66, beating the first document's 1.58 even with the default 1.05 margin.
        rows[0] = Row({{0, 1}, {2, 3}});
        rows[128] = Row({{1, 1}, {2, 59}});
        query = Row({{0, 1}, {1, 2}});
        params["bm25_avgdl"] = 40.0;
    }
    SECTION("A low-scoring block needs a larger correction than its whole list") {
        rows[0] = Row({{0, 1}, {2, 3}});
        for (uint32_t i = 1; i < 128; ++i) {
            rows[i] = Row({{1, 1}, {2, 399}});
        }
        rows[128] = Row({{1, 1}, {2, 59}});
        // The filtered last posting sets the term maximum near saturation. Applying
        // its small growth factor to the previous block would drop the true winner.
        rows[129] = Row({{1, 100}});
        query = Row({{0, 1}, {1, 2}});
        params["bm25_avgdl"] = 40.0;
    }
    SECTION("WAND needs the configured ratio on the block bound of a single term") {
        rows[0] = Row({{0, 1}, {1, 21}});
        rows[128] = Row({{0, 1}, {1, 20}});
        query = Row({{0, 1}});
        params["bm25_avgdl"] = 40.0;
        params["dim_max_score_ratio"] = 1.3f;
    }
    auto data = GenDataSet(n, 3, rows.data());
    auto q = GenDataSet(1, 3, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    const auto type =
        storage == "Growable" ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    Json build{{"metric_type", "BM25"},
               {"dim", 3},
               {"bm25_k1", 1.2},
               {"bm25_b", 0.75},
               {"bm25_avgdl", 20.0},
               {"block_max_block_size", 64},
               {"inverted_index_algo", "BLOCK_MAX_MAXSCORE"},
               {"inverted_index_codec", storage == "Block" ? "block_adaptive" : ""}};
    REQUIRE(index.Build(data, build) == Status::success);
    std::vector<uint32_t> ids(129);
    std::iota(ids.begin(), ids.end(), 0);
    const auto bits = MakeFilterMask(n, ids);
    const BitsetView mask(bits.data(), n);
    params["search_algo"] = "TAAT_NAIVE";
    const auto exact = index.Search(q, params, mask);
    REQUIRE(exact.has_value());
    REQUIRE(exact.value()->GetIds()[0] == 128);
    for (float threshold : {0.999f, 1.0f}) {
        params["shared_filter_threshold"] = threshold;
        auto check = [&](const char* algo, int bulk_threshold) {
            CAPTURE(algo, bulk_threshold, threshold);
            params["search_algo"] = algo;
            params["bulk_query_nnz_threshold"] = bulk_threshold;
            const auto hits = index.Search(q, params, mask);
            REQUIRE(hits.has_value());
            REQUIRE(hits.value()->GetIds()[0] == exact.value()->GetIds()[0]);
            REQUIRE(hits.value()->GetDistance()[0] == Catch::Approx(exact.value()->GetDistance()[0]).epsilon(1e-5));
        };
        check("DAAT_MAXSCORE", 0);
        check("DAAT_MAXSCORE", 1000);
        check("DAAT_WAND", 1000);
        check("BLOCK_MAX_MAXSCORE", 0);
        check("BLOCK_MAX_MAXSCORE", 1000);
        check("BLOCK_MAX_WAND", 1000);
    }
}

TEST_CASE("BM25 WAND retains small terms in bounds and scores", "[sparse][maxscore-filter][avgdl]") {
    using Row = sparse::SparseRow<float>;
    // All lengths equal avgdl and matching TFs are 1. Row 0 sets the threshold, and row 1
    // puts the strong term first in pivot order. Each weak term is below half an FP32 ulp
    // at 4, but together they make row 3 win. Vary query order for shared filtering too.
    constexpr uint32_t weak_count = 80;
    constexpr float weak_weight = 2.2e-7f;
    constexpr uint32_t lead = weak_count + 1;
    constexpr uint32_t filler = lead + 1;
    const uint32_t strong = GENERATE(false, true) ? weak_count : 0;
    std::vector<Row> rows{Row({{lead, 1}, {filler, 127}}), Row({{strong, 1}, {filler, 127}}), Row(weak_count + 1),
                          Row(weak_count + 2)};
    Row query(weak_count + 2);
    for (uint32_t i = 0, j = 0; i <= weak_count; ++i) {
        if (i != strong) {
            rows[2].set_at(j++, i, 1);
        }
        rows[3].set_at(i, i, 1);
        query.set_at(i, i, i == strong ? 4.0f : weak_weight);
    }
    rows[2].set_at(weak_count, filler, 128 - weak_count);
    rows[3].set_at(weak_count + 1, filler, 127 - weak_count);
    query.set_at(lead, lead, 4.000010f);
    auto data = GenDataSet(rows.size(), filler + 1, rows.data());
    auto q = GenDataSet(1, filler + 1, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    const auto codec = GENERATE("block_adaptive", "block_streamvbyte", "");
    Json cfg{{"metric_type", "BM25"},
             {"dim", filler + 1},
             {"bm25_k1", 1.2},
             {"bm25_b", 0.75},
             {"bm25_avgdl", 128},
             {"inverted_index_algo", "BLOCK_MAX_WAND"},
             {"inverted_index_codec", codec}};
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    REQUIRE(index.Build(data, cfg) == Status::success);
    const uint8_t bits = 1u << 2;
    const BitsetView mask(&bits, rows.size(), 1);
    for (const auto* algo : {"DAAT_WAND", "BLOCK_MAX_WAND"}) {
        Json search{{"metric_type", "BM25"}, {"bm25_avgdl", 128}, {"k", 1}, {"search_algo", algo}};
        auto check = [&](const BitsetView& filter, float shared_threshold) {
            search["shared_filter_threshold"] = shared_threshold;
            CAPTURE(strong, codec, algo, shared_threshold, filter.num_bits());
            const auto hits = index.Search(q, search, filter);
            REQUIRE(hits.has_value());
            REQUIRE(hits.value()->GetIds()[0] == 3);
            REQUIRE(hits.value()->GetDistance()[0] == Catch::Approx(4.0 + weak_count * weak_weight).margin(5e-7));
        };
        check(BitsetView{}, 1.0f);
        check(mask, 1.0f);
        check(mask, 0.0f);
        // A loose bound admits the candidate even with FP32 pruning. Scoring must still retain the small terms.
        search["dim_max_score_ratio"] = 1.05f;
        check(mask, 0.0f);
    }
}

TEST_CASE("WAND scores all matching terms after a candidate passes the bounds", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    const auto storage = GENERATE(std::string("Block"), std::string("Flatten"), std::string("Growable"));
    CAPTURE(storage);
    constexpr uint32_t n = 3000;
    std::vector<Row> rows(n);
    Row query;
    Json build{{"dim", 3},
               {"inverted_index_algo", "BLOCK_MAX_WAND"},
               {"inverted_index_codec", storage == "Block" ? "block_adaptive" : ""}};
    Json search{{"k", 1}, {"dim_max_score_ratio", 1.05}};
    SECTION("The last BM25 term pushes the second document above the threshold") {
        build.update(Json{
            {"metric_type", "BM25"}, {"quant_type", "u16"}, {"bm25_k1", 1.2}, {"bm25_b", 0.75}, {"bm25_avgdl", 20.0}});
        search.update(Json{{"metric_type", "BM25"}, {"bm25_k1", 1.2}, {"bm25_b", 0.75}, {"bm25_avgdl", 21.0}});
        rows[0] = Row({{1, 1}, {2, 19}});
        rows[1] = Row({{0, 1}, {1, 1}, {2, 18}});
        rows[2] = Row({{0, 6}});
        query = Row({{0, 0.015f}, {1, 1}});
    }
    SECTION("A large excluded IP posting must not erase the remaining score") {
        build.update(Json{{"metric_type", "IP"}, {"quant_type", "fp32"}});
        search["metric_type"] = "IP";
        const auto first_term = GENERATE(0U, 1U);
        CAPTURE(first_term);
        rows[0] = Row({{first_term, 2}});
        rows[1] = Row({{0, 1}, {1, 10}});
        rows[2] = Row({{0, 1e9f}});
        query = Row({{0, 1}, {1, 1}});
    }
    auto data = GenDataSet(n, 3, rows.data());
    auto q = GenDataSet(1, 3, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    const auto type =
        storage == "Growable" ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    REQUIRE(index.Build(data, build) == Status::success);
    // Allow extra empty rows to exercise posting-side filtering with the same hits.
    for (const auto& ids : {std::vector<uint32_t>{0, 1}, std::vector<uint32_t>{0, 1, 3, 4, 5}}) {
        CAPTURE(ids);
        const auto bits = MakeFilterMask(n, ids);
        const BitsetView mask(bits.data(), n);
        search["search_algo"] = "TAAT_NAIVE";
        const auto exact = index.Search(q, search, mask);
        REQUIRE(exact.has_value());
        REQUIRE(exact.value()->GetIds()[0] == 1);
        for (const auto* algo : {"DAAT_WAND", "BLOCK_MAX_WAND"}) {
            CAPTURE(algo);
            search["search_algo"] = algo;
            const auto hits = index.Search(q, search, mask);
            REQUIRE(hits.has_value());
            REQUIRE(hits.value()->GetIds()[0] == exact.value()->GetIds()[0]);
            REQUIRE(hits.value()->GetDistance()[0] == Catch::Approx(exact.value()->GetDistance()[0]).epsilon(1e-5));
        }
    }
}

TEST_CASE("Shared WAND skips stop at a joining list or block boundary", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    constexpr uint32_t n = 12000;
    std::vector<Row> rows(n);
    for (uint32_t id = 0; id < 256; ++id) {
        rows[id] = Row(id == 140 || id == 200 ? 2 : 1);
        // At 64 only a globally weak list is present. At 128 the strong
        // list returns, but its first 32 postings there are all weak.
        rows[id].set_at(0, id >= 64 && id < 128 ? 1 : 0, id == 0 ? 10.0f : id == 160 ? 30.0f : 1.0f);
    }
    rows[140].set_at(1, 2, 20.0f);
    rows[200].set_at(1, 2, 50.0f);  // Excluded even though it has the highest score.
    Row query(3);
    for (uint32_t i = 0; i < 3; ++i) {
        query.set_at(i, i, 1.0f);
    }
    auto data = GenDataSet(n, 3, rows.data());
    auto q = GenDataSet(1, 3, &query);
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11).value();
    Json build{{"metric_type", "IP"},
               {"dim", 3},
               {"quant_type", "fp32"},
               {"inverted_index_algo", "BLOCK_MAX_WAND"},
               {"block_max_block_size", 32}};
    REQUIRE(index.Build(data, build) == Status::success);
    for (const auto* algo : {"DAAT_WAND", "BLOCK_MAX_WAND"}) {
        Json config{{"metric_type", "IP"}, {"search_algo", algo}, {"k", 1}, {"dim_max_score_ratio", 1.0}};
        for (bool allow_next_block : {false, true}) {
            CAPTURE(algo, allow_next_block);
            std::vector<uint32_t> ids{0, 64, 65, 128, 130, 140, 145, 151, n - 1};
            if (allow_next_block) {
                ids.push_back(160);
            }
            const auto bits = MakeFilterMask(n, ids);
            auto hits = index.Search(q, config, BitsetView(bits.data(), n));
            REQUIRE(hits.has_value());
            REQUIRE(hits.value()->GetIds()[0] == (allow_next_block ? 160 : 140));
            REQUIRE(hits.value()->GetDistance()[0] == (allow_next_block ? 30.0f : 21.0f));
        }
    }
}

TEST_CASE("Filtered MaxScore and WAND match brute force", "[sparse][maxscore-filter]") {
    using Row = sparse::SparseRow<float>;
    const auto [metric, quant_type] = GENERATE(table<std::string, std::string>({
        {"BM25", "u16"},
        {"IP", "fp32"},
        {"IP", "fp16"},
    }));
    const auto [algo, threshold] = GENERATE(table<std::string, int>({
        {"DAAT_MAXSCORE", 0},
        {"DAAT_MAXSCORE", 1000},
        {"BLOCK_MAX_MAXSCORE", 0},
        {"BLOCK_MAX_MAXSCORE", 1000},
        {"DAAT_WAND", 1000},
        {"BLOCK_MAX_WAND", 1000},
    }));
    const auto storage = GENERATE(std::string("Block"), std::string("Flatten"), std::string("Growable"));
    CAPTURE(metric, quant_type, algo, storage);
    constexpr uint32_t n = 400007;
    constexpr uint32_t dim = 33;
    const std::vector<uint32_t> ids = {0, 1, 7, 8, 63, 64, 65, 127, 511, 512, 513, 4095, 4096, n - 9, n - 1};
    std::vector<Row> rows(n);
    for (size_t i = 0; i < n; i += 29) {
        rows[i] = Row(2);
        rows[i].set_at(0, 0, 1.0f);
        rows[i].set_at(1, 1, 1.0f);
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        // ID 64 is allowed but never matches. The last row contains singleton postings.
        if (id == 64) {
            rows[id] = Row(1);
            rows[id].set_at(0, dim - 1, 1.0f);
            continue;
        }
        rows[id] = Row(id == n - 1 ? dim - 1 : 2);
        rows[id].set_at(0, 0, (i + 1) * (metric == "IP" ? 0.25f : 1.0f));
        rows[id].set_at(1, 1, 1.0f);
    }
    std::vector<Row> queries;
    queries.emplace_back(1);
    queries.emplace_back(dim - 1);
    queries[0].set_at(0, 0, 1.0f);
    queries[1].set_at(0, 0, 1.0f);
    for (uint32_t j = 1; j < dim - 1; ++j) {
        rows.back().set_at(j, j, 1.0f);
        queries[1].set_at(j, j, 1.0f);
    }
    // The low-impact second list becomes non-essential after the heap fills.
    queries.emplace_back(2);
    queries.back().set_at(0, 0, 1.25f);
    queries.back().set_at(1, 1, 0.125f);
    auto data = GenDataSet(n, dim, rows.data());
    auto q = GenDataSet(queries.size(), dim, queries.data());
    data->SetIsSparse(true);
    q->SetIsSparse(true);
    Json config{{"metric_type", metric}};
    if (metric == "BM25") {
        config.update(Json{{"bm25_k1", 1.2}, {"bm25_b", 0.75}, {"bm25_avgdl", 25.0}});
    }
    Json build = config;
    build.update(Json{{"dim", dim},
                      {"quant_type", quant_type},
                      {"inverted_index_algo", algo},
                      {"inverted_index_codec", storage == "Block" ? "block_adaptive" : ""}});
    const auto type =
        storage == "Growable" ? IndexEnum::INDEX_SPARSE_INVERTED_INDEX_CC : IndexEnum::INDEX_SPARSE_INVERTED_INDEX;
    auto index = IndexFactory::Instance().Create<sparse_u32_f32>(type, 11).value();
    if (storage == "Growable") {
        auto prefix = GenDataSet(n - 1, dim, rows.data());
        auto tail = GenDataSet(1, dim, &rows.back());
        prefix->SetIsSparse(true);
        tail->SetIsSparse(true);
        REQUIRE(index.Build(prefix, build) == Status::success);
        REQUIRE(index.Add(tail, build) == Status::success);
    } else {
        REQUIRE(index.Build(data, build) == Status::success);
        // An explicit block codec overrides the legacy flat default. Check the
        // actual wire encoding so the two sealed layouts cannot alias silently.
        using namespace sparse::inverted;
        BinarySet binary;
        REQUIRE(index.Serialize(binary) == Status::success);
        const auto blob = binary.GetByName(type);
        REQUIRE(blob != nullptr);
        MemoryIOReader reader(blob->data.get(), blob->size);
        reader.advance(kInvertedIndexHeaderFlagsOffset);
        uint32_t header_flags = 0;
        reader.read(&header_flags, sizeof(header_flags));
        const bool has_merged_block_max = (header_flags & kInvertedIndexHeaderFlagHasMergedBlockMax) != 0;
        reader.seekg(kInvertedIndexFileHeaderSize);
        uint32_t count = 0;
        reader.read(&count, sizeof(count));
        const auto sections = read_section_headers(reader, count);
        const auto* block_max = find_section_header(sections, InvertedIndexSectionType::BLOCK_MAX_SCORES);
        const bool has_block_max = (block_max != nullptr) || has_merged_block_max;
        REQUIRE(has_block_max == (algo == "BLOCK_MAX_MAXSCORE" || algo == "BLOCK_MAX_WAND"));
        const auto* postings = find_section_header(sections, InvertedIndexSectionType::POSTING_LISTS);
        REQUIRE(postings != nullptr);
        reader.seekg(postings->offset);
        uint32_t encoding = 0;
        reader.read(&encoding, sizeof(encoding));
        const auto expected = storage == "Block" ? InvertedIndexEncoding::BLOCK_ADAPTIVE : InvertedIndexEncoding::FLAT;
        REQUIRE(encoding == static_cast<uint32_t>(expected));
    }
    REQUIRE(index.Count() == n);
    config["search_algo"] = algo;

    const auto empty_bits = MakeFilterMask(n, {});
    const auto bits = MakeFilterMask(n, ids);
    // Allow additional empty documents to exercise posting-side filtering
    // with the same exact hits as the sparse mask.
    auto dense_ids = ids;
    for (uint32_t id = 0; id < n; id += 32) {
        if (rows[id].size() == 0) {
            dense_ids.push_back(id);
        }
    }
    const auto dense_bits = MakeFilterMask(n, dense_ids);
    auto shares_filter = [&](const auto& bitmap) {
        BitsetView view(bitmap.data(), n);
        view.count_filtered_bits(0, n);
        return sparse::inverted::ShouldUseSharedFilter(view, n);
    };
    REQUIRE_FALSE(shares_filter(dense_bits));
    REQUIRE(shares_filter(bits));
    // Place two hits across a batch boundary, followed by a whole batch
    // of non-matches and a short final batch containing the best hit.
    constexpr size_t batch = 128;
    std::vector<uint32_t> window_ids(ids.begin(), std::lower_bound(ids.begin(), ids.end(), 4095));
    auto pad_with_empty_rows = [&](size_t length) {
        for (auto id = window_ids.back() + 1; window_ids.size() < length; ++id) {
            if (rows[id].size() == 0) {
                window_ids.push_back(id);
            }
        }
    };
    pad_with_empty_rows(batch - 1);
    window_ids.insert(window_ids.end(), {4095, 4096});
    pad_with_empty_rows(3 * batch);
    window_ids.insert(window_ids.end(), {n - 9, n - 1});
    const auto window_bits = MakeFilterMask(n, window_ids);
    REQUIRE(shares_filter(window_bits));
    const auto shifted_bits = MakeFilterMask(n, ids, 5);
    BitsetView shifted(shifted_bits.data(), n + 5);
    shifted.set_id_offset(5);
    shifted.set_vector_count(n);
    std::vector<int32_t> reverse(n);
    std::iota(reverse.rbegin(), reverse.rend(), 0);
    IdArray out;
    out.SetType(IdArray::Type::ARRAY);
    out.Set(reverse.data(), reverse.size());
    auto reversed_ids = ids;
    for (auto& id : reversed_ids) {
        id = n - id - 1;
    }
    const auto reversed_bits = MakeFilterMask(n, reversed_ids);
    BitsetView mapped(reversed_bits.data(), n);
    mapped.set_out_ids(out, n);
    CAPTURE(threshold);
    config["bulk_query_nnz_threshold"] = threshold;
    for (const size_t k : {3, 20}) {
        config.update(Json{{"k", k}, {"dim_max_score_ratio", 1.05}});
        const auto empty = index.Search(q, config, BitsetView(empty_bits.data(), n));
        REQUIRE(empty.has_value());
        for (size_t i = 0; i < queries.size() * k; ++i) {
            REQUIRE(empty.value()->GetIds()[i] == -1);
        }
        const auto reference = BruteForce::SearchSparse(data, q, config, BitsetView(bits.data(), n));
        REQUIRE(reference.has_value());
        auto check_results = [&](const BitsetView& mask, const Json& params) {
            CAPTURE(k, mask.has_known_count(), mask.id_offset(), mask.has_out_ids());
            const auto hits = index.Search(q, params, mask);
            REQUIRE(hits.has_value());
            for (size_t i = 0; i < queries.size() * k; ++i) {
                const auto id = hits.value()->GetIds()[i];
                REQUIRE(id == reference.value()->GetIds()[i]);
                REQUIRE(id != 64);
                if (id == -1) {
                    REQUIRE(std::isnan(hits.value()->GetDistance()[i]));
                } else {
                    REQUIRE_FALSE(mask.test(id));
                    REQUIRE(hits.value()->GetDistance()[i] ==
                            Catch::Approx(reference.value()->GetDistance()[i]).epsilon(1e-5));
                }
            }
        };
        for (const auto& mask : {BitsetView(bits.data(), n), BitsetView(bits.data(), n, n - ids.size()), shifted,
                                 mapped, BitsetView(dense_bits.data(), n), BitsetView(window_bits.data(), n)}) {
            check_results(mask, config);
        }
        // Switch each mask to the opposite strategy on the same index.
        auto custom = config;
        custom["shared_filter_threshold"] = 0.95f;
        check_results(BitsetView(dense_bits.data(), n), custom);
        custom["shared_filter_threshold"] = 1.0f;
        check_results(BitsetView(bits.data(), n), custom);
    }
}
}  // namespace
