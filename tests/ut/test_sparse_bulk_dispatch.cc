// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "index/sparse/searcher/daat_maxscore.h"

namespace {

using knowhere::BitsetView;
using knowhere::sparse::inverted::IndexScorerType;
using knowhere::sparse::inverted::UseBulkMaxScore;

struct BlockCursor {
    struct {
        uint32_t df;
        uint32_t
        posting_count() const {
            return df;
        }
        uint32_t
        block_maxid(uint32_t) const {
            FAIL("dispatch must not inspect the blocks");
            return 0;
        }
    } index_cursor;
};

TEST_CASE("BM25 bulk dispatch accounts for posting density without overriding explicit thresholds", "[sparse]") {
    constexpr uint32_t rows = 1000000;
    constexpr auto bm25 = IndexScorerType::BM25;
    std::vector<BlockCursor> lists(8, BlockCursor{{1000}});
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows, {}, false, 1.05f));
    CHECK(UseBulkMaxScore(lists, 0, bm25, rows, {}, false, 1.05f));
    lists.back().index_cursor.df = rows;
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows, {}, false, 1.05f));

    lists.assign(8, BlockCursor{{10000}});
    CHECK(UseBulkMaxScore(lists, std::nullopt, bm25, rows, {}, false, 1.05f));
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows, {}, false, 0.9f));
    CHECK_FALSE(UseBulkMaxScore(lists, 20, bm25, rows, {}, false, 1.05f));
    CHECK(UseBulkMaxScore(lists, 8, bm25, rows, {}, false, 1.05f));
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, IndexScorerType::IP, rows, {}, false, 1.05f));

    std::vector<uint8_t> mask(rows / 8, 0xff);
    std::fill_n(mask.begin(), mask.size() / 10, 0);
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows, BitsetView(mask.data(), rows), false, 1.05f));
    const BitsetView filtered(mask.data(), rows, rows * 9 / 10);
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows, filtered, false, 1.05f));
    lists.assign(8, BlockCursor{{rows / 2}});
    CHECK(UseBulkMaxScore(lists, std::nullopt, bm25, rows, filtered, false, 1.05f));
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows, filtered, true, 1.05f));
    auto narrowed = filtered;
    narrowed.set_vector_count(rows / 2);
    CHECK_FALSE(UseBulkMaxScore(lists, std::nullopt, bm25, rows / 2, narrowed, false, 1.05f));
    lists.assign(20, BlockCursor{{1}});
    CHECK(UseBulkMaxScore(lists, std::nullopt, bm25, rows, filtered, true, 1.05f));
    CHECK_FALSE(UseBulkMaxScore(lists, 21, bm25, rows, filtered, true, 1.05f));
}

}  // namespace
