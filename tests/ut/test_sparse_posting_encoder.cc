// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "index/sparse/block_inverted_index.h"
#include "index/sparse/codec/adaptive.h"
#include "index/sparse/codec/maskedvbyte.h"
#include "index/sparse/codec/streamvbyte.h"
#include "index/sparse/compact_posting.h"
#include "index/sparse/flatten_inverted_index.h"
#include "index/sparse/growable_inverted_index.h"
#include "index/sparse/row_sums_storage.h"
#include "io/memory_io.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"

namespace sparse = knowhere::sparse::inverted;

namespace {

std::array<sparse::BlockCodecPtr, 3>
Codecs() {
    return {std::make_shared<sparse::StreamVByteBlockCodec>(), std::make_shared<sparse::MaskedVByteBlockCodec>(),
            std::make_shared<sparse::AdaptiveBlockCodec>()};
}

template <sparse::IndexScorerType Metric, typename Value>
void
RequireRoundTrip(const sparse::BlockCodecPtr& codec, std::span<const uint32_t> ids, std::span<const Value> values,
                 sparse::PostingEncodeWorkspace& workspace) {
    CAPTURE(codec->get_name(), ids.size());
    sparse::EncodePostingList<Metric, Value>(codec, ids, values, workspace);
    const auto first_encoding = workspace.encoded;
    sparse::EncodePostingList<Metric, Value>(codec, ids, values, workspace);
    REQUIRE(workspace.encoded == first_encoding);
    workspace.encoded.resize(workspace.encoded.size() + 16, 0);  // Ordinary decoder's SIMD tail guard.
    using DecodedValue = std::conditional_t<Metric == sparse::IndexScorerType::IP, Value, uint32_t>;
    const uint32_t universe = ids.back() + 1;
    sparse::BlockInvertedIndexCursor<DecodedValue> cursor(codec, workspace.encoded.data(), universe, {});
    for (size_t i = 0; i < ids.size(); ++i) {
        REQUIRE(cursor.vec_id() == ids[i]);
        REQUIRE(cursor.val() == static_cast<DecodedValue>(values[i]));
        cursor.next();
    }
    REQUIRE(cursor.vec_id() == universe);
}

}  // namespace

TEST_CASE("Sparse shared posting encoder round trips block boundaries and reuses workspace",
          "[sparse][posting-encoder]") {
    for (const auto& codec : Codecs()) {
        sparse::PostingEncodeWorkspace workspace;
        // The final singleton also exercises clearing a previously larger output.
        for (const uint32_t count : {1U, 2U, 255U, 256U, 257U, 512U, 513U, 1U}) {
            std::vector<uint32_t> ids(count);
            std::vector<float> floats(count);
            std::vector<knowhere::fp16> halves(count);
            std::vector<uint16_t> shorts(count);
            std::vector<uint32_t> integers(count);
            constexpr std::array<uint32_t, 8> tfs{1,        65535,    16777215,       16777216,
                                                  16777217, 16777218, UINT32_MAX - 1, UINT32_MAX};
            for (size_t i = 0; i < count; ++i) {
                ids[i] = static_cast<uint32_t>(7 + i * 3);
                floats[i] = 0.25F * (i + 1);
                halves[i] = static_cast<knowhere::fp16>(floats[i]);
                shorts[i] = i % 2 == 0 ? 1 : UINT16_MAX;
                integers[i] = tfs[i % tfs.size()];
            }
            RequireRoundTrip<sparse::IndexScorerType::IP, float>(codec, ids, floats, workspace);
            RequireRoundTrip<sparse::IndexScorerType::IP, knowhere::fp16>(codec, ids, halves, workspace);
            RequireRoundTrip<sparse::IndexScorerType::BM25, uint16_t>(codec, ids, shorts, workspace);
            RequireRoundTrip<sparse::IndexScorerType::BM25, uint32_t>(codec, ids, integers, workspace);
        }
        const std::array<uint32_t, 1> ids{7};
        for (const uint32_t tf : {1U, 16777216U, 16777217U, 16777218U, UINT32_MAX - 1, UINT32_MAX}) {
            const std::array<uint32_t, 1> values{tf};
            RequireRoundTrip<sparse::IndexScorerType::BM25, uint32_t>(codec, ids, values, workspace);
        }
    }
}

TEST_CASE("Sparse shared posting encoder preserves singleton wire bytes", "[sparse][posting-encoder]") {
    const auto codec = std::make_shared<sparse::AdaptiveBlockCodec>();
    const std::array<uint32_t, 1> ids{7};
    sparse::PostingEncodeWorkspace workspace;
    const std::array<float, 1> ip{3.5F};
    sparse::EncodePostingList<sparse::IndexScorerType::IP, float>(codec, ids, ip, workspace);
    REQUIRE(workspace.encoded == std::vector<uint8_t>{0x80, 7, 0, 0, 0, 0, 0, 0x60, 0x40});
    for (const auto tf : {1U, 2U, 128U}) {
        const std::array<uint32_t, 1> values{tf};
        sparse::EncodePostingList<sparse::IndexScorerType::BM25, uint32_t>(codec, ids, values, workspace);
        REQUIRE(workspace.encoded == std::vector<uint8_t>{0x80, 7, 0, 0, 0, static_cast<uint8_t>(0x80 | (tf - 1))});
    }
}

TEST_CASE("Sparse shared posting encoder preserves BM25 U16 clamping", "[sparse][posting-encoder]") {
    // U16 TF - 1 promotes to signed int. Preserve the old clamp of -1 to zero,
    // which decodes to TF == 1, without routing the subtraction through float.
    for (const auto& codec : Codecs()) {
        for (const uint32_t count : {1U, 257U}) {
            CAPTURE(codec->get_name(), count);
            std::vector<uint32_t> ids(count);
            for (uint32_t i = 0; i < count; ++i) {
                ids[i] = i;
            }
            const std::vector<uint16_t> values(count, 0);
            sparse::PostingEncodeWorkspace workspace;
            sparse::EncodePostingList<sparse::IndexScorerType::BM25, uint16_t>(codec, ids, values, workspace);
            workspace.encoded.resize(workspace.encoded.size() + 16, 0);
            sparse::BlockInvertedIndexCursor<uint32_t> cursor(codec, workspace.encoded.data(), count, {});
            for (uint32_t i = 0; i < count; ++i) {
                REQUIRE(cursor.vec_id() == i);
                REQUIRE(cursor.val() == 1);
                cursor.next();
            }
            REQUIRE(cursor.vec_id() == count);
        }
    }
}

TEST_CASE("Sparse ordinary BM25 build preserves quantized U32 term frequencies", "[sparse][posting-encoder]") {
    // Each input is representable as f32. Re-converting integer TF - 1 through f32
    // loses one at 16777218 and can wrap UINT32_MAX back to zero during decoding.
    constexpr std::array<float, 5> raw_tfs{1.0F, 65535.0F, 16777216.0F, 16777218.0F, 4294967296.0F};
    for (const auto& codec : Codecs()) {
        for (const uint32_t count : {1U, 257U}) {
            for (const float tf : raw_tfs) {
                CAPTURE(codec->get_name(), count, tf);
                std::vector<knowhere::sparse::SparseRow<float>> rows;
                for (uint32_t i = 0; i < count; ++i) {
                    rows.emplace_back(std::vector<std::pair<uint32_t, float>>{{7, tf}});
                }
                sparse::BlockInvertedIndex<float, uint32_t, sparse::IndexScorerType::BM25> index(codec);
                sparse::IndexScorerConfig scorer{};
                scorer.scorer_type = sparse::IndexScorerType::BM25;
                scorer.scorer_params.bm25 = {1.2F, 0.75F, tf};
                index.set_build_scorer(scorer);
                REQUIRE(index.add(rows.data(), rows.size(), 8) == knowhere::Status::success);
                const auto expected_tf = sparse::get_quant_val<float, uint32_t>(tf);
                auto cursor = index.get_dim_plist_cursor(0, {});
                for (uint32_t i = 0; i < count; ++i) {
                    REQUIRE(cursor.vec_id() == i);
                    REQUIRE(cursor.val() == expected_tf);
                    cursor.next();
                }
                REQUIRE(cursor.vec_id() == count);
            }
        }
    }
}

TEST_CASE("Sparse RowSumsStorage compresses document lengths adaptively and round-trips",
          "[sparse][posting-encoder][row-sums]") {
    auto round_trip_check = [](const std::vector<float>& values, sparse::RowSumsStorage::Mode expected_mode) {
        sparse::RowSumsStorage storage;
        storage.compress_from(values);
        REQUIRE(storage.size() == values.size());
        REQUIRE(storage.mode() == expected_mode);
        for (size_t i = 0; i < values.size(); ++i) {
            REQUIRE(storage.get(static_cast<uint32_t>(i)) == values[i]);
        }

        // Serialize and zero-copy deserialize via ROW_SUMS_COMPRESSED format.
        knowhere::MemoryIOWriter writer;
        storage.write_compressed_section(writer);
        std::unique_ptr<uint8_t[]> writer_guard(writer.data());
        REQUIRE(writer.tellg() == storage.compressed_section_size());

        sparse::RowSumsStorage loaded;
        REQUIRE(loaded.load_compressed_section(writer.data(), writer.tellg(), static_cast<uint32_t>(values.size())) ==
                knowhere::Status::success);
        REQUIRE(loaded.mode() == expected_mode);
        REQUIRE(loaded.byte_size() == storage.byte_size());
        for (size_t i = 0; i < values.size(); ++i) {
            REQUIRE(loaded.get(static_cast<uint32_t>(i)) == values[i]);
        }
        return storage.byte_size();
    };

    SECTION("U8 lossless for short docs with full 8-bit spread") {
        std::vector<float> vals(1024);
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<float>(i % 256);
        }
        const size_t bytes = round_trip_check(vals, sparse::RowSumsStorage::Mode::U8);
        REQUIRE(bytes == vals.size());
    }

    SECTION("U16 lossless for wide 16-bit spread") {
        std::mt19937 rng(42);
        std::uniform_int_distribution<uint32_t> dist(0, 65535);
        std::vector<float> vals(1024);
        for (auto& v : vals) {
            v = static_cast<float>(dist(rng));
        }
        const size_t bytes = round_trip_check(vals, sparse::RowSumsStorage::Mode::U16);
        REQUIRE(bytes == vals.size() * sizeof(uint16_t));
    }

    SECTION("RowGroupPacked beats Float32 on >16-bit clustered lengths and constant groups") {
        // 4 groups of 256 + 17 tail docs with values > 65535 (cannot fit in flat U16):
        // group 0: constant 70000 (0 bits/doc), groups 1..3: values in [80000, 80063] (6 bits/doc).
        std::vector<float> vals(256 * 4 + 17);
        for (size_t i = 0; i < 256; ++i) {
            vals[i] = 70000.0F;
        }
        for (size_t i = 256; i < vals.size(); ++i) {
            vals[i] = static_cast<float>(80000 + (i % 64));
        }
        const size_t bytes = round_trip_check(vals, sparse::RowSumsStorage::Mode::RowGroupPacked);
        REQUIRE(bytes < vals.size());  // Strictly smaller than 1 byte/doc while lossless over >16-bit values!

        // Under 16-bit max, lossless mode prefers flat U16 for single-load prefetchable DAAT lookups.
        std::vector<float> sub16(256 * 4 + 17, 500.0F);
        for (size_t i = 256; i < sub16.size(); ++i) {
            sub16[i] = static_cast<float>(1000 + (i % 64));
        }
        round_trip_check(sub16, sparse::RowSumsStorage::Mode::U16);
    }

    SECTION("Float32 fallback for fractional values") {
        const std::vector<float> vals{1.5F, 2.25F, 10.75F, 0.0F};
        const size_t bytes = round_trip_check(vals, sparse::RowSumsStorage::Mode::Float32);
        REQUIRE(bytes == vals.size() * sizeof(float));
    }

    SECTION("resize_raw preserves earlier values and move resets source") {
        sparse::RowSumsStorage storage;
        storage.resize_raw(3);
        storage.mutable_raw_vector()[0] = 10.0F;
        storage.mutable_raw_vector()[1] = 20.0F;
        storage.mutable_raw_vector()[2] = 30.0F;
        storage.resize_raw(5);
        storage.mutable_raw_vector()[3] = 40.0F;
        storage.mutable_raw_vector()[4] = 50.0F;
        REQUIRE(storage.size() == 5);
        REQUIRE(storage.get(0) == 10.0F);
        REQUIRE(storage.get(1) == 20.0F);
        REQUIRE(storage.get(2) == 30.0F);
        REQUIRE(storage.get(3) == 40.0F);
        REQUIRE(storage.get(4) == 50.0F);

        sparse::RowSumsStorage moved(std::move(storage));
        REQUIRE(moved.size() == 5);
        REQUIRE(storage.empty());
        REQUIRE(storage.byte_size() == 0);
    }

    SECTION("Rejects corrupted ROW_SUMS_COMPRESSED payload") {
        sparse::RowSumsStorage loaded;
        const std::array<uint8_t, 2> tiny{0, 0};
        REQUIRE(loaded.load_compressed_section(tiny.data(), tiny.size(), 10) ==
                knowhere::Status::invalid_serialized_index_type);

        // Bad version.
        const uint32_t bad_ver = (99U << 8) | static_cast<uint32_t>(sparse::RowSumsStorage::Mode::U8);
        std::array<uint8_t, 14> bad_buf{};
        std::memcpy(bad_buf.data(), &bad_ver, sizeof(bad_ver));
        REQUIRE(loaded.load_compressed_section(bad_buf.data(), bad_buf.size(), 10) ==
                knowhere::Status::invalid_serialized_index_type);

        // Invalid mode even when expected_rows == 0.
        const uint32_t bad_mode = (sparse::RowSumsStorage::kSectionFormatVersion << 8) | 0xFFU;
        std::array<uint8_t, 4> bad_mode_buf{};
        std::memcpy(bad_mode_buf.data(), &bad_mode, sizeof(bad_mode));
        REQUIRE(loaded.load_compressed_section(bad_mode_buf.data(), bad_mode_buf.size(), 0) ==
                knowhere::Status::invalid_serialized_index_type);
    }
}

TEST_CASE("Sparse compact posting helpers: fp16 upper bound, SplitEfDimOffsets, interleaved BM25",
          "[sparse][posting-encoder][compact]") {
    SECTION("encode_upper_bound_fp16 is a tight conservative upper bound") {
        const std::array<float, 14> samples{
            0.0F,    1e-10F,  1e-5F,    0.0012345F, 0.33333334F, 1.0F,     1.234567F,
            2.1999F, 15.777F, 1024.33F, 65503.9F,   65504.0F,    65504.5F, 1e9F,
        };
        for (const float v : samples) {
            const uint16_t h = sparse::encode_upper_bound_fp16(v);
            const float decoded = sparse::decode_upper_bound_fp16(h);
            REQUIRE(decoded >= v);
            if (v > 1e-4F && v <= 65504.0F) {
                REQUIRE((decoded - v) / v <= 0.002F);
            }
        }
        REQUIRE(sparse::decode_upper_bound_fp16(sparse::encode_upper_bound_fp16(-5.0F)) == 0.0F);
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        REQUIRE(sparse::decode_upper_bound_fp16(sparse::encode_upper_bound_fp16(nan_val)) == 0.0F);
    }

    SECTION("Short BM25 lists fuse tf==1 into gap bit and shrink vs separate codec") {
        const auto codec = std::make_shared<sparse::AdaptiveBlockCodec>();
        // Realistic short posting list with varied gaps and mostly tf==1:
        // separate bitpack needs 12 bits/doc for the outlier gap + TF block, while interleaved needs only 8 bytes.
        const std::vector<uint32_t> ids{5, 18, 2500, 2510, 2515, 2520};
        const std::vector<uint32_t> tfs{1, 1, 2, 1, 1, 1};
        sparse::CompactPostingEncodeWorkspace cws;
        sparse::EncodeCompactPostingList<sparse::IndexScorerType::BM25, uint32_t>(codec, ids, tfs, nullptr, cws);
        const auto header = sparse::parse_compact_posting_header(cws.encoded.data(), codec->block_size(), false);
        REQUIRE(header.count == ids.size());
        REQUIRE(header.nr_blocks == 1);
        REQUIRE(header.tail_interleaved);
        REQUIRE(header.block_max_ids == nullptr);  // Single-block short list omits 4B block_max_id.

        sparse::PostingEncodeWorkspace legacy_ws;
        sparse::EncodePostingList<sparse::IndexScorerType::BM25, uint32_t>(codec, ids, tfs, legacy_ws);
        REQUIRE(cws.encoded.size() < legacy_ws.encoded.size());

        cws.encoded.resize(cws.encoded.size() + 16, 0);
        auto cursor =
            sparse::BlockInvertedIndexCursor<uint32_t>::MakeCompact(codec, cws.encoded.data(), false, 3000U, {});
        for (size_t i = 0; i < ids.size(); ++i) {
            REQUIRE(cursor.vec_id() == ids[i]);
            REQUIRE(cursor.val() == tfs[i]);
            cursor.next();
        }
        REQUIRE_FALSE(cursor.valid());

        // Test reset(lower_bound) and next_geq on single-block list without stored block_max_id.
        {
            auto seek_hit = sparse::BlockInvertedIndexCursor<uint32_t>::MakeCompact(codec, cws.encoded.data(), false,
                                                                                    3000U, {}, 2501U);
            REQUIRE(seek_hit.valid());
            REQUIRE(seek_hit.vec_id() == 2510U);
            REQUIRE(seek_hit.val() == 1U);
            seek_hit.next_geq(2520U);
            REQUIRE(seek_hit.valid());
            REQUIRE(seek_hit.vec_id() == 2520U);
            seek_hit.next_geq(2521U);
            REQUIRE_FALSE(seek_hit.valid());

            auto seek_miss = sparse::BlockInvertedIndexCursor<uint32_t>::MakeCompact(codec, cws.encoded.data(), false,
                                                                                     3000U, {}, 2521U);
            REQUIRE_FALSE(seek_miss.valid());
        }

        // Also test multi-block list with interleaved final partial tail block (256 + 6 = 262 postings).
        std::vector<uint32_t> long_ids(262);
        std::vector<uint32_t> long_tfs(262, 1U);
        for (uint32_t i = 0; i < 256; ++i) {
            long_ids[i] = i * 3U;
            long_tfs[i] = 1U + (i % 4U);
        }
        const std::array<uint32_t, 6> tail_ids{800, 810, 5000, 5012, 5020, 5025};
        const std::array<uint32_t, 6> tail_tfs{1, 1, 3, 1, 1, 1};
        for (size_t i = 0; i < 6; ++i) {
            long_ids[256 + i] = tail_ids[i];
            long_tfs[256 + i] = tail_tfs[i];
        }
        sparse::EncodeCompactPostingList<sparse::IndexScorerType::BM25, uint32_t>(codec, long_ids, long_tfs, nullptr,
                                                                                  cws);
        const auto long_header = sparse::parse_compact_posting_header(cws.encoded.data(), codec->block_size(), false);
        REQUIRE(long_header.nr_blocks == 2);
        REQUIRE(long_header.tail_interleaved);
        cws.encoded.resize(cws.encoded.size() + 16, 0);
        auto long_cursor =
            sparse::BlockInvertedIndexCursor<uint32_t>::MakeCompact(codec, cws.encoded.data(), false, 6000U, {});
        for (size_t i = 0; i < long_ids.size(); ++i) {
            REQUIRE(long_cursor.vec_id() == long_ids[i]);
            REQUIRE(long_cursor.val() == long_tfs[i]);
            long_cursor.next();
        }
        REQUIRE_FALSE(long_cursor.valid());
    }

    SECTION("select_in_word edge cases and SplitEfDimOffsetsView round-trip") {
        // Verify select_in_word across all 64 single-bit positions and dense/alternating masks.
        for (uint32_t bit = 0; bit < 64; ++bit) {
            REQUIRE(sparse::select_in_word(uint64_t{1} << bit, 0) == bit);
        }
        for (uint32_t k = 0; k < 64; ++k) {
            REQUIRE(sparse::select_in_word(~uint64_t{0}, k) == k);
        }
        for (uint32_t k = 0; k < 32; ++k) {
            REQUIRE(sparse::select_in_word(0xAAAAAAAAAAAAAAAAULL, k) == 2U * k + 1U);
            REQUIRE(sparse::select_in_word(0x5555555555555555ULL, k) == 2U * k);
        }

        // Case 1: Mixed two-stream split across multiple 512-dim rank blocks and 64-offset EF sample blocks.
        {
            constexpr uint32_t kDims = 1600;
            constexpr uint8_t kDocBits = 22;
            constexpr uint8_t kValBits = 3;
            std::vector<bool> is_sing(kDims, false);
            std::vector<uint32_t> expect_doc(kDims, 0);
            std::vector<uint32_t> expect_val(kDims, 0);
            std::vector<uint64_t> expect_off(kDims, 0);
            uint32_t nr_sing = 0;
            uint32_t nr_off = 0;
            uint64_t cur_off = 0;
            for (uint32_t i = 0; i < kDims; ++i) {
                if ((i % 5U) != 0U && i != 511 && i != 512 && i != 1024) {
                    is_sing[i] = true;
                    expect_doc[i] = (i * 2654435U) & ((1U << kDocBits) - 1U);
                    expect_val[i] = (i % 8U);
                    ++nr_sing;
                } else {
                    expect_off[i] = cur_off;
                    cur_off += 7ULL + ((i * 37ULL) % 500ULL);
                    ++nr_off;
                }
            }
            const auto hdr = sparse::make_split_ef_dim_offsets_header(nr_sing, nr_off, cur_off, kDocBits, kValBits);
            const auto layout = sparse::SplitEfDimOffsetsLayout::Compute(hdr, kDims);
            REQUIRE(layout.has_value());
            REQUIRE(layout->has_split);
            std::vector<uint8_t> buf(layout->section_bytes, 0);
            {
                sparse::SplitEfDimOffsetsWriter writer(buf.data(), hdr, *layout);
                for (uint32_t i = 0; i < kDims; ++i) {
                    if (is_sing[i]) {
                        writer.append_singleton(i, expect_doc[i], expect_val[i]);
                    } else {
                        writer.append_offset(i, expect_off[i]);
                    }
                }
                writer.finish();
            }
            const sparse::SplitEfDimOffsetsView view(buf.data() + sizeof(sparse::SplitEfDimOffsetsHeader), kDims, hdr,
                                                     *layout);
            REQUIRE(view.valid());
            REQUIRE(view.byte_size() == layout->section_bytes);
            for (uint32_t i = 0; i < kDims; ++i) {
                const auto res = view.lookup(i);
                REQUIRE(res.is_singleton == is_sing[i]);
                if (is_sing[i]) {
                    REQUIRE(res.doc_id == expect_doc[i]);
                    REQUIRE(res.val_payload == expect_val[i]);
                } else {
                    REQUIRE(res.byte_offset == expect_off[i]);
                }
            }
        }

        // Case 2: All-offsets (nr_singletons == 0), including > 32-bit offsets and dense ef_lower_bits == 0.
        for (const bool huge_offsets : {false, true}) {
            constexpr uint32_t kN = 300;
            std::vector<uint64_t> offsets(kN, 0);
            uint64_t cur = 0;
            for (uint32_t i = 0; i < kN; ++i) {
                offsets[i] = cur;
                cur += huge_offsets ? (25000000ULL + (i * 100003ULL)) : (i % 3 == 0 ? 0ULL : 1ULL);
            }
            const uint64_t universe = std::max<uint64_t>(cur, 1ULL);
            const auto hdr = sparse::make_split_ef_dim_offsets_header(0, kN, universe, 0, 0);
            const auto layout = sparse::SplitEfDimOffsetsLayout::Compute(hdr, kN);
            REQUIRE(layout.has_value());
            REQUIRE_FALSE(layout->has_split);
            if (!huge_offsets) {
                REQUIRE(hdr.ef_lower_bits == 0);
            } else {
                REQUIRE(offsets.back() > (uint64_t{1} << 32));
            }
            std::vector<uint8_t> buf(layout->section_bytes, 0);
            {
                sparse::SplitEfDimOffsetsWriter writer(buf.data(), hdr, *layout);
                for (uint32_t i = 0; i < kN; ++i) {
                    writer.append_offset(i, offsets[i]);
                }
                writer.finish();
            }
            const sparse::SplitEfDimOffsetsView view(buf.data() + sizeof(sparse::SplitEfDimOffsetsHeader), kN, hdr,
                                                     *layout);
            for (uint32_t i = 0; i < kN; ++i) {
                const auto res = view.lookup(i);
                REQUIRE_FALSE(res.is_singleton);
                REQUIRE(res.byte_offset == offsets[i]);
            }
        }

        // Case 3: All-singletons (nr_offsets == 0) across BM25 tf==1, IP fp16, and IP fp32 bit widths.
        for (const auto& [doc_bits, val_bits] :
             std::vector<std::pair<uint8_t, uint8_t>>{{1, 0}, {22, 0}, {32, 0}, {20, 16}, {26, 31}}) {
            constexpr uint32_t kN = 130;
            const uint32_t doc_mask = (doc_bits == 32) ? 0xFFFFFFFFU : ((1U << doc_bits) - 1U);
            const uint32_t val_mask = (val_bits == 0) ? 0U : ((1U << val_bits) - 1U);
            const auto hdr = sparse::make_split_ef_dim_offsets_header(kN, 0, 0, doc_bits, val_bits);
            const auto layout = sparse::SplitEfDimOffsetsLayout::Compute(hdr, kN);
            REQUIRE(layout.has_value());
            REQUIRE_FALSE(layout->has_split);
            std::vector<uint8_t> buf(layout->section_bytes, 0);
            {
                sparse::SplitEfDimOffsetsWriter writer(buf.data(), hdr, *layout);
                for (uint32_t i = 0; i < kN; ++i) {
                    const uint32_t doc_id = (i == kN - 1) ? doc_mask : ((i * 7919U) & doc_mask);
                    const uint32_t val_payload = (i == kN - 1) ? val_mask : ((i * 104729U) & val_mask);
                    writer.append_singleton(i, doc_id, val_payload);
                }
                writer.finish();
            }
            const sparse::SplitEfDimOffsetsView view(buf.data() + sizeof(sparse::SplitEfDimOffsetsHeader), kN, hdr,
                                                     *layout);
            for (uint32_t i = 0; i < kN; ++i) {
                const uint32_t expect_doc = (i == kN - 1) ? doc_mask : ((i * 7919U) & doc_mask);
                const uint32_t expect_val = (i == kN - 1) ? val_mask : ((i * 104729U) & val_mask);
                const auto res = view.lookup(i);
                REQUIRE(res.is_singleton);
                REQUIRE(res.doc_id == expect_doc);
                REQUIRE(res.val_payload == expect_val);
            }
        }

        // Case 4: Heavily skewed posting offsets triggering sparse-block overflow in block 0, middle, and final
        // partial block (plus mixed with inline singletons).
        {
            constexpr uint32_t kOff = 10003;  // 156 full 64-offset blocks + 1 partial 19-offset block (157 total).
            constexpr uint32_t kDims = kOff * 2U;
            std::vector<uint64_t> offsets(kOff, 0);
            uint64_t cur = 0;
            for (uint32_t i = 0; i < kOff; ++i) {
                offsets[i] = cur;
                // Inject giant posting lists in block 0 (i=0), middle block 70 (i=4485 and i=4520), and final
                // partial block 156 (i=9990); keep all remaining blocks dense.
                if (i == 0 || i == 4485 || i == 4520 || i == 9990) {
                    cur += 10000000ULL;
                } else {
                    cur += 12ULL;
                }
            }
            const uint64_t universe = cur;
            auto hdr = sparse::make_split_ef_dim_offsets_header(kOff, kOff, universe, 20, 0);
            sparse::EfOverflowBlockCounter counter(hdr.ef_lower_bits, hdr.ef_log_sampling1);
            for (uint64_t off : offsets) {
                counter.observe_offset(off);
            }
            hdr.ef_overflow_blocks = counter.finish();
            // Blocks 0, 70, and 156 exceed kEfSparseBlockSpanBits (3 sparse blocks out of 157).
            REQUIRE(hdr.ef_overflow_blocks == 3U);
            const auto layout = sparse::SplitEfDimOffsetsLayout::Compute(hdr, kDims);
            REQUIRE(layout.has_value());
            REQUIRE(layout->num_pointers1 == 157U);

            std::vector<uint8_t> buf(layout->section_bytes, 0);
            {
                sparse::SplitEfDimOffsetsWriter writer(buf.data(), hdr, *layout);
                for (uint32_t d = 0; d < kDims; ++d) {
                    if ((d & 1U) == 0U) {
                        writer.append_singleton(d, d * 3U, 0);
                    } else {
                        writer.append_offset(d, offsets[d >> 1]);
                    }
                }
                writer.finish();
            }
            const sparse::SplitEfDimOffsetsView view(buf.data() + sizeof(sparse::SplitEfDimOffsetsHeader), kDims, hdr,
                                                     *layout);
            REQUIRE(view.valid());
            REQUIRE(view.ef_overflow_blocks() == 3U);
            for (uint32_t d = 0; d < kDims; ++d) {
                const auto res = view.lookup(d);
                if ((d & 1U) == 0U) {
                    REQUIRE(res.is_singleton);
                    REQUIRE(res.doc_id == d * 3U);
                    REQUIRE(res.val_payload == 0U);
                } else {
                    REQUIRE_FALSE(res.is_singleton);
                    REQUIRE(res.byte_offset == offsets[d >> 1]);
                }
            }
        }

        // Case 5: Empty and invalid header rejection.
        {
            const auto empty_hdr = sparse::make_split_ef_dim_offsets_header(0, 0, 0, 0, 0);
            const auto empty_layout = sparse::SplitEfDimOffsetsLayout::Compute(empty_hdr, 0);
            REQUIRE(empty_layout.has_value());

            sparse::SplitEfDimOffsetsHeader bad_hdr = empty_hdr;
            bad_hdr.nr_singletons = 1;
            bad_hdr.doc_bits = 32;
            bad_hdr.singleton_val_bits = 31;  // 32 + 31 = 63 > 57
            REQUIRE_FALSE(sparse::SplitEfDimOffsetsLayout::Compute(bad_hdr, 1).has_value());

            sparse::SplitEfDimOffsetsHeader bad_overflow_empty = empty_hdr;
            bad_overflow_empty.ef_overflow_blocks = 1;  // non-zero overflow with nr_offsets == 0
            REQUIRE_FALSE(sparse::SplitEfDimOffsetsLayout::Compute(bad_overflow_empty, 0).has_value());

            auto bad_overflow_count = sparse::make_split_ef_dim_offsets_header(0, 100, 10000, 0, 0);
            bad_overflow_count.ef_overflow_blocks = 3;  // num_pointers1 == 2 for 100 offsets
            REQUIRE_FALSE(sparse::SplitEfDimOffsetsLayout::Compute(bad_overflow_count, 100).has_value());

            auto bad_log_sampling = sparse::make_split_ef_dim_offsets_header(0, 100, 10000, 0, 0);
            bad_log_sampling.ef_log_sampling1 = 0;
            REQUIRE_FALSE(sparse::SplitEfDimOffsetsLayout::Compute(bad_log_sampling, 100).has_value());
            bad_log_sampling.ef_log_sampling1 = sparse::kEfLogSampling1 + 1U;
            REQUIRE_FALSE(sparse::SplitEfDimOffsetsLayout::Compute(bad_log_sampling, 100).has_value());
        }
    }

    SECTION("Validated fp16 max_score_per_dim safety checks and fallback") {
        // Safe normal BM25/SPLADE values compress cleanly to fp16 with strict upper-bound guarantee.
        sparse::InvertedIndexMetaData safe_meta;
        safe_meta.resize_max_score_per_dim(5, 0.0F);
        const std::array<float, 5> safe_vals{0.0F, 0.001F, 1.23456F, 2.2F, 65504.0F};
        for (size_t i = 0; i < safe_vals.size(); ++i) {
            safe_meta.max_score_per_dim_[i] = safe_vals[i];
        }
        REQUIRE(safe_meta.compress_max_score_per_dim_fp16_if_safe());
        REQUIRE(safe_meta.has_fp16_max_scores_per_dim());
        REQUIRE(safe_meta.max_score_per_dim_byte_size() == safe_vals.size() * sizeof(uint16_t));
        for (size_t i = 0; i < safe_vals.size(); ++i) {
            const float decoded = safe_meta.get_max_score_per_dim(static_cast<uint32_t>(i));
            REQUIRE(decoded >= safe_vals[i]);
            if (safe_vals[i] > 0.0F) {
                REQUIRE(decoded <= safe_vals[i] * 1.001F);
            }
        }

        // Unsafe values (overflow > 65504, negative, tiny subnormal < 2^-14, +inf, NaN) stay float32.
        for (const float bad : {65505.0F, -0.5F, 1.0e-6F, std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
            sparse::InvertedIndexMetaData unsafe_meta;
            unsafe_meta.resize_max_score_per_dim(2, 0.0F);
            unsafe_meta.max_score_per_dim_[0] = 1.5F;
            unsafe_meta.max_score_per_dim_[1] = bad;
            REQUIRE_FALSE(unsafe_meta.compress_max_score_per_dim_fp16_if_safe());
            REQUIRE_FALSE(unsafe_meta.has_fp16_max_scores_per_dim());
            REQUIRE(unsafe_meta.max_score_per_dim_byte_size() == 2 * sizeof(float));
        }
    }
}

TEST_CASE("BlockInvertedIndex compact skip + merged fp16 block-max + SplitEfDimOffsets + compressed ROW_SUMS",
          "[sparse][posting-encoder][compact]") {
    // Build a BM25 index with:
    //   - 9500 rows (so a high-DF dim has 38 blocks of 256, exercising multi-block skip + merged fp16 block-max)
    //   - many singleton dims (exercising two-stream inline singletons)
    //   - short dims with mostly tf==1 (exercising interleaved short-list fusion)
    constexpr size_t kRows = 9500;
    constexpr uint32_t kHotDim = 0;
    constexpr uint32_t kShortDim = 1;
    constexpr uint32_t kSingletonDimBase = 10;
    constexpr uint32_t kNumSingletons = 200;

    std::vector<knowhere::sparse::SparseRow<float>> rows(kRows);
    for (size_t r = 0; r < kRows; ++r) {
        std::vector<std::pair<uint32_t, float>> elems;
        // Hot dim appears in every row (9500 postings -> 38 blocks of 256).
        elems.emplace_back(kHotDim, static_cast<float>(1 + (r % 5)));
        if (r % 900 == 17) {
            elems.emplace_back(kShortDim, (r % 2700 == 17) ? 2.0F : 1.0F);
        }
        if (r < kNumSingletons) {
            elems.emplace_back(kSingletonDimBase + static_cast<uint32_t>(r), 1.0F);
        }
        rows[r] = knowhere::sparse::SparseRow<float>(elems);
    }

    const auto codec = std::make_shared<sparse::AdaptiveBlockCodec>();
    sparse::BlockInvertedIndex<float, uint32_t, sparse::IndexScorerType::BM25> index(codec);
    index.set_build_algo("BLOCK_MAX_WAND", 256);
    sparse::IndexScorerConfig scorer_cfg{};
    scorer_cfg.scorer_type = sparse::IndexScorerType::BM25;
    scorer_cfg.scorer_params.bm25 = {1.2F, 0.75F, 5.0F};
    index.set_build_scorer(scorer_cfg);
    REQUIRE(index.add(rows.data(), rows.size(), kSingletonDimBase + kNumSingletons) == knowhere::Status::success);

    // ROW_SUMS must be compressed (all doc lengths are tiny integers 1..6 -> U8).
    REQUIRE(index.get_row_sums().is_compressed());
    REQUIRE(index.get_row_sums().byte_size() < kRows * sizeof(float) / 2);

    // Serialize and verify: no duplicate BLOCK_MAX_SCORES section, ROW_SUMS_COMPRESSED present.
    knowhere::MemoryIOWriter writer;
    REQUIRE(index.serialize(writer) == knowhere::Status::success);
    std::unique_ptr<uint8_t[]> writer_guard(writer.data());

    knowhere::MemoryIOReader header_reader(writer.data(), writer.tellg());
    header_reader.advance(sparse::kInvertedIndexHeaderFlagsOffset);
    uint32_t header_flags = 0;
    header_reader.read(&header_flags, sizeof(header_flags));
    REQUIRE(header_flags ==
            (sparse::kInvertedIndexHeaderFlagCompactBlockPosting | sparse::kInvertedIndexHeaderFlagHasMergedBlockMax));
    header_reader.seekg(sparse::kInvertedIndexFileHeaderSize);
    uint32_t nr_sections = 0;
    header_reader.read(&nr_sections, sizeof(nr_sections));
    const auto headers = sparse::read_section_headers(header_reader, nr_sections);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::BLOCK_MAX_SCORES) == nullptr);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::ROW_SUMS_COMPRESSED) != nullptr);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16) != nullptr);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM) == nullptr);

    // Verify deserialize rejects unknown header_flags bits and invalid merged-without-compact combinations.
    {
        std::vector<uint8_t> bad_bytes(writer.data(), writer.data() + writer.tellg());
        const uint32_t unknown_flag = header_flags | (1U << 15);
        std::memcpy(bad_bytes.data() + sparse::kInvertedIndexHeaderFlagsOffset, &unknown_flag, sizeof(unknown_flag));
        sparse::BlockInvertedIndex<float, uint32_t, sparse::IndexScorerType::BM25> bad_idx(codec);
        bad_idx.set_build_algo("BLOCK_MAX_WAND", 256);
        bad_idx.set_build_scorer(scorer_cfg);
        knowhere::MemoryIOReader bad_reader(bad_bytes.data(), bad_bytes.size());
        REQUIRE(bad_idx.deserialize(bad_reader) == knowhere::Status::invalid_serialized_index_type);

        const uint32_t merged_only = sparse::kInvertedIndexHeaderFlagHasMergedBlockMax;
        std::memcpy(bad_bytes.data() + sparse::kInvertedIndexHeaderFlagsOffset, &merged_only, sizeof(merged_only));
        knowhere::MemoryIOReader bad_reader2(bad_bytes.data(), bad_bytes.size());
        REQUIRE(bad_idx.deserialize(bad_reader2) == knowhere::Status::invalid_serialized_index_type);
    }

    // Deserialize into a fresh BlockInvertedIndex and verify exact search parity across algorithms.
    sparse::BlockInvertedIndex<float, uint32_t, sparse::IndexScorerType::BM25> loaded(codec);
    loaded.set_build_algo("BLOCK_MAX_WAND", 256);
    loaded.set_build_scorer(scorer_cfg);
    knowhere::MemoryIOReader reader(writer.data(), writer.tellg());
    REQUIRE(loaded.deserialize(reader) == knowhere::Status::success);
    REQUIRE(loaded.has_block_max_scores());
    REQUIRE(loaded.get_row_sums().is_compressed());

    // Verify random seeks on the 38-block hot dim posting cursor and merged BlockMaxDataCursor.
    {
        uint32_t hot_inner_dim = UINT32_MAX;
        for (uint32_t d = 0; d < 2U + kNumSingletons; ++d) {
            auto c = loaded.get_dim_plist_cursor(d, {});
            if (c.posting_count() == kRows) {
                hot_inner_dim = d;
                break;
            }
        }
        REQUIRE(hot_inner_dim != UINT32_MAX);

        auto hot_cursor = loaded.get_dim_plist_cursor(hot_inner_dim, {});
        for (const uint32_t target : {0U, 100U, 500U, 8192U, 8300U, 9499U}) {
            hot_cursor.next_geq(target);
            REQUIRE(hot_cursor.valid());
            REQUIRE(hot_cursor.vec_id() == target);
            REQUIRE(hot_cursor.val() == 1U + (target % 5U));
        }
        hot_cursor.next_geq(kRows);
        REQUIRE_FALSE(hot_cursor.valid());

        auto bm_cursor = loaded.get_block_max_data_cursor(hot_inner_dim);
        for (const uint32_t target : {0U, 300U, 8192U, 9000U, 9499U}) {
            bm_cursor.next_geq(target);
            REQUIRE(bm_cursor.vec_id() >= target);
            REQUIRE(bm_cursor.score() > 0.0F);
        }
    }

    // Run multi-term query hitting hot dim + short dim + inline singleton dim across all search algos.
    const std::vector<std::pair<uint32_t, float>> q_elems{
        {kHotDim, 1.0F}, {kShortDim, 2.5F}, {kSingletonDimBase + 17U, 3.0F}};
    const knowhere::sparse::SparseRow<float> query(q_elems);
    constexpr size_t kTopK = 10;

    auto run_search = [&](const auto& idx, sparse::InvertedIndexAlgo algo) {
        std::vector<float> dists(kTopK);
        std::vector<knowhere::sparse::label_t> labels(kTopK);
        sparse::InvertedIndexSearchParams params{};
        params.algo = algo;
        params.scorer_config = scorer_cfg;
        params.bulk_query_nnz_threshold = 2;
        params.approx = {0.0F, 1.0F};
        idx.search(query, kTopK, dists.data(), labels.data(), {}, params);
        return std::pair{dists, labels};
    };

    const auto [ref_dists, ref_labels] = run_search(index, sparse::InvertedIndexAlgo::TAAT_NAIVE);
    for (const auto algo : {sparse::InvertedIndexAlgo::DAAT_MAXSCORE, sparse::InvertedIndexAlgo::DAAT_WAND,
                            sparse::InvertedIndexAlgo::BLOCK_MAX_WAND, sparse::InvertedIndexAlgo::BLOCK_MAX_MAXSCORE}) {
        const auto [d1, l1] = run_search(index, algo);
        const auto [d2, l2] = run_search(loaded, algo);
        REQUIRE(l1 == ref_labels);
        REQUIRE(l2 == ref_labels);
        for (size_t i = 0; i < kTopK; ++i) {
            REQUIRE(std::abs(d1[i] - ref_dists[i]) < 1e-5F);
            REQUIRE(std::abs(d2[i] - ref_dists[i]) < 1e-5F);
        }
    }
}

TEST_CASE("GrowableInvertedIndex incremental BM25 add preserves earlier row_sums",
          "[sparse][posting-encoder][compact]") {
    std::vector<knowhere::sparse::SparseRow<float>> rows(12);
    for (size_t r = 0; r < rows.size(); ++r) {
        rows[r] = knowhere::sparse::SparseRow<float>(
            {{0U, static_cast<float>(1 + (r % 3))}, {1U, static_cast<float>(2 + r)}});
    }

    sparse::IndexScorerConfig scorer_cfg{};
    scorer_cfg.scorer_type = sparse::IndexScorerType::BM25;
    scorer_cfg.scorer_params.bm25 = {1.2F, 0.75F, 10.0F};

    sparse::GrowableInvertedIndex<float, uint32_t> single_batch;
    single_batch.set_build_algo("DAAT_MAXSCORE", 256);
    single_batch.set_build_scorer(scorer_cfg);
    REQUIRE(single_batch.add(rows.data(), rows.size(), 4) == knowhere::Status::success);

    sparse::GrowableInvertedIndex<float, uint32_t> multi_batch;
    multi_batch.set_build_algo("DAAT_MAXSCORE", 256);
    multi_batch.set_build_scorer(scorer_cfg);
    REQUIRE(multi_batch.add(rows.data(), 4, 4) == knowhere::Status::success);
    REQUIRE(multi_batch.add(rows.data() + 4, 4, 4) == knowhere::Status::success);
    REQUIRE(multi_batch.add(rows.data() + 8, 4, 4) == knowhere::Status::success);

    REQUIRE(multi_batch.get_row_sums().size() == rows.size());
    for (uint32_t r = 0; r < rows.size(); ++r) {
        REQUIRE(multi_batch.get_row_sums().get(r) == single_batch.get_row_sums().get(r));
    }

    const knowhere::sparse::SparseRow<float> query({{0U, 1.5F}, {1U, 2.0F}});
    constexpr size_t kTopK = 5;
    std::vector<float> d_single(kTopK), d_multi(kTopK);
    std::vector<knowhere::sparse::label_t> l_single(kTopK), l_multi(kTopK);
    sparse::InvertedIndexSearchParams params{};
    params.algo = sparse::InvertedIndexAlgo::DAAT_MAXSCORE;
    params.scorer_config = scorer_cfg;
    params.approx = {0.0F, 1.0F};
    single_batch.search(query, kTopK, d_single.data(), l_single.data(), {}, params);
    multi_batch.search(query, kTopK, d_multi.data(), l_multi.data(), {}, params);
    REQUIRE(l_multi == l_single);
    for (size_t i = 0; i < kTopK; ++i) {
        REQUIRE(std::abs(d_multi[i] - d_single[i]) < 1e-6F);
    }
}

TEST_CASE("BlockInvertedIndex IP weights > fp16 max fall back to float32 block-max without NaN",
          "[sparse][posting-encoder][compact]") {
    constexpr size_t kRows = 600;  // > 2 blocks of 256 to exercise multi-block BlockMax.
    std::vector<knowhere::sparse::SparseRow<float>> rows(kRows);
    for (size_t r = 0; r < kRows; ++r) {
        const float w0 = (r == 550) ? 100000.0F : static_cast<float>(100 + (r % 50));
        const float w1 = (r == 550) ? 200000.0F : static_cast<float>(50 + (r % 30));
        rows[r] = knowhere::sparse::SparseRow<float>({{0U, w0}, {1U, w1}});
    }

    const auto codec = std::make_shared<sparse::AdaptiveBlockCodec>();
    sparse::BlockInvertedIndex<float, float, sparse::IndexScorerType::IP> index(codec);
    index.set_build_algo("BLOCK_MAX_WAND", 256);
    sparse::IndexScorerConfig scorer_cfg{};
    scorer_cfg.scorer_type = sparse::IndexScorerType::IP;
    index.set_build_scorer(scorer_cfg);
    REQUIRE(index.add(rows.data(), rows.size(), 4) == knowhere::Status::success);

    // Must fall back to separate float32 BLOCK_MAX_SCORES and float32 MAX_SCORES_PER_DIM.
    knowhere::MemoryIOWriter writer;
    REQUIRE(index.serialize(writer) == knowhere::Status::success);
    std::unique_ptr<uint8_t[]> writer_guard(writer.data());
    knowhere::MemoryIOReader hdr_reader(writer.data(), writer.tellg());
    hdr_reader.advance(sparse::kInvertedIndexHeaderFlagsOffset);
    uint32_t header_flags = 0;
    hdr_reader.read(&header_flags, sizeof(header_flags));
    REQUIRE(header_flags == sparse::kInvertedIndexHeaderFlagCompactBlockPosting);
    hdr_reader.seekg(sparse::kInvertedIndexFileHeaderSize);
    uint32_t nr_sections = 0;
    hdr_reader.read(&nr_sections, sizeof(nr_sections));
    const auto headers = sparse::read_section_headers(hdr_reader, nr_sections);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::BLOCK_MAX_SCORES) != nullptr);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM) != nullptr);
    REQUIRE(sparse::find_section_header(headers, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16) == nullptr);

    sparse::BlockInvertedIndex<float, float, sparse::IndexScorerType::IP> loaded(codec);
    loaded.set_build_algo("BLOCK_MAX_WAND", 256);
    loaded.set_build_scorer(scorer_cfg);
    knowhere::MemoryIOReader reader(writer.data(), writer.tellg());
    REQUIRE(loaded.deserialize(reader) == knowhere::Status::success);
    REQUIRE(loaded.has_block_max_scores());

    const knowhere::sparse::SparseRow<float> query({{0U, 1.0F}, {1U, 1.0F}});
    constexpr size_t kTopK = 5;
    auto run_ip = [&](const auto& idx, sparse::InvertedIndexAlgo algo) {
        std::vector<float> dists(kTopK);
        std::vector<knowhere::sparse::label_t> labels(kTopK);
        sparse::InvertedIndexSearchParams params{};
        params.algo = algo;
        params.scorer_config = scorer_cfg;
        params.approx = {0.0F, 1.0F};
        idx.search(query, kTopK, dists.data(), labels.data(), {}, params);
        return std::pair{dists, labels};
    };

    const auto [ref_d, ref_l] = run_ip(index, sparse::InvertedIndexAlgo::TAAT_NAIVE);
    REQUIRE(ref_l[0] == 550);
    REQUIRE(ref_d[0] == 300000.0F);
    for (const auto algo : {sparse::InvertedIndexAlgo::DAAT_MAXSCORE, sparse::InvertedIndexAlgo::BLOCK_MAX_WAND,
                            sparse::InvertedIndexAlgo::BLOCK_MAX_MAXSCORE}) {
        const auto [d1, l1] = run_ip(index, algo);
        const auto [d2, l2] = run_ip(loaded, algo);
        REQUIRE(l1 == ref_l);
        REQUIRE(l2 == ref_l);
        for (size_t i = 0; i < kTopK; ++i) {
            REQUIRE(std::abs(d1[i] - ref_d[i]) < 1e-3F);
            REQUIRE(std::abs(d2[i] - ref_d[i]) < 1e-3F);
        }
    }
}

TEST_CASE("Sparse compact format is gated on index version >= 11", "[sparse][posting-encoder][compact]") {
    constexpr size_t kRows = 600;
    constexpr int64_t kDim = 1000;
    std::vector<knowhere::sparse::SparseRow<float>> rows(kRows);
    for (size_t r = 0; r < kRows; ++r) {
        std::vector<std::pair<uint32_t, float>> elems{
            {0U, static_cast<float>(1 + (r % 4))},
            {static_cast<uint32_t>(1 + (r % 17)), static_cast<float>(1 + (r % 3))},
            {static_cast<uint32_t>(100 + r), 1.0F},  // singleton dim
        };
        rows[r] = knowhere::sparse::SparseRow<float>(elems);
    }
    auto train_ds = knowhere::GenDataSet(kRows, kDim, rows.data());
    train_ds->SetIsSparse(true);
    train_ds->SetIsOwner(false);

    std::vector<knowhere::sparse::SparseRow<float>> queries{
        knowhere::sparse::SparseRow<float>({{0U, 1.0F}, {3U, 2.0F}, {117U, 3.0F}}),
    };
    auto query_ds = knowhere::GenDataSet(queries.size(), kDim, queries.data());
    query_ds->SetIsSparse(true);
    query_ds->SetIsOwner(false);

    auto inspect_wire = [](const knowhere::BinaryPtr& bin) {
        knowhere::MemoryIOReader reader(bin->data.get(), bin->size);
        reader.advance(sparse::kInvertedIndexHeaderFlagsOffset);
        uint32_t header_flags = 0;
        reader.read(&header_flags, sizeof(header_flags));
        reader.seekg(sparse::kInvertedIndexFileHeaderSize);
        uint32_t nr_sections = 0;
        reader.read(&nr_sections, sizeof(nr_sections));
        auto sections = sparse::read_section_headers(reader, nr_sections);
        return std::pair{header_flags, std::move(sections)};
    };

    auto make_cfg = [](const std::string& algo, const std::string& codec) {
        return knowhere::Json{
            {knowhere::meta::METRIC_TYPE, knowhere::metric::BM25},
            {knowhere::meta::TOPK, 10},
            {knowhere::meta::BM25_K1, 1.2F},
            {knowhere::meta::BM25_B, 0.75F},
            {knowhere::meta::BM25_AVGDL, 6.0F},
            {knowhere::indexparam::INVERTED_INDEX_ALGO, algo},
            {"inverted_index_codec", codec},
            {knowhere::meta::DIM_MAX_SCORE_RATIO, 1.0F},
        };
    };

    // BlockInvertedIndex: v10 writes legacy wire format; v11 writes compact wire format.
    const auto block_cfg = make_cfg("BLOCK_MAX_MAXSCORE", "block_adaptive");
    knowhere::BinarySet bs_v10;
    knowhere::BinarySet bs_v11;
    std::vector<int64_t> ids_v10;
    std::vector<float> dists_v10;

    {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 10)
                       .value();
        REQUIRE(idx.Build(train_ds, block_cfg) == knowhere::Status::success);
        REQUIRE(idx.Serialize(bs_v10) == knowhere::Status::success);
        auto bin = bs_v10.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
        REQUIRE(bin != nullptr);
        const auto [flags, sections] = inspect_wire(bin);
        REQUIRE(flags == 0U);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::ROW_SUMS) != nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::ROW_SUMS_COMPRESSED) ==
                nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM) != nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16) ==
                nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::BLOCK_MAX_SCORES) != nullptr);

        auto res = idx.Search(query_ds, block_cfg, nullptr).value();
        ids_v10.assign(res->GetIds(), res->GetIds() + 10);
        dists_v10.assign(res->GetDistance(), res->GetDistance() + 10);
    }

    {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11)
                       .value();
        REQUIRE(idx.Build(train_ds, block_cfg) == knowhere::Status::success);
        REQUIRE(idx.Serialize(bs_v11) == knowhere::Status::success);
        auto bin = bs_v11.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
        REQUIRE(bin != nullptr);
        const auto [flags, sections] = inspect_wire(bin);
        REQUIRE(flags == (sparse::kInvertedIndexHeaderFlagCompactBlockPosting |
                          sparse::kInvertedIndexHeaderFlagHasMergedBlockMax));
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::ROW_SUMS_COMPRESSED) !=
                nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::ROW_SUMS) == nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16) !=
                nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM) == nullptr);
        REQUIRE(sparse::find_section_header(sections, sparse::InvertedIndexSectionType::BLOCK_MAX_SCORES) == nullptr);
        REQUIRE(bin->size < bs_v10.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX)->size);
    }

    // Both v10 and v11 binaries deserialize cleanly under either loader version and match exact top-k.
    for (const int32_t loader_version : {10, 11}) {
        for (const auto* bs : {&bs_v10, &bs_v11}) {
            auto loaded =
                knowhere::IndexFactory::Instance()
                    .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, loader_version)
                    .value();
            REQUIRE(loaded.Deserialize(*bs, block_cfg) == knowhere::Status::success);
            auto res = loaded.Search(query_ds, block_cfg, nullptr).value();
            for (size_t i = 0; i < 10; ++i) {
                REQUIRE(res->GetIds()[i] == ids_v10[i]);
                REQUIRE(std::abs(res->GetDistance()[i] - dists_v10[i]) < 1e-5F);
            }
        }
    }

    // FlattenInvertedIndex: v10 writes legacy ROW_SUMS / MAX_SCORES_PER_DIM; v11 writes compressed sections.
    const auto flat_cfg = make_cfg("DAAT_MAXSCORE", "");
    for (const int32_t version : {10, 11}) {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                       .value();
        REQUIRE(idx.Build(train_ds, flat_cfg) == knowhere::Status::success);
        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        auto bin = bs.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
        REQUIRE(bin != nullptr);
        const auto [flags, sections] = inspect_wire(bin);
        REQUIRE(flags == 0U);
        const bool expect_compact = version >= 11;
        REQUIRE((sparse::find_section_header(sections, sparse::InvertedIndexSectionType::ROW_SUMS_COMPRESSED) !=
                 nullptr) == expect_compact);
        REQUIRE((sparse::find_section_header(sections, sparse::InvertedIndexSectionType::ROW_SUMS) != nullptr) ==
                !expect_compact);
        REQUIRE((sparse::find_section_header(sections, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16) !=
                 nullptr) == expect_compact);
        REQUIRE((sparse::find_section_header(sections, sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM) !=
                 nullptr) == !expect_compact);

        auto loaded = knowhere::IndexFactory::Instance()
                          .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, version)
                          .value();
        REQUIRE(loaded.Deserialize(bs, flat_cfg) == knowhere::Status::success);
        auto res = loaded.Search(query_ds, flat_cfg, nullptr).value();
        for (size_t i = 0; i < 10; ++i) {
            REQUIRE(res->GetIds()[i] == ids_v10[i]);
            REQUIRE(std::abs(res->GetDistance()[i] - dists_v10[i]) < 1e-5F);
        }
    }

    // Explicit non-codec block_max_block_size on v11 honors the requested block size via separate BLOCK_MAX_SCORES.
    {
        auto custom_cfg = make_cfg("BLOCK_MAX_MAXSCORE", "block_adaptive");
        custom_cfg["block_max_block_size"] = 64;
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11)
                       .value();
        REQUIRE(idx.Build(train_ds, custom_cfg) == knowhere::Status::success);
        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        auto bin = bs.GetByName(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX);
        REQUIRE(bin != nullptr);
        const auto [flags, sections] = inspect_wire(bin);
        REQUIRE(flags == sparse::kInvertedIndexHeaderFlagCompactBlockPosting);
        const auto* bm_sec = sparse::find_section_header(sections, sparse::InvertedIndexSectionType::BLOCK_MAX_SCORES);
        REQUIRE(bm_sec != nullptr);
        uint32_t stored_block_size = 0;
        std::memcpy(&stored_block_size, bin->data.get() + bm_sec->offset + sizeof(size_t), sizeof(stored_block_size));
        REQUIRE(stored_block_size == 64U);

        auto loaded = knowhere::IndexFactory::Instance()
                          .Create<knowhere::sparse_u32_f32>(knowhere::IndexEnum::INDEX_SPARSE_INVERTED_INDEX, 11)
                          .value();
        REQUIRE(loaded.Deserialize(bs, custom_cfg) == knowhere::Status::success);
        auto res = loaded.Search(query_ds, custom_cfg, nullptr).value();
        for (size_t i = 0; i < 10; ++i) {
            REQUIRE(res->GetIds()[i] == ids_v10[i]);
            REQUIRE(std::abs(res->GetDistance()[i] - dists_v10[i]) < 1e-5F);
        }
    }
}

TEST_CASE("RowSumsStorage reserve_raw keeps view valid and deserialize rejects malformed sections",
          "[sparse][posting-encoder][compact]") {
    // Verify reserve_raw preserves values and keeps raw_float_view valid across vector reallocation.
    {
        sparse::RowSumsStorage storage;
        storage.push_back_raw(1.5F);
        storage.push_back_raw(2.5F);
        storage.reserve_raw(1024);
        REQUIRE(storage.size() == 2);
        REQUIRE(storage.raw_float_view().size() == 2);
        REQUIRE(storage.get(0) == 1.5F);
        REQUIRE(storage.get(1) == 2.5F);
    }
    {
        const std::array<float, 2> ext{3.0F, 4.0F};
        sparse::RowSumsStorage storage;
        storage.set_raw_view(ext);
        storage.reserve_raw(128);
        REQUIRE(storage.size() == 2);
        REQUIRE(storage.get(0) == 3.0F);
        REQUIRE(storage.get(1) == 4.0F);
    }

    // Build a valid compact BLOCK_MAX_MAXSCORE BlockInvertedIndex and test malformed section rejection.
    std::vector<knowhere::sparse::SparseRow<float>> rows(300);
    for (size_t r = 0; r < rows.size(); ++r) {
        rows[r] = knowhere::sparse::SparseRow<float>({{0U, 1.0F}, {static_cast<uint32_t>(10 + r), 1.0F}});
    }
    const auto codec = std::make_shared<sparse::AdaptiveBlockCodec>();
    sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> idx(codec);
    idx.set_build_algo("BLOCK_MAX_MAXSCORE", 256);
    sparse::IndexScorerConfig scorer_cfg{};
    scorer_cfg.scorer_type = sparse::IndexScorerType::BM25;
    scorer_cfg.scorer_params.bm25 = {1.2F, 0.75F, 2.0F};
    idx.set_build_scorer(scorer_cfg);
    REQUIRE(idx.add(rows.data(), rows.size(), 400) == knowhere::Status::success);

    knowhere::MemoryIOWriter writer;
    REQUIRE(idx.serialize(writer) == knowhere::Status::success);
    std::unique_ptr<uint8_t[]> writer_guard(writer.data());
    const std::vector<uint8_t> valid_bytes(writer.data(), writer.data() + writer.tellg());

    // 1) Truncated file (< header + section count).
    {
        std::vector<uint8_t> buf(valid_bytes.begin(), valid_bytes.begin() + 16);
        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> loaded(codec);
        knowhere::MemoryIOReader reader(buf.data(), buf.size());
        REQUIRE(loaded.deserialize(reader) == knowhere::Status::invalid_serialized_index_type);
    }
    // 2) Section header exceeding file buffer bounds.
    {
        auto buf = valid_bytes;
        uint64_t bad_size = static_cast<uint64_t>(buf.size()) + 1024ULL;
        const size_t first_sec_size_off =
            sparse::kInvertedIndexFileHeaderSize + sparse::kInvertedIndexSectionCountSize + sizeof(uint64_t) * 2;
        std::memcpy(buf.data() + first_sec_size_off, &bad_size, sizeof(bad_size));
        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> loaded(codec);
        knowhere::MemoryIOReader reader(buf.data(), buf.size());
        REQUIRE(loaded.deserialize(reader) == knowhere::Status::invalid_serialized_index_type);
    }
    // 3) Merged block-max file missing MAX_SCORES_PER_DIM / MAX_SCORES_PER_DIM_FP16 section.
    {
        auto buf = valid_bytes;
        uint32_t nr_sections = 0;
        std::memcpy(&nr_sections, buf.data() + sparse::kInvertedIndexFileHeaderSize, sizeof(nr_sections));
        const size_t sec_base = sparse::kInvertedIndexFileHeaderSize + sparse::kInvertedIndexSectionCountSize;
        for (uint32_t i = 0; i < nr_sections; ++i) {
            sparse::InvertedIndexSectionHeader sh{};
            std::memcpy(&sh, buf.data() + sec_base + i * sizeof(sh), sizeof(sh));
            if (sh.type == sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16 ||
                sh.type == sparse::InvertedIndexSectionType::MAX_SCORES_PER_DIM) {
                sh.type = static_cast<sparse::InvertedIndexSectionType>(999);
                std::memcpy(buf.data() + sec_base + i * sizeof(sh), &sh, sizeof(sh));
            }
        }
        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> loaded(codec);
        knowhere::MemoryIOReader reader(buf.data(), buf.size());
        REQUIRE(loaded.deserialize(reader) == knowhere::Status::invalid_serialized_index_type);
    }
    // 4) Missing POSTING_LISTS section in FlattenInvertedIndex.
    {
        sparse::FlattenInvertedIndex<float, uint16_t> flat;
        flat.set_build_algo("DAAT_MAXSCORE");
        flat.set_build_scorer(scorer_cfg);
        REQUIRE(flat.add(rows.data(), rows.size(), 400) == knowhere::Status::success);
        knowhere::MemoryIOWriter fwriter;
        REQUIRE(flat.serialize(fwriter) == knowhere::Status::success);
        std::unique_ptr<uint8_t[]> fguard(fwriter.data());
        std::vector<uint8_t> fbuf(fwriter.data(), fwriter.data() + fwriter.tellg());
        const size_t sec_base = sparse::kInvertedIndexFileHeaderSize + sparse::kInvertedIndexSectionCountSize;
        sparse::InvertedIndexSectionHeader sh{};
        std::memcpy(&sh, fbuf.data() + sec_base, sizeof(sh));
        REQUIRE(sh.type == sparse::InvertedIndexSectionType::POSTING_LISTS);
        sh.type = static_cast<sparse::InvertedIndexSectionType>(999);
        std::memcpy(fbuf.data() + sec_base, &sh, sizeof(sh));
        sparse::FlattenInvertedIndex<float, uint16_t> loaded;
        knowhere::MemoryIOReader reader(fbuf.data(), fbuf.size());
        REQUIRE(loaded.deserialize(reader) == knowhere::Status::invalid_serialized_index_type);
    }
}

TEST_CASE("BlockInvertedIndex accounts for EF sparse-block overflow in singleton bit-width selection",
          "[sparse][posting-encoder]") {
    const auto codec = std::make_shared<sparse::AdaptiveBlockCodec>();
    sparse::IndexScorerConfig scorer_cfg{};
    scorer_cfg.scorer_type = sparse::IndexScorerType::BM25;
    scorer_cfg.scorer_params.bm25 = {1.2F, 0.75F, 2.0F};

    auto read_posting_header = [](const std::vector<uint8_t>& bytes, uint64_t* section_size_out = nullptr) {
        uint32_t nr_sections = 0;
        std::memcpy(&nr_sections, bytes.data() + sparse::kInvertedIndexFileHeaderSize, sizeof(nr_sections));
        const size_t sec_base = sparse::kInvertedIndexFileHeaderSize + sparse::kInvertedIndexSectionCountSize;
        for (uint32_t s = 0; s < nr_sections; ++s) {
            sparse::InvertedIndexSectionHeader sh{};
            std::memcpy(&sh, bytes.data() + sec_base + s * sizeof(sh), sizeof(sh));
            if (sh.type == sparse::InvertedIndexSectionType::POSTING_LISTS) {
                sparse::SplitEfDimOffsetsHeader hdr{};
                std::memcpy(&hdr, bytes.data() + sh.offset + sizeof(uint32_t), sizeof(hdr));
                if (section_size_out != nullptr) {
                    *section_size_out = sh.size;
                }
                return hdr;
            }
        }
        FAIL("POSTING_LISTS section not found");
        return sparse::SplitEfDimOffsetsHeader{};
    };

    SECTION("overflow cost flips optimal singleton_val_bits from 0 to 1") {
        // Construct a BM25 index where:
        // - With singleton_val_bits = 0 (all tf=2 singletons fall back to EF stream), nr_offsets is larger so
        //   ef_lower_bits drops by 1 (6 -> 5), pushing the giant posting list across kEfSparseBlockSpanBits (2048)
        //   and creating >= 1 EF overflow block.
        // - With singleton_val_bits = 1 (tf=2 singletons inlined), ef_lower_bits stays 6 and ef_overflow_blocks == 0.
        // - kTf1Singletons is chosen so cand0's lower-bound estimate (ignoring overflow) is strictly smaller than
        //   cand1's total size, while cand1's exact size is strictly smaller than cand0's actual size with overflow.
        //   Any regression to lower-bound-only selection will pick singleton_val_bits == 0 and fail this test.
        constexpr uint32_t kRows = 45000;
        constexpr uint32_t kSmallMultiDims = 1300;
        constexpr uint32_t kTf2Singletons = 300;
        constexpr uint32_t kTf1Singletons = 4500;
        constexpr uint32_t kMaxDim = 25000;

        std::vector<std::vector<std::pair<uint32_t, float>>> per_row(kRows);
        for (uint32_t r = 0; r < kRows; ++r) {
            const uint32_t tf0 = 1U + ((r * 2654435761U) & 0x3FFFU);
            per_row[r].emplace_back(0U, static_cast<float>(tf0));
        }
        for (uint32_t d = 0; d < kSmallMultiDims; ++d) {
            const uint32_t ext_dim = 1U + d;
            per_row[d].emplace_back(ext_dim, 1.0F);
            per_row[d + 100U].emplace_back(ext_dim, 1.0F);
        }
        for (uint32_t d = 0; d < kTf2Singletons; ++d) {
            per_row[d % 64U].emplace_back(5000U + d, 2.0F);
        }
        for (uint32_t d = 0; d < kTf1Singletons; ++d) {
            per_row[d].emplace_back(10000U + d, 1.0F);
        }

        std::vector<knowhere::sparse::SparseRow<float>> rows;
        rows.reserve(kRows);
        for (uint32_t r = 0; r < kRows; ++r) {
            rows.emplace_back(per_row[r]);
        }

        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> idx(codec);
        idx.set_build_algo("DAAT_MAXSCORE", 256);
        idx.set_build_scorer(scorer_cfg);
        REQUIRE(idx.add(rows.data(), rows.size(), kMaxDim) == knowhere::Status::success);

        knowhere::MemoryIOWriter writer;
        REQUIRE(idx.serialize(writer) == knowhere::Status::success);
        std::unique_ptr<uint8_t[]> writer_guard(writer.data());
        std::vector<uint8_t> bytes(writer.data(), writer.data() + writer.tellg());

        constexpr size_t kExpectedInnerDims = 1U + kSmallMultiDims + kTf2Singletons + kTf1Singletons;
        const auto hdr = read_posting_header(bytes);
        const auto layout = sparse::SplitEfDimOffsetsLayout::Compute(hdr, kExpectedInnerDims);
        REQUIRE(layout.has_value());

        // Verify the exact cost-model precondition: ignoring overflow, val_bits=0 would have looked strictly smaller,
        // so only exact overflow-aware selection chooses val_bits=1 with 0 overflow blocks.
        // Each tf=2 singleton with doc_id < 64 encodes as 3 bytes in BM25 compact fallback:
        // [mode header (1B), varint((doc_id << 1) | 0) (1B), varint(tf - 1 = 1) (1B)].
        constexpr uint64_t kTf2FallbackBytes = static_cast<uint64_t>(kTf2Singletons) * 3ULL;
        const auto cand0_hdr =
            sparse::make_split_ef_dim_offsets_header(kTf1Singletons, 1U + kSmallMultiDims + kTf2Singletons,
                                                     hdr.ef_universe + kTf2FallbackBytes, hdr.doc_bits, 0U, 0U);
        const auto cand0_lb_layout = sparse::SplitEfDimOffsetsLayout::Compute(cand0_hdr, kExpectedInnerDims);
        REQUIRE(cand0_lb_layout.has_value());
        const uint64_t cand0_lower_bound =
            static_cast<uint64_t>(cand0_lb_layout->section_bytes) + hdr.ef_universe + kTf2FallbackBytes;
        const uint64_t cand1_exact = static_cast<uint64_t>(layout->section_bytes) + hdr.ef_universe;
        INFO("chosen val_bits=" << static_cast<int>(hdr.singleton_val_bits)
                                << " ef_lower_bits=" << static_cast<int>(hdr.ef_lower_bits) << " ef_overflow_blocks="
                                << hdr.ef_overflow_blocks << " ef_universe=" << hdr.ef_universe
                                << " cand0_ef_lower_bits=" << static_cast<int>(cand0_hdr.ef_lower_bits)
                                << " cand0_lower_bound=" << cand0_lower_bound << " cand1_exact=" << cand1_exact);
        REQUIRE(cand0_hdr.ef_lower_bits < hdr.ef_lower_bits);
        REQUIRE(cand0_lower_bound < cand1_exact);
        REQUIRE(hdr.singleton_val_bits == 1U);
        REQUIRE(hdr.ef_overflow_blocks == 0U);
        REQUIRE(hdr.nr_singletons == kTf1Singletons + kTf2Singletons);
        REQUIRE(hdr.nr_offsets == 1U + kSmallMultiDims);
        REQUIRE(hdr.ef_log_sampling1 <= sparse::kEfLogSampling1);

        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> loaded(codec);
        loaded.set_build_algo("DAAT_MAXSCORE", 256);
        loaded.set_build_scorer(scorer_cfg);
        knowhere::MemoryIOReader reader(bytes.data(), bytes.size());
        REQUIRE(loaded.deserialize(reader) == knowhere::Status::success);
        REQUIRE(loaded.size() == idx.size());

        sparse::InvertedIndexSearchParams search_params{};
        search_params.algo = sparse::InvertedIndexAlgo::DAAT_MAXSCORE;
        search_params.scorer_config = scorer_cfg;
        search_params.approx = {0.0F, 1.0F};

        auto check_single_term_top1 = [&](uint32_t ext_dim, knowhere::sparse::label_t expect_doc) {
            knowhere::sparse::SparseRow<float> q({{ext_dim, 1.0F}});
            float dist = 0.0F;
            knowhere::sparse::label_t label = -1;
            loaded.search(q, 1, &dist, &label, {}, search_params);
            REQUIRE(label == expect_doc);
            REQUIRE(dist > 0.0F);
        };
        check_single_term_top1(10000U + 42U, 42);
        check_single_term_top1(5000U + 17U, 17);
        for (const uint32_t ext_dim : {0U, 1U, 500U}) {
            knowhere::sparse::SparseRow<float> q({{ext_dim, 1.0F}});
            std::array<float, 5> d1{}, d2{};
            std::array<knowhere::sparse::label_t, 5> l1{}, l2{};
            idx.search(q, 5, d1.data(), l1.data(), {}, search_params);
            loaded.search(q, 5, d2.data(), l2.data(), {}, search_params);
            REQUIRE(l1 == l2);
            for (size_t j = 0; j < l1.size(); ++j) {
                if (l1[j] != -1) {
                    REQUIRE(d1[j] == d2[j]);
                }
            }
        }
    }

    SECTION("end-to-end round-trip when EF sparse-block overflow is active") {
        constexpr uint32_t kRows = 32768;
        constexpr uint32_t kSmallMultiDims = 6000;
        constexpr uint32_t kTf1Singletons = 2000;
        constexpr uint32_t kTf2Singletons = 150;
        constexpr uint32_t kTf5Singletons = 30;
        constexpr uint32_t kMaxDim = 25000;

        std::vector<std::vector<std::pair<uint32_t, float>>> per_row(kRows);
        for (uint32_t r = 0; r < kRows; ++r) {
            const uint32_t tf0 = 1U + ((r * 2654435761U) & 0x3FFFU);
            const uint32_t tf1 = 1U + (((r ^ 0x5A5AU) * 2246822519U) & 0x3FFFU);
            per_row[r].emplace_back(0U, static_cast<float>(tf0));
            per_row[r].emplace_back(1U, static_cast<float>(tf1));
        }
        for (uint32_t d = 0; d < kSmallMultiDims; ++d) {
            const uint32_t ext_dim = 2U + d;
            per_row[d].emplace_back(ext_dim, 1.0F);
            per_row[d + 100U].emplace_back(ext_dim, 1.0F);
        }
        for (uint32_t d = 0; d < kTf1Singletons; ++d) {
            per_row[d].emplace_back(10000U + d, 1.0F);
        }
        for (uint32_t d = 0; d < kTf2Singletons; ++d) {
            per_row[d].emplace_back(20000U + d, 2.0F);
        }
        for (uint32_t d = 0; d < kTf5Singletons; ++d) {
            per_row[d].emplace_back(21000U + d, 5.0F);
        }

        std::vector<knowhere::sparse::SparseRow<float>> rows;
        rows.reserve(kRows);
        for (uint32_t r = 0; r < kRows; ++r) {
            rows.emplace_back(per_row[r]);
        }

        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> idx(codec);
        idx.set_build_algo("DAAT_MAXSCORE", 256);
        idx.set_build_scorer(scorer_cfg);
        REQUIRE(idx.add(rows.data(), rows.size(), kMaxDim) == knowhere::Status::success);

        knowhere::MemoryIOWriter writer;
        REQUIRE(idx.serialize(writer) == knowhere::Status::success);
        std::unique_ptr<uint8_t[]> writer_guard(writer.data());
        std::vector<uint8_t> bytes(writer.data(), writer.data() + writer.tellg());

        constexpr size_t kExpectedInnerDims = 2U + kSmallMultiDims + kTf1Singletons + kTf2Singletons + kTf5Singletons;
        const auto hdr = read_posting_header(bytes);
        const auto layout = sparse::SplitEfDimOffsetsLayout::Compute(hdr, kExpectedInnerDims);
        REQUIRE(layout.has_value());
        REQUIRE(hdr.ef_overflow_blocks >= 1U);
        REQUIRE(hdr.ef_log_sampling1 <= sparse::kEfLogSampling1);

        sparse::BlockInvertedIndex<float, uint16_t, sparse::IndexScorerType::BM25> loaded(codec);
        loaded.set_build_algo("DAAT_MAXSCORE", 256);
        loaded.set_build_scorer(scorer_cfg);
        knowhere::MemoryIOReader reader(bytes.data(), bytes.size());
        REQUIRE(loaded.deserialize(reader) == knowhere::Status::success);
        REQUIRE(loaded.size() == idx.size());

        sparse::InvertedIndexSearchParams search_params{};
        search_params.algo = sparse::InvertedIndexAlgo::DAAT_MAXSCORE;
        search_params.scorer_config = scorer_cfg;
        search_params.approx = {0.0F, 1.0F};

        auto check_single_term_top1 = [&](uint32_t ext_dim, knowhere::sparse::label_t expect_doc) {
            knowhere::sparse::SparseRow<float> q({{ext_dim, 1.0F}});
            float dist = 0.0F;
            knowhere::sparse::label_t label = -1;
            loaded.search(q, 1, &dist, &label, {}, search_params);
            REQUIRE(label == expect_doc);
            REQUIRE(dist > 0.0F);
        };
        check_single_term_top1(10000U + 42U, 42);
        check_single_term_top1(20000U + 17U, 17);
        check_single_term_top1(21000U + 5U, 5);
        for (const uint32_t ext_dim : {0U, 1U, 2U, 1500U}) {
            knowhere::sparse::SparseRow<float> q({{ext_dim, 1.0F}});
            std::array<float, 5> d1{}, d2{};
            std::array<knowhere::sparse::label_t, 5> l1{}, l2{};
            idx.search(q, 5, d1.data(), l1.data(), {}, search_params);
            loaded.search(q, 5, d2.data(), l2.data(), {}, search_params);
            REQUIRE(l1 == l2);
            for (size_t j = 0; j < l1.size(); ++j) {
                if (l1[j] != -1) {
                    REQUIRE(d1[j] == d2[j]);
                }
            }
        }
    }
}
