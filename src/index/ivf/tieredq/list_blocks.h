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

// ListBlocks: one single-manifold TieredQ codec's rows in caller-owned list memory (RAM or a file mapping), scanned in
// place by TieredQ's fast kernels.
// - A block laid out for `capacity` rows (a multiple of capacity_granularity) is filled slot by slot and scanned over
//   its first `live` slots.
// - TieredQ's FastFine decides whether codes split: blocks then hold a narrow prefix of every code, and the remaining
//   fine_bytes() of each row lie in a fine array beside the block. Rows go in and come out whole.
// The implementation uses TieredQ's private headers, so it is compiled with that library (cmake/libs/libtieredq.cmake).
#pragma once

#include <tieredq/tieredq.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace tq::tieredq_detail {
class FastRowReader;
struct FastFine;
struct FastScanCache;
}  // namespace tq::tieredq_detail

namespace knowhere::ivf_tieredq {

class ListBlocks {
 public:
    static constexpr size_t alignment = 64;
    // Documents per vector of the fast kernels.
    static constexpr size_t capacity_granularity = 16;
    // Readable bytes a fine array needs past its last row.
    static constexpr size_t fine_read_slack = 8;

    explicit ListBlocks(const tq::TieredQ& codec);

    const tq::TieredQ&
    codec() const {
        return codec_;
    }
    // 0 for no capacity.
    size_t
    block_bytes(size_t capacity) const;
    // Bytes of a row in the fine array; 0 when blocks hold whole codes and scanned scores are final.
    size_t
    fine_bytes() const;
    // Rows to rescore for the top k of `rows` scanned ones.
    size_t
    candidate_depth(size_t k, size_t rows) const;

    // Stores a codec encode() row in slot of a zero-initialized block, replacing what the slot held.
    void
    write_row(uint8_t* block, uint8_t* fine, size_t capacity, size_t slot, const uint8_t* row) const;
    // The encode() rows of slots[0..count).
    void
    read_rows(const uint8_t* block, const uint8_t* fine, size_t capacity, const uint32_t* slots, size_t count,
              uint8_t* rows) const;

    // One query's tables, reusable for any block of the ListBlocks that made it, which must outlive it. Not
    // thread-safe. Scores are the metric's, larger is better (negative squared distances for L2).
    class Scanner {
     public:
        explicit Scanner(const ListBlocks& blocks);
        ~Scanner();
        Scanner(Scanner&&) noexcept;
        Scanner&
        operator=(Scanner&&) noexcept;

        void
        set_query(const float* query);
        // Scores slots [0, live): final scores, or prefix scores when the codec has fine_bytes().
        void
        score(const uint8_t* block, size_t capacity, size_t live, float* scores);
        // Exact scores of slots[0..count) of the block last passed to score(), written to scores[slot].
        void
        rescore(const uint8_t* fine, const uint32_t* slots, size_t count, float* scores);

     private:
        struct State;
        std::unique_ptr<State> state_;
    };

 private:
    // Writes the unmapped model scores of slots[0..count) of the block `view` points at.
    void
    score_exact(const tq::tieredq_detail::FastScanCache& view, const tq::TieredQQuery& weights, const uint8_t* fine,
                const uint32_t* slots, size_t count, float* scores) const;
    // The codec whose rows the blocks hold: codec_, or its prefix view when codes split.
    const tq::TieredQ&
    stored_codec() const;

    tq::TieredQ codec_;
    std::shared_ptr<const tq::tieredq_detail::FastFine> fine_;           // null when codes do not split
    std::shared_ptr<const tq::tieredq_detail::FastScanCache> geometry_;  // the scan layout, without rows
    std::shared_ptr<const tq::tieredq_detail::FastRowReader> reader_;
};

}  // namespace knowhere::ivf_tieredq
