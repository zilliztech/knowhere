// Block-Max cursor shared by WAND and MaxScore, derived from PISA (Apache License 2.0).
// https://github.com/pisa-engine/pisa

#pragma once

#include <cstdint>

#include "index/sparse/block_max_data.h"
#include "index/sparse/scorer.h"
#include "index/sparse/searcher/searcher.h"

namespace knowhere::sparse::inverted {

template <typename IndexType>
struct BlockMaxCursor {
    typename IndexType::posting_list_iterator index_cursor;
    DimScorer scorer;
    float max_score;
    BlockMaxDataCursor block_max_data_cursor;
    ScoreUpperBound bounds;
    float weight;
    float qval_p1;
    // A small block maximum can grow faster than the maximum of the whole list.
    // Project it independently and reuse the result until the block changes.
    float block_bound = bounds(block_max_data_cursor.score(), weight);

    [[nodiscard]] uint32_t
    vec_id() const noexcept {
        return index_cursor.vec_id();
    }

    [[nodiscard]] float
    score() noexcept {
        return scorer(index_cursor.vec_id(), index_cursor.val());
    }

    template <PostingFilterMode FilterMode>
    void
    next() noexcept {
        NextPosting<FilterMode>(index_cursor);
    }

    template <PostingFilterMode FilterMode>
    void
    next_geq(uint32_t vec_id) noexcept {
        NextPostingGEQ<FilterMode>(index_cursor, vec_id);
    }

    [[nodiscard]] bool
    valid() const noexcept {
        return index_cursor.valid();
    }

    [[nodiscard]] float
    block_max_score() const noexcept {
        return block_bound;
    }

    [[nodiscard]] uint32_t
    block_max_vec_id() const noexcept {
        return block_max_data_cursor.vec_id();
    }

    void
    block_max_next_geq(uint32_t vec_id) {
        block_max_data_cursor.next_geq(vec_id);
        block_bound = bounds(block_max_data_cursor.score(), weight);
    }
};

}  // namespace knowhere::sparse::inverted
