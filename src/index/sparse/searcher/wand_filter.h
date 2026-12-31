#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "index/sparse/scorer.h"
#include "index/sparse/searcher/shared_filter.h"

namespace knowhere::sparse::inverted {

// WAND can add a large contribution before many terms smaller than half an FP32 ulp.
// Accumulate both bounds and candidate scores in the same wider type for BM25.
// Only the value passed to the float heap is rounded, never the running sum.
template <IndexScorerType ScorerType>
using WandAccumulator = std::conditional_t<ScorerType == IndexScorerType::BM25, double, float>;

// The filter supplies candidate IDs in increasing order. Once aligned, all
// lists at the candidate form the first group in WAND's DocID order. We
// only need that group and the minimum ID after it, not a full cursor sort.
template <IndexScorerType ScorerType, bool BlockMax, typename Cursor>
void
RunSharedWand(const SharedFilter& filter, std::vector<Cursor>& cursors, const BM25ScoringContext& context,
              SparseHeap& topk) {
    std::vector<Cursor*> matches;
    matches.reserve(cursors.size());
    auto id = filter.bounds.lower_bound;
    while (id < filter.bounds.upper_bound) {
        matches.clear();
        WandAccumulator<ScorerType> upper_bound = 0;
        auto next = filter.bounds.upper_bound;
        for (auto& cursor : cursors) {
            cursor.template next_geq<PostingFilterMode::None>(id);
            if (cursor.vec_id() == id) {
                matches.push_back(&cursor);
                upper_bound += cursor.max_score;
            } else {
                next = std::min(next, cursor.vec_id());
            }
        }

        // Before the next list joins, only these matches can contribute.
        // If their combined maximum cannot reach the threshold, the first
        // possible pivot is at or beyond that next list.
        if (matches.empty() || !topk.WouldEnter(static_cast<float>(upper_bound))) {
            id = filter.advance(next);
            continue;
        }

        if constexpr (BlockMax) {
            WandAccumulator<ScorerType> block_bound = 0;
            auto block_end = filter.bounds.upper_bound;
            for (auto* cursor : matches) {
                if (cursor->block_max_vec_id() < id) {
                    cursor->block_max_next_geq(id);
                }
                block_bound += cursor->block_max_score();
                block_end = std::min(block_end, cursor->block_max_vec_id());
            }
            if (!topk.WouldEnter(static_cast<float>(block_bound))) {
                // The block bound expires when a block ends or another list joins.
                id = filter.advance(block_end < next ? block_end + 1 : next);
                continue;
            }
        }

        float norm = 0;
        if constexpr (ScorerType == IndexScorerType::BM25) {
            norm = context.doc_norm(id);
        }
        // Score every matching term once the candidate passes the bounds. Subtracting
        // a large block maximum from a float sum can erase smaller contributions.
        WandAccumulator<ScorerType> score = 0;
        for (auto* cursor : matches) {
            if constexpr (ScorerType == IndexScorerType::BM25) {
                score += context.score(cursor->qval_p1, static_cast<float>(cursor->index_cursor.val()), norm);
            } else {
                score += cursor->score();
            }
            // Skip bitmap gaps where no posting can match, including the entire tail.
            cursor->template next<PostingFilterMode::None>();
            next = std::min(next, cursor->vec_id());
        }
        topk.Push(static_cast<float>(score), id);
        id = filter.advance(next);
    }
}

}  // namespace knowhere::sparse::inverted
