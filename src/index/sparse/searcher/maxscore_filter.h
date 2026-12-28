#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "index/sparse/scorer.h"
#include "index/sparse/searcher/shared_filter.h"

namespace knowhere::sparse::inverted {

class MaxScoreFilter : public SharedFilter {
 public:
    using SharedFilter::SharedFilter;

    // A filter hit need not occur in any posting. Seek and score in a
    // single pass and load the BM25 norm only on the first match.
    template <IndexScorerType ScorerType, typename Cursor, typename BM25Ctx, typename ScoreTerm>
    bool
    score_one(Cursor* cursors, size_t essential_count, uint32_t id, uint32_t& next, float& score, float& norm,
              const BM25Ctx& context, ScoreTerm&& score_term) const {
        bool matched = false;
        for (size_t i = 0; i < essential_count; ++i) {
            auto& cursor = cursors[i];
            cursor.template next_geq<PostingFilterMode::None>(id);
            if (cursor.vec_id() == id) {
                if constexpr (ScorerType == IndexScorerType::BM25) {
                    if (!matched) {
                        norm = context.doc_norm(id);
                    }
                }
                matched = true;
                score += score_term(cursor, norm);
                cursor.template next<PostingFilterMode::None>();
            }
            next = std::min(next, cursor.vec_id());
        }
        return matched;
    }

    template <IndexScorerType ScorerType, typename Cursor, typename ScoreTerm, typename Complete, typename Update>
    void
    score_bulk(Cursor* cursors, const size_t& essential_count, const BM25ScoringContext& context,
               ScoreTerm&& score_term, Complete&& complete, Update&& update) const {
        uint32_t target = bounds.lower_bound;
        while (essential_count > 1) {
            target = score_window<ScorerType>(cursors, essential_count, target, context, score_term, complete);
            if (target >= bounds.upper_bound || !update()) {
                return;
            }
        }

        // A single essential list can intersect the filter directly.
        auto& lead = cursors[0];
        while (target < bounds.upper_bound) {
            target = advance(std::max(target, lead.vec_id()));
            if (target >= bounds.upper_bound) {
                return;
            }
            lead.template next_geq<PostingFilterMode::None>(target);
            if (lead.vec_id() == target) {
                const float norm = doc_norm<ScorerType>(context, target);
                complete(target, score_term(lead, norm), norm);
                lead.template next<PostingFilterMode::None>();
                if (!update()) {
                    return;
                }
            }
        }
    }

 private:
    template <IndexScorerType ScorerType>
    static float
    doc_norm(const BM25ScoringContext& context, uint32_t id) {
        if constexpr (ScorerType == IndexScorerType::BM25) {
            return context.doc_norm(id);
        }
        return 0.0F;
    }

    // In a sparse filter, a fixed document range can be almost entirely
    // excluded. Pack accepted IDs into a bounded window and visit each
    // essential posting once per window. The caller updates the MaxScore
    // partition after completing the competitive candidates.
    template <IndexScorerType ScorerType, typename Cursor, typename ScoreTerm, typename Complete>
    uint32_t
    score_window(Cursor* cursors, size_t essential_count, uint32_t target, const BM25ScoringContext& context,
                 ScoreTerm& score_term, Complete& complete) const {
        constexpr size_t kBatchSize = 128;
        constexpr size_t kLookahead = 8;
        struct Candidate {
            float norm;
            float score;
            bool matched;
        };
        std::array<uint32_t, kBatchSize> ids;
        std::array<Candidate, kBatchSize> candidates;

        // Skip ahead if every essential list is already beyond the window.
        uint32_t next = bounds.upper_bound;
        for (size_t i = 0; i < essential_count; ++i) {
            next = std::min(next, cursors[i].vec_id());
        }
        size_t count = 0;
        target = std::max(next, target);
        while (count < kBatchSize) {
            target = advance(target);
            if (target >= bounds.upper_bound) {
                break;
            }
            ids[count] = target;
            candidates[count++] = {doc_norm<ScorerType>(context, target), 0.0f, false};
            ++target;
        }
        if (count == 0) {
            return bounds.upper_bound;
        }

        for (size_t i = 0; i < essential_count; ++i) {
            auto& cursor = cursors[i];
            for (size_t j = 0; j < count; ++j) {
                cursor.template next_geq<PostingFilterMode::None>(ids[j]);
                const auto id = cursor.vec_id();
                if (id == ids[j]) {
                    auto& candidate = candidates[j];
                    candidate.matched = true;
                    candidate.score += score_term(cursor, candidate.norm);
                } else if (id > ids[count - 1]) {
                    break;
                } else if (j + kLookahead < count && ids[j + kLookahead] < id) {
                    // Only binary search when a posting skips several filter hits.
                    const auto first = ids.begin() + j + kLookahead + 1;
                    j = std::lower_bound(first, ids.begin() + count, id) - ids.begin() - 1;
                }
            }
        }
        for (size_t j = 0; j < count; ++j) {
            const auto& candidate = candidates[j];
            if (candidate.matched) {
                complete(ids[j], candidate.score, candidate.norm);
            }
        }
        return target;
    }
};

}  // namespace knowhere::sparse::inverted
