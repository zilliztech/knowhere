// Document-at-a-Time (DAAT) WAND (Weak AND) searcher.
// Derived from the PISA search engine (Performant Indexes and Search for Academia).
//   Paper: A. Broder et al., "Efficient Query Evaluation using a Two-Level Retrieval Process",
//          CIKM, 2003.
//   Repository: https://github.com/pisa-engine/pisa
//   License: Apache License 2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

#include "index/sparse/scorer.h"
#include "index/sparse/searcher/searcher.h"
#include "index/sparse/searcher/wand_filter.h"
#include "knowhere/bitsetview.h"

namespace knowhere::sparse::inverted {

template <typename IndexType>
class DaatWandSearcher : public RankedSearcher {
 public:
    struct Cursor {
        typename IndexType::posting_list_iterator index_cursor;
        DimScorer scorer;
        float max_score;
        float qval_p1;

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
    };

    explicit DaatWandSearcher(const IndexType& index, const std::vector<std::pair<uint32_t, float>>& query,
                              const std::shared_ptr<IndexScorer>& search_scorer, const uint32_t k,
                              const uint32_t max_vec_id, const BitsetView& bitset, const ScoreUpperBound& bounds,
                              float shared_filter_threshold = kDefaultSharedFilterThreshold)
        : RankedSearcher(k),
          filter_(bitset, max_vec_id, shared_filter_threshold),
          bm25_context_(index.get_row_sums(), *search_scorer),
          cursors_(make_cursors(index, query, search_scorer, bm25_context_, filter_, bounds)),
          max_vec_id_(filter_.bounds.upper_bound),
          scorer_type_(search_scorer->config().scorer_type),
          filter_mode_(GetPostingFilterMode(bitset, max_vec_id)) {
    }

    void
    search() override {
        if (cursors_.empty()) {
            return;
        }

        if (scorer_type_ == IndexScorerType::BM25) {
            run_dispatch<IndexScorerType::BM25>();
        } else {
            run_dispatch<IndexScorerType::IP>();
        }
    }

 private:
    template <IndexScorerType ScorerType, PostingFilterMode FilterMode>
    void
    run() {
        std::vector<Cursor*> ordered_cursors;
        ordered_cursors.reserve(cursors_.size());
        for (auto& en : cursors_) {
            ordered_cursors.push_back(&en);
        }

        auto sort_cursors = [&]() {
            // sort cursors by increasing vec_id
            std::sort(ordered_cursors.begin(), ordered_cursors.end(),
                      [](Cursor* lhs, Cursor* rhs) { return lhs->vec_id() < rhs->vec_id(); });
        };

        sort_cursors();
        while (true) {
            // find pivot
            WandAccumulator<ScorerType> upper_bound = 0;
            size_t pivot = 0;
            bool found_pivot = false;
            for (pivot = 0; pivot < ordered_cursors.size(); ++pivot) {
                if (ordered_cursors[pivot]->vec_id() >= max_vec_id_) {
                    break;
                }
                upper_bound += ordered_cursors[pivot]->max_score;
                if (this->topk_.WouldEnter(static_cast<float>(upper_bound))) {
                    found_pivot = true;
                    break;
                }
            }

            // no pivot found, we can stop the search
            if (!found_pivot) {
                break;
            }

            // check if pivot is a possible match
            uint64_t pivot_id = ordered_cursors[pivot]->vec_id();
            if (pivot_id == ordered_cursors[0]->vec_id()) {
                WandAccumulator<ScorerType> score = 0;
                float doc_norm = 0.0F;
                if constexpr (ScorerType == IndexScorerType::BM25) {
                    doc_norm = bm25_context_.doc_norm(pivot_id);
                }
                for (Cursor* en : ordered_cursors) {
                    if (en->vec_id() != pivot_id) {
                        break;
                    }
                    if constexpr (ScorerType == IndexScorerType::BM25) {
                        const float tf = static_cast<float>(en->index_cursor.val());
                        score += bm25_context_.score(en->qval_p1, tf, doc_norm);
                    } else {
                        score += en->score();
                    }
                    en->template next<FilterMode>();
                }
                this->topk_.Push(static_cast<float>(score), pivot_id);
                // resort by vector id
                sort_cursors();
            } else {
                // no match, move farthest list up to the pivot
                uint64_t next_list = pivot;
                for (; ordered_cursors[next_list]->vec_id() == pivot_id; --next_list) {
                }
                ordered_cursors[next_list]->template next_geq<FilterMode>(pivot_id);
                // bubble down the advanced list
                for (size_t i = next_list + 1; i < ordered_cursors.size(); ++i) {
                    if (ordered_cursors[i]->vec_id() >= ordered_cursors[i - 1]->vec_id()) {
                        break;
                    }
                    std::swap(ordered_cursors[i], ordered_cursors[i - 1]);
                }
            }
        }
    }

    template <IndexScorerType ScorerType>
    void
    run_dispatch() {
        if (filter_.shared) {
            RunSharedWand<ScorerType, false>(filter_, cursors_, bm25_context_, topk_);
            return;
        }
        switch (filter_mode_) {
            case PostingFilterMode::None:
                run<ScorerType, PostingFilterMode::None>();
                break;
            case PostingFilterMode::Direct:
                run<ScorerType, PostingFilterMode::Direct>();
                break;
            case PostingFilterMode::Generic:
                run<ScorerType, PostingFilterMode::Generic>();
                break;
        }
    }

    static std::vector<Cursor>
    make_cursors(const IndexType& index, const std::vector<std::pair<uint32_t, float>>& query,
                 const std::shared_ptr<IndexScorer>& index_scorer, const BM25ScoringContext& bm25_context,
                 const SharedFilter& filter, const ScoreUpperBound& bounds) {
        if (filter.bounds.lower_bound >= filter.bounds.upper_bound) {
            return {};
        }
        std::vector<Cursor> cursors;
        cursors.reserve(query.size());
        for (const auto& [dim_id, dim_val] : query) {
            cursors.push_back(Cursor{filter.posting_cursor(index, dim_id), index_scorer->dim_scorer(dim_val),
                                     bounds(index.get_dim_max_score(dim_id), dim_val),
                                     bm25_context.query_component(dim_val)});
        }
        return cursors;
    }

    SharedFilter filter_;
    BM25ScoringContext bm25_context_;
    std::vector<Cursor> cursors_;
    uint32_t max_vec_id_;
    IndexScorerType scorer_type_;
    const PostingFilterMode filter_mode_;
};
}  // namespace knowhere::sparse::inverted
