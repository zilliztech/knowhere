// Block-Max MaxScore (BMM) searcher.
// Derived from the PISA search engine (Performant Indexes and Search for Academia).
//   Paper: S. Ding and T. Suel, "Faster Top-k Document Retrieval Using Block-Max Indexes",
//          SIGIR, 2011.
//          H. Turtle and J. Flood, "Query Evaluation: Strategies and Optimizations,"
//          Information Processing & Management, 1995.
//   Repository: https://github.com/pisa-engine/pisa
//   License: Apache License 2.0

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <span>
#include <utility>
#include <vector>

#include "index/sparse/block_max_data.h"
#include "index/sparse/scorer.h"
#include "index/sparse/searcher/bulk_simd.h"
#include "index/sparse/searcher/maxscore_filter.h"
#include "index/sparse/searcher/searcher.h"
#include "knowhere/bitsetview.h"

namespace knowhere::sparse::inverted {

template <typename IndexType>
class BlockMaxMaxScoreSearcher : public RankedSearcher {
 public:
    struct Cursor {
        typename IndexType::posting_list_iterator index_cursor;
        DimScorer scorer;
        float max_score;
        BlockMaxDataCursor block_max_data_cursor;
        float weight;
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

        [[nodiscard]] float
        block_max_score() const noexcept {
            return block_max_data_cursor.score() * weight;
        }

        [[nodiscard]] uint32_t
        block_max_vec_id() const noexcept {
            return block_max_data_cursor.vec_id();
        }

        void
        block_max_next_geq(uint32_t vec_id) {
            block_max_data_cursor.next_geq(vec_id);
        }
    };

    explicit BlockMaxMaxScoreSearcher(const IndexType& index, std::vector<std::pair<uint32_t, float>>& query,
                                      const std::shared_ptr<IndexScorer>& search_scorer, const uint32_t k,
                                      const uint32_t max_vec_id, const BitsetView& bitset, float dim_max_score_ratio,
                                      size_t bulk_query_nnz_threshold,
                                      float shared_filter_threshold = kDefaultSharedFilterThreshold)
        : RankedSearcher(k),
          filter_(bitset, max_vec_id, shared_filter_threshold),
          bm25_context_(index.get_row_sums(), *search_scorer),
          cursors_([&]() {
              auto cursors = make_cursors(index, query, search_scorer, bm25_context_, filter_, dim_max_score_ratio);
              // Prefer cheaper high-impact lists as essential, just as in DAAT MaxScore.
              std::vector<size_t> order(cursors.size());
              for (size_t i = 0; i < order.size(); ++i) {
                  order[i] = i;
              }
              std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                  const double left = static_cast<double>(cursors[a].max_score) /
                                      std::max<size_t>(1, cursors[a].index_cursor.posting_count());
                  const double right = static_cast<double>(cursors[b].max_score) /
                                       std::max<size_t>(1, cursors[b].index_cursor.posting_count());
                  return left != right ? left > right : a < b;
              });
              std::vector<Cursor> sorted;
              sorted.reserve(cursors.size());
              for (const auto i : order) {
                  sorted.push_back(std::move(cursors[i]));
              }
              return sorted;
          }()),
          max_vec_id_(filter_.bounds.upper_bound),
          scorer_type_(search_scorer->config().scorer_type),
          bulk_query_nnz_threshold_(bulk_query_nnz_threshold),
          filter_mode_(GetPostingFilterMode(bitset, max_vec_id)) {
    }

    void
    search() override {
        if (cursors_.empty()) {
            return;
        }

        if (scorer_type_ == IndexScorerType::BM25) {
            run_sorted_dispatch<IndexScorerType::BM25>();
        } else {
            run_sorted_dispatch<IndexScorerType::IP>();
        }
    }

 private:
    [[nodiscard]] std::vector<float>
    calc_upper_bounds() const {
        std::vector<float> upper_bounds(cursors_.size() + 1, 0.0f);
        float bound_sum = 0.0f;
        for (size_t i = cursors_.size() - 1; i + 1 > 0; --i) {
            bound_sum += cursors_[i].max_score;
            upper_bounds[i] = bound_sum;
        }
        return upper_bounds;
    }

    template <IndexScorerType ScorerType, PostingFilterMode FilterMode, bool SharedFilter, typename BM25Ctx>
    __attribute__((noinline)) void
    run_sorted_linear_impl(const BM25Ctx& bm25) {
        auto upper_bounds = calc_upper_bounds();

        float threshold = topk_.Threshold();

        size_t ne_start_cursor_id = cursors_.size();
        uint32_t curr_cand_vec_id = (*std::min_element(cursors_.begin(), cursors_.end(), [](auto&& lhs, auto&& rhs) {
                                        return lhs.vec_id() < rhs.vec_id();
                                    })).vec_id();

        while (ne_start_cursor_id > 0 && curr_cand_vec_id < max_vec_id_) {
            if constexpr (SharedFilter) {
                curr_cand_vec_id = filter_.advance(curr_cand_vec_id);
                if (curr_cand_vec_id >= max_vec_id_) {
                    return;
                }
            }
            float score = 0;
            uint32_t next_cand_vec_id = max_vec_id_;
            float doc_norm = 0.0F;
            if constexpr (ScorerType == IndexScorerType::BM25 && !SharedFilter) {
                doc_norm = bm25.doc_norm(curr_cand_vec_id);
            }

            auto score_term = [&](Cursor& cursor, float norm) -> float {
                if constexpr (ScorerType == IndexScorerType::BM25) {
                    const float tf = static_cast<float>(cursor.index_cursor.val());
                    return bm25.score(cursor.qval_p1, tf, norm);
                } else {
                    return cursor.score();
                }
            };

            if constexpr (SharedFilter) {
                if (!filter_.score_one<ScorerType>(cursors_.data(), ne_start_cursor_id, curr_cand_vec_id,
                                                   next_cand_vec_id, score, doc_norm, bm25, score_term)) {
                    curr_cand_vec_id = next_cand_vec_id;
                    continue;
                }
            } else {
                // score essential list and find next
                for (auto& cursor : std::span(cursors_.data(), ne_start_cursor_id)) {
                    if (cursor.vec_id() == curr_cand_vec_id) {
                        score += score_term(cursor, doc_norm);
                        cursor.template next<FilterMode>();
                        if constexpr (ScorerType == IndexScorerType::BM25) {
                            if (cursor.vec_id() < max_vec_id_) {
                                bm25.prefetch_document(cursor.vec_id());
                            }
                        }
                    }
                    if (cursor.vec_id() < next_cand_vec_id) {
                        next_cand_vec_id = cursor.vec_id();
                    }
                }
            }

            if (score + upper_bounds[ne_start_cursor_id] > threshold) {
                // Bounds are scaled for pruning. Never add them into the actual posting score.
                float remaining_block_bound = 0.0F;
                const auto first_non_essential = cursors_.begin() + ne_start_cursor_id;
                auto suffix = upper_bounds.cbegin() + ne_start_cursor_id + 1;
                for (auto it = first_non_essential; it != cursors_.end(); ++it, ++suffix) {
                    auto& cursor = *it;
                    if (cursor.block_max_vec_id() < curr_cand_vec_id) {
                        cursor.block_max_next_geq(curr_cand_vec_id);
                    }
                    remaining_block_bound += cursor.block_max_score();
                    if (score + remaining_block_bound + *suffix <= threshold) {
                        break;
                    }
                }
                for (auto it = first_non_essential; it != cursors_.end() && score + remaining_block_bound > threshold;
                     ++it) {
                    auto& cursor = *it;
                    cursor.template next_geq<FilterMode>(curr_cand_vec_id);
                    if (cursor.vec_id() == curr_cand_vec_id) {
                        score += score_term(cursor, doc_norm);
                    }
                    remaining_block_bound -= cursor.block_max_score();
                }
                if (score > threshold) {
                    topk_.Push(score, curr_cand_vec_id);
                    threshold = topk_.Threshold();
                    // update non-essential lists
                    while (ne_start_cursor_id != 0 && upper_bounds[ne_start_cursor_id - 1] <= threshold) {
                        --ne_start_cursor_id;
                    }
                }
            }
            curr_cand_vec_id = next_cand_vec_id;
        }
    }

    template <IndexScorerType ScorerType, PostingFilterMode FilterMode, bool SharedFilter = false>
    void
    run_sorted_linear() {
        if constexpr (ScorerType == IndexScorerType::BM25) {
            bm25_context_.dispatch(
                [&](const auto& bm25) { run_sorted_linear_impl<ScorerType, FilterMode, SharedFilter>(bm25); });
        } else {
            run_sorted_linear_impl<ScorerType, FilterMode, SharedFilter>(bm25_context_);
        }
    }

    template <IndexScorerType ScorerType, PostingFilterMode FilterMode, bool SharedFilter = false>
    void
    run_sorted_bulk() {
        // Batch essential postings in a fixed-size inner window. Non-essential block maxima are cached over their
        // common validity range, so block boundaries tighten candidate completion without fragmenting the score
        // window into many tiny ranges for long queries.
        auto upper_bounds = calc_upper_bounds();
        auto above_threshold = [&](float score) { return topk_.WouldEnter(score); };

        const size_t cursor_count = cursors_.size();
        Cursor* const cursor_data = cursors_.data();
        Cursor* const cursor_end = cursor_data + cursor_count;
        size_t essential_count = cursor_count;
        uint32_t cached_block_window_max = 0;
        float cached_block_upper_bound = 0.0F;
        std::vector<float> cached_block_scores(cursor_count, 0.0F);
        float* const cached_scores_data = cached_block_scores.data();

        auto update_non_essential_lists = [&]() {
            const size_t previous_essential_count = essential_count;
            while (essential_count != 0 && !above_threshold(upper_bounds[essential_count - 1])) {
                --essential_count;
            }
            if (essential_count != previous_essential_count) {
                // A newly non-essential cursor changes both the block sum and its common validity range.
                cached_block_window_max = 0;
            }
            return essential_count != 0;
        };

        if (!update_non_essential_lists()) {
            return;
        }

        auto score_term = [&](Cursor& cursor, float doc_norm) -> float {
            if constexpr (ScorerType == IndexScorerType::BM25) {
                const float tf = static_cast<float>(cursor.index_cursor.val());
                return bm25_context_.score(cursor.qval_p1, tf, doc_norm);
            } else {
                return cursor.score();
            }
        };

        auto refresh_block_upper_bound = [&](uint32_t vec_id) {
            if (vec_id < cached_block_window_max) {
                return;
            }

            cached_block_upper_bound = 0.0F;
            cached_block_window_max = max_vec_id_;
            float* cached_score = cached_scores_data + essential_count;
            for (Cursor* it = cursor_data + essential_count; it != cursor_end; ++it, ++cached_score) {
                auto& cursor = *it;
                float block_score = 0.0F;
                if (cursor.vec_id() < max_vec_id_) {
                    // There cannot be a match before the posting cursor. Advancing the block cursor to that posting
                    // skips filtered/exhausted blocks while keeping one bound valid through the selected block end.
                    const uint32_t block_lower_bound = std::max(vec_id, cursor.vec_id());
                    if (cursor.block_max_vec_id() < block_lower_bound) {
                        cursor.block_max_next_geq(block_lower_bound);
                    }
                    block_score = cursor.block_max_score();
                    const uint32_t block_window_max = static_cast<uint32_t>(
                        std::min<uint64_t>(max_vec_id_, static_cast<uint64_t>(cursor.block_max_vec_id()) + 1));
                    cached_block_window_max = std::min(cached_block_window_max, block_window_max);
                }
                *cached_score = block_score;
                cached_block_upper_bound += block_score;
            }
        };

        auto complete_candidate = [&](uint32_t vec_id, float score, float doc_norm) {
            // Preserve MaxScore's (possibly ratio-adjusted) global gate before paying for block metadata.
            if (!above_threshold(score + upper_bounds[essential_count])) {
                return;
            }

            refresh_block_upper_bound(vec_id);
            if (!above_threshold(score + cached_block_upper_bound)) {
                return;
            }

            float remaining_block_upper_bound = cached_block_upper_bound;
            const float* cached_score = cached_scores_data + essential_count;
            for (Cursor* it = cursor_data + essential_count; it != cursor_end; ++it, ++cached_score) {
                auto& cursor = *it;
                cursor.template next_geq<FilterMode>(vec_id);
                if (cursor.vec_id() == vec_id) {
                    score += score_term(cursor, doc_norm);
                }
                remaining_block_upper_bound = std::max(0.0F, remaining_block_upper_bound - *cached_score);
                if (!above_threshold(score + remaining_block_upper_bound)) {
                    return;
                }
            }
            topk_.Push(score, vec_id);
        };

        if constexpr (SharedFilter) {
            filter_.score_bulk<ScorerType>(cursor_data, essential_count, bm25_context_, score_term, complete_candidate,
                                           update_non_essential_lists);
            return;
        }

        // Keep these buffers uninitialized for queries that reduce to a single essential posting list.
        std::array<float, kBulkWindowSize> window_scores;
        std::array<uint64_t, kBulkWindowSize / 64> window_matches;
        bool window_buffers_initialized = false;

        while (true) {
            uint32_t window_min = max_vec_id_;
            uint32_t second_vec_id = max_vec_id_;
            Cursor* lead_cursor = cursor_data;
            for (auto& cursor : std::span(cursor_data, essential_count)) {
                const uint32_t vec_id = cursor.vec_id();
                if (vec_id < window_min) {
                    second_vec_id = window_min;
                    window_min = vec_id;
                    lead_cursor = &cursor;
                } else if (vec_id < second_vec_id) {
                    second_vec_id = vec_id;
                }
            }
            if (window_min >= max_vec_id_) [[unlikely]] {
                return;
            }

            const uint32_t window_max = static_cast<uint32_t>(
                std::min<uint64_t>(max_vec_id_, static_cast<uint64_t>(window_min) + kBulkWindowSize));

            // A lone lead list needs no score buffer. The same direct path wins while all other essential lists are
            // at least half a window away.
            const bool single_lead_range =
                essential_count == 1 || static_cast<uint64_t>(window_min) + kBulkWindowSize / 2 <= second_vec_id;
            if (single_lead_range) {
                const uint32_t range_max = essential_count == 1 ? window_max : std::min(window_max, second_vec_id);
                auto& cursor = *lead_cursor;
                while (cursor.vec_id() < range_max) {
                    const uint32_t vec_id = cursor.vec_id();
                    float doc_norm = 0.0F;
                    if constexpr (ScorerType == IndexScorerType::BM25) {
                        doc_norm = bm25_context_.doc_norm(vec_id);
                    }
                    const float score = score_term(cursor, doc_norm);
                    cursor.template next<FilterMode>();
                    if constexpr (ScorerType == IndexScorerType::BM25) {
                        if (cursor.vec_id() < max_vec_id_) {
                            bm25_context_.prefetch_document(cursor.vec_id());
                        }
                    }
                    complete_candidate(vec_id, score, doc_norm);
                }
            } else {
                if (!window_buffers_initialized) {
                    window_scores.fill(0.0F);
                    window_matches.fill(0);
                    window_buffers_initialized = true;
                }

                for (auto& cursor : std::span(cursor_data, essential_count)) {
                    if constexpr (ScorerType == IndexScorerType::BM25) {
                        AccumulateBM25Bulk<FilterMode>(cursor.index_cursor, cursor.qval_p1, bm25_context_, window_min,
                                                       window_max, window_scores.data(), window_matches.data());
                    } else {
                        AccumulateIPBulk<FilterMode>(cursor.index_cursor, cursor.qval_p1, window_min, window_max,
                                                     window_scores.data(), window_matches.data());
                    }
                    if constexpr (ScorerType == IndexScorerType::BM25) {
                        if (cursor.vec_id() < max_vec_id_) {
                            bm25_context_.prefetch_document(cursor.vec_id());
                        }
                    }
                }

                const size_t window_word_count = (static_cast<size_t>(window_max - window_min) + 63) / 64;
                for (size_t word_index = 0; word_index < window_word_count; ++word_index) {
                    uint64_t matches = std::exchange(window_matches[word_index], 0);
                    if (topk_.Full() && std::popcount(matches) >= 16) {
                        matches = FilterBulkCandidates(window_scores.data() + word_index * 64, matches,
                                                       upper_bounds[essential_count], topk_.Threshold());
                    }
                    while (matches != 0) {
                        const uint32_t bit_index = static_cast<uint32_t>(std::countr_zero(matches));
                        matches &= matches - 1;
                        const uint32_t offset = static_cast<uint32_t>(word_index * 64) + bit_index;
                        const uint32_t vec_id = window_min + offset;
                        const float score = std::exchange(window_scores[offset], 0.0F);
                        float doc_norm = 0.0F;
                        if constexpr (ScorerType == IndexScorerType::BM25) {
                            doc_norm = bm25_context_.doc_norm(vec_id);
                        }
                        complete_candidate(vec_id, score, doc_norm);
                    }
                }
            }

            if (!update_non_essential_lists()) {
                return;
            }
        }
    }

    template <IndexScorerType ScorerType, PostingFilterMode FilterMode, bool SharedFilter = false>
    void
    run_sorted() {
        if (cursors_.size() >= bulk_query_nnz_threshold_) {
            run_sorted_bulk<ScorerType, FilterMode, SharedFilter>();
        } else {
            run_sorted_linear<ScorerType, FilterMode, SharedFilter>();
        }
    }

    template <IndexScorerType ScorerType>
    void
    run_sorted_dispatch() {
        if (filter_.shared) {
            run_sorted<ScorerType, PostingFilterMode::None, true>();
            return;
        }
        // TODO: Check whether template-based handling of filter_mode_ is really needed, or whether passing
        // filter_mode_ directly as a field to the hot path performs equally well.
        switch (filter_mode_) {
            case PostingFilterMode::None:
                run_sorted<ScorerType, PostingFilterMode::None>();
                break;
            case PostingFilterMode::Direct:
                run_sorted<ScorerType, PostingFilterMode::Direct>();
                break;
            case PostingFilterMode::Generic:
                run_sorted<ScorerType, PostingFilterMode::Generic>();
                break;
        }
    }

    static std::vector<Cursor>
    make_cursors(const IndexType& index, const std::vector<std::pair<uint32_t, float>>& query,
                 const std::shared_ptr<IndexScorer>& index_scorer, const BM25ScoringContext& bm25_context,
                 const MaxScoreFilter& filter, float dim_max_score_ratio) {
        if (filter.bounds.lower_bound >= filter.bounds.upper_bound) {
            return {};
        }
        std::vector<Cursor> cursors;
        cursors.reserve(query.size());
        for (const auto& [dim_id, dim_val] : query) {
            cursors.push_back(Cursor{filter.posting_cursor(index, dim_id), index_scorer->dim_scorer(dim_val),
                                     dim_max_score_ratio * index.get_dim_max_score(dim_id, dim_val),
                                     index.get_block_max_data_cursor(dim_id), dim_val * dim_max_score_ratio,
                                     bm25_context.query_component(dim_val)});
        }
        return cursors;
    }

    MaxScoreFilter filter_;
    BM25ScoringContext bm25_context_;
    std::vector<Cursor> cursors_;
    uint32_t max_vec_id_;
    IndexScorerType scorer_type_;
    const size_t bulk_query_nnz_threshold_;
    const PostingFilterMode filter_mode_;
};
}  // namespace knowhere::sparse::inverted
