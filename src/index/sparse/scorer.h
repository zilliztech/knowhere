#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <vector>

#include "index/sparse/row_sums_storage.h"

namespace knowhere::sparse::inverted {

enum class IndexScorerType { UNKNOWN, IP, BM25 };

struct IndexScorerConfig {
    IndexScorerType scorer_type;

    union {
        struct {
            float k1;
            float b;
            float avgdl;
        } bm25;
    } scorer_params;
};

[[nodiscard]] inline bool
valid_bm25_scorer(const IndexScorerConfig& config) noexcept {
    if (config.scorer_type != IndexScorerType::BM25) {
        return false;
    }
    const auto& bm25 = config.scorer_params.bm25;
    return std::isfinite(bm25.k1) && bm25.k1 >= 0 && std::isfinite(bm25.b) && bm25.b >= 0 && bm25.b <= 1 &&
           std::isfinite(bm25.avgdl) && bm25.avgdl > 0;
}

// Convert a stored, unweighted term or block maximum into a query-time pruning bound.
// BM25 first corrects the maximum for the search avgdl. The configured ratio then scales
// the corrected bound, so a ratio below 1 prunes equally hard whatever the averages are.
class ScoreUpperBound {
 public:
    ScoreUpperBound(float ratio, const IndexScorerConfig& config, float build_avgdl) : ratio_(ratio) {
        if (config.scorer_type != IndexScorerType::BM25) {
            return;
        }
        // Leave room for FP32 rounding in the build and search scorers, including FMA differences.
        calibrate_ = true;
        margin_ = kRoundingMargin;
        const auto& bm25 = config.scorer_params.bm25;
        if (bm25.avgdl > build_avgdl && bm25.k1 > 0 && bm25.b > 0) {
            r_ = static_cast<double>(build_avgdl) / bm25.avgdl;
            slope_ = (1.0 - r_) / (1.0f + bm25.k1);
        }
    }

    [[nodiscard]] float
    ratio() const noexcept {
        return ratio_;
    }

    [[nodiscard]] float
    operator()(float maximum, float weight) const noexcept {
        if (weight == 0) {
            return 0;
        }
        const float floor = margin_ * (maximum * weight);
        if (slope_ == 0 || maximum <= 0 || !std::isfinite(maximum)) {
            return ratio_ * floor;
        }
        // Write the build score as K/(1+x+y) <= M, with K=1+k1, x=k1*(1-b)/tf
        // and y=k1*b*dl/(build_avgdl*tf). At search time 1+x+r*y >= 1-r+r*K/M.
        // Thus M/(r+(1-r)*M/K) bounds the score. Apply the query weight only afterwards.
        const double upper = maximum / (r_ + slope_ * maximum);
        return ratio_ * std::max(floor, static_cast<float>(upper * weight * margin_));
    }

    // MaxScore compares a partial score plus a suffix sum against the heap threshold.
    // Adding small terms one at a time to a large prefix can round up even when the
    // grouped sum ties the threshold. Reserve an absolute margin at the scale of the
    // entire query for scoring, accumulating bounds and subtracting completed blocks.
    template <typename Cursor>
    [[nodiscard]] float
    sum_rounding_margin(const std::vector<Cursor>& cursors) const noexcept {
        if (!calibrate_ || cursors.size() < 2) {
            return 0;
        }
        double total = 0;
        for (const auto& cursor : cursors) {
            total += cursor.max_score;
        }
        return static_cast<float>(2 * std::numeric_limits<float>::epsilon() * cursors.size() * total);
    }

 private:
    static constexpr float kRoundingMargin = 1.0f + 16 * std::numeric_limits<float>::epsilon();
    float ratio_;
    float margin_ = 1.0f;
    bool calibrate_ = false;
    double r_ = 1.0;
    double slope_ = 0.0;
};

/**
 * DimScorer is a function that computes a relevance score for a vector.
 * @param uint32_t The vector ID
 * @param float The vector's dimension value, such as term frequency in BM25 or value in IP
 * @return float The computed relevance score
 */
using DimScorer = std::function<float(uint32_t, float)>;

[[nodiscard]] inline float
bm25_score_with_doc_norm(float qval_p1, float tf, float p2, float doc_norm) noexcept {
    return qval_p1 * tf / ((tf + p2) + doc_norm);
}

/** Index scorer construct scorers for dimensions in the index. */
class IndexScorer {
 public:
    IndexScorer() = default;
    IndexScorer(const IndexScorer&) = default;
    IndexScorer(IndexScorer&&) noexcept = default;
    IndexScorer&
    operator=(const IndexScorer&) = delete;
    IndexScorer&
    operator=(IndexScorer&&) noexcept = delete;
    virtual ~IndexScorer() = default;
    [[nodiscard]] virtual DimScorer
    dim_scorer(float qval) const = 0;
    [[nodiscard]] virtual float
    vec_score(uint32_t rid, float rval) const = 0;

    [[nodiscard]] const IndexScorerConfig&
    config() const {
        return config_;
    }

 protected:
    IndexScorerConfig config_;
};

/** Index scorer for IP. */
struct IPIndexScorer : public IndexScorer {
 public:
    explicit IPIndexScorer() {
        config_.scorer_type = IndexScorerType::IP;
    }

    [[nodiscard]] DimScorer
    dim_scorer(float qval) const override {
        return [qval](uint32_t rid, float rval) { return qval * rval; };
    }

    [[nodiscard]] float
    vec_score(uint32_t rid, float rval) const override {
        return rval;
    }
};

/** Index scorer for BM25. */
struct BM25IndexScorer : public IndexScorer {
 public:
    explicit BM25IndexScorer(const float k1, const float b, const float avgdl, const RowSumsStorage& row_sums)
        : p1_(k1 + 1), p2_(k1 * (1 - b)), p3_(k1 * b / avgdl), row_sums_(row_sums) {
        config_.scorer_type = IndexScorerType::BM25;
        config_.scorer_params.bm25.k1 = k1;
        config_.scorer_params.bm25.b = b;
        config_.scorer_params.bm25.avgdl = avgdl;
    }

    ~BM25IndexScorer() override = default;

    // In senario of BM25, qval is IDF value, rval is TF value
    [[nodiscard]] DimScorer
    dim_scorer(float qval) const override {
        const float qval_p1 = qval * p1_;
        return [&, qval_p1](uint32_t rid, uint32_t rval) {
            return qval_p1 * rval / (rval + p2_ + p3_ * row_sums_.get(rid));
        };
    }

    [[nodiscard]] float
    vec_score(uint32_t rid, float rval) const override {
        return p1_ * rval / (rval + p2_ + p3_ * row_sums_.get(rid));
    }

    [[nodiscard]] const RowSumsStorage&
    row_sums() const {
        return row_sums_;
    }

    [[nodiscard]] float
    p1() const {
        return p1_;
    }

    [[nodiscard]] float
    p2() const {
        return p2_;
    }

    [[nodiscard]] float
    p3() const {
        return p3_;
    }

 protected:
    const float p1_;
    const float p2_;
    const float p3_;
    const RowSumsStorage& row_sums_;
};

class BM25ScoringContext {
 public:
    template <RowSumsStorage::Mode Mode>
    struct FastView {
        const void* data_ptr{nullptr};
        float p2{0.0F};
        float p3{0.0F};

        [[nodiscard]] inline float
        doc_norm(uint32_t vec_id) const noexcept {
            if constexpr (Mode == RowSumsStorage::Mode::U16) {
                uint16_t v = 0;
                std::memcpy(&v, static_cast<const uint8_t*>(data_ptr) + static_cast<size_t>(vec_id) * sizeof(uint16_t),
                            sizeof(v));
                return p3 * static_cast<float>(v);
            } else if constexpr (Mode == RowSumsStorage::Mode::U8) {
                return p3 * static_cast<float>(static_cast<const uint8_t*>(data_ptr)[vec_id]);
            } else if constexpr (Mode == RowSumsStorage::Mode::Float32) {
                return p3 * static_cast<const float*>(data_ptr)[vec_id];
            } else {
                return p3 * static_cast<const RowSumsStorage*>(data_ptr)->get(vec_id);
            }
        }

        inline void
        prefetch_document(uint32_t vec_id) const noexcept {
            if constexpr (Mode == RowSumsStorage::Mode::U16) {
                __builtin_prefetch(
                    static_cast<const uint8_t*>(data_ptr) + static_cast<size_t>(vec_id) * sizeof(uint16_t), 0, 3);
            } else if constexpr (Mode == RowSumsStorage::Mode::U8) {
                __builtin_prefetch(static_cast<const uint8_t*>(data_ptr) + vec_id, 0, 3);
            } else if constexpr (Mode == RowSumsStorage::Mode::Float32) {
                __builtin_prefetch(static_cast<const float*>(data_ptr) + vec_id, 0, 3);
            } else {
                static_cast<const RowSumsStorage*>(data_ptr)->prefetch(vec_id);
            }
        }

        [[nodiscard]] inline float
        score(float qval_p1, float tf, float doc_norm) const noexcept {
            return bm25_score_with_doc_norm(qval_p1, tf, p2, doc_norm);
        }

        [[nodiscard]] inline float
        denominator_bias() const noexcept {
            return p2;
        }
    };

    // The search request owns the immutable row-sum storage for this context's lifetime.
    explicit BM25ScoringContext(const RowSumsStorage& row_sums, const IndexScorer& scorer)
        : row_sums_(&row_sums), mode_(row_sums.mode()) {
        if (scorer.config().scorer_type == IndexScorerType::BM25) {
            const auto* bm25_scorer = dynamic_cast<const BM25IndexScorer*>(&scorer);
            assert(bm25_scorer != nullptr);
            p1_ = bm25_scorer->p1();
            p2_ = bm25_scorer->p2();
            p3_ = bm25_scorer->p3();
        }
        if (mode_ == RowSumsStorage::Mode::Float32) {
            float_ptr_ = row_sums.raw_float_data();
        } else if (mode_ == RowSumsStorage::Mode::U8 || mode_ == RowSumsStorage::Mode::U16) {
            byte_ptr_ = row_sums.raw_bytes_data();
        }
    }

    template <typename Fn>
    void
    dispatch(Fn&& fn) const {
        if (mode_ == RowSumsStorage::Mode::U16) [[likely]] {
            fn(FastView<RowSumsStorage::Mode::U16>{byte_ptr_, p2_, p3_});
            return;
        }
        if (mode_ == RowSumsStorage::Mode::Float32) {
            fn(FastView<RowSumsStorage::Mode::Float32>{float_ptr_, p2_, p3_});
            return;
        }
        if (mode_ == RowSumsStorage::Mode::U8) {
            fn(FastView<RowSumsStorage::Mode::U8>{byte_ptr_, p2_, p3_});
            return;
        }
        fn(*this);
    }

    [[nodiscard]] float
    query_component(float query_value) const noexcept {
        return query_value * p1_;
    }

    [[nodiscard]] inline float
    doc_norm(uint32_t vec_id) const noexcept {
        if (mode_ == RowSumsStorage::Mode::U16) [[likely]] {
            uint16_t v = 0;
            std::memcpy(&v, byte_ptr_ + static_cast<size_t>(vec_id) * sizeof(uint16_t), sizeof(v));
            return p3_ * static_cast<float>(v);
        }
        if (mode_ == RowSumsStorage::Mode::Float32) {
            return p3_ * float_ptr_[vec_id];
        }
        if (mode_ == RowSumsStorage::Mode::U8) {
            return p3_ * static_cast<float>(byte_ptr_[vec_id]);
        }
        return p3_ * row_sums_->get(vec_id);
    }

    [[nodiscard]] float
    score(float qval_p1, float tf, float doc_norm) const noexcept {
        return bm25_score_with_doc_norm(qval_p1, tf, p2_, doc_norm);
    }

    [[nodiscard]] float
    denominator_bias() const noexcept {
        return p2_;
    }

    inline void
    prefetch_document(uint32_t vec_id) const noexcept {
        if (mode_ == RowSumsStorage::Mode::U16) [[likely]] {
            __builtin_prefetch(byte_ptr_ + static_cast<size_t>(vec_id) * sizeof(uint16_t), 0, 3);
            return;
        }
        if (mode_ == RowSumsStorage::Mode::Float32) {
            __builtin_prefetch(float_ptr_ + vec_id, 0, 3);
            return;
        }
        if (mode_ == RowSumsStorage::Mode::U8) {
            __builtin_prefetch(byte_ptr_ + vec_id, 0, 3);
            return;
        }
        row_sums_->prefetch(vec_id);
    }

 private:
    const RowSumsStorage* row_sums_;
    const uint8_t* byte_ptr_{nullptr};
    const float* float_ptr_{nullptr};
    RowSumsStorage::Mode mode_{RowSumsStorage::Mode::Float32};
    float p1_{1.0F};
    float p2_{0.0F};
    float p3_{0.0F};
};
}  // namespace knowhere::sparse::inverted
