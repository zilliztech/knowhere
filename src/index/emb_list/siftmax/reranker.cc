// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#include "reranker.h"

#include <faiss/utils/Heap.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "builder.h"
#include "sign_scan.h"

namespace knowhere::siftmax {

namespace {

// Preserve first-stage order for ties and count each real document only once toward the heap threshold.
std::vector<size_t>
EligibleDocuments(const TokenStore& store, std::span<const size_t> candidates, size_t k) {
    if (store.rotation == nullptr) {
        throw std::invalid_argument("SiftMax requires a built store");
    }

    std::vector<size_t> documents;
    if (k == 0) {
        return documents;
    }

    std::unordered_set<size_t> seen;
    for (const size_t doc : candidates) {
        if (doc >= store.doc_token_offsets.size() - 1) {
            throw std::out_of_range("Invalid SiftMax candidate document ID");
        }
        if (store.doc_token_offsets[doc] != store.doc_token_offsets[doc + 1] && seen.insert(doc).second) {
            documents.push_back(doc);
        }
    }
    return documents;
}

std::vector<size_t>
EligibleDocuments(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidates, size_t k) {
    if (query.tokens.empty()) {
        throw std::invalid_argument("SiftMax requires a prepared query");
    }
    return EligibleDocuments(store, candidates, k);
}

}  // namespace

float
RefineTokenMaximum(const TokenStore& store, size_t doc, const QueryToken& query, PairRefinement mode,
                   RefinementScratch& scratch, RerankStats& stats, CentroidLookup centroids) {
    const size_t count = store.doc_token_offsets.at(doc + 1) - store.doc_token_offsets.at(doc);
    if (mode == PairRefinement::ArticleGate && count > 1) {
        // Section 5.4 uses the maximum lower endpoint across every real token, including later blocks.
        scratch.pair_uppers.resize(count);
        float row_lower = std::numeric_limits<float>::lowest();
        std::array<SignScore, TokenStore::kBlockSize> scores;
        for (size_t first = 0; first < count; first += scores.size()) {
            const size_t lanes = ScoreSignBlock(store, doc, first / scores.size(), query, scores, centroids);
            ++stats.rescanned_sign_blocks;
            for (size_t lane = 0; lane < lanes; ++lane) {
                row_lower = std::max(row_lower, scores[lane].bounds.lower);
                scratch.pair_uppers[first + lane] = scores[lane].bounds.upper;
            }
        }

        float best = std::numeric_limits<float>::lowest();
        for (size_t i = 0; i < count; ++i) {
            if (scratch.pair_uppers[i] >= row_lower) {
                best = std::max(best, ScoreRefinedToken(store, doc, i, query, scratch, centroids));
                ++stats.refined_pairs;
            }
        }
        return best;
    }

    // Seed from a real token so an all-negative row and a singleton both have the same semantics as full refinement.
    float best = ScoreRefinedToken(store, doc, 0, query, scratch, centroids);
    if (mode == PairRefinement::Full || count == 1) {
        for (size_t i = 1; i < count; ++i) {
            best = std::max(best, ScoreRefinedToken(store, doc, i, query, scratch, centroids));
        }
        stats.refined_pairs += count;
        return best;
    }

    ++stats.refined_pairs;
    std::array<float, TokenStore::kBlockSize> gates;
#if defined(__x86_64__) || defined(__aarch64__)
#if defined(__x86_64__)
    const auto can_score_mask = [&store] {
        return IsAvx512SignScan(faiss::SIMDConfig::get_level()) && CanGatherCentroidTerms(store);
    };
    constexpr auto score_mask = ScoreReferenceGateMaskAvx512;
#else
    const auto can_score_mask = [] { return IsNeonSignScan(faiss::SIMDConfig::get_level()); };
    constexpr auto score_mask = ScoreReferenceGateMaskNeon;
#endif
    if (mode == PairRefinement::ReferenceGate && HasPackedSignTerms(store, query, centroids) && can_score_mask()) {
        const auto row = GetPackedSignRow(store, doc);
        for (size_t first = 0; first < count; first += gates.size()) {
            uint32_t mask = score_mask(row, first, query, centroids, best, gates);
            ++stats.rescanned_sign_blocks;
            if (first == 0) {
                mask &= ~1u;
            }
            while (mask != 0) {
                const size_t lane = std::countr_zero(mask);
                mask &= mask - 1;
                // Earlier refinements can raise the cutoff after the vector comparison.
                if (gates[lane] > best) {
                    best = std::max(best, ScoreRefinedToken(store, doc, first + lane, query, scratch, centroids));
                    ++stats.refined_pairs;
                }
            }
        }
        return best;
    }
#endif

    for (size_t first = 0; first < count; first += gates.size()) {
        const size_t lanes = ScorePairGateBlock(store, doc, first / gates.size(), query,
                                                mode == PairRefinement::RoundingAwareGate, gates, centroids);
        ++stats.rescanned_sign_blocks;
        for (size_t lane = first == 0 ? 1 : 0; lane < lanes; ++lane) {
            if (gates[lane] > best) {
                best = std::max(best, ScoreRefinedToken(store, doc, first + lane, query, scratch, centroids));
                ++stats.refined_pairs;
            }
        }
    }
    return best;
}

namespace {

void
RefineDocuments(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> documents, size_t k,
                PairRefinement mode, RerankStats& stats, std::vector<RankedDocument>& results,
                const QueryCentroidTable& centroids, size_t* sign_computations) {
    std::vector<RankedDocument> ranked;
    ranked.reserve(documents.size());
    RefinementScratch scratch;
    for (const size_t doc : documents) {
        float sum = 0;
        for (size_t q = 0; q < query.tokens.size(); ++q) {
            sum += RefineTokenMaximum(store, doc, query.tokens[q], mode, scratch, stats,
                                      centroids.Row(q, sign_computations));
        }
        ranked.push_back({.doc_id = doc, .maxsim = sum});
    }

    SelectTopDocuments(ranked, k, results);
}

}  // namespace

void
SelectTopDocuments(std::span<const RankedDocument> scored, size_t k, std::vector<RankedDocument>& results) {
    const size_t count = std::min(k, scored.size());
    // A stable sort would also preserve the first-stage order for equal MaxSim scores:
    // results.assign(scored.begin(), scored.end());
    // std::stable_sort(results.begin(), results.end(),
    //                  [](const RankedDocument& a, const RankedDocument& b) { return a.maxsim > b.maxsim; });
    // results.resize(count);
    // libstdc++ 12 implements stable_sort using the deprecated std::get_temporary_buffer, which clang-tidy 22
    // reports as an error in CI. Use the original candidate position to break ties in partial_sort instead.
    std::vector<size_t> order(scored.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](size_t a, size_t b) {
        return scored[a].maxsim == scored[b].maxsim ? a < b : scored[a].maxsim > scored[b].maxsim;
    });

    results.resize(count);
    for (size_t i = 0; i < count; ++i) {
        results[i] = scored[order[i]];
    }
}

void
RerankExhaustive(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidate_doc_ids,
                 size_t k, std::vector<RankedDocument>& results) {
    const auto documents = EligibleDocuments(store, query, candidate_doc_ids, k);
    RerankStats stats;
    RefineDocuments(store, query, documents, k, PairRefinement::Full, stats, results, {}, nullptr);
}

namespace {

float
RoundUp(float value) {
    return std::nextafter(value, std::numeric_limits<float>::max());
}

// Return how many query tokens were scanned. An early rejection supplies only an upper endpoint.
size_t
ScanDocument(const TokenStore& store, const PreparedQuery& query, size_t doc_id, std::span<ScoreBounds> maxima,
             std::optional<float> threshold, ScoreBounds& document, const QueryCentroidTable& centroids,
             size_t* sign_computations, float geometry_alpha) {
    if (doc_id >= store.doc_block_offsets.size() - 1) {
        throw std::out_of_range("Invalid SiftMax candidate document ID");
    }
    const size_t n = query.tokens.size();
    const size_t blocks = store.doc_block_offsets[doc_id + 1] - store.doc_block_offsets[doc_id];
    if (blocks == 0 || n == 0 || maxima.size() != n) {
        throw std::invalid_argument("SiftMax document bounds require real tokens and one output per query token");
    }

    if (threshold.has_value()) {
        std::fill(maxima.begin(), maxima.end(), ScoreBounds{.lower = -kUnitIpLimit, .upper = kUnitIpLimit});
    }
    float scanned_upper = 0.f;
    for (size_t pos = 0; pos < n; ++pos) {
        const size_t q = query.scan_order.empty() ? pos : query.scan_order[pos];
        const auto centroid_row = centroids.Row(q, sign_computations);
        const auto bounds = ScoreSignRow(store, doc_id, query.tokens[q], centroid_row,
                                         {.lower = -kUnitIpLimit, .upper = -kUnitIpLimit});
        maxima[q] = {.lower = std::min(kUnitIpLimit, bounds.lower), .upper = std::min(kUnitIpLimit, bounds.upper)};
        if (!threshold.has_value() || pos + 1 == n) {
            continue;
        }

        // Use the measured one-bit maximum for this row. Propagated bounds apply only to unevaluated rows.
        scanned_upper = RoundUp(scanned_upper + maxima[q].upper);
        float partial = scanned_upper;
        const float unit_upper = std::clamp(RoundUp(maxima[q].upper / kUnitIpLimit), -1.f, 1.f);
        const float sine = std::sqrt(std::fma(-unit_upper, unit_upper, 1.f));
        for (size_t next = pos + 1; next < n; ++next) {
            const size_t target = query.scan_order[next];
            const auto& angle = query.angles[q * n + target];
            maxima[target].upper =
                std::min(maxima[target].upper, angle.PropagateUpper(unit_upper, sine, geometry_alpha));
            partial = RoundUp(partial + maxima[target].upper);
        }

        // Even with upward rounding, FP32 cancellation in scan order can put partial below the threshold
        // when the score summed in original token order would tie or exceed it. We intentionally tolerate
        // this rounding noise near the cutoff to avoid re-summing every row on each proposed rejection.
        if (partial < *threshold) {
            document = {.lower = std::numeric_limits<float>::lowest(), .upper = partial};
            return pos + 1;
        }
    }

    // Reduce in original token order before widening the document endpoints.
    float lower = 0;
    float upper = 0;
    for (const auto& bounds : maxima) {
        lower += bounds.lower;
        upper += bounds.upper;
    }
    document = {.lower = std::nextafter(lower, std::numeric_limits<float>::lowest()), .upper = RoundUp(upper)};
    return n;
}

}  // namespace

void
BoundDocument(const TokenStore& store, const PreparedQuery& query, size_t doc_id,
              std::span<ScoreBounds> query_token_maxima, ScoreBounds& document_bounds) {
    ScanDocument(store, query, doc_id, query_token_maxima, std::nullopt, document_bounds, {}, nullptr, 1.f);
}

namespace {

struct SurvivorBounds {
    // Measured one-bit maxima in original query-token order, indexed by surviving candidate position.
    std::vector<std::vector<float>> rows;

    // Summed one-bit document uppers retained for sorting after compaction.
    std::vector<float> document;
};

void
FilterEligible(const TokenStore& store, const PreparedQuery& query, size_t k, bool propagate_bounds,
               std::vector<size_t>& documents, SurvivorBounds* saved, bool save_rows, RerankStats& stats,
               const QueryCentroidTable& centroids, size_t* sign_computations, float geometry_alpha) {
    if (documents.size() <= k) {
        return;
    }

    std::vector<float> lower_heap(k);
    std::vector<int64_t> heap_ids(k);
    std::vector<float> upper_bounds(documents.size());
    std::vector<ScoreBounds> maxima(query.tokens.size());

    size_t row_bytes = 0;
    if (save_rows) {
        saved->rows.resize(documents.size());
    }

    for (size_t i = 0; i < documents.size(); ++i) {
        const size_t doc = documents[i];
        ScoreBounds bounds;
        std::optional<float> threshold;
        if (i >= k && propagate_bounds && !query.angles.empty()) {
            threshold = lower_heap.front();
        }
        const size_t scanned =
            ScanDocument(store, query, doc, maxima, threshold, bounds, centroids, sign_computations, geometry_alpha);
        stats.scanned_sign_blocks += scanned * (store.doc_block_offsets[doc + 1] - store.doc_block_offsets[doc]);
        upper_bounds[i] = bounds.upper;
        if (scanned < query.tokens.size()) {
            ++stats.early_stopped_documents;
            continue;
        }

        if (save_rows && (i < k || bounds.upper >= lower_heap.front())) {
            auto& row = saved->rows[i];
            row.reserve(maxima.size());
            for (const auto& bounds_for_token : maxima) {
                row.push_back(bounds_for_token.upper);
            }
            row_bytes += row.capacity() * sizeof(float);
        }

        if (i < k) {
            faiss::minheap_push(i + 1, lower_heap.data(), heap_ids.data(), bounds.lower, doc);
        } else if (bounds.lower > lower_heap.front()) {
            faiss::minheap_replace_top(k, lower_heap.data(), heap_ids.data(), bounds.lower, doc);
        }
    }

    // The threshold can rise when a strong candidate arrives late. Apply its final value to every candidate.
    // Keep equality and preserve first-stage order for stable multi-bit ties.
    size_t kept = 0;
    for (size_t i = 0; i < documents.size(); ++i) {
        if (upper_bounds[i] >= lower_heap.front()) {
            documents[kept] = documents[i];
            if (saved != nullptr && i != kept) {
                if (save_rows) {
                    saved->rows[kept] = std::move(saved->rows[i]);
                }
                upper_bounds[kept] = upper_bounds[i];
            }
            ++kept;
        }
    }
    stats.filtered_documents = documents.size() - kept;
    documents.resize(kept);
    if (saved != nullptr) {
        // The scan already needs upper_bounds. Its allocation becomes ordered scratch only after filtering.
        stats.peak_ordered_scratch_bytes = saved->rows.capacity() * sizeof(std::vector<float>) + row_bytes;
        if (save_rows) {
            saved->rows.resize(kept);
        }
        upper_bounds.resize(kept);
        saved->document = std::move(upper_bounds);
    }
}

void
RefineByUpperBound(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> documents, size_t k,
                   PairRefinement mode, DocumentRefinement traversal, CrossDocumentStop cross_stop,
                   const SurvivorBounds& saved, RerankStats& stats, std::vector<RankedDocument>& results,
                   const QueryCentroidTable& centroids, size_t* sign_computations) {
    // Compaction preserves original rank. Keep that index even when the visitation order changes.
    std::vector<size_t> order(documents.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return saved.document[a] == saved.document[b] ? a < b : saved.document[a] > saved.document[b];
    });

    std::vector<float> heap(k);
    std::vector<int64_t> heap_ids(k);
    std::vector<float> maxima(query.tokens.size());
    size_t bytes = saved.rows.capacity() * sizeof(std::vector<float>) + saved.document.capacity() * sizeof(float) +
                   order.capacity() * sizeof(size_t) + heap.capacity() * sizeof(float) +
                   heap_ids.capacity() * sizeof(int64_t) + maxima.capacity() * sizeof(float);
    for (const auto& row : saved.rows) {
        bytes += row.capacity() * sizeof(float);
    }
    stats.peak_ordered_scratch_bytes = std::max(stats.peak_ordered_scratch_bytes, bytes);

    constexpr size_t batch_size = 64;
    const bool batch_within = traversal == DocumentRefinement::WithinDocumentStopBatch64;
    std::optional<float> within_cutoff;
    size_t filled = 0;
    RefinementScratch scratch;
    for (size_t i = 0; i < order.size(); ++i) {
        const size_t rank = order[i];
        const bool batch_start = i % batch_size == 0;
        const bool check_suffix =
            cross_stop == CrossDocumentStop::PerDocument || (cross_stop == CrossDocumentStop::Batch64 && batch_start);
        if (check_suffix && filled == k && saved.document[rank] < heap.front()) {
            // Descending order makes this upper the largest in the unvisited suffix.
            stats.skipped_survivors = order.size() - i;
            break;
        }

        // A batch that starts without k completed scores has no within-document cutoff for its entire run.
        if (filled == k && (traversal == DocumentRefinement::WithinDocumentStop || (batch_within && batch_start))) {
            within_cutoff = heap.front();
        }
        float mixed =
            within_cutoff.has_value() ? std::accumulate(saved.rows[rank].begin(), saved.rows[rank].end(), 0.0f) : 0.0f;
        size_t pos = 0;
        for (; pos < maxima.size(); ++pos) {
            const size_t q = query.scan_order.empty() ? pos : query.scan_order[pos];
            maxima[q] = RefineTokenMaximum(store, documents[rank], query.tokens[q], mode, scratch, stats,
                                           centroids.Row(q, sign_computations));
            if (within_cutoff.has_value() && pos + 1 < maxima.size()) {
                mixed += maxima[q] - saved.rows[rank][q];
                // FP32 updates can round mixed below the cutoff even when the final sum would tie or exceed it.
                // This early stop intentionally tolerates rounding noise near the cutoff to avoid summing all
                // query-token rows again on each proposed rejection.
                if (mixed < *within_cutoff) {
                    ++stats.refinement_stops;
                    stats.skipped_refinement_rows += maxima.size() - pos - 1;
                    break;
                }
            }
        }
        if (pos < maxima.size()) {
            continue;
        }

        const float score = std::accumulate(maxima.begin(), maxima.end(), 0.f);
        // The incremental bound can round below the completed score. Use the score to preserve cutoff ties.
        if (batch_within && within_cutoff.has_value() && score < *within_cutoff) {
            ++stats.last_row_rejections;
            continue;
        }
        // Faiss puts the smallest ID at the root on ties. Negate rank so the latest tied candidate leaves first.
        const int64_t id = -static_cast<int64_t>(rank);
        if (filled < k) {
            faiss::minheap_push(++filled, heap.data(), heap_ids.data(), score, id);
        } else if (score > heap.front() || (score == heap.front() && id > heap_ids.front())) {
            faiss::minheap_replace_top(k, heap.data(), heap_ids.data(), score, id);
        }
    }

    results.resize(filled);
    while (filled != 0) {
        results[filled - 1] = {.doc_id = documents[-heap_ids.front()], .maxsim = heap.front()};
        faiss::minheap_pop(filled--, heap.data(), heap_ids.data());
    }
}

}  // namespace

std::vector<size_t>
FilterDocuments(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidate_doc_ids,
                size_t k, bool propagate_bounds, RerankStats& stats, const QueryCentroidTable& centroids) {
    auto documents = EligibleDocuments(store, query, candidate_doc_ids, k);
    stats = {};
    FilterEligible(store, query, k, propagate_bounds, documents, nullptr, false, stats, centroids, nullptr, 1.f);
    return documents;
}

namespace {

RerankStats
RerankEligible(const TokenStore& store, const PreparedQuery& query, std::vector<size_t> documents, size_t k,
               std::vector<RankedDocument>& results, bool propagate_bounds, PairRefinement mode,
               DocumentRefinement traversal, CrossDocumentStop cross_stop, bool reuse_centroid_terms,
               RerankProfile* profile, float geometry_alpha) {
    using Clock = std::chrono::steady_clock;
    auto start = profile != nullptr ? Clock::now() : Clock::time_point{};
    auto* sign_computations = profile != nullptr ? &profile->sign_centroid_computations : nullptr;
    QueryCentroidTable centroids;
    if (reuse_centroid_terms && !documents.empty() && (documents.size() > k || mode != PairRefinement::Full)) {
        centroids.Prepare(store, query, documents);
    }
    if (profile != nullptr) {
        const auto now = Clock::now();
        profile->centroid_preparation = now - start;
        start = now;
        profile->prepared_centroid_computations = centroids.Computations();
        profile->peak_centroid_scratch_bytes = centroids.PeakBytes();
    }

    RerankStats stats;
    SurvivorBounds saved;
    const bool ordered = documents.size() > k &&
                         (traversal != DocumentRefinement::CandidateOrder || cross_stop != CrossDocumentStop::Disabled);
    const bool within_stop = traversal == DocumentRefinement::WithinDocumentStop ||
                             traversal == DocumentRefinement::WithinDocumentStopBatch64;
    FilterEligible(store, query, k, propagate_bounds, documents, ordered ? &saved : nullptr, ordered && within_stop,
                   stats, centroids, sign_computations, geometry_alpha);
    if (profile != nullptr) {
        const auto now = Clock::now();
        profile->filtering = now - start;
        start = now;
    }

    if (ordered) {
        RefineByUpperBound(store, query, documents, k, mode, traversal, cross_stop, saved, stats, results, centroids,
                           sign_computations);
    } else {
        RefineDocuments(store, query, documents, k, mode, stats, results, centroids, sign_computations);
    }
    if (profile != nullptr) {
        profile->refinement = Clock::now() - start;
    }
    return stats;
}

}  // namespace

void
PrepareAndRerank(const TokenStore& store, std::span<const float> tokens, std::span<const size_t> candidates, size_t k,
                 PairRefinement mode, PreparedQuery& query, std::vector<RankedDocument>& results, float geometry_alpha,
                 DocumentRefinement traversal) {
    auto documents = EligibleDocuments(store, candidates, k);
    if (documents.empty()) {
        ValidateUnitRows(tokens, store.rotation->d_in);
        query = {};
        results.clear();
        return;
    }

    // Every eligible document fits in the result when its count is at most k.
    // Only pair gates need the one-bit lookup tables in that case.
    if (documents.size() > k) {
        PrepareProgressiveQuery(tokens, store, query);
    } else if (mode == PairRefinement::Full) {
        PrepareQuery(tokens, store, query);
    } else {
        PrepareSignQuery(tokens, store, query);
    }
    const auto stop = traversal == DocumentRefinement::WithinDocumentStopBatch64 ? CrossDocumentStop::Batch64
                                                                                 : CrossDocumentStop::Disabled;
    RerankEligible(store, query, std::move(documents), k, results, true, mode, traversal, stop, true, nullptr,
                   geometry_alpha);
}

RerankStats
RerankProgressive(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidate_doc_ids,
                  size_t k, std::vector<RankedDocument>& results, bool propagate_bounds, PairRefinement mode,
                  DocumentRefinement traversal, CrossDocumentStop cross_stop, bool reuse_centroid_terms,
                  RerankProfile* profile) {
    using Clock = std::chrono::steady_clock;
    auto start = profile != nullptr ? Clock::now() : Clock::time_point{};
    auto documents = EligibleDocuments(store, query, candidate_doc_ids, k);
    if (profile != nullptr) {
        *profile = {};
        profile->eligibility = Clock::now() - start;
    }
    return RerankEligible(store, query, std::move(documents), k, results, propagate_bounds, mode, traversal, cross_stop,
                          reuse_centroid_terms, profile, 1.f);
}

}  // namespace knowhere::siftmax
