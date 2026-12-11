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

#pragma once

#include <chrono>
#include <limits>

#include "scoring.h"

namespace knowhere::siftmax {

struct RankedDocument {
    // Compact candidate document ID. The maximum value denotes an unassigned result.
    size_t doc_id = std::numeric_limits<size_t>::max();

    // Sum of the best document-token inner product for each query token.
    float maxsim = std::numeric_limits<float>::lowest();
};

// Return the top k scores in descending order, keeping the input order on ties.
void
SelectTopDocuments(std::span<const RankedDocument> scored, size_t k, std::vector<RankedDocument>& results);

// Exhaustive control for one prepared query. Use ScoreRefinedToken for every eligible pair and return the top k
// documents by the sum of the per-query-token maxima.
void
RerankExhaustive(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidate_doc_ids,
                 size_t k, std::vector<RankedDocument>& results);

// Combine ScoreSignBlock intervals into per-query-token maxima and sum their endpoints to bound the document.
void
BoundDocument(const TokenStore& store, const PreparedQuery& query, size_t doc_id,
              std::span<ScoreBounds> query_token_maxima, ScoreBounds& document_bounds);

// ArticleGate compares full one-bit intervals across the row. The other gates use the authors' shortened radius.
enum class PairRefinement { Full, ReferenceGate, RoundingAwareGate, ArticleGate };

// UpperBoundOrder provides the matched full-document control for the within-document stopping experiment.
// WithinDocumentStopBatch64 freezes the within-document cutoff at the start of each 64-survivor batch.
// Combine it with CrossDocumentStop::Batch64 for the authors' refinement schedule.
enum class DocumentRefinement { CandidateOrder, UpperBoundOrder, WithinDocumentStop, WithinDocumentStopBatch64 };

// Compare the greatest remaining one-bit document upper with the completed multi-bit cutoff.
// Batch64 checks only between groups of 64 visited survivors, as in the reference refinement loop.
enum class CrossDocumentStop { Disabled, PerDocument, Batch64 };

struct RerankStats {
    // Unique, nonempty candidates excluded by the document upper bound.
    size_t filtered_documents = 0;

    // Query-token/document-token pairs scored with the full multi-bit code.
    size_t refined_pairs = 0;

    // One-bit document blocks scored, counted once per evaluated query token.
    size_t scanned_sign_blocks = 0;

    // Additional sign blocks read during selective multi-bit refinement.
    size_t rescanned_sign_blocks = 0;

    // Documents rejected before scanning all query tokens.
    size_t early_stopped_documents = 0;

    // Survivors discarded after at least one multi-bit row and before their last row.
    size_t refinement_stops = 0;

    // Query-token maxima left unevaluated in stopped survivors.
    size_t skipped_refinement_rows = 0;

    // Batch-scheduled documents rejected after computing their final row, with no rows saved.
    size_t last_row_rejections = 0;

    // Entire surviving documents left unvisited by the cross-document cutoff.
    size_t skipped_survivors = 0;

    // Peak heap buffer capacity used by the optional ordered refinement, including pre-compaction storage.
    size_t peak_ordered_scratch_bytes = 0;
};

struct RerankProfile {
    // Candidate validation and deduplication before preparing centroid terms.
    std::chrono::nanoseconds eligibility{};

    // Collection of distinct centroids and preparation of the query-wide table.
    std::chrono::nanoseconds centroid_preparation{};

    // First-pass document scoring and pruning.
    std::chrono::nanoseconds filtering{};

    // Pair-gate rescans, multi-bit scoring, and final result selection.
    std::chrono::nanoseconds refinement{};

    // Centroid evaluations performed in the one-bit scorer, including pair-gate rescans.
    size_t sign_centroid_computations = 0;

    // Query-token/centroid entries prepared before filtering, each with FP64 and FP32 terms.
    size_t prepared_centroid_computations = 0;

    // Peak allocated bytes for one query's centroid table and its construction scratch.
    size_t peak_centroid_scratch_bytes = 0;
};

// Return the distinct surviving candidate IDs in their original order and record first-pass work.
// Pass the reranker's prepared centroid terms to reproduce its cutoff decisions during an audit.
std::vector<size_t>
FilterDocuments(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidate_doc_ids,
                size_t k, bool propagate_bounds, RerankStats& stats, const QueryCentroidTable& centroids = {});

// Four-bit maximum for one query token and one nonempty surviving document. Add actual work to stats.
float
RefineTokenMaximum(const TokenStore& store, size_t doc, const QueryToken& query, PairRefinement mode,
                   RefinementScratch& scratch, RerankStats& stats, CentroidLookup centroids = {});

// Prepare and score a raw query using the requested document order. Build query-pair geometry only when filtering
// can prune an eligible candidate. Empty shortlists still require valid unit token rows.
void
PrepareAndRerank(const TokenStore& store, std::span<const float> tokens, std::span<const size_t> candidates, size_t k,
                 PairRefinement mode, PreparedQuery& query, std::vector<RankedDocument>& results,
                 float geometry_alpha = 1.f, DocumentRefinement traversal = DocumentRefinement::CandidateOrder);

// PrepareProgressiveQuery enables farthest-first order and propagation. PrepareSignQuery keeps the full-scan control.
// With a progressive query, disable propagation to evaluate ordering alone. IDs arrive in first-stage order.
// Cross-document stopping implies upper-bound order and composes with optional within-document stopping.
// Disable query-wide centroid reuse to compare with the block-local scorer.
RerankStats
RerankProgressive(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> candidate_doc_ids,
                  size_t k, std::vector<RankedDocument>& results, bool propagate_bounds = true,
                  PairRefinement mode = PairRefinement::Full,
                  DocumentRefinement traversal = DocumentRefinement::CandidateOrder,
                  CrossDocumentStop cross_stop = CrossDocumentStop::Disabled, bool reuse_centroid_terms = true,
                  RerankProfile* profile = nullptr);

}  // namespace knowhere::siftmax
