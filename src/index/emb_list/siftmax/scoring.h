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

#include <faiss/utils/AlignedTable.h>

#include <limits>

#include "token_store.h"

namespace knowhere::siftmax {

// Query-local data for one token. The shared sign lookup table serves lanes with different centroid IDs.
struct QueryToken {
    // Query token in the coordinate system used to encode document tokens.
    std::vector<float> rotated_vector;

    // Packed sign lookup table shared by all document blocks scored for this query token.
    faiss::AlignedTableTightAlloc<uint8_t> packed_lut;

    // Scale for converting a FastScan accumulator back to sign-dot-product units.
    float lut_scale = 1.0f;

    // Additive correction for the zero point of the quantized lookup table.
    float lut_offset = 0.0f;

    // Allowance for lookup-table rounding when forming a token-pair score interval.
    float lut_rounding_slack = 0.0f;
};

// Geometry for propagating a source token's maximum IP to a target during one-bit filtering.
struct QueryAngle {
    // Lower endpoint of the query-query cosine used in the unit-sphere calculation.
    float cosine_lower = -1.f;

    // Sine corresponding to cosine_lower, rounded upward.
    float sine_upper = 0.f;

    float
    PropagateUpper(float unit_upper, float unit_sine, float geometry_alpha = 1.f) const;
};

struct PreparedQuery {
    // Prepared tokens of one query, indexed by their original query position.
    std::vector<QueryToken> tokens;

    // Query-token positions in the order used for progressive filtering.
    std::vector<size_t> scan_order;

    // Row-major query-pair geometry in original token order, shared across candidate documents.
    std::vector<QueryAngle> angles;
};

struct CentroidTerms {
    // FP32 inner product shared by the one-bit estimate and multi-bit scorer.
    float ip = 0;

    // Upper bound on the Euclidean distance for the RaBitQ error radius.
    float distance_upper = 0;

    // Upper bound on absolute rounding error in the FP32 dot product.
    float ip_error = 0;
};

struct CentroidLookup {
    // Maps store centroid IDs to slots in the current query token's row.
    const uint32_t* slots = nullptr;

    // Terms indexed by compact centroid slot. Null selects the block-local scorer.
    const CentroidTerms* row = nullptr;

    // Optional count of centroid evaluations performed by the block-local scorer.
    size_t* sign_computations = nullptr;
};

class QueryCentroidTable {
 public:
    // Documents have already been validated and deduplicated by the reranker.
    void
    Prepare(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> documents);

    CentroidLookup
    Row(size_t token, size_t* sign_computations = nullptr) const;

    size_t
    Computations() const;

    size_t
    PeakBytes() const;

 private:
    // Maps global centroid IDs to compact slots shared by all query-token rows.
    std::vector<uint32_t> slots_;

    // Row-major terms indexed by query-token position, then compact slot.
    std::vector<CentroidTerms> terms_;

    // Number of distinct centroids referenced by the candidates.
    size_t width_ = 0;

    // Peak vector capacity during preparation, including the temporary list of centroid IDs.
    size_t peak_bytes_ = 0;
};

struct ScoreBounds {
    // Lower endpoint of the estimated score interval.
    float lower = std::numeric_limits<float>::lowest();

    // Upper endpoint of the estimated score interval.
    float upper = std::numeric_limits<float>::max();
};

// Read d_in coordinates per token and use the stored transform's apply_noalloc to produce d_out coordinates.
// Exhaustive scoring only needs the rotated coordinates.
void
PrepareQuery(std::span<const float> query_tokens, const TokenStore& store, PreparedQuery& query);

// Prepare the shared sign LUT as well as the rotated rows used for refinement.
void
PrepareSignQuery(std::span<const float> query_tokens, const TokenStore& store, PreparedQuery& query);

// Prepare shared sign tables, the farthest-first token order and FP32 propagation geometry.
void
PrepareProgressiveQuery(std::span<const float> query_tokens, const TokenStore& store, PreparedQuery& query);

struct SignScore {
    // One-bit IP estimate after dequantization and centroid correction.
    float estimate = 0;

    // Interval including both RaBitQ uncertainty and lookup-table rounding.
    ScoreBounds bounds;
};

// Return the number of real lanes written. The caller can reuse a 32-lane output buffer for short tails.
size_t
ScoreSignBlock(const TokenStore& store, size_t doc_id, size_t block_in_doc, const QueryToken& query_token,
               std::span<SignScore> scores, CentroidLookup centroids = {});

// Reduce the two endpoint maxima across the real tokens of a validated candidate document.
ScoreBounds
ScoreSignRow(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
             ScoreBounds bounds);

// Rescan one sign block for multi-bit refinement. Return one heuristic gate per valid lane.
size_t
ScorePairGateBlock(const TokenStore& store, size_t doc_id, size_t block_in_doc, const QueryToken& query,
                   bool include_lut_slack, std::span<float> gates, CentroidLookup centroids = {});

// Reused across multi-bit token scores.
struct RefinementScratch {
    // Flat sign bytes recovered from one valid lane.
    std::vector<uint8_t> signs;

    // Query minus the token's rotated center.
    std::vector<float> residual;

    // Full one-bit upper endpoints for the current document row when using the article's pair rule.
    std::vector<float> pair_uppers;
};

// Score one real lane, addressed by document ID and the token's position within that document.
float
ScoreRefinedToken(const TokenStore& store, size_t doc_id, size_t token_in_doc, const QueryToken& query,
                  RefinementScratch& scratch, CentroidLookup centroids = {});

}  // namespace knowhere::siftmax
