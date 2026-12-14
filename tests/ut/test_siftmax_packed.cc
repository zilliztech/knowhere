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

#include <faiss/impl/RaBitQUtils.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/emb_list/siftmax/scalar_reference.h"
#include "index/emb_list/siftmax/sign_scan.h"

namespace {
using namespace knowhere::siftmax;

TEST_CASE("SiftMax packed blocks preserve Faiss token records and exhaustive MaxSim", "[siftmax][packed]") {
    const size_t bits = GENERATE(2, 3, 4, 5, 6, 7, 8, 9);
    CAPTURE(bits);
    constexpr size_t dim = 9;
    constexpr float tolerance = 2e-5f;
    const std::array<size_t, 7> offsets{0, 31, 31, 63, 96, 97, 98};
    std::vector<float> tokens(offsets.back() * dim);
    ClusteringResult clusters;
    clusters.centroids.resize(2 * dim);
    clusters.centroids[0] = 0.125f;
    clusters.centroids[dim + 1] = -0.25f;
    for (size_t token = 0; token < offsets.back(); ++token) {
        clusters.token_centroid_ids.push_back(token % 2);
        for (size_t j = 0; j < dim; ++j) {
            const size_t pattern = token >= 96 ? 0 : token + 1;
            tokens[token * dim + j] = ((pattern >> (j % 7)) & 1) == 0 ? -1.f / 3 : 1.f / 3;
        }
    }
    clusters.token_centroid_ids.back() = clusters.token_centroid_ids[96];
    const CorpusView corpus{tokens, offsets, dim};

    // Column permutation in Faiss convention; feed its transpose to the NumPy-style frozen scalar path.
    auto rotation = std::make_unique<faiss::LinearTransform>(dim, dim);
    rotation->A.resize(dim * dim);
    std::vector<float> row_rotation(dim * dim);
    for (size_t j = 0; j < dim; ++j) {
        rotation->A[j * dim + (j + 1) % dim] = 1;
        row_rotation[((j + 1) % dim) * dim + j] = 1;
    }
    rotation->set_is_orthonormal();
    rotation->is_trained = true;
    const auto scalar = ScalarReference::FromFrozen(corpus, clusters, row_rotation, bits);
    const auto store = EncodeTokenStore(corpus, clusters, std::move(rotation), bits);
    REQUIRE(store.RefinementBytes() == (dim * (bits - 1) + 7) / 8 + 2 * sizeof(float));
    REQUIRE(store.doc_block_offsets == std::vector<size_t>{0, 1, 1, 2, 4, 5, 6});
    REQUIRE(store.centroid_ids == clusters.token_centroid_ids);
    REQUIRE(store.refinement_records.size() == offsets.back() * store.RefinementBytes());
    REQUIRE(store.sign_blocks.size() == 6 * store.BlockBytes());

    std::vector<float> query(2 * dim, 1.f / 3);
    query[0] *= -1;
    PreparedQuery prepared;
    PrepareSignQuery(query, store, prepared);
    REQUIRE(prepared.tokens[0].packed_lut.size() != 0);
    QueryCentroidTable table;
    table.Prepare(store, prepared, std::array<size_t, 5>{0, 2, 3, 4, 5});
    REQUIRE(table.Computations() == prepared.tokens.size() * 2);
    RefinementScratch scratch;
    for (size_t doc = 0; doc + 1 < offsets.size(); ++doc) {
        for (size_t token = offsets[doc]; token < offsets[doc + 1]; ++token) {
            const size_t local = token - offsets[doc];
            const size_t lane = local % 32;
            const auto* block =
                store.sign_blocks.data() + (store.doc_block_offsets[doc] + local / 32) * store.BlockBytes();
            SignFactors factors;
            std::memcpy(&factors, block + 32 * store.SignBytes() + lane * sizeof(factors), sizeof(factors));
            const auto code = scalar.Code(token);
            const auto extra = code.last(store.RefinementBytes());
            REQUIRE(std::equal(extra.begin(), extra.end(), store.refinement_records.begin() + token * extra.size()));

            for (size_t q = 0; q < prepared.tokens.size(); ++q) {
                const auto raw = std::span(query).subspan(q * dim, dim);
                const auto expected = scalar.Score(raw, token);
                const auto& rotated = prepared.tokens[q];
                const float full = ScoreRefinedToken(store, doc, local, rotated, scratch);
                CHECK(ScoreRefinedToken(store, doc, local, rotated, scratch, table.Row(q)) == full);
                CHECK(std::abs(full - expected.refined_ip) < tolerance);
                REQUIRE(std::equal(scratch.signs.begin(), scratch.signs.end(), code.begin()));

                float sign_ip = factors.centroid_offset;
                float distance_sq = 0;
                for (size_t j = 0; j < dim; ++j) {
                    const float center = store.rotated_centroids[store.centroid_ids[token] * dim + j];
                    const float sign = faiss::rabitq_utils::extract_bit_standard(scratch.signs.data(), j) ? 1.f : -1.f;
                    sign_ip += (center + sign * factors.multiplier) * rotated.rotated_vector[j];
                    const float delta = rotated.rotated_vector[j] - center;
                    distance_sq += delta * delta;
                }
                CHECK(std::abs(sign_ip - expected.sign_ip) < tolerance);
                CHECK(std::abs(std::sqrt(distance_sq) * factors.error_factor - expected.sign_radius) < tolerance);
            }
        }
    }

    // Compare every valid scan lane with the independent residual-based scalar estimator.
    for (size_t doc = 0; doc + 1 < offsets.size(); ++doc) {
        if (offsets[doc] == offsets[doc + 1]) {
            continue;
        }
        std::vector<ScoreBounds> maxima(prepared.tokens.size());
        ScoreBounds document;
        BoundDocument(store, prepared, doc, maxima, document);
        for (size_t q = 0; q < prepared.tokens.size(); ++q) {
            const auto raw = std::span(query).subspan(q * dim, dim);
            const auto& query_token = prepared.tokens[q];
            float best = std::numeric_limits<float>::lowest();
            for (size_t first = offsets[doc]; first < offsets[doc + 1]; first += 32) {
                std::array<SignScore, 32> lanes;
                std::array<SignScore, 32> cached_lanes;
                lanes.back().estimate = 42;
                const size_t block = (first - offsets[doc]) / 32;
                const size_t count = ScoreSignBlock(store, doc, block, query_token, lanes);
                REQUIRE(ScoreSignBlock(store, doc, block, query_token, cached_lanes, table.Row(q)) == count);
                REQUIRE(count == std::min<size_t>(32, offsets[doc + 1] - first));
                if (count < lanes.size()) {
                    CHECK(lanes.back().estimate == 42);
                }
                std::array<float, 32> reference_gates;
                std::array<float, 32> rounding_gates;
                std::array<float, 32> cached_reference_gates;
                std::array<float, 32> cached_rounding_gates;
                reference_gates.fill(42);
                rounding_gates.fill(42);
                cached_reference_gates.fill(42);
                cached_rounding_gates.fill(42);
                REQUIRE(ScorePairGateBlock(store, doc, block, query_token, false, reference_gates) == count);
                REQUIRE(ScorePairGateBlock(store, doc, block, query_token, false, cached_reference_gates,
                                           table.Row(q)) == count);
                REQUIRE(ScorePairGateBlock(store, doc, block, query_token, true, rounding_gates) == count);
                REQUIRE(ScorePairGateBlock(store, doc, block, query_token, true, cached_rounding_gates, table.Row(q)) ==
                        count);
                if (count < lanes.size()) {
                    CHECK(reference_gates[count] == 42);
                    CHECK(rounding_gates[count] == 42);
                    CHECK(cached_reference_gates[count] == 42);
                    CHECK(cached_rounding_gates[count] == 42);
                }
                for (size_t lane = 0; lane < count; ++lane) {
                    CHECK(std::abs(cached_lanes[lane].estimate - lanes[lane].estimate) < tolerance);
                    CHECK(cached_lanes[lane].bounds.lower <= lanes[lane].bounds.lower);
                    CHECK(cached_lanes[lane].bounds.upper >= lanes[lane].bounds.upper);
                    CHECK(cached_reference_gates[lane] >= reference_gates[lane]);
                    CHECK(cached_rounding_gates[lane] >= rounding_gates[lane]);
                    const size_t id = first + lane;
                    const auto expected = scalar.Score(raw, id);
                    const auto code = scalar.Code(id);
                    faiss::rabitq_utils::SignBitFactorsWithError base;
                    std::memcpy(&base, code.data() + store.SignBytes(), sizeof(base));
                    const double slack = std::abs(base.dp_multiplier) / std::sqrt(dim) * query_token.lut_rounding_slack;
                    const float gate =
                        lanes[lane].estimate + std::ldexp(expected.sign_radius, 1 - static_cast<int>(bits));
                    CHECK(std::abs(reference_gates[lane] - gate) < tolerance);
                    CHECK(std::abs(rounding_gates[lane] - (gate + slack)) < tolerance);
                    CHECK(std::abs(lanes[lane].estimate - expected.sign_ip) <= slack + tolerance);
                    CHECK(lanes[lane].bounds.lower <= expected.sign_ip - expected.sign_radius + tolerance);
                    CHECK(lanes[lane].bounds.upper >= expected.sign_ip + expected.sign_radius - tolerance);
                    best = std::max(best, lanes[lane].bounds.upper);
                }
                // Select the strongest one-bit lane and check its refinement record against its original token ID.
                const auto selected =
                    std::max_element(lanes.begin(), lanes.begin() + count,
                                     [](const auto& a, const auto& b) { return a.estimate < b.estimate; }) -
                    lanes.begin();
                CHECK(std::abs(ScoreRefinedToken(store, doc, block * 32 + selected, query_token, scratch) -
                               scalar.Score(raw, first + selected).refined_ip) < tolerance);
            }
            CHECK(std::abs(maxima[q].upper - std::clamp(best, -1.001f, 1.001f)) < tolerance);
        }
        if (doc == 4 || doc == 5) {
            CHECK(document.upper < 0);
        }
        CHECK(document.lower <= maxima[0].lower + maxima[1].lower);
        CHECK(document.upper >= maxima[0].upper + maxima[1].upper);
    }
    std::array<SignScore, 1> short_buffer;
    CHECK_THROWS_AS(ScoreSignBlock(store, 0, 0, prepared.tokens[0], short_buffer), std::invalid_argument);
    CHECK_THROWS_AS(ScoreSignBlock(store, 1, 0, prepared.tokens[0], short_buffer), std::out_of_range);

    const std::array<size_t, 7> candidates{5, 3, 1, 2, 0, 4, 3};
    const auto expected = scalar.Rerank(query, candidates, 8);
    std::vector<RankedDocument> ranked;
    RerankExhaustive(store, prepared, candidates, 8, ranked);
    REQUIRE(ranked.size() == 5);
    REQUIRE(ranked.size() == expected.size());
    for (size_t i = 0; i < ranked.size(); ++i) {
        CHECK(ranked[i].doc_id == expected[i].doc_id);
        CHECK(std::abs(ranked[i].maxsim - expected[i].maxsim) < tolerance);
    }
    CHECK(ranked[3].doc_id == 5);
    CHECK(ranked[4].doc_id == 4);
    CHECK(ranked[4].maxsim < 0);
    CHECK_THROWS_AS(ScoreRefinedToken(store, 0, 31, prepared.tokens[0], scratch), std::out_of_range);
    RerankExhaustive(store, prepared, candidates, 1, ranked);
    REQUIRE(ranked.size() == 1);
    CHECK(ranked[0].doc_id == expected[0].doc_id);
    RerankExhaustive(store, prepared, candidates, 0, ranked);
    CHECK(ranked.empty());

    PrepareProgressiveQuery(query, store, prepared);
    for (auto mode : {PairRefinement::Full, PairRefinement::ReferenceGate, PairRefinement::RoundingAwareGate,
                      PairRefinement::ArticleGate}) {
        std::vector<RankedDocument> control;
        RerankProfile cold, cached;
        const auto before =
            RerankProgressive(store, prepared, candidates, 2, control, true, mode,
                              DocumentRefinement::WithinDocumentStopBatch64, CrossDocumentStop::Batch64, false, &cold);
        const auto after =
            RerankProgressive(store, prepared, candidates, 2, ranked, true, mode,
                              DocumentRefinement::WithinDocumentStopBatch64, CrossDocumentStop::Batch64, true, &cached);
        REQUIRE(ranked.size() == control.size());
        for (size_t i = 0; i < ranked.size(); ++i) {
            CHECK(ranked[i].doc_id == control[i].doc_id);
            CHECK(std::abs(ranked[i].maxsim - control[i].maxsim) < tolerance);
        }
        CHECK(after.scanned_sign_blocks == before.scanned_sign_blocks);
        CHECK(after.rescanned_sign_blocks == before.rescanned_sign_blocks);
        CHECK(after.refined_pairs == before.refined_pairs);
        CHECK(after.early_stopped_documents == before.early_stopped_documents);
        CHECK(cold.sign_centroid_computations > cached.prepared_centroid_computations);
        CHECK(cached.prepared_centroid_computations == table.Computations());
        CHECK(cached.sign_centroid_computations == 0);
    }
}

TEST_CASE("SiftMax trained token store supports padded rotations", "[siftmax][packed]") {
    const std::array tokens{1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    const std::array<size_t, 3> offsets{0, 1, 2};
    const auto store = BuildTokenStore({tokens, offsets, 3}, 2, std::make_unique<faiss::HadamardRotation>(3));
    REQUIRE(store.rotation->d_out == 4);

    PreparedQuery query;
    PrepareSignQuery(std::span(tokens).first(3), store, query);
    std::array<SignScore, 1> lane;
    for (size_t doc = 0; doc < 2; ++doc) {
        REQUIRE(ScoreSignBlock(store, doc, 0, query.tokens.front(), lane) == 1);
        const float expected = doc == 0 ? 1.f : 0.f;
        CHECK(std::abs(lane[0].estimate - expected) < 2e-5f);
        CHECK(lane[0].bounds.lower <= expected);
        CHECK(lane[0].bounds.upper >= expected);
    }

    std::vector<RankedDocument> results;
    RerankExhaustive(store, query, std::array<size_t, 2>{1, 0}, 2, results);
    REQUIRE(results.size() == 2);
    CHECK(results[0].doc_id == 0);
    CHECK(std::abs(results[0].maxsim - 1.f) < 2e-5f);
    CHECK(std::abs(results[1].maxsim) < 2e-5f);
    CHECK_THROWS_AS(RerankExhaustive(store, query, std::array<size_t, 1>{2}, 1, results), std::out_of_range);
}

TEST_CASE("SiftMax batches 128-dimensional centroid terms with conservative bounds", "[siftmax][packed]") {
    constexpr size_t dim = 128;
    constexpr size_t centers = 5;
    constexpr size_t query_count = 5;
    const std::array<size_t, 3> offsets{0, 33, 82};
    ClusteringResult clusters{std::vector<float>(centers * dim), std::vector<uint32_t>(offsets.back())};
    std::vector<float> tokens(offsets.back() * dim);
    auto fill = [](std::span<float> row, size_t seed) {
        for (size_t j = 0; j < row.size(); ++j) {
            row[j] = static_cast<int>((j * (seed + 5) + seed) % 103) - 51;
        }
        const float norm = std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.f));
        for (auto& value : row) {
            value /= norm;
        }
    };
    for (size_t token = 0; token < offsets.back(); ++token) {
        fill(std::span(tokens).subspan(token * dim, dim), token);
        clusters.token_centroid_ids[token] = token % centers;
    }
    for (size_t center = 0; center < centers; ++center) {
        fill(std::span(clusters.centroids).subspan(center * dim, dim), 97 + center);
    }
    auto rotation = std::make_unique<faiss::RandomRotationMatrix>(dim, dim);
    rotation->init(42);
    const size_t bits = GENERATE(2, 3, 4, 5, 6, 7, 8, 9);
    CAPTURE(bits);
    const auto store = EncodeTokenStore({tokens, offsets, dim}, clusters, std::move(rotation), bits);
    REQUIRE(store.BlockBytes() == 896);
    REQUIRE(store.RefinementBytes() == 16 * (bits - 1) + 8);

    // Cover a four-row batch and a scalar tail, both with a near-cancellation case.
    std::vector<float> query_rows(query_count * dim);
    std::copy_n(clusters.centroids.data(), dim, query_rows.data());
    for (size_t q = 1; q + 1 < query_count; ++q) {
        fill(std::span(query_rows).subspan(q * dim, dim), 227 + q);
    }
    std::copy_n(clusters.centroids.data(), dim, query_rows.data() + (query_count - 1) * dim);
    query_rows.back() += 1e-5f;
    PreparedQuery query;
    PrepareProgressiveQuery(query_rows, store, query);
    REQUIRE(query.tokens.size() == query_count);
    QueryCentroidTable table;
    table.Prepare(store, query, std::array<size_t, 2>{1, 0});
    REQUIRE(table.Computations() == query.tokens.size() * centers);
    RefinementScratch scratch;
    for (size_t q = 0; q < query.tokens.size(); ++q) {
        const auto lookup = table.Row(q);
        for (size_t center = 0; center < centers; ++center) {
            const auto& terms = lookup.row[lookup.slots[center]];
            double ip = 0;
            double squared = 0;
            for (size_t j = 0; j < dim; ++j) {
                const double query_value = query.tokens[q].rotated_vector[j];
                const double center_value = store.rotated_centroids[center * dim + j];
                ip += query_value * center_value;
                const double residual = query_value - center_value;
                squared += residual * residual;
            }
            CHECK(std::abs(ip - terms.ip) <= terms.ip_error);
            CHECK(std::sqrt(squared) <= terms.distance_upper);
            if (center == 0 && (q == 0 || q == query_count - 1)) {
                CHECK(terms.distance_upper < 1e-4f);
            }
        }
        for (size_t doc = 0; doc + 1 < offsets.size(); ++doc) {
            const auto check_bounds = [&](const QueryToken& token) {
                constexpr auto lowest = std::numeric_limits<float>::lowest();
                const ScoreBounds seed{lowest, lowest};
                const auto expected = ScoreSignRowScalar(store, doc, token, lookup, seed);
                const auto observed = ScoreSignRow(store, doc, token, lookup, seed);
                // Allow for rounding across several SIMD operations. Without a LUT both calls use the scalar path.
                const float tolerance =
                    token.packed_lut.size() == 0 ? 0.f : 10.f * std::numeric_limits<float>::epsilon();
                CHECK(std::abs(observed.lower - expected.lower) <= tolerance);
                CHECK(std::abs(observed.upper - expected.upper) <= tolerance);
            };
            check_bounds(query.tokens[q]);
            QueryToken without_lut;
            without_lut.rotated_vector = query.tokens[q].rotated_vector;
            check_bounds(without_lut);

            for (size_t token = 0; token < offsets[doc + 1] - offsets[doc]; ++token) {
                const float baseline = ScoreRefinedToken(store, doc, token, query.tokens[q], scratch);
                const float scored = ScoreRefinedToken(store, doc, token, query.tokens[q], scratch, lookup);
                CHECK(std::abs(scored - baseline) < 2e-6f);

                // Compare scalar and SIMD reconstruction on identical encoded bytes. Re-encoding a single
                // tail token can round the rotation differently from a BLAS matrix-matrix multiply.
                const size_t id = offsets[doc] + token;
                const size_t stride = store.RefinementBytes();
                const auto record = std::span(store.refinement_records).subspan(id * stride, stride);
                faiss::rabitq_utils::ExtraBitsFactors factors;
                std::memcpy(&factors, record.last(sizeof(factors)).data(), sizeof(factors));
                const float center_ip = lookup.row[lookup.slots[store.centroid_ids[id]]].ip;
                const float scalar = faiss::rabitq_utils::compute_full_multibit_distance<faiss::SIMDLevel::NONE>(
                    scratch.signs.data(), record.data(), factors, scratch.residual.data(), center_ip, dim, bits - 1,
                    faiss::METRIC_INNER_PRODUCT);
                CHECK(std::abs(scored - scalar) < 2e-5f);
            }
        }
    }
}

TEST_CASE("SiftMax document filter uses the kth distinct lower bound before refinement", "[siftmax][packed]") {
    // Frozen centroids equal the tokens, giving tight one-bit intervals with known four-bit ordering.
    constexpr size_t dim = 2;
    // Four float steps let document 7's outward-rounded upper endpoint exactly meet document 4's lower endpoint.
    float boundary = 0.6f;
    for (size_t step = 0; step < 4; ++step) {
        boundary = std::nextafter(boundary, 0.f);
    }
    const std::vector<float> tokens{-1,   0,    -1, 0, -0.6f, 0.8f, 0.6f,     0.8f,
                                    0.6f, 0.8f, 1,  0, -0.8f, 0.6f, boundary, 0.8f};
    const std::array<size_t, 9> offsets{0, 2, 3, 3, 4, 5, 6, 7, 8};
    const ClusteringResult clusters{tokens, {0, 1, 2, 3, 4, 5, 6, 7}};
    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A = {1, 0, 0, 1};
    identity->set_is_orthonormal();
    identity->is_trained = true;
    const auto store = EncodeTokenStore({tokens, offsets, dim}, clusters, std::move(identity));
    PreparedQuery query;
    PrepareProgressiveQuery(std::array{1.f, 0.f, 1.f, 0.f}, store, query);

    // Document 5 is ineligible upstream. The two highest eligible documents tie and arrive late in reverse ID order.
    const std::array<size_t, 8> candidates{0, 1, 0, 2, 4, 3, 4, 6};
    std::vector<RankedDocument> ranked;
    auto check = [&](std::span<const size_t> ids, size_t k, size_t filtered, size_t pairs) {
        const auto stats = RerankProgressive(store, query, ids, k, ranked);
        CHECK(stats.filtered_documents == filtered);
        CHECK(stats.refined_pairs == pairs);

        std::vector<RankedDocument> control;
        RerankExhaustive(store, query, ids, k, control);
        REQUIRE(ranked.size() == control.size());
        for (size_t i = 0; i < ranked.size(); ++i) {
            CHECK(ranked[i].doc_id == control[i].doc_id);
            CHECK(ranked[i].maxsim == control[i].maxsim);
        }
    };
    check(candidates, 1, 3, 4);
    REQUIRE(ranked.size() == 1);
    CHECK(ranked.front().doc_id == 4);
    check(candidates, 2, 3, 4);
    check(candidates, 3, 2, 6);
    check(candidates, 20, 0, 12);
    check(std::array<size_t, 3>{0, 1, 6}, 2, 1, 4);
    CHECK(ranked.front().maxsim < 0);
    check(candidates, 0, 0, 0);
    check(std::array<size_t, 1>{2}, 1, 0, 0);
    check({}, 1, 0, 0);
    CHECK_THROWS_AS(RerankProgressive(store, query, std::array<size_t, 2>{0, 8}, 1, ranked), std::out_of_range);

    std::array<ScoreBounds, 2> maxima;
    ScoreBounds leader;
    ScoreBounds challenger;
    BoundDocument(store, query, 4, maxima, leader);
    BoundDocument(store, query, 7, maxima, challenger);
    REQUIRE(challenger.upper == leader.lower);
    check(std::array<size_t, 2>{4, 7}, 1, 0, 4);

    const std::array<size_t, 3> descending{4, 1, 0};
    const auto ordered = RerankProgressive(store, query, descending, 1, ranked, false);
    const auto propagated = RerankProgressive(store, query, descending, 1, ranked);
    CHECK(ordered.scanned_sign_blocks == 6);
    CHECK(ordered.early_stopped_documents == 0);
    CHECK(propagated.scanned_sign_blocks == 4);
    CHECK(propagated.early_stopped_documents == 2);
    CHECK(propagated.refined_pairs == ordered.refined_pairs);
    REQUIRE(ranked.size() == 1);
    CHECK(ranked[0].doc_id == 4);

    PrepareProgressiveQuery(std::array{1.f, 0.f, 1.f, 0.f, 0.f, 1.f, -1.f, 0.f}, store, query);
    CHECK(query.scan_order == std::vector<size_t>{3, 0, 2, 1});

    // Check the propagated upper endpoints against raw IP using a wider oracle. Include accepted norms on
    // either side of one, nearly parallel queries, cancelling products, and negative source bounds.
    const std::array<float, 12> rows{0.6002f,  0.8002f,  0.5999f, 0.7999f, -0.8001f, 0.6001f,
                                     -0.5999f, -0.7999f, 0.9998f, 0.0001f, -0.0001f, 1.0002f};
    PrepareProgressiveQuery(rows, store, query);
    const size_t n = query.tokens.size();
    auto dot = [&](size_t a, size_t b) {
        return static_cast<double>(rows[2 * a]) * rows[2 * b] + static_cast<double>(rows[2 * a + 1]) * rows[2 * b + 1];
    };
    size_t tightened = 0;
    for (size_t source = 0; source < n; ++source) {
        for (size_t doc = 0; doc < n; ++doc) {
            const float u = std::clamp(
                std::nextafter(static_cast<float>(dot(source, doc) / kUnitIpLimit), std::numeric_limits<float>::max()),
                -1.f, 1.f);
            const float sine = std::sqrt(std::fma(-u, u, 1.f));
            for (size_t target = 0; target < n; ++target) {
                if (source == target) {
                    continue;
                }
                const float upper = query.angles[source * n + target].PropagateUpper(u, sine);
                CHECK(upper >= dot(target, doc));
                tightened += static_cast<size_t>(upper < kUnitIpLimit);
            }
        }
    }
    CHECK(tightened > 0);
}

TEST_CASE("SiftMax pair skipping preserves negative maxima across blocks and handles equality", "[siftmax][packed]") {
    constexpr size_t dim = 2;
    const std::array<size_t, 5> offsets{0, 33, 35, 35, 36};
    ClusteringResult clusters;
    clusters.centroids = {-0.8f, 0.6f, -1.f, 0.f, -0.6f, 0.8f};
    clusters.token_centroid_ids.assign(offsets.back(), 1);
    clusters.token_centroid_ids[0] = clusters.token_centroid_ids[1] = 0;
    clusters.token_centroid_ids[32] = 2;
    std::vector<float> rows;
    for (const size_t id : clusters.token_centroid_ids) {
        rows.insert(rows.end(), clusters.centroids.begin() + id * dim, clusters.centroids.begin() + (id + 1) * dim);
    }

    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A = {1, 0, 0, 1};
    identity->set_is_orthonormal();
    identity->is_trained = true;
    const auto store = EncodeTokenStore({rows, offsets, dim}, clusters, std::move(identity));
    PreparedQuery query;
    PrepareProgressiveQuery(std::array{1.f, 0.f, 1.f, 0.f}, store, query);
    const std::array<size_t, 5> candidates{3, 2, 0, 0, 1};
    std::vector<RankedDocument> ranked;
    auto check = [&](PairRefinement mode, size_t pairs, size_t rescans) {
        // The fixture places the raw gate exactly at the cutoff. Test that comparison without centroid slack.
        const auto stats = RerankProgressive(store, query, candidates, 4, ranked, true, mode,
                                             DocumentRefinement::CandidateOrder, CrossDocumentStop::Disabled, false);
        CHECK(stats.refined_pairs == pairs);
        CHECK(stats.rescanned_sign_blocks == rescans);
        REQUIRE(ranked.size() == 3);
        CHECK(ranked[0].doc_id == 0);
        CHECK(ranked[0].maxsim == -1.2f);
        CHECK(ranked[1].doc_id == 3);
        CHECK(ranked[1].maxsim == -2.f);
        CHECK(ranked[2].doc_id == 1);
    };
    // The reference skips equality. Upward rounding admits the equal second token in docs 0 and 1.
    check(PairRefinement::Full, 72, 0);
    check(PairRefinement::ReferenceGate, 8, 6);
    check(PairRefinement::RoundingAwareGate, 12, 6);
    // The last block of doc 0 sets the article threshold. Only its negative maximum qualifies in that doc.
    check(PairRefinement::ArticleGate, 8, 6);
    const auto empty = RerankProgressive(store, query, candidates, 0, ranked, true, PairRefinement::ReferenceGate);
    CHECK(ranked.empty());
    CHECK(empty.refined_pairs == 0);
    CHECK(empty.rescanned_sign_blocks == 0);
}

TEST_CASE("SiftMax article pair selection uses the full row lower and retains equality", "[siftmax][packed]") {
    const size_t bits = GENERATE(4, 8);
    CAPTURE(bits);
    constexpr size_t dim = 2;
    const std::array<size_t, 3> offsets{0, 2, 3};
    const std::array<float, 6> tokens{1, 0, 0, 1, -1, 0};
    ClusteringResult clusters{{0, 0}, {0, 0, 0}};
    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A = {1, 0, 0, 1};
    identity->set_is_orthonormal();
    identity->is_trained = true;
    auto store = EncodeTokenStore({tokens, offsets, dim}, clusters, std::move(identity), bits);
    PreparedQuery query;
    PrepareProgressiveQuery(std::array{1.f, 0.f}, store, query);

    auto set_lane = [&](size_t doc, size_t lane, float estimate, float radius, float refined) {
        auto* block = store.sign_blocks.data() + store.doc_block_offsets[doc] * store.BlockBytes();
        const SignFactors base{0.f, estimate, radius};
        std::memcpy(block + TokenStore::kBlockSize * store.SignBytes() + lane * sizeof(base), &base, sizeof(base));
        faiss::rabitq_utils::ExtraBitsFactors extra{};
        extra.f_add_ex = refined;
        const size_t token = offsets[doc] + lane;
        std::memcpy(store.refinement_records.data() + (token + 1) * store.RefinementBytes() - sizeof(extra), &extra,
                    sizeof(extra));
    };
    set_lane(0, 0, 0.5f, 0.f, 0.5f);
    set_lane(0, 1, 0.4f, 0.5f, 0.625f);
    set_lane(1, 0, 0.5625f, 0.125f, 0.5625f);
    auto check = [&](PairRefinement mode, size_t winner, float score, size_t pairs) {
        const std::array<size_t, 2> ids{0, 1};
        std::vector<RankedDocument> results;
        const auto work = RerankProgressive(store, query, ids, 1, results, true, mode);
        REQUIRE(results.size() == 1);
        CHECK(work.filtered_documents == 0);
        CHECK(work.refined_pairs == pairs);
        CHECK(results.front().doc_id == winner);
        CHECK(results.front().maxsim == score);
    };

    SECTION("the full radius admits the winning token below the shortened gate cutoff") {
        check(PairRefinement::Full, 0, 0.625f, 3);
        check(PairRefinement::ReferenceGate, 1, 0.5625f, 2);
        check(PairRefinement::ArticleGate, 0, 0.625f, 3);
    }
    SECTION("a later token passes the four-bit reference gate and misses the eight-bit gate") {
        set_lane(0, 1, 0.48f, 0.5f, 0.625f);
        for (auto mode : {PairRefinement::ReferenceGate, PairRefinement::RoundingAwareGate}) {
            if (bits == 4) {
                check(mode, 0, 0.625f, 3);
            } else {
                check(mode, 1, 0.5625f, 2);
            }
        }
        check(PairRefinement::ArticleGate, 0, 0.625f, 3);
        check(PairRefinement::Full, 0, 0.625f, 3);
    }
    SECTION("a lane exactly on the stored row lower is eligible") {
        // ScoreSignBlock rounds both endpoints outward. Two ULPs of separation make the endpoints touch.
        const float below = std::nextafter(0.5f, 0.f);
        set_lane(0, 1, std::nextafter(below, 0.f), 0.f, 0.625f);
        std::array<SignScore, TokenStore::kBlockSize> scores;
        REQUIRE(ScoreSignBlock(store, 0, 0, query.tokens.front(), scores) == 2);
        REQUIRE(scores[1].bounds.upper == scores[0].bounds.lower);
        check(PairRefinement::ArticleGate, 0, 0.625f, 3);

        set_lane(0, 1, std::nextafter(std::nextafter(below, 0.f), 0.f), 0.f, 0.625f);
        check(PairRefinement::ArticleGate, 1, 0.5625f, 2);
    }
}

TEST_CASE("SiftMax within-document stopping tracks the completed four-bit cutoff", "[siftmax][packed]") {
    // A zero residual makes each four-bit score equal its centroid IP. Vary only the stored one-bit
    // factors to control survivor order and the last few ULPs of the mixed score independently.
    constexpr size_t dim = 2;
    const std::array<size_t, 7> offsets{0, 1, 2, 3, 36, 37, 37};
    ClusteringResult clusters;
    clusters.centroids = {-0.5f, std::sqrt(0.75f), -0.8f, 0.6f};
    clusters.token_centroid_ids.assign(offsets.back(), 1);
    clusters.token_centroid_ids[0] = clusters.token_centroid_ids[2] = clusters.token_centroid_ids.back() = 0;
    std::vector<float> tokens;
    for (size_t id : clusters.token_centroid_ids) {
        tokens.insert(tokens.end(), clusters.centroids.begin() + id * dim, clusters.centroids.begin() + (id + 1) * dim);
    }
    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A = {1, 0, 0, 1};
    identity->set_is_orthonormal();
    identity->is_trained = true;
    auto store = EncodeTokenStore({tokens, offsets, dim}, clusters, std::move(identity));
    const float adjacent = std::nextafter(-0.5f, -1.f);
    const float below = std::nextafter(adjacent, -1.f);
    const std::array<float, 5> bias{adjacent + 0.5f, 0.f, 0.f, 0.f, std::nextafter(below, -1.f) + 0.5f};
    const std::array<float, 5> error{0.f, 0.9f, 0.5f, 0.28f, 0.f};
    for (size_t doc = 0; doc < bias.size(); ++doc) {
        for (size_t i = 0; i < offsets[doc + 1] - offsets[doc]; ++i) {
            auto* block = store.sign_blocks.data() + (store.doc_block_offsets[doc] + i / 32) * store.BlockBytes();
            SignFactors factors;
            factors.centroid_offset = bias[doc];
            factors.error_factor = error[doc];
            std::memcpy(block + 32 * store.SignBytes() + (i % 32) * sizeof(factors), &factors, sizeof(factors));
        }
    }

    PreparedQuery query;
    PrepareProgressiveQuery(std::array{1.f, 0.f, 1.f, 0.f}, store, query);
    std::array<ScoreBounds, 2> maxima;
    ScoreBounds bounds;
    BoundDocument(store, query, 0, maxima, bounds);
    REQUIRE(maxima[1].upper == -0.5f);
    BoundDocument(store, query, 4, maxima, bounds);
    REQUIRE(maxima[1].upper == below);
    REQUIRE(-0.5f + below < -1.f);

    const std::array<size_t, 8> candidates{0, 5, 1, 2, 3, 4, 0, 3};
    std::vector<RankedDocument> results;
    for (auto traversal : {DocumentRefinement::CandidateOrder, DocumentRefinement::UpperBoundOrder,
                           DocumentRefinement::WithinDocumentStop}) {
        // Use the same block-local bounds as the exact cutoff assertions above.
        const auto work = RerankProgressive(store, query, candidates, 1, results, true, PairRefinement::Full, traversal,
                                            CrossDocumentStop::Disabled, false);
        const bool stop = traversal == DocumentRefinement::WithinDocumentStop;
        CHECK(work.filtered_documents == 0);
        CHECK(work.refinement_stops == (stop ? 2 : 0));
        CHECK(work.skipped_refinement_rows == work.refinement_stops);
        CHECK(work.refined_pairs == (stop ? 40 : 74));
        CHECK(work.rescanned_sign_blocks == 0);
        CHECK((work.peak_ordered_scratch_bytes > 0) == (traversal != DocumentRefinement::CandidateOrder));
        // Visit 1, 2, 3, 0, 4. Completing 2 raises the cutoff enough to stop the padded document 3.
        // After that stop, 0 must still finish at equality and win the tie against the earlier-visited 2.
        REQUIRE(results.size() == 1);
        CHECK(results.front().doc_id == 0);
        CHECK(results.front().maxsim == -1.f);
    }

    auto run = [&](std::span<const size_t> ids, size_t k) {
        return RerankProgressive(store, query, ids, k, results, true, PairRefinement::Full,
                                 DocumentRefinement::WithinDocumentStop, CrossDocumentStop::Disabled, false);
    };
    // With two slots, the initial cutoff is lower. Document 3 must finish before document 0 replaces the weak seed.
    const auto two = run(candidates, 2);
    REQUIRE(results.size() == 2);
    CHECK(results[0].doc_id == 0);
    CHECK(results[1].doc_id == 2);
    CHECK(two.refinement_stops == 1);
    CHECK(two.refined_pairs == 73);

    const auto equality = run(std::array<size_t, 2>{0, 2}, 1);
    CHECK(equality.refinement_stops == 0);
    CHECK(equality.refined_pairs == 4);
    REQUIRE(results.size() == 1);
    CHECK(results.front().doc_id == 0);

    const auto direct = run(candidates, 8);
    CHECK(direct.peak_ordered_scratch_bytes == 0);
    CHECK(direct.scanned_sign_blocks == 0);
    CHECK(direct.refined_pairs == 74);
    CHECK(results.size() == 5);
    CHECK(run({}, 1).refined_pairs == 0);
    CHECK(results.empty());
    CHECK(run(candidates, 0).peak_ordered_scratch_bytes == 0);
    CHECK(results.empty());
}

TEST_CASE("SiftMax cross-document cutoff skips only the unvisited ordered suffix", "[siftmax][packed]") {
    constexpr size_t docs = 70;
    constexpr size_t dim = 2;
    std::vector<size_t> offsets(docs + 1);
    std::iota(offsets.begin(), offsets.end(), size_t{0});
    offsets.push_back(docs);  // Empty final document.
    const ClusteringResult clusters{{-1.f, 0.f}, std::vector<uint32_t>(docs, 0)};
    std::vector<float> tokens(docs * dim, 0.f);
    for (size_t doc = 0; doc < docs; ++doc) {
        tokens[dim * doc] = -1.f;
    }
    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A = {1, 0, 0, 1};
    identity->set_is_orthonormal();
    identity->is_trained = true;
    auto store = EncodeTokenStore({tokens, offsets, dim}, clusters, std::move(identity));

    // Four-bit scores all equal -1. Loose lower endpoints keep every document through the first pass.
    // Document 1 seeds the cutoff, 0 meets it exactly after outward rounding, and all later uppers fall below it.
    const float below = std::nextafter(-1.f, -2.f);
    for (size_t doc = 0; doc < docs; ++doc) {
        SignFactors factors;
        factors.error_factor = 0.25f;
        factors.centroid_offset = -0.5005f;
        if (doc == 0) {
            factors.centroid_offset = -0.5f + (std::nextafter(below, -2.f) + 1.f);
        } else if (doc == 1) {
            factors.centroid_offset = 0.f;
        }
        auto* block = store.sign_blocks.data() + doc * store.BlockBytes();
        std::memcpy(block + 32 * store.SignBytes(), &factors, sizeof(factors));
    }

    PreparedQuery query;
    PrepareProgressiveQuery(std::array{1.f, 0.f}, store, query);
    std::array<ScoreBounds, 1> row;
    ScoreBounds document;
    BoundDocument(store, query, 0, row, document);
    REQUIRE(document.upper == -1.f);
    BoundDocument(store, query, 2, row, document);
    REQUIRE(document.upper < -1.f);

    std::vector<size_t> candidates(docs);
    std::iota(candidates.begin(), candidates.end(), size_t{0});
    candidates.insert(candidates.end(), {0, docs});
    std::vector<RankedDocument> results;
    auto run = [&](std::span<const size_t> ids, size_t k, CrossDocumentStop stop,
                   DocumentRefinement traversal = DocumentRefinement::CandidateOrder) {
        // Use the same bounds as the exact cutoff assertions above.
        return RerankProgressive(store, query, ids, k, results, true, PairRefinement::Full, traversal, stop, false);
    };
    for (auto stop : {CrossDocumentStop::Disabled, CrossDocumentStop::PerDocument, CrossDocumentStop::Batch64}) {
        const auto work = run(candidates, 1, stop);
        const size_t expected = stop == CrossDocumentStop::Disabled  ? docs
                                : stop == CrossDocumentStop::Batch64 ? 64
                                                                     : 2;
        CHECK(work.filtered_documents == 0);
        CHECK(work.refined_pairs == expected);
        CHECK(work.skipped_survivors == docs - expected);
        CHECK(work.refinement_stops == 0);
        REQUIRE(results.size() == 1);
        CHECK(results.front().doc_id == 0);
        CHECK(results.front().maxsim == -1.f);
    }

    const auto ids = std::span(candidates);
    CHECK(run(ids.first(64), 1, CrossDocumentStop::Batch64).skipped_survivors == 0);
    CHECK(run(ids.first(65), 1, CrossDocumentStop::Batch64).skipped_survivors == 1);
    CHECK(run(candidates, 65, CrossDocumentStop::Batch64).skipped_survivors == 0);
    CHECK(run(candidates, 65, CrossDocumentStop::PerDocument).skipped_survivors == 5);
    REQUIRE(results.size() == 65);
    CHECK(results.back().doc_id == 64);
    CHECK(run(candidates, docs + 1, CrossDocumentStop::PerDocument).scanned_sign_blocks == 0);
    CHECK(results.size() == docs);
    CHECK(run(candidates, 0, CrossDocumentStop::PerDocument).refined_pairs == 0);
    CHECK(results.empty());

    // A remaining one-bit upper may underestimate a true four-bit tie winner.
    CHECK(run(std::array<size_t, 2>{2, 1}, 1, CrossDocumentStop::Disabled).refined_pairs == 2);
    REQUIRE(results.front().doc_id == 2);
    CHECK(run(std::array<size_t, 2>{2, 1}, 1, CrossDocumentStop::PerDocument).skipped_survivors == 1);
    REQUIRE(results.front().doc_id == 1);

    // Give document 0 enough first-row headroom to survive the suffix cutoff. Its second-row upper is
    // below the four-bit score for that row, making the mixed bound strictly lower after the first row.
    const SignFactors first_doc{0.f, -0.46f, 0.25f};
    std::memcpy(store.sign_blocks.data() + TokenStore::kBlockSize * store.SignBytes(), &first_doc, sizeof(first_doc));
    PrepareProgressiveQuery(std::array{1.f, 0.f, 0.5f, std::sqrt(0.75f)}, store, query);
    std::array<ScoreBounds, 2> two_rows;
    BoundDocument(store, query, 0, two_rows, document);
    REQUIRE(document.upper >= -1.5f);
    REQUIRE(-1.f + two_rows[1].upper < -1.5f);
    const auto cross = run(candidates, 1, CrossDocumentStop::PerDocument);
    CHECK(cross.refined_pairs == 4);
    CHECK(results.front().doc_id == 0);
    const auto both = run(candidates, 1, CrossDocumentStop::PerDocument, DocumentRefinement::WithinDocumentStop);
    CHECK(both.refined_pairs == 3);
    CHECK(both.refinement_stops == 1);
    CHECK(both.skipped_refinement_rows == 1);
    CHECK(both.skipped_survivors == docs - 2);
    CHECK(both.peak_ordered_scratch_bytes > cross.peak_ordered_scratch_bytes);
    CHECK(results.front().doc_id == 1);

    const auto batch = run(candidates, 1, CrossDocumentStop::Batch64, DocumentRefinement::WithinDocumentStopBatch64);
    CHECK(batch.refined_pairs == 128);
    CHECK(batch.refinement_stops == 0);
    CHECK(batch.last_row_rejections == 0);
    CHECK(batch.skipped_survivors == docs - 64);
    CHECK(results.front().doc_id == 0);
}

TEST_CASE("SiftMax freezes the within-document cutoff for each batch of survivors", "[siftmax][packed]") {
    constexpr size_t docs = 131;
    constexpr size_t dim = 2;
    std::vector<size_t> offsets(docs + 1);
    std::iota(offsets.begin(), offsets.end(), size_t{0});
    const ClusteringResult clusters{{0.f, 0.f}, std::vector<uint32_t>(docs, 0)};
    std::vector<float> tokens(docs * dim);
    for (size_t doc = 0; doc < docs; ++doc) {
        tokens[doc * dim] = 1.f;
    }
    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A = {1, 0, 0, 1};
    identity->set_is_orthonormal();
    identity->is_trained = true;
    auto store = EncodeTokenStore({tokens, offsets, dim}, clusters, std::move(identity));
    for (size_t doc = 0; doc < docs; ++doc) {
        // Equal one-bit uppers preserve candidate order. Two identical query rows yield cutoff 0.5
        // after batch one. Doc 64 raises it to 1.25, and doc 65 exactly meets the old cutoff.
        const SignFactors factors{0.f, 0.f, 0.75f};
        auto* block = store.sign_blocks.data() + doc * store.BlockBytes();
        std::memcpy(block + TokenStore::kBlockSize * store.SignBytes(), &factors, sizeof(factors));
        faiss::rabitq_utils::ExtraBitsFactors extra{};
        if (doc < 64 || doc == 65) {
            extra.f_add_ex = 0.25f;
        } else if (doc == 64) {
            extra.f_add_ex = 0.625f;
        } else if (doc >= 128) {
            extra.f_add_ex = -0.5f;
        }
        std::memcpy(store.refinement_records.data() + (doc + 1) * store.RefinementBytes() - sizeof(extra), &extra,
                    sizeof(extra));
    }

    PreparedQuery query;
    PrepareProgressiveQuery(std::array{1.f, 0.f, 1.f, 0.f}, store, query);
    const auto candidates = std::span(offsets).first(docs);
    std::vector<RankedDocument> results;
    auto run = [&](size_t k, DocumentRefinement schedule) {
        return RerankProgressive(store, query, candidates, k, results, true, PairRefinement::Full, schedule,
                                 CrossDocumentStop::Batch64);
    };

    const auto frozen = run(1, DocumentRefinement::WithinDocumentStopBatch64);
    CHECK(frozen.filtered_documents == 0);
    CHECK(frozen.skipped_survivors == 0);
    CHECK(frozen.refinement_stops == 3);
    CHECK(frozen.skipped_refinement_rows == 3);
    CHECK(frozen.last_row_rejections == 62);
    CHECK(frozen.refined_pairs == 2 * docs - 3);
    REQUIRE(results.size() == 1);
    CHECK(results.front().doc_id == 64);
    CHECK(results.front().maxsim == 1.25f);

    const auto live = run(1, DocumentRefinement::WithinDocumentStop);
    CHECK(live.refinement_stops == 66);
    CHECK(live.last_row_rejections == 0);
    CHECK(live.refined_pairs == 2 * docs - 66);
    CHECK(results.front().doc_id == 64);

    // The heap fills during batch two. Its first cutoff becomes visible at survivor 129.
    const auto partial = run(65, DocumentRefinement::WithinDocumentStopBatch64);
    CHECK(partial.refinement_stops == 3);
    CHECK(partial.last_row_rejections == 0);
    CHECK(partial.refined_pairs == 2 * docs - 3);
    REQUIRE(results.size() == 65);
    CHECK(results.front().doc_id == 64);
    CHECK(results.back().doc_id == 63);
}

TEST_CASE("SiftMax sign scan keeps large LUT sums in range and supports scalar scoring", "[siftmax][packed]") {
    // Without rounding headroom, the 268 group maxima would each round to 245 and overflow a uint16 lane.
    constexpr size_t dim = 4 * 268;
    std::vector<float> token(dim, static_cast<float>(1.0003 / std::sqrt(dim)));
    const std::array<size_t, 2> offsets{0, 1};
    const ClusteringResult clusters{std::vector<float>(dim), {0}};
    auto identity = std::make_unique<faiss::LinearTransform>(dim, dim);
    identity->A.resize(dim * dim);
    for (size_t j = 0; j < dim; ++j) {
        identity->A[j * dim + j] = 1;
    }
    identity->is_orthonormal = true;
    identity->is_trained = true;
    const size_t bits = GENERATE(2, 4, 8, 9);
    CAPTURE(bits);
    const auto store = EncodeTokenStore({token, offsets, dim}, clusters, std::move(identity), bits);
    PreparedQuery query;
    PrepareSignQuery(token, store, query);
    REQUIRE(query.tokens[0].packed_lut.size() != 0);
    std::array<SignScore, 1> packed;
    REQUIRE(ScoreSignBlock(store, 0, 0, query.tokens[0], packed) == 1);
    // The packed bounds include the LUT rounding allowance. A wrapped sum would miss the actual IP.
    const float exact = std::inner_product(token.begin(), token.end(), token.begin(), 0.f);
    CHECK(packed[0].bounds.lower <= exact + 1e-4f);
    CHECK(packed[0].bounds.upper >= exact - 1e-4f);

    // PrepareQuery leaves the LUT empty, selecting the scalar sign-dot path for the same query and store.
    PrepareQuery(token, store, query);
    REQUIRE(query.tokens[0].packed_lut.size() == 0);
    std::array<SignScore, 1> scores;
    REQUIRE(ScoreSignBlock(store, 0, 0, query.tokens[0], scores) == 1);
    CHECK(std::abs(scores[0].estimate - 1.0006f) < 1e-4f);
    std::array<float, 1> reference;
    std::array<float, 1> aware;
    REQUIRE(ScorePairGateBlock(store, 0, 0, query.tokens[0], false, reference) == 1);
    REQUIRE(ScorePairGateBlock(store, 0, 0, query.tokens[0], true, aware) == 1);
    CHECK(std::abs(reference[0] - scores[0].estimate) < 1e-4f);
    CHECK(std::abs(aware[0] - reference[0]) < 1e-5f);
    std::array<ScoreBounds, 1> maxima;
    ScoreBounds document;
    BoundDocument(store, query, 0, maxima, document);
    CHECK(document.upper > 1.f);
}

}  // namespace
