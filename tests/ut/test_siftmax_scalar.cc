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

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/emb_list/siftmax/scalar_reference.h"

namespace {
using namespace knowhere::siftmax;

constexpr double kTolerance = 2e-5;

TEST_CASE("SiftMax scalar IP agrees with direct projection on decoded directions", "[siftmax][scalar]") {
    // X @ R maps (x,y,z) to (-y,x,z). Its transpose would give different sign bits.
    const std::array rotation{0.f, 1.f, 0.f, -1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
    const std::array token{0.6f, 0.8f, 0.f};
    const std::array query{0.f, -0.8f, 0.6f};
    const std::array<size_t, 2> offsets{0, 1};
    const ClusteringResult frozen{{0.2f, -0.1f, 0.05f}, {0}};
    const unsigned bits = GENERATE(2, 3, 4, 5, 6, 7, 8, 9);
    CAPTURE(bits);
    const unsigned extra_bits = bits - 1;
    const auto index = ScalarReference::FromFrozen({token, offsets, 3}, frozen, rotation, bits);
    const auto code = index.Code(0);
    // One sign byte, three base factors, packed refinement bits, and two refinement factors.
    const auto extra_bytes = (3 * extra_bits + 7) / 8;
    REQUIRE(code.size() == 1 + 5 * sizeof(float) + extra_bytes);
    REQUIRE(code[0] == 0b010);

    const std::array r{-0.9, 0.4, -0.05};  // (v - c) @ R
    const std::array u{0.7, -0.2, 0.55};   // (q - c) @ R
    const std::array center{0.1, 0.2, 0.05};
    const std::array rotated_query{0.8, 0.0, 0.6};
    const double correction = std::inner_product(r.begin(), r.end(), center.begin(), 0.0) +
                              std::inner_product(rotated_query.begin(), rotated_query.end(), center.begin(), 0.0);
    const double norm_sq = std::inner_product(r.begin(), r.end(), r.begin(), 0.0);
    const auto refinement = code.subspan(1 + 3 * sizeof(float), extra_bytes);
    unsigned extra = 0;
    for (size_t byte = 0; byte < refinement.size(); ++byte) {
        extra |= static_cast<unsigned>(refinement[byte]) << (8 * byte);
    }
    const unsigned levels = 1u << extra_bits;

    // Independently reconstruct the signed directions and project the residual onto each.
    // Using ||r||² / (r·direction) checks both Faiss multipliers without reading the stored factors.
    double sign_r = 0;
    double sign_u = 0;
    double full_r = 0;
    double full_u = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const unsigned sign = (code[0] >> i) & 1u;
        const double direction = sign == 0 ? -1.0 : 1.0;
        const unsigned magnitude = (extra >> (extra_bits * i)) & (levels - 1);
        const double full = static_cast<double>(sign * levels + magnitude) - (levels - 0.5);
        sign_r += direction * r[i];
        sign_u += direction * u[i];
        full_r += full * r[i];
        full_u += full * u[i];
    }
    const double query_distance = std::sqrt(std::inner_product(u.begin(), u.end(), u.begin(), 0.0));
    const double radius = 1.9 * std::sqrt(norm_sq * (3 * norm_sq / (sign_r * sign_r) - 1) / 2) * query_distance;

    const auto score = index.Score(query, 0);
    CHECK(std::abs(score.sign_ip - (correction + norm_sq * sign_u / sign_r)) < kTolerance);
    CHECK(std::abs(score.refined_ip - (correction + norm_sq * full_u / full_r)) < kTolerance);
    CHECK(std::abs(score.sign_radius - radius) < kTolerance);
}

TEST_CASE("SiftMax scalar MaxSim preserves original rows and candidate order", "[siftmax][scalar]") {
    // Equal-magnitude residual coordinates are collinear with both quantized directions.
    // On this fixture the exact raw IP is therefore an independent oracle for both estimates.
    constexpr size_t dim = 9;
    std::vector<float> tokens;
    for (const int row : {-1, 1, 0, -1}) {
        for (size_t i = 0; i < dim; ++i) {
            const int sign = row == 0 ? (i % 2 == 0 ? 1 : -1) : row;
            tokens.push_back(static_cast<float>(sign) / 3);
        }
    }
    const std::array<size_t, 5> offsets{0, 1, 3, 3, 4};
    std::vector<float> rotation(dim * dim);
    for (size_t i = 0; i < dim; ++i) {
        rotation[i * dim + i] = 1;
    }
    ClusteringResult clusters{std::vector<float>(2 * dim), {0, 1, 0, 0}};
    std::fill(clusters.centroids.begin() + dim, clusters.centroids.end(), 0.125f);
    const auto index = ScalarReference::FromFrozen({tokens, offsets, dim}, clusters, rotation);
    const auto query = std::span(tokens).subspan(dim, 2 * dim);
    REQUIRE(index.Code(2).size() == 26);
    CHECK(index.Code(2)[0] == 0x55);
    CHECK(index.Code(2)[1] == 1);

    std::vector<float> direct(4);
    for (const size_t doc : {0, 1, 3}) {
        for (size_t q = 0; q < query.size(); q += dim) {
            float best = std::numeric_limits<float>::lowest();
            const auto row = query.subspan(q, dim);
            for (size_t id = offsets[doc]; id < offsets[doc + 1]; ++id) {
                const float ip = std::inner_product(row.begin(), row.end(), tokens.begin() + id * dim, 0.f);
                const auto score = index.Score(row, id);
                CHECK(std::abs(score.sign_ip - ip) < kTolerance);
                CHECK(std::abs(score.refined_ip - ip) < kTolerance);
                best = std::max(best, ip);
            }
            direct[doc] += best;
        }
    }

    const std::array<size_t, 5> candidates{3, 2, 1, 3, 0};
    const auto results = index.Rerank(query, candidates, 10);
    REQUIRE(results.size() == 3);
    CHECK(results[0].doc_id == 1);
    CHECK(results[1].doc_id == 3);
    CHECK(results[2].doc_id == 0);
    for (const auto& result : results) {
        CHECK(std::abs(result.maxsim - direct[result.doc_id]) < kTolerance);
    }
    CHECK(results[1].maxsim < 0);
    CHECK(index.Rerank(query, candidates, 1).front().doc_id == 1);
    CHECK(index.Rerank(query, candidates, 0).empty());
    CHECK_THROWS_AS(index.Rerank(query, std::array<size_t, 1>{4}, 1), std::out_of_range);
}

TEST_CASE("SiftMax scalar handles zero and near-zero residuals", "[siftmax][scalar]") {
    const std::array tokens{1.f, 0.f, 1.f, 5e-11f};
    const std::array<size_t, 2> offsets{0, 2};
    const CorpusView corpus{tokens, offsets, 2};
    const ClusteringResult clusters{{1.f, 0.f}, {0, 0}};
    const std::array rotation{1.f, 0.f, 0.f, 1.f};
    const auto index = ScalarReference::FromFrozen(corpus, clusters, rotation);
    const std::array query{-0.6f, 0.8f};
    for (size_t token = 0; token < 2; ++token) {
        const auto score = index.Score(query, token);
        CHECK(std::abs(score.sign_ip + 0.6f) < kTolerance);
        CHECK(std::abs(score.refined_ip + 0.6f) < kTolerance);
        CHECK(score.sign_radius == 0);
    }
    CHECK_THROWS_AS(index.Score(std::array{1.f, 1.f}, 0), std::invalid_argument);
    CHECK_THROWS_AS(index.Code(2), std::out_of_range);
    CHECK_THROWS_AS(ScalarReference::FromFrozen(corpus, clusters, std::array{1.f, 0.f, 1.f, 1.f}),
                    std::invalid_argument);
    const ClusteringResult invalid_assignments{{1.f, 0.f}, {1, 0}};
    CHECK_THROWS_AS(ScalarReference::FromFrozen(corpus, invalid_assignments, rotation), std::invalid_argument);
}

TEST_CASE("SiftMax centroid tuning keeps initial L2 assignments through encoding", "[siftmax][scalar]") {
    const std::array tokens{0.8f, 0.6f, -1.f, 0.f, -1.f, 0.f, 1.f, 0.f};
    const std::array<size_t, 3> offsets{0, 2, 4};
    const CorpusView corpus{tokens, offsets, 2};
    ClusteringResult clusters{{0.6f, 0.8f, 1.f, 0.f, 0.f, -1.f}, {0, 0, 0, 1}};
    const auto initial = clusters;
    auto distance = [&](size_t row, float x, float y) {
        return std::pow(tokens[2 * row] - x, 2) + std::pow(tokens[2 * row + 1] - y, 2);
    };
    auto objective = [&](float x, float y) {
        return (1 + x * x + y * y) * (distance(0, x, y) + distance(1, x, y) + distance(2, x, y));
    };
    REQUIRE(distance(0, 0.6f, 0.8f) < distance(0, 1.f, 0.f));
    RefineCentroids(corpus, clusters);
    const float x = clusters.centroids[0];
    const float y = clusters.centroids[1];
    CHECK(objective(x, y) < objective(-0.4f, 0.2f));  // fixed-cell mean
    CHECK(objective(x, y) < objective(x * 1.01f, y * 1.01f));
    CHECK(objective(x, y) < objective(x * 0.99f, y * 0.99f));
    CHECK(clusters.centroids[4] == initial.centroids[4]);  // empty cell
    CHECK(clusters.centroids[5] == initial.centroids[5]);
    CHECK(clusters.token_centroid_ids == initial.token_centroid_ids);
    REQUIRE(distance(0, x, y) > distance(0, clusters.centroids[2], clusters.centroids[3]));

    const auto frozen = ScalarReference::FromFrozen(corpus, clusters, std::array{1.f, 0.f, 0.f, 1.f});
    CHECK(frozen.Code(0)[0] == 0b11);  // the new nearest center would encode (-,+)
    ClusteringResult learned;
    ClusterTokens(corpus, 2, learned);
    REQUIRE(learned.centroids.size() == 4);
    REQUIRE(learned.token_centroid_ids.size() == 4);
    for (size_t row = 0; row < learned.token_centroid_ids.size(); ++row) {
        const size_t id = learned.token_centroid_ids[row];
        REQUIRE(id < 2);
        const size_t other = 1 - id;
        CHECK(distance(row, learned.centroids[2 * id], learned.centroids[2 * id + 1]) <=
              distance(row, learned.centroids[2 * other], learned.centroids[2 * other + 1]) + kTolerance);
    }
    const auto trained = ScalarReference::Train(corpus, 2, 42);
    CHECK(std::isfinite(trained.Score(std::span(tokens).first(2), 0).refined_ip));
}
}  // namespace
