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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace siftmax_benchmark {

// Shared inputs for the packed benchmark and offline encoder comparison. Integer samples and FP64
// normalization make the frozen FP32 rows reproducible across the reference and Knowhere builds.
struct Fixture {
    static constexpr size_t kDim = 128;
    static constexpr size_t kDocs = 48;
    static constexpr size_t kQueries = 32;
    static constexpr size_t kQueryTokens = 6;
    static constexpr size_t kCandidates = 32;

    // End sentinel follows the last real token.
    std::vector<size_t> offsets{0};

    // Row-major unit vectors in identity-rotated coordinates.
    std::vector<float> tokens;

    // Six frozen nonzero centroids.
    std::vector<float> centers;

    // Nearest initial center for each original row.
    std::vector<uint32_t> assignments;

    // Unit query rows, grouped into consecutive six-token queries.
    std::vector<float> queries;

    explicit Fixture(size_t document_count = kDocs) {
        constexpr std::array<size_t, 4> lengths{7, 31, 32, 33};
        for (size_t doc = 0; doc < document_count; ++doc) {
            offsets.push_back(offsets.back() + lengths[doc % lengths.size()]);
        }
        std::mt19937 rng(23456);
        auto rows = [&](size_t count, double norm) {
            std::vector<float> values(count * kDim);
            for (size_t i = 0; i < count; ++i) {
                auto row = std::span(values).subspan(i * kDim, kDim);
                double squared = 0;
                for (float& value : row) {
                    value = static_cast<float>(static_cast<int>(rng() % 65535) - 32767);
                    squared += static_cast<double>(value) * value;
                }
                const double scale = norm / std::sqrt(squared);
                for (float& value : row) {
                    value = static_cast<float>(value * scale);
                }
            }
            return values;
        };
        tokens = rows(offsets.back(), 1);
        centers = rows(6, 0.15);
        queries = rows(kQueries * kQueryTokens, 1);
        for (size_t i = 0; i < offsets.back(); ++i) {
            const auto row = std::span(tokens).subspan(i * kDim, kDim);
            std::array<double, 6> distances{};
            for (size_t c = 0; c < distances.size(); ++c) {
                for (size_t j = 0; j < kDim; ++j) {
                    const double delta = static_cast<double>(row[j]) - centers[c * kDim + j];
                    distances[c] += delta * delta;
                }
            }
            assignments.push_back(std::min_element(distances.begin(), distances.end()) - distances.begin());
        }
    }

    // A fixed first-stage row per query, independent of encoder scores.
    void
    Candidates(size_t query, std::span<size_t> result) const {
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = (query * 7 + i * 13) % (offsets.size() - 1);
        }
    }

    std::array<size_t, kCandidates>
    Candidates(size_t query) const {
        std::array<size_t, kCandidates> result{};
        Candidates(query, result);
        return result;
    }

    // Include token rows, centers, assignments and queries in the cross-build fixture identity.
    uint64_t
    Fingerprint() const {
        uint64_t hash = 14695981039346656037ULL;
        auto append = [&](const auto& values) {
            for (const std::byte byte : std::as_bytes(std::span(values))) {
                hash = (hash ^ std::to_integer<uint8_t>(byte)) * 1099511628211ULL;
            }
        };
        append(tokens);
        append(centers);
        append(assignments);
        append(queries);
        return hash;
    }
};
}  // namespace siftmax_benchmark
