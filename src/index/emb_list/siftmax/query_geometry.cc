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

#include <faiss/utils/distances.h>

#include <algorithm>
#include <cmath>

#include "builder.h"
#include "scoring.h"

namespace knowhere::siftmax {

float
QueryAngle::PropagateUpper(float unit_upper, float unit_sine, float geometry_alpha) const {
    if (cosine_lower <= unit_upper) {
        return kUnitIpLimit;
    }

    // Above unit_upper the spherical-cap maximum decreases with cosine. Evaluate it at the lower endpoint.
    // FMA avoids cancellation in the sines near +/-1. Eight absolute epsilons cover the remaining FP32
    // rounding in the square roots, products, sum and conversion back to the input IP scale.
    const float cap = std::fma(cosine_lower, unit_upper, sine_upper * unit_sine);
    const float upper = std::min(kUnitIpLimit, cap * kUnitIpLimit + 8.f * std::numeric_limits<float>::epsilon());
    if (geometry_alpha == 1.f) {
        return upper;
    }
    // Relax only the increment over the source token's upper bound, on the original IP scale.
    return std::lerp(unit_upper * kUnitIpLimit, upper, geometry_alpha);
}

void
PrepareProgressiveQuery(std::span<const float> query_tokens, const TokenStore& store, PreparedQuery& query) {
    PreparedQuery prepared;
    PrepareSignQuery(query_tokens, store, prepared);
    const size_t n = prepared.tokens.size();
    const size_t dim = store.rotation->d_in;
    // The angle matrix has the larger element size of the two square tables.
    if (n > prepared.angles.max_size() / n) {
        throw std::invalid_argument("SiftMax query geometry exceeds the maximum matrix size");
    }
    prepared.angles.resize(n * n);
    std::vector<float> norms(n);
    std::vector<float> cosines(n * n);
    std::vector<float> sums(n);
    for (size_t i = 0; i < n; ++i) {
        norms[i] = std::sqrt(faiss::fvec_norm_L2sqr(query_tokens.data() + i * dim, dim));
    }

    // Embed each input row divided by sqrt(limit) on a unit sphere by adding a private orthogonal coordinate.
    // Distinct query rows and query/document pairs then have embedded dot = original dot / limit, even when
    // their lengths differ. Compute in input coordinates so rotation roundoff cannot change these angles.
    // Cauchy-Schwarz bounds sum(abs(x*y)) by limit. For d*eps < 1/4, 4*d*eps conservatively covers
    // a float dot reduction and its scaling by limit. For larger d use the trivial cap.
    const float dot_slack = 4.f * static_cast<float>(dim) * std::numeric_limits<float>::epsilon();
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const float dot =
                faiss::fvec_inner_product(query_tokens.data() + i * dim, query_tokens.data() + j * dim, dim);
            const float similarity = std::clamp(dot / (norms[i] * norms[j]), -1.f, 1.f);
            cosines[i * n + j] = cosines[j * n + i] = similarity;
            sums[i] += similarity;
            sums[j] += similarity;

            const float lower = dot_slack < 1.f ? std::clamp(dot / kUnitIpLimit - dot_slack, -1.f, 1.f) : -1.f;
            const float sine =
                std::nextafter(std::sqrt(std::fma(-lower, lower, 1.f)), std::numeric_limits<float>::max());
            prepared.angles[i * n + j] = prepared.angles[j * n + i] = {.cosine_lower = lower, .sine_upper = sine};
        }
    }

    // The smallest sum is also the smallest mean. Strict comparisons retain input order on ties.
    size_t next = std::min_element(sums.begin(), sums.end()) - sums.begin();
    std::vector<float> nearest(n, -1.f);
    std::vector<uint8_t> selected(n, 0);
    prepared.scan_order.reserve(n);
    for (size_t pos = 0; pos < n; ++pos) {
        const size_t current = next;
        prepared.scan_order.push_back(current);
        selected[current] = 1;
        float lowest = std::numeric_limits<float>::max();
        for (size_t j = 0; j < n; ++j) {
            if (selected[j] != 0) {
                continue;
            }
            nearest[j] = std::max(nearest[j], cosines[current * n + j]);
            if (nearest[j] < lowest) {
                lowest = nearest[j];
                next = j;
            }
        }
    }
    query = std::move(prepared);
}

}  // namespace knowhere::siftmax
