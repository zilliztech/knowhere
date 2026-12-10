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

#ifdef __aarch64__

#include <arm_neon.h>
#include <faiss/impl/fast_scan/fast_scan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "centroid_terms.h"
#include "sign_scan.h"

namespace knowhere::siftmax {
namespace {

float32x4x3_t
LoadFactorsNeon(const uint8_t* base) {
    constexpr size_t loaded_bytes = 4 * sizeof(SignFactors);
    static_assert(loaded_bytes == 48);

    // vld3q_f32 takes a float pointer, so the intrinsic path copied these packed bytes into a float array.
    // GCC 15.2 kept that stack copy on Graviton 5. The byte operand below lets ld3 read the factors directly.
    register float32x4_t multiplier __asm__("v0");
    register float32x4_t correction __asm__("v1");
    register float32x4_t error __asm__("v2");
    __asm__("ld3 {v0.4s-v2.4s}, %3"
            : "=w"(multiplier), "=w"(correction), "=w"(error)
            : "Q"(*reinterpret_cast<const uint8_t (*)[loaded_bytes]>(base)));
    return {multiplier, correction, error};
}

ScoreBounds
ReduceSignRowNeon(const uint8_t* codes, size_t stride, size_t sign_bytes, std::span<const uint32_t> centroid_ids,
                  const QueryToken& query, CentroidLookup centroids) {
    constexpr size_t lanes = TokenStore::kBlockSize;
    constexpr size_t vector_lanes = 4;
    constexpr float lowest = std::numeric_limits<float>::lowest();
    static_assert(sizeof(SignFactors) == 3 * sizeof(float));

    alignas(64) std::array<uint16_t, lanes> sums;
    ScoreBounds raw{lowest, lowest};
    for (size_t first = 0; first < centroid_ids.size(); first += lanes, codes += stride) {
        faiss::accumulate_to_mem(1, lanes, 2 * sign_bytes, codes, query.packed_lut.data(), sums.data());
        const auto* factors = codes + lanes * sign_bytes;
        const size_t count = std::min(lanes, centroid_ids.size() - first);
        auto lower = vdupq_n_f32(lowest);
        auto upper = lower;
        size_t lane = 0;
        for (; lane + vector_lanes <= count; lane += vector_lanes) {
            std::array<float, vector_lanes> center_ip;
            std::array<float, vector_lanes> center_distance;
            std::array<float, vector_lanes> center_slack;
            for (size_t i = 0; i < vector_lanes; ++i) {
                const auto& terms = centroids.row[centroids.slots[centroid_ids[first + lane + i]]];
                center_ip[i] = terms.ip;
                center_distance[i] = terms.distance_upper;
                center_slack[i] = terms.ip_error;
            }

            const auto values = LoadFactorsNeon(factors + lane * sizeof(SignFactors));
            const auto accumulators = vcvtq_f32_u32(vmovl_u16(vld1_u16(sums.data() + lane)));
            const auto dot = accumulators * query.lut_scale + vdupq_n_f32(query.lut_offset);
            const auto ip = values.val[0] * dot + values.val[1] + vld1q_f32(center_ip.data());
            const auto radius = values.val[2] * vld1q_f32(center_distance.data());
            const auto lut_slack = vabsq_f32(values.val[0]) * query.lut_rounding_slack;
            const auto total_radius = radius + lut_slack + vld1q_f32(center_slack.data());
            lower = vmaxnmq_f32(lower, ip - total_radius);
            upper = vmaxnmq_f32(upper, ip + total_radius);
        }

        raw.lower = std::max(raw.lower, vmaxvq_f32(lower));
        raw.upper = std::max(raw.upper, vmaxvq_f32(upper));
        for (; lane < count; ++lane) {
            const auto& terms = centroids.row[centroids.slots[centroid_ids[first + lane]]];
            SignFactors values;
            std::memcpy(&values, factors + lane * sizeof(values), sizeof(values));
            const float dot = sums[lane] * query.lut_scale + query.lut_offset;
            const float ip = values.multiplier * dot + values.centroid_offset + terms.ip;
            const float radius = values.error_factor * terms.distance_upper;
            const float lut_slack = std::abs(values.multiplier) * query.lut_rounding_slack;
            const float total_radius = radius + lut_slack + terms.ip_error;
            raw.lower = std::max(raw.lower, ip - total_radius);
            raw.upper = std::max(raw.upper, ip + total_radius);
        }
    }
    return raw;
}

std::array<CentroidTerms, kCentroidQueryBatchSize>
MakeCentroidTermsBatchNeon(const CentroidQueryBatch& rows, const float* center, size_t dim, const VectorNorm* norms,
                           VectorNorm center_norm, const CentroidDotBatch& dots, const CentroidRoundoff& error) {
    const float32x4_t query_lengths{norms[0].length, norms[1].length, norms[2].length, norms[3].length};
    const float32x4_t query_squared{norms[0].squared, norms[1].squared, norms[2].squared, norms[3].squared};
    const auto dot = vld1q_f32(dots.data());
    const auto floor = vdupq_n_f32(error.dot_floor);
    const auto dot_error = vfmaq_n_f32(floor, vmulq_n_f32(query_lengths, error.dot), center_norm.length);
    const auto combined = vaddq_f32(query_squared, vdupq_n_f32(center_norm.squared));
    const auto squared = vfmaq_n_f32(combined, dot, -2.0f);
    const auto norm_error = vfmaq_n_f32(floor, combined, error.norm_identity);
    const auto squared_upper = vaddq_f32(vfmaq_n_f32(squared, dot_error, 2.0f), norm_error);
    const auto cancellation = vcleq_f32(squared, vmulq_n_f32(vaddq_f32(dot_error, norm_error), 8.0f));
    const auto distance = vsqrtq_f32(vmaxnmq_f32(squared_upper, vdupq_n_f32(0.0f)));
    const auto limit = vdupq_n_f32(std::numeric_limits<float>::max());
    const auto invalid = vmvnq_u32(vandq_u32(vcltq_f32(distance, limit), vcltq_f32(dot_error, limit)));
    const uint32x4_t lane_bits{1, 2, 4, 8};
    const uint32_t fallback = vaddvq_u32(vandq_u32(vorrq_u32(cancellation, invalid), lane_bits));

    // Positive finite floats widen by incrementing their encoding. Normalize signed zero first.
    const auto widen = [](float32x4_t values) {
        const auto bits = vbicq_u32(vreinterpretq_u32_f32(values), vceqzq_f32(values));
        return vreinterpretq_f32_u32(vaddq_u32(bits, vdupq_n_u32(1)));
    };
    std::array<float, kCentroidQueryBatchSize> distances;
    std::array<float, kCentroidQueryBatchSize> errors;
    std::array<CentroidTerms, kCentroidQueryBatchSize> terms;
    vst1q_f32(distances.data(), widen(distance));
    vst1q_f32(errors.data(), widen(dot_error));
    for (size_t i = 0; i < terms.size(); ++i) {
        if ((fallback & (1u << i)) != 0) {
            terms[i] = MakeCentroidTerms(rows[i], center, dim, norms[i], center_norm, dots[i], error);
        } else {
            terms[i] = {dots[i], distances[i], errors[i]};
        }
    }
    return terms;
}

}  // namespace

ScoreBounds
ScoreSignRowNeon(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
                 ScoreBounds bounds) {
    const auto row = GetPackedSignRow(store, doc_id);
    const auto raw = ReduceSignRowNeon(row.blocks, row.stride, row.sign_bytes, row.centroid_ids, query, centroids);
    return MergeWidenedSignBounds(bounds, raw);
}

uint32_t
ScoreReferenceGateMaskNeon(PackedSignRow row, size_t first, const QueryToken& query, CentroidLookup centroids,
                           float best, std::span<float, TokenStore::kBlockSize> gates) {
    constexpr size_t lanes = TokenStore::kBlockSize;
    constexpr size_t vector_lanes = 4;

    const auto* codes = row.blocks + (first / lanes) * row.stride;
    const auto* factors = codes + lanes * row.sign_bytes;
    const auto* ids = row.centroid_ids.data() + first;
    const size_t count = std::min(lanes, row.centroid_ids.size() - first);
    alignas(64) std::array<uint16_t, lanes> sums;
    faiss::accumulate_to_mem(1, lanes, 2 * row.sign_bytes, codes, query.packed_lut.data(), sums.data());

    const uint32x4_t lane_bits{1, 2, 4, 8};
    uint32_t mask = 0;
    size_t lane = 0;
    for (; lane + vector_lanes <= count; lane += vector_lanes) {
        std::array<float, vector_lanes> center_ip;
        std::array<float, vector_lanes> center_distance;
        for (size_t i = 0; i < vector_lanes; ++i) {
            const auto& terms = centroids.row[centroids.slots[ids[lane + i]]];
            center_ip[i] = terms.ip + terms.ip_error;
            center_distance[i] = terms.distance_upper;
        }

        const auto values = LoadFactorsNeon(factors + lane * sizeof(SignFactors));
        const auto sums_f32 = vcvtq_f32_u32(vmovl_u16(vld1_u16(sums.data() + lane)));
        const auto dot = vfmaq_n_f32(vdupq_n_f32(query.lut_offset), sums_f32, query.lut_scale);
        const auto ip = vaddq_f32(vfmaq_f32(values.val[1], values.val[0], dot), vld1q_f32(center_ip.data()));
        const auto radius = vmulq_f32(values.val[2], vld1q_f32(center_distance.data()));
        const auto gate = vfmaq_n_f32(ip, radius, row.radius_scale);
        const auto admit = vcgtq_f32(gate, vdupq_n_f32(best));
        mask |= vaddvq_u32(vandq_u32(admit, lane_bits)) << lane;
        vst1q_f32(gates.data() + lane, gate);
    }

    for (; lane < count; ++lane) {
        const auto& terms = centroids.row[centroids.slots[ids[lane]]];
        SignFactors values;
        std::memcpy(&values, factors + lane * sizeof(values), sizeof(values));
        const float dot = std::fma(static_cast<float>(sums[lane]), query.lut_scale, query.lut_offset);
        const float ip = std::fma(values.multiplier, dot, values.centroid_offset) + (terms.ip + terms.ip_error);
        const float radius = values.error_factor * terms.distance_upper;
        const float gate = std::fma(radius, row.radius_scale, ip);
        gates[lane] = gate;
        if (gate > best) {
            mask |= 1u << lane;
        }
    }
    return mask;
}

void
FillQueryCentroidTermsNeon(const TokenStore& store, const PreparedQuery& query, std::span<const uint32_t> used,
                           std::span<const VectorNorm> query_norms, std::span<CentroidTerms> terms,
                           const CentroidRoundoff& error) {
    FillQueryCentroidTerms(store, query, used, query_norms, terms, error, MakeCentroidTermsBatchNeon);
}

}  // namespace knowhere::siftmax

#endif
