// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifdef __x86_64__

#include <faiss/impl/fast_scan/fast_scan.h>
#include <immintrin.h>

#include <algorithm>
#include <limits>

#include "centroid_terms.h"
#include "sign_scan.h"

namespace knowhere::siftmax {
namespace {

// Keep all headers and shared helpers at the baseline ISA. Only these functions
// run behind the SiftMax AVX-512 dispatch check.
#define SIFTMAX_AVX512 __attribute__((target("avx2,avx512f,avx512dq,avx512bw,avx512vl")))

constexpr size_t kLanes = TokenStore::kBlockSize;
constexpr size_t kVectorLanes = 16;
constexpr float kLowest = std::numeric_limits<float>::lowest();
static_assert(kLanes == 2 * kVectorLanes);
static_assert(sizeof(SignFactors) == 3 * sizeof(float));
static_assert(sizeof(CentroidTerms) == 3 * sizeof(float));

struct LaneFactors {
    // Multiplier for the query-to-sign dot product.
    __m512 multiplier;

    // Centroid offset in the reconstructed inner product.
    __m512 correction;

    // Error factor scaled by the query-to-centroid distance.
    __m512 error;
};

SIFTMAX_AVX512 LaneFactors
LoadFactors(const uint8_t* base) {
    // Each padded half block contains 16 records of three floats.
    const auto first = _mm512_loadu_ps(base);
    const auto second = _mm512_loadu_ps(base + 16 * sizeof(float));
    const auto third = _mm512_loadu_ps(base + 32 * sizeof(float));
    const auto multiplier_indices = _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45);
    const auto correction_indices = _mm512_add_epi32(multiplier_indices, _mm512_set1_epi32(1));
    const auto error_indices = _mm512_add_epi32(multiplier_indices, _mm512_set1_epi32(2));
    const auto multiplier = _mm512_permutex2var_ps(first, multiplier_indices, second);
    const auto correction = _mm512_permutex2var_ps(first, correction_indices, second);
    const auto error = _mm512_permutex2var_ps(first, error_indices, second);
    // Replace lanes whose field lies in floats 32–47 with values from the third vector.
    return {.multiplier = _mm512_mask_permutexvar_ps(multiplier, 0xf800, multiplier_indices, third),
            .correction = _mm512_mask_permutexvar_ps(correction, 0xf800, correction_indices, third),
            .error = _mm512_mask_permutexvar_ps(error, 0xfc00, error_indices, third)};
}

struct LaneCentroidTerms {
    // Query-to-centroid inner product.
    __m512 ip;

    // Upper bound on the query-to-centroid distance.
    __m512 distance;

    // Outward error allowance for the centroid inner product.
    __m512 slack;
};

SIFTMAX_AVX512 LaneCentroidTerms
LoadCentroidTerms(const uint32_t* centroid_ids, CentroidLookup centroids, __mmask16 mask) {
    const auto ids = _mm512_maskz_loadu_epi32(mask, centroid_ids);
    const auto slots = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), mask, ids, centroids.slots, 4);
    const auto one = _mm512_set1_epi32(1);
    auto terms = _mm512_add_epi32(slots, _mm512_add_epi32(slots, slots));
    const auto center_ip = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask, terms, centroids.row, 4);
    terms = _mm512_add_epi32(terms, one);
    const auto center_distance = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask, terms, centroids.row, 4);
    terms = _mm512_add_epi32(terms, one);
    const auto center_slack = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask, terms, centroids.row, 4);
    return {.ip = center_ip, .distance = center_distance, .slack = center_slack};
}

// In Faiss's decompose_qbs.h, kernel_accumulate_block() selects pq4_kernel_qbs_512()
// only when FAISS_SIMD_TU(AVX512) is true. This requires both COMPILE_SIMD_AVX512
// and __AVX512F__ during preprocessing. A function's target attribute cannot define
// __AVX512F__, and file-wide AVX-512 flags can leak AVX instructions into shared
// C++ helpers that also run on older CPUs.
//
// Use Faiss's separately compiled accumulate_to_mem_impl() specialization instead.
// Each block contains 32 sign codes followed by SiftMax factors, so we advance by
// row.stride ourselves. Each call writes 32 sums to memory for the caller to reload.
//
// TODO: If shared helpers can stay at the baseline ISA, benchmark restoring
// faiss::kernel_accumulate_block_loop<1, faiss::SIMDLevel::AVX512>() with
// faiss::DummyScaler<faiss::SIMDLevel::AVX512> and row.stride. Use custom result
// handlers to consume the sums directly in SIMD registers for both sign bounds
// (the padded row) and reference gating (one block).
SIFTMAX_AVX512 void
AccumulateBlock(const uint8_t* block, size_t sign_bytes, const QueryToken& query, uint16_t* sums) {
    faiss::accumulate_to_mem_impl<faiss::SIMDLevel::AVX512>(1, kLanes, 2 * sign_bytes, block, query.packed_lut.data(),
                                                            sums);
}

SIFTMAX_AVX512 ScoreBounds
ReduceSignRowAvx512(PackedSignRow row, const QueryToken& query, CentroidLookup centroids) {
    ScoreBounds bounds{.lower = kLowest, .upper = kLowest};
    for (size_t first = 0; first < row.centroid_ids.size(); first += kLanes) {
        const auto* block = row.blocks + (first / kLanes) * row.stride;
        alignas(64) uint16_t values[kLanes];
        AccumulateBlock(block, row.sign_bytes, query, values);
        const auto* factors = block + kLanes * row.sign_bytes;
        const size_t count = std::min(kLanes, row.centroid_ids.size() - first);
        const auto scale = _mm512_set1_ps(query.lut_scale);
        const auto offset = _mm512_set1_ps(query.lut_offset);
        const auto lut_slack = _mm512_set1_ps(query.lut_rounding_slack);
        const auto abs_mask = _mm512_set1_epi32(0x7fffffff);
        auto lower = _mm512_set1_ps(kLowest);
        auto upper = lower;

        for (size_t lane = 0; lane < count; lane += kVectorLanes) {
            const auto mask = static_cast<__mmask16>((1u << std::min(kVectorLanes, count - lane)) - 1);
            const auto [center_ip, center_distance, center_slack] =
                LoadCentroidTerms(row.centroid_ids.data() + first + lane, centroids, mask);

            const auto* base = factors + lane * sizeof(SignFactors);
            const auto [multiplier, correction, error] = LoadFactors(base);
            const auto sums = _mm512_cvtepi32_ps(
                _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(values + lane))));
            const auto dot = _mm512_fmadd_ps(sums, scale, offset);
            const auto ip = _mm512_add_ps(_mm512_fmadd_ps(multiplier, dot, correction), center_ip);
            const auto absolute = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(multiplier), abs_mask));
            const auto radius = _mm512_mul_ps(error, center_distance);
            const auto total_radius = _mm512_add_ps(_mm512_fmadd_ps(absolute, lut_slack, radius), center_slack);
            const auto lo = _mm512_sub_ps(ip, total_radius);
            const auto hi = _mm512_add_ps(ip, total_radius);

            // Match the scalar ordered comparison and exclude padding lanes.
            lower = _mm512_mask_mov_ps(lower, mask & _mm512_cmp_ps_mask(lo, lower, _CMP_GT_OQ), lo);
            upper = _mm512_mask_mov_ps(upper, mask & _mm512_cmp_ps_mask(hi, upper, _CMP_GT_OQ), hi);
        }

        bounds.lower = std::max(bounds.lower, _mm512_reduce_max_ps(lower));
        bounds.upper = std::max(bounds.upper, _mm512_reduce_max_ps(upper));
    }
    return bounds;
}

SIFTMAX_AVX512 std::array<CentroidTerms, kCentroidQueryBatchSize>
MakeCentroidTermsBatchAvx512(const CentroidQueryBatch& rows, const float* center, size_t dim, const VectorNorm* norms,
                             VectorNorm center_norm, const CentroidDotBatch& dots, const CentroidRoundoff& error) {
    const auto qlength = _mm_setr_ps(norms[0].length, norms[1].length, norms[2].length, norms[3].length);
    const auto qsquared = _mm_setr_ps(norms[0].squared, norms[1].squared, norms[2].squared, norms[3].squared);
    const auto dot = _mm_loadu_ps(dots.data());
    const auto floor = _mm_set1_ps(error.dot_floor);
    const auto dot_error =
        _mm_mask_fmadd_ps(_mm_mul_ps(_mm_set1_ps(error.dot), qlength), 0xf, _mm_set1_ps(center_norm.length), floor);
    const auto combined = _mm_add_ps(qsquared, _mm_set1_ps(center_norm.squared));
    const auto squared = _mm_mask_fmadd_ps(_mm_set1_ps(-2.f), 0xf, dot, combined);
    const auto norm_error = _mm_mask_fmadd_ps(_mm_set1_ps(error.norm_identity), 0xf, combined, floor);
    const auto squared_upper = _mm_add_ps(_mm_mask_fmadd_ps(_mm_set1_ps(2.f), 0xf, dot_error, squared), norm_error);
    const auto cancellation = _mm_cmple_ps(squared, _mm_mul_ps(_mm_set1_ps(8.f), _mm_add_ps(dot_error, norm_error)));
    const auto distance = _mm_sqrt_ps(_mm_max_ps(squared_upper, _mm_setzero_ps()));

    std::array<float, 4> distances;
    std::array<float, 4> errors;
    std::array<CentroidTerms, kCentroidQueryBatchSize> terms;
    const auto max = _mm_set1_ps(std::numeric_limits<float>::max());
    const auto nonfinite = _mm_or_ps(_mm_cmpnlt_ps(distance, max), _mm_cmpnlt_ps(dot_error, max));
    const auto fallback = _mm_movemask_ps(_mm_or_ps(cancellation, nonfinite));
    const auto step = _mm_set1_epi32(1);
    const auto widen = [step](__m128 values) {
        // These inputs are nonnegative. Normalize signed zero before incrementing the encoding.
        const auto zero = _mm_cmpeq_ps(values, _mm_setzero_ps());
        const auto bits = _mm_castps_si128(_mm_andnot_ps(zero, values));
        return _mm_castsi128_ps(_mm_add_epi32(bits, step));
    };
    _mm_storeu_ps(distances.data(), widen(distance));
    _mm_storeu_ps(errors.data(), widen(dot_error));
    for (size_t i = 0; i < terms.size(); ++i) {
        if ((fallback & (1u << i)) != 0) {
            terms[i] = MakeCentroidTerms(rows[i], center, dim, norms[i], center_norm, dots[i], error);
        } else {
            terms[i] = {.ip = dots[i], .distance_upper = distances[i], .ip_error = errors[i]};
        }
    }
    return terms;
}

}  // namespace

SIFTMAX_AVX512 ScoreBounds
ScoreSignRowAvx512(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
                   ScoreBounds bounds) {
    const auto row = GetPackedSignRow(store, doc_id);
    const auto raw = ReduceSignRowAvx512(row, query, centroids);
    return MergeWidenedSignBounds(bounds, raw);
}

SIFTMAX_AVX512 uint32_t
ScoreReferenceGateMaskAvx512(PackedSignRow row, size_t first, const QueryToken& query, CentroidLookup centroids,
                             float best, std::span<float, kLanes> gates) {
    const auto* block = row.blocks + first / kLanes * row.stride;
    alignas(64) uint16_t totals[kLanes];
    AccumulateBlock(block, row.sign_bytes, query, totals);
    uint32_t mask = 0;
    const auto* factors = block + kLanes * row.sign_bytes;
    const size_t count = std::min(kLanes, row.centroid_ids.size() - first);
    const auto scale = _mm512_set1_ps(query.lut_scale);
    const auto offset = _mm512_set1_ps(query.lut_offset);
    const auto radius_scale = _mm512_set1_ps(row.radius_scale);
    const auto cutoff = _mm512_set1_ps(best);

    for (size_t lane = 0; lane < count; lane += kVectorLanes) {
        const auto valid = static_cast<__mmask16>((1u << std::min(kVectorLanes, count - lane)) - 1);
        const auto [center_ip, center_distance, center_slack] =
            LoadCentroidTerms(row.centroid_ids.data() + first + lane, centroids, valid);

        const auto* base = factors + lane * sizeof(SignFactors);
        const auto [multiplier, correction, error] = LoadFactors(base);
        const auto sums = _mm512_cvtepi32_ps(
            _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(totals + lane))));
        const auto dot = _mm512_fmadd_ps(sums, scale, offset);
        const auto ip =
            _mm512_add_ps(_mm512_fmadd_ps(multiplier, dot, correction), _mm512_add_ps(center_ip, center_slack));
        const auto radius = _mm512_mul_ps(error, center_distance);
        const auto values = _mm512_fmadd_ps(radius, radius_scale, ip);
        const __mmask16 admitted = valid & _mm512_cmp_ps_mask(values, cutoff, _CMP_GT_OQ);
        _mm512_mask_storeu_ps(gates.data() + lane, admitted, values);
        mask |= static_cast<uint32_t>(admitted) << lane;
    }
    return mask;
}

void
FillQueryCentroidTermsAvx512(const TokenStore& store, const PreparedQuery& query, std::span<const uint32_t> used,
                             std::span<const VectorNorm> query_norms, std::span<CentroidTerms> terms,
                             const CentroidRoundoff& error) {
    FillQueryCentroidTerms(store, query, used, query_norms, terms, error, MakeCentroidTermsBatchAvx512);
}

#undef SIFTMAX_AVX512

}  // namespace knowhere::siftmax

#endif
