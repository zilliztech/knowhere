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

#include "sign_scan.h"

#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/quantize_lut.h>
#include <faiss/utils/simd_levels.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "centroid_terms.h"

namespace knowhere::siftmax {
namespace {

constexpr size_t kEntries = 16;

// The low bit of the Faiss nibble selects the first coordinate. Missing coordinates contribute zero.
float
SignEntry(std::span<const float> group, unsigned nibble) {
    float sum = 0;
    for (size_t j = 0; j < group.size(); ++j) {
        sum += (nibble & (1u << j)) != 0 ? group[j] : -group[j];
    }
    return sum;
}

void
BuildSignLut(QueryToken& token) {
    const auto row = std::span(token.rotated_vector);
    const size_t groups = (row.size() + 3) / 4;
    const size_t padded = (groups + 1) / 2 * 2;
    std::vector<float> table(groups * kEntries);
    for (size_t g = 0; g < groups; ++g) {
        const auto group = row.subspan(4 * g, std::min<size_t>(4, row.size() - 4 * g));
        for (unsigned n = 0; n < kEntries; ++n) {
            table[g * kEntries + n] = SignEntry(group, n);
        }
    }

    std::vector<uint8_t> bytes(padded * kEntries);
    float a = 0;
    faiss::quantize_lut::quantize_LUT_and_bias(1, groups, kEntries, false, table.data(), nullptr, bytes.data(), padded,
                                               nullptr, &a);
    if (!(a > 0) || !std::isfinite(a)) {
        return;
    }

    // Faiss subtracts each group's minimum. Recover their sum and accumulate each group's largest quantization error.
    const float scale = 1.0f / a;
    float offset = 0;
    float slack = 0;
    size_t largest_sum = 0;
    for (size_t g = 0; g < groups; ++g) {
        const auto group = row.subspan(4 * g, std::min<size_t>(4, row.size() - 4 * g));
        const auto entries = std::span(table).subspan(g * kEntries, kEntries);
        const auto codes = std::span(bytes).subspan(g * kEntries, kEntries);
        const float minimum = *std::min_element(entries.begin(), entries.end());
        offset += minimum;
        largest_sum += *std::max_element(codes.begin(), codes.end());
        float worst = 0;
        for (unsigned n = 0; n < kEntries; ++n) {
            worst = std::max(worst, std::abs(SignEntry(group, n) - (minimum + scale * codes[n])));
        }
        slack += worst;
    }

    // Rounding each byte independently can push the worst sum above 65535 even when the float range fits.
    // An empty table selects the exact sign-dot fallback for this token only.
    if (largest_sum > std::numeric_limits<uint16_t>::max() || !std::isfinite(slack)) {
        return;
    }
    token.lut_scale = scale;
    token.lut_offset = offset;
    token.lut_rounding_slack = slack;
    token.packed_lut.resize(bytes.size());
    faiss::pq4_pack_LUT(1, padded, bytes.data(), token.packed_lut.data());
}

struct BlockCentroid {
    // ID of the centroid currently in this block-local cache slot.
    size_t id = std::numeric_limits<size_t>::max();

    // FP32 inner product used by the block-local control.
    float ip = 0;

    // Direct Euclidean distance used by the block-local control.
    float distance = 0;
};

BlockCentroid
ComputeBlockCentroid(size_t id, const float* center, std::span<const float> query) {
    float ip = 0;
    float squared = 0;
    for (size_t j = 0; j < query.size(); ++j) {
        const float q = query[j];
        ip += q * center[j];
        const float delta = q - center[j];
        squared += delta * delta;
    }
    return {.id = id, .ip = ip, .distance = std::sqrt(squared)};
}

CentroidRoundoff
MakeCentroidRoundoff(size_t dim) {
    constexpr float float_u = std::numeric_limits<float>::epsilon() / 2.0f;
    constexpr float min_normal = std::numeric_limits<float>::min();
    const float dot_ops = 2.0f * dim + 4;
    const float distance_ops = 4.0f * dim + 8;
    const float dot_u = dot_ops * float_u;
    const float distance_u = distance_ops * float_u;
    const float norm_ops = (2.f * dim + 12.f) * float_u;
    const float norm_roundoff = norm_ops / (1.f - 2.f * norm_ops);
    return {.dot = dot_u / (1 - dot_u) * (1 + norm_roundoff),
            .norm_identity = norm_roundoff,
            .dot_floor = dot_ops * min_normal,
            .distance_floor = distance_ops * min_normal,
            .direct_inflation = 1 / (1 - distance_u / (1 - distance_u))};
}

template <bool Upper>
float
WidenScore(float value) {
    constexpr float limit = Upper ? std::numeric_limits<float>::max() : std::numeric_limits<float>::lowest();
    if (!std::isfinite(value) || value == limit) {
        return std::nextafter(value, limit);
    }
    if (value == 0) {
        constexpr float min_subnormal = std::numeric_limits<float>::denorm_min();
        return Upper ? min_subnormal : -min_subnormal;
    }
    const auto bits = std::bit_cast<uint32_t>(value);
    return std::bit_cast<float>((value > 0) == Upper ? bits + 1 : bits - 1);
}

}  // namespace

CentroidTerms
MakeCentroidTerms(const float* query, const float* center, size_t dim, VectorNorm query_norm, VectorNorm center_norm,
                  float dot, const CentroidRoundoff& error) {
    // Cauchy-Schwarz bounds the sum of absolute products by the product of the two norms.
    const float dot_error = error.dot * query_norm.length * center_norm.length + error.dot_floor;
    const float combined_norm = query_norm.squared + center_norm.squared;
    const float squared_residual = std::fma(-2.f, dot, combined_norm);
    const float norm_error = error.norm_identity * combined_norm + error.dot_floor;
    float squared_upper = squared_residual + 2 * dot_error + norm_error;
    if (squared_residual <= 8 * (dot_error + norm_error)) {
        // Use direct subtraction when cancellation in the norm identity would dominate the result.
        const float direct = faiss::fvec_L2sqr(query, center, dim);
        squared_upper = (direct + error.distance_floor) * error.direct_inflation;
    }
    const float distance = std::sqrt(std::max(0.0f, squared_upper));
    return {.ip = dot, .distance_upper = WidenScore<true>(distance), .ip_error = WidenScore<true>(dot_error)};
}

namespace {

template <bool UpperCentroidIP, typename Emit>
size_t
ScanSignBlock(const TokenStore& store, size_t doc_id, size_t block_in_doc, const QueryToken& query, size_t capacity,
              CentroidLookup centroids, Emit emit) {
    constexpr size_t lanes = TokenStore::kBlockSize;
    if (doc_id >= store.doc_block_offsets.size() - 1 ||
        block_in_doc >= store.doc_block_offsets[doc_id + 1] - store.doc_block_offsets[doc_id]) {
        throw std::out_of_range("Invalid SiftMax document or sign block");
    }
    const size_t first = store.doc_token_offsets[doc_id] + block_in_doc * lanes;
    const size_t count = std::min(lanes, store.doc_token_offsets[doc_id + 1] - first);
    const size_t dim = store.rotation->d_out;
    if (capacity < count || query.rotated_vector.size() != dim) {
        throw std::invalid_argument("SiftMax sign scan output or query dimension mismatch");
    }

    const size_t sign_bytes = store.SignBytes();
    const size_t nsq = 2 * sign_bytes;
    const uint8_t* block =
        store.sign_blocks.data() + (store.doc_block_offsets[doc_id] + block_in_doc) * store.BlockBytes();
    alignas(64) std::array<uint16_t, lanes> sums{};
    std::vector<uint8_t> flat_signs;
    const bool use_table = query.packed_lut.size() != 0;
    if (use_table) {
        if (query.packed_lut.size() != nsq * kEntries) {
            throw std::invalid_argument("Invalid SiftMax sign LUT width");
        }
        faiss::accumulate_to_mem(1, lanes, nsq, block, query.packed_lut.data(), sums.data());
    } else {
        flat_signs.resize(sign_bytes);
    }

    std::array<BlockCentroid, lanes> centers;
    size_t computations = 0;
    for (size_t lane = 0; lane < count; ++lane) {
        float dot = 0;
        if (use_table) {
            dot = sums[lane] * query.lut_scale + query.lut_offset;
        } else {
            faiss::rabitq_utils::unpack_sign_bits_from_packed(block, lanes, nsq, lane, store.BlockBytes(),
                                                              flat_signs.data());
            for (size_t j = 0; j < dim; ++j) {
                dot += faiss::rabitq_utils::extract_bit_standard(flat_signs.data(), j) ? query.rotated_vector[j]
                                                                                       : -query.rotated_vector[j];
            }
        }

        const size_t id = store.centroid_ids[first + lane];
        float centroid_ip;
        float centroid_distance;
        float centroid_slack = 0;
        if (centroids.row != nullptr) {
            const auto& terms = centroids.row[centroids.slots[id]];
            centroid_ip = terms.ip;
            centroid_distance = terms.distance_upper;
            centroid_slack = terms.ip_error;
        } else {
            auto& center = centers[id % lanes];
            if (center.id != id) {
                center = ComputeBlockCentroid(id, store.rotated_centroids.data() + id * dim, query.rotated_vector);
                ++computations;
            }
            centroid_ip = center.ip;
            centroid_distance = center.distance;
        }
        SignFactors factors;
        std::memcpy(&factors, block + lanes * sign_bytes + lane * sizeof(factors), sizeof(factors));
        // The pair gate only needs an upper endpoint. Add the dot allowance before the existing FP32 conversion.
        if constexpr (UpperCentroidIP) {
            centroid_ip += centroid_slack;
        }
        const float ip = factors.multiplier * dot + factors.centroid_offset + centroid_ip;
        const float rabitq_radius = factors.error_factor * centroid_distance;
        const float lut_slack = std::abs(factors.multiplier) * query.lut_rounding_slack;
        emit(lane, ip, rabitq_radius, lut_slack, centroid_slack);
    }
    if (centroids.sign_computations != nullptr) {
        *centroids.sign_computations += computations;
    }
    return count;
}

}  // namespace

void
QueryCentroidTable::Prepare(const TokenStore& store, const PreparedQuery& query, std::span<const size_t> documents) {
    constexpr uint32_t unassigned = std::numeric_limits<uint32_t>::max();
    constexpr float max_squared_norm = std::numeric_limits<float>::max() / 16.0f;
    const size_t dim = store.rotation->d_out;
    width_ = 0;
    terms_.clear();
    peak_bytes_ = 0;
    std::vector<VectorNorm> query_norms;
    query_norms.reserve(query.tokens.size());
    for (const auto& token : query.tokens) {
        if (token.rotated_vector.size() != dim) {
            throw std::invalid_argument("SiftMax rotated query dimension mismatch");
        }
        const auto norm = ComputeVectorNorm(token.rotated_vector);
        if (!(norm.squared <= max_squared_norm)) {
            return;
        }
        query_norms.push_back(norm);
    }

    slots_.assign(store.rotated_centroids.size() / dim, unassigned);
    std::vector<uint32_t> used;
    for (const size_t doc : documents) {
        for (size_t i = store.doc_token_offsets[doc]; i < store.doc_token_offsets[doc + 1]; ++i) {
            const uint32_t id = store.centroid_ids[i];
            if (slots_[id] == unassigned) {
                // Use block-local scoring when the norm identity can overflow.
                if (!(store.centroid_norms[id].squared <= max_squared_norm)) {
                    return;
                }
                slots_[id] = static_cast<uint32_t>(used.size());
                used.push_back(id);
            }
        }
    }

    width_ = used.size();
    if (width_ == 0) {
        return;
    }
    if (query.tokens.size() > terms_.max_size() / width_) {
        throw std::length_error("SiftMax query-centroid table is too large");
    }
    terms_.resize(query.tokens.size() * width_);
    peak_bytes_ = (slots_.capacity() + used.capacity()) * sizeof(uint32_t) + terms_.capacity() * sizeof(CentroidTerms) +
                  query_norms.capacity() * sizeof(VectorNorm);
    const auto error = MakeCentroidRoundoff(dim);
#if defined(__x86_64__)
    if (IsAvx512SignScan(faiss::SIMDConfig::get_level())) {
        FillQueryCentroidTermsAvx512(store, query, used, query_norms, terms_, error);
        return;
    }
#elif defined(__aarch64__)
    if (IsNeonSignScan(faiss::SIMDConfig::get_level())) {
        FillQueryCentroidTermsNeon(store, query, used, query_norms, terms_, error);
        return;
    }
#endif

    FillQueryCentroidTerms(store, query, used, query_norms, terms_, error,
                           [](const CentroidQueryBatch& rows, const float* center, size_t dim, const VectorNorm* norms,
                              VectorNorm center_norm, const CentroidDotBatch& dots, const CentroidRoundoff& error) {
                               std::array<CentroidTerms, kCentroidQueryBatchSize> batch;
                               for (size_t i = 0; i < batch.size(); ++i) {
                                   batch[i] =
                                       MakeCentroidTerms(rows[i], center, dim, norms[i], center_norm, dots[i], error);
                               }
                               return batch;
                           });
}

CentroidLookup
QueryCentroidTable::Row(size_t token, size_t* sign_computations) const {
    return {.slots = slots_.data(),
            .row = width_ == 0 ? nullptr : terms_.data() + token * width_,
            .sign_computations = sign_computations};
}

size_t
QueryCentroidTable::Computations() const {
    return terms_.size();
}

size_t
QueryCentroidTable::PeakBytes() const {
    return peak_bytes_;
}

void
PrepareSignQuery(std::span<const float> query_tokens, const TokenStore& store, PreparedQuery& query) {
    PreparedQuery prepared;
    PrepareQuery(query_tokens, store, prepared);
    for (auto& token : prepared.tokens) {
        BuildSignLut(token);
    }
    query = std::move(prepared);
}

size_t
ScoreSignBlock(const TokenStore& store, size_t doc_id, size_t block_in_doc, const QueryToken& query,
               std::span<SignScore> scores, CentroidLookup centroids) {
    return ScanSignBlock<false>(store, doc_id, block_in_doc, query, scores.size(), centroids,
                                [&](size_t lane, float ip, float radius, float slack, float centroid_slack) {
                                    const float total_radius = radius + slack + centroid_slack;
                                    scores[lane].estimate = ip;
                                    scores[lane].bounds.lower = WidenScore<false>(ip - total_radius);
                                    scores[lane].bounds.upper = WidenScore<true>(ip + total_radius);
                                });
}

ScoreBounds
MergeWidenedSignBounds(ScoreBounds bounds, ScoreBounds raw) {
    // Widening is monotone, so widening the maxima preserves the lane-by-lane result.
    return {.lower = std::max(bounds.lower, WidenScore<false>(raw.lower)),
            .upper = std::max(bounds.upper, WidenScore<true>(raw.upper))};
}

ScoreBounds
ScoreSignRow(const TokenStore& store, size_t doc_id, const QueryToken& query, CentroidLookup centroids,
             ScoreBounds bounds) {
#if defined(__x86_64__) || defined(__aarch64__)
    const bool can_use_packed_row = store.doc_block_offsets[doc_id] != store.doc_block_offsets[doc_id + 1] &&
                                    HasPackedSignTerms(store, query, centroids);
    if (can_use_packed_row) {
        const auto simd = faiss::SIMDConfig::get_level();
#if defined(__x86_64__)
        if (IsAvx512SignScan(simd) && CanGatherCentroidTerms(store)) {
            return ScoreSignRowAvx512(store, doc_id, query, centroids, bounds);
        }
#elif defined(__aarch64__)
        if (IsNeonSignScan(simd)) {
            return ScoreSignRowNeon(store, doc_id, query, centroids, bounds);
        }
#endif
    }
#endif

    return ScoreSignRowScalar(store, doc_id, query, centroids, bounds);
}

size_t
ScorePairGateBlock(const TokenStore& store, size_t doc_id, size_t block_in_doc, const QueryToken& query,
                   bool include_lut_slack, std::span<float> gates, CentroidLookup centroids) {
    const float radius_scale = store.PairRadiusScale();
    return ScanSignBlock<true>(store, doc_id, block_in_doc, query, gates.size(), centroids,
                               [&](size_t lane, float ip, float radius, float slack, float) {
                                   // The reference applies the shortened RaBitQ radius in FP32. The byte-LUT variant
                                   // keeps the entire rounding allowance and rounds its gate upward before the
                                   // comparison.
                                   if (include_lut_slack) {
                                       gates[lane] = WidenScore<true>(ip + radius * radius_scale + slack);
                                   } else {
                                       gates[lane] = ip + radius * radius_scale;
                                   }
                               });
}

}  // namespace knowhere::siftmax
