// Fast FP32 SIMD scale-grid scoring and exact O(1)-bucket final quantization for TieredQ encoding (#69).
// Keeps scalar, AVX2 (8 scales/pass), AVX-512 (16 scales/pass), and NEON (4 scales/pass) kernels aligned
// on the same FP32 quantization rules, with 1-bit scale invariance factored out and register-only trees for 2-4 bits.
#pragma once
#include "tieredq_encode_grid.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tq::tieredq_detail {

constexpr size_t scale_grid_f32_lanes = 16;

// Monotone bucket index for O(1) exact quantization on 5-12 bit codebooks, plus a direct L1-resident
// approximate level LUT for zero-branch SIMD scale-grid scoring on 5-8 bit tiers.
struct QuantizeBucketTable {
  static constexpr size_t max_allowed_span = 16;
  static constexpr int approx_size = 2048;
  bool valid = false;
  double d_min = 0.0;
  double d_max = 0.0;
  float x_min = 0.0f;
  float x_max = 0.0f;
  float inv_step = 0.0f;
  float approx_inv_step = 0.0f;
  float level_min = 0.0f;
  float level_max = 0.0f;
  int num_buckets = 0;
  unsigned max_code = 0;
  std::vector<uint16_t> lo;
  std::vector<uint16_t> hi;
  std::vector<float> approx_levels;

  void build(const std::vector<double>& thresholds_f64, const std::vector<float>& levels, unsigned bits) {
    valid = false;
    if (bits < 5 || thresholds_f64.empty() || levels.size() != thresholds_f64.size() + 1) return;
    max_code = static_cast<unsigned>(thresholds_f64.size());
    level_min = levels.front();
    level_max = levels.back();
    const double min_thresh = thresholds_f64.front();
    const double max_thresh = thresholds_f64.back();
    if (!std::isfinite(min_thresh) || !std::isfinite(max_thresh) || !(max_thresh > min_thresh)) return;
    const float f_min = static_cast<float>(min_thresh);
    const float f_max = static_cast<float>(max_thresh);
    const float span = f_max - f_min;
    if (!std::isfinite(span) || !(span > 0.0f)) return;

    num_buckets = bits <= 9 ? 1024 : 2048;
    inv_step = static_cast<float>(num_buckets - 1) / span;
    if (!std::isfinite(inv_step) || !(inv_step > 0.0f)) return;
    d_min = min_thresh;
    d_max = max_thresh;
    x_min = f_min;
    x_max = f_max;

    lo.resize(static_cast<size_t>(num_buckets));
    hi.resize(static_cast<size_t>(num_buckets));
    const double d_inv = static_cast<double>(inv_step);
    size_t worst_span = 0;
    for (int k = 0; k < num_buckets; ++k) {
      // Generous 0.02-bucket margin guarantees float rounding of (x - x_min) * inv_step never leaves [lo, hi].
      const double bound_lo = static_cast<double>(x_min) + (static_cast<double>(k) - 0.02) / d_inv;
      const double bound_hi = static_cast<double>(x_min) + (static_cast<double>(k) + 1.02) / d_inv;
      const unsigned c_lo = k == 0 ? 0u : quantize_code(bound_lo, thresholds_f64);
      const unsigned c_hi = k == num_buckets - 1 ? max_code : quantize_code(bound_hi, thresholds_f64);
      lo[static_cast<size_t>(k)] = static_cast<uint16_t>(c_lo);
      hi[static_cast<size_t>(k)] = static_cast<uint16_t>(c_hi);
      worst_span = std::max<size_t>(worst_span, c_hi >= c_lo ? c_hi - c_lo : 0);
    }
    if (worst_span > max_allowed_span) {
      lo.clear();
      hi.clear();
      return;
    }
    if (bits <= widest_code_bits) {
      // Index 0 holds level_min (< x_min), index approx_size-1 holds level_max (>= x_max); interior indices cover [x_min, x_max).
      approx_inv_step = static_cast<float>(approx_size - 2) / span;
      approx_levels.resize(static_cast<size_t>(approx_size));
      approx_levels[0] = level_min;
      approx_levels[static_cast<size_t>(approx_size - 1)] = level_max;
      const double a_inv = static_cast<double>(approx_inv_step);
      for (int k = 1; k < approx_size - 1; ++k) {
        const double x_mid = static_cast<double>(x_min) + (static_cast<double>(k) - 0.5) / a_inv;
        approx_levels[static_cast<size_t>(k)] = levels[quantize_code(x_mid, thresholds_f64)];
      }
    }
    valid = true;
  }

  inline unsigned quantize_f32(float x, const float* thresholds) const {
    if (!(x > x_min)) return 0u;
    if (x > x_max) return max_code;
    int idx = static_cast<int>((x - x_min) * inv_step);
    if (idx < 0) idx = 0;
    else if (idx >= num_buckets) idx = num_buckets - 1;
    unsigned code = lo[static_cast<size_t>(idx)];
    const unsigned end = hi[static_cast<size_t>(idx)];
    while (code < end && x > thresholds[code]) ++code;
    return code;
  }

  inline unsigned quantize_f64(double x, const double* thresholds) const {
    if (!(x > d_min)) return 0u;
    if (x > d_max) return max_code;
    int idx = static_cast<int>((static_cast<float>(x) - x_min) * inv_step);
    if (idx < 0) idx = 0;
    else if (idx >= num_buckets) idx = num_buckets - 1;
    unsigned code = lo[static_cast<size_t>(idx)];
    const unsigned end = hi[static_cast<size_t>(idx)];
    while (code < end && x > thresholds[code]) ++code;
    return code;
  }
};

// Immutable per-model encoding tables built once in EncoderData (or once per standalone workspace in unit tests).
struct ScaleGridCodebooks {
  std::array<std::vector<double>, widest_fine_code_bits + 1> thresholds_f64;
  std::array<std::vector<float>, widest_fine_code_bits + 1> thresholds_f32;
  std::array<std::array<double, 16>, 5> small_levels_f64{};
  std::array<std::array<float, 16>, 5> small_levels_f32{};
  std::array<QuantizeBucketTable, widest_fine_code_bits + 1> buckets;

  ScaleGridCodebooks() = default;
  ScaleGridCodebooks(const std::vector<std::vector<float>>& levels, const std::vector<TieredQTier>& tiers) {
    std::array<bool, widest_fine_code_bits + 1> used{};
    for (const auto& t : tiers) if (t.bits < used.size()) used[t.bits] = true;
    for (size_t b = 1; b < levels.size() && b <= widest_fine_code_bits; ++b) {
      const auto& book = levels[b];
      if (book.empty()) continue;
      if (b < small_levels_f64.size()) {
        std::copy(book.begin(), book.end(), small_levels_f64[b].begin());
        std::copy(book.begin(), book.end(), small_levels_f32[b].begin());
      }
      thresholds_f64[b].resize(book.size() > 0 ? book.size() - 1 : 0);
      thresholds_f32[b].resize(thresholds_f64[b].size());
      for (size_t i = 0; i + 1 < book.size(); ++i) {
        const double mid = (static_cast<double>(book[i]) + static_cast<double>(book[i + 1])) * 0.5;
        thresholds_f64[b][i] = mid;
        thresholds_f32[b][i] = static_cast<float>(mid);
      }
      if (used[b] && b >= 5) buckets[b].build(thresholds_f64[b], book, static_cast<unsigned>(b));
    }
  }
};

// Per-row FP32 precomputed arrays for fast scale-grid scoring.
struct ScaleGridRowF32 {
  const float* z;
  const float* v_sigma;
  const float* sigma_sq;
  const ScaleGridCodebooks* books;
  const std::vector<size_t>* varying_1bit;  // 1-bit ranks whose sign can flip within [min_scale, max_scale]
};

inline unsigned quantize_code_f32(float value, const float* thresholds, size_t count) {
  unsigned code = 0;
  for (size_t step = (count + 1) / 2; step; step /= 2) {
    const unsigned probe = code + static_cast<unsigned>(step);
    if (value > thresholds[probe - 1]) code = probe;
  }
  return code;
}

// Factors out 1-bit ranks that map to the same code across the entire scale interval [min_scale, max_scale].
inline void factor_invariant_1bit(const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
                                  const ScaleGridCodebooks& books, const float* z, const float* v_sigma,
                                  const float* sigma_sq, float min_scale, float max_scale,
                                  float& const_dot, float& const_norm, std::vector<size_t>& varying_1bit) {
  const_dot = 0.0f;
  const_norm = 0.0f;
  varying_1bit.clear();
  if (levels.size() <= 1 || levels[1].size() < 2 || books.thresholds_f32[1].empty()) return;
  const float t0 = books.thresholds_f32[1][0];
  const float l0 = levels[1][0], l1 = levels[1][1];
  const float l0_sq = l0 * l0, l1_sq = l1 * l1;
  for (const auto& tier : tiers) {
    if (tier.bits != 1) continue;
    for (size_t j = 0; j < tier.dimensions; ++j) {
      const size_t r = tier.start + j;
      const float zr = z[r];
      const bool gt_min = (zr * min_scale) > t0;
      const bool gt_max = (zr * max_scale) > t0;
      if (gt_min == gt_max) {
        const_dot += v_sigma[r] * (gt_min ? l1 : l0);
        const_norm += sigma_sq[r] * (gt_min ? l1_sq : l0_sq);
      } else {
        varying_1bit.push_back(r);
      }
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
inline void scale_grid_f32_scalar(const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
                                  const ScaleGridRowF32& row, float* dots, float* norms,
                                  const float* scales, size_t points) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const auto& books = *row.books;
  for (size_t p = 0; p < points; ++p) {
    const float scale = scales[p];
    float dot = 0.0f, norm = 0.0f;
    if (row.varying_1bit && !row.varying_1bit->empty()) {
      const float t0 = books.thresholds_f32[1][0];
      const float l0 = levels[1][0], l1 = levels[1][1];
      for (size_t r : *row.varying_1bit) {
        const float lv = (row.z[r] * scale) > t0 ? l1 : l0;
        dot += row.v_sigma[r] * lv;
        norm += row.sigma_sq[r] * (lv * lv);
      }
    }
    for (const auto& tier : tiers) {
      if (tier.bits == 1 && row.varying_1bit) continue;
      const auto& th = books.thresholds_f32[tier.bits];
      const auto& lv_book = levels[tier.bits];
      const auto& bucket = books.buckets[tier.bits];
      if (bucket.valid && tier.bits > widest_code_bits) {
        const float lmin = bucket.level_min, lmax = bucket.level_max;
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const float lv = std::clamp(row.z[r] * scale, lmin, lmax);
          dot += row.v_sigma[r] * lv;
          norm += row.sigma_sq[r] * (lv * lv);
        }
      } else if (bucket.valid && !bucket.approx_levels.empty()) {
        const float x_min = bucket.x_min, inv = bucket.approx_inv_step;
        constexpr float max_offset = static_cast<float>(QuantizeBucketTable::approx_size - 2);
        const float* lut = bucket.approx_levels.data();
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const float raw = (row.z[r] * scale - x_min) * inv;
          const float t = raw >= -1.0f ? (raw <= max_offset ? raw : max_offset) : -1.0f;
          const int idx = 1 + static_cast<int>(std::floor(t));
          const float lv = lut[idx];
          dot += row.v_sigma[r] * lv;
          norm += row.sigma_sq[r] * (lv * lv);
        }
      } else {
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const unsigned code = quantize_code_f32(row.z[r] * scale, th.data(), th.size());
          const float lv = lv_book[code];
          dot += row.v_sigma[r] * lv;
          norm += row.sigma_sq[r] * (lv * lv);
        }
      }
    }
    dots[p] = dot;
    norms[p] = norm;
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#ifdef TIEREDQ_ENCODING_X86
__attribute__((target("avx2,fma"))) inline void scale_grid_tier2_avx2(
    const TieredQTier& tier, const ScaleGridRowF32& row, __m256 grid, __m256& dot, __m256& norm) {
  const float* th = row.books->thresholds_f32[2].data();
  const float* lv = row.books->small_levels_f32[2].data();
  const __m256 t0 = _mm256_set1_ps(th[0]), t1 = _mm256_set1_ps(th[1]), t2 = _mm256_set1_ps(th[2]);
  const __m256 l0 = _mm256_set1_ps(lv[0]), l1 = _mm256_set1_ps(lv[1]);
  const __m256 l2 = _mm256_set1_ps(lv[2]), l3 = _mm256_set1_ps(lv[3]);
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
    __m256 level = _mm256_blendv_ps(l0, l1, _mm256_cmp_ps(val, t0, _CMP_GT_OQ));
    level = _mm256_blendv_ps(level, l2, _mm256_cmp_ps(val, t1, _CMP_GT_OQ));
    level = _mm256_blendv_ps(level, l3, _mm256_cmp_ps(val, t2, _CMP_GT_OQ));
    dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
    norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
  }
}

__attribute__((target("avx2,fma"))) inline void scale_grid_tier3_avx2(
    const TieredQTier& tier, const ScaleGridRowF32& row, __m256 grid, __m256& dot, __m256& norm) {
  const float* th = row.books->thresholds_f32[3].data();
  const __m256 levels_vec = _mm256_loadu_ps(row.books->small_levels_f32[3].data());
  const __m256 t0 = _mm256_set1_ps(th[0]), t1 = _mm256_set1_ps(th[1]), t2 = _mm256_set1_ps(th[2]);
  const __m256 t3 = _mm256_set1_ps(th[3]), t4 = _mm256_set1_ps(th[4]), t5 = _mm256_set1_ps(th[5]);
  const __m256 t6 = _mm256_set1_ps(th[6]);
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
    // All seven comparisons are independent; subtracting true masks (-1) yields the exact code in [0, 7].
    __m256i code = _mm256_setzero_si256();
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t0, _CMP_GT_OQ)));
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t1, _CMP_GT_OQ)));
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t2, _CMP_GT_OQ)));
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t3, _CMP_GT_OQ)));
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t4, _CMP_GT_OQ)));
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t5, _CMP_GT_OQ)));
    code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(val, t6, _CMP_GT_OQ)));
    const __m256 level = _mm256_permutevar8x32_ps(levels_vec, code);
    dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
    norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
  }
}

__attribute__((target("avx2,fma"))) inline void scale_grid_tier4_avx2(
    const TieredQTier& tier, const ScaleGridRowF32& row, __m256 grid, __m256& dot, __m256& norm) {
  const float* th = row.books->thresholds_f32[4].data();
  const float* lv = row.books->small_levels_f32[4].data();
  const __m256 l_lo = _mm256_loadu_ps(lv), l_hi = _mm256_loadu_ps(lv + 8);
  const __m256 t7 = _mm256_set1_ps(th[7]);
  const __m256 t3 = _mm256_set1_ps(th[3]), t11 = _mm256_set1_ps(th[11]);
  const __m256 t_l2 = _mm256_setr_ps(th[1], th[5], th[9], th[13], 0.0f, 0.0f, 0.0f, 0.0f);
  const __m256 t_l3 = _mm256_setr_ps(th[0], th[2], th[4], th[6], th[8], th[10], th[12], th[14]);
  const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2);
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
    const __m256 gt0 = _mm256_cmp_ps(val, t7, _CMP_GT_OQ);
    const __m256 gt1 = _mm256_cmp_ps(val, _mm256_blendv_ps(t3, t11, gt0), _CMP_GT_OQ);
    const __m256i idx2 = _mm256_or_si256(_mm256_and_si256(_mm256_castps_si256(gt0), two),
                                         _mm256_and_si256(_mm256_castps_si256(gt1), one));
    const __m256 gt2 = _mm256_cmp_ps(val, _mm256_permutevar8x32_ps(t_l2, idx2), _CMP_GT_OQ);
    const __m256i idx3 = _mm256_sub_epi32(_mm256_slli_epi32(idx2, 1), _mm256_castps_si256(gt2));
    const __m256 gt3 = _mm256_cmp_ps(val, _mm256_permutevar8x32_ps(t_l3, idx3), _CMP_GT_OQ);
    const __m256i code = _mm256_sub_epi32(_mm256_slli_epi32(idx3, 1), _mm256_castps_si256(gt3));
    const __m256 level = _mm256_blendv_ps(_mm256_permutevar8x32_ps(l_lo, code),
                                          _mm256_permutevar8x32_ps(l_hi, code), gt0);
    dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
    norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
__attribute__((target("avx2,fma"))) inline void scale_grid_wide_avx2(
    const TieredQTier& tier, const std::vector<float>& levels, const ScaleGridRowF32& row,
    __m256 grid, __m256& dot, __m256& norm) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const auto& bucket = row.books->buckets[tier.bits];
  if (bucket.valid && tier.bits > widest_code_bits) {
    // Fine tiers (> 8 bits, 512+ levels) always coexist with narrower tiers (total budget <= 8*d), so interior
    // quantization error is captured by the narrower tiers while clipping is captured in 2 SIMD instructions.
    // 7- and 8-bit tiers must stay quantized through approx_levels so all-wide 7-8 bit/dim allocations do not
    // become scale-invariant below clipping and collapse to the smallest grid scale (#80).
    const __m256 v_lmin = _mm256_set1_ps(bucket.level_min);
    const __m256 v_lmax = _mm256_set1_ps(bucket.level_max);
    for (size_t j = 0; j < tier.dimensions; ++j) {
      const size_t r = tier.start + j;
      const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
      const __m256 level = _mm256_min_ps(_mm256_max_ps(val, v_lmin), v_lmax);
      dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
      norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
    }
    return;
  }
  if (bucket.valid && !bucket.approx_levels.empty()) {
    const __m256 v_xmin = _mm256_set1_ps(bucket.x_min);
    const __m256 v_inv = _mm256_set1_ps(bucket.approx_inv_step);
    const __m256 v_lo = _mm256_set1_ps(-1.0f);
    const __m256 v_hi = _mm256_set1_ps(static_cast<float>(QuantizeBucketTable::approx_size - 2));
    const __m256i v_one = _mm256_set1_epi32(1);
    const float* lut = bucket.approx_levels.data();
    for (size_t j = 0; j < tier.dimensions; ++j) {
      const size_t r = tier.start + j;
      const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
      const __m256 raw = _mm256_mul_ps(_mm256_sub_ps(val, v_xmin), v_inv);
      const __m256 t = _mm256_min_ps(_mm256_max_ps(raw, v_lo), v_hi);
      const __m256i idx = _mm256_add_epi32(_mm256_cvttps_epi32(_mm256_floor_ps(t)), v_one);
      const __m256 level = _mm256_i32gather_ps(lut, idx, 4);
      dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
      norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
    }
    return;
  }
  const auto& th = row.books->thresholds_f32[tier.bits];
  const float* th_ptr = th.data();
  const float* lv_ptr = levels.data();
  const size_t th_count = th.size();
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
    alignas(32) float vals[8], lvs[8];
    _mm256_store_ps(vals, val);
    for (int lane = 0; lane < 8; ++lane) lvs[lane] = lv_ptr[quantize_code_f32(vals[lane], th_ptr, th_count)];
    const __m256 level = _mm256_load_ps(lvs);
    dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
    norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

__attribute__((target("avx2,fma"))) inline void scale_grid_f32_avx2(
    const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
    const ScaleGridRowF32& row, float* dots, float* norms, const float* scales, size_t points) {
  constexpr size_t lanes = 8;
  for (size_t p = 0; p < points; p += lanes) {
    const __m256 grid = _mm256_loadu_ps(scales + p);
    __m256 dot = _mm256_setzero_ps(), norm = _mm256_setzero_ps();
    if (row.varying_1bit && !row.varying_1bit->empty()) {
      const __m256 t0 = _mm256_set1_ps(row.books->thresholds_f32[1][0]);
      const __m256 l0 = _mm256_set1_ps(levels[1][0]), l1 = _mm256_set1_ps(levels[1][1]);
      for (size_t r : *row.varying_1bit) {
        const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
        const __m256 level = _mm256_blendv_ps(l0, l1, _mm256_cmp_ps(val, t0, _CMP_GT_OQ));
        dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
        norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
      }
    }
    for (const auto& tier : tiers) {
      if (tier.bits == 1) {
        if (row.varying_1bit) continue;
        const __m256 t0 = _mm256_set1_ps(row.books->thresholds_f32[1][0]);
        const __m256 l0 = _mm256_set1_ps(levels[1][0]), l1 = _mm256_set1_ps(levels[1][1]);
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const __m256 val = _mm256_mul_ps(_mm256_set1_ps(row.z[r]), grid);
          const __m256 level = _mm256_blendv_ps(l0, l1, _mm256_cmp_ps(val, t0, _CMP_GT_OQ));
          dot = _mm256_fmadd_ps(level, _mm256_set1_ps(row.v_sigma[r]), dot);
          norm = _mm256_fmadd_ps(_mm256_mul_ps(level, level), _mm256_set1_ps(row.sigma_sq[r]), norm);
        }
        continue;
      }
      if (tier.bits == 2) { scale_grid_tier2_avx2(tier, row, grid, dot, norm); continue; }
      if (tier.bits == 3) { scale_grid_tier3_avx2(tier, row, grid, dot, norm); continue; }
      if (tier.bits == 4) { scale_grid_tier4_avx2(tier, row, grid, dot, norm); continue; }
      scale_grid_wide_avx2(tier, levels[tier.bits], row, grid, dot, norm);
    }
    _mm256_storeu_ps(dots + p, dot);
    _mm256_storeu_ps(norms + p, norm);
  }
}

__attribute__((target("avx512f"))) inline void scale_grid_tier2_avx512(
    const TieredQTier& tier, const ScaleGridRowF32& row, __m512 grid, __m512& dot, __m512& norm) {
  const float* th = row.books->thresholds_f32[2].data();
  const float* lv = row.books->small_levels_f32[2].data();
  const __m512 t0 = _mm512_set1_ps(th[0]), t1 = _mm512_set1_ps(th[1]), t2 = _mm512_set1_ps(th[2]);
  const __m512 l0 = _mm512_set1_ps(lv[0]), l1 = _mm512_set1_ps(lv[1]);
  const __m512 l2 = _mm512_set1_ps(lv[2]), l3 = _mm512_set1_ps(lv[3]);
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
    __m512 level = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(val, t0, _CMP_GT_OQ), l0, l1);
    level = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(val, t1, _CMP_GT_OQ), level, l2);
    level = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(val, t2, _CMP_GT_OQ), level, l3);
    dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
    norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
  }
}

__attribute__((target("avx512f"))) inline void scale_grid_tier3_avx512(
    const TieredQTier& tier, const ScaleGridRowF32& row, __m512 grid, __m512& dot, __m512& norm) {
  const float* th = row.books->thresholds_f32[3].data();
  const __m512 levels_vec = _mm512_loadu_ps(row.books->small_levels_f32[3].data());
  const __m512 t0 = _mm512_set1_ps(th[0]), t1 = _mm512_set1_ps(th[1]), t2 = _mm512_set1_ps(th[2]);
  const __m512 t3 = _mm512_set1_ps(th[3]), t4 = _mm512_set1_ps(th[4]), t5 = _mm512_set1_ps(th[5]);
  const __m512 t6 = _mm512_set1_ps(th[6]);
  const __m512i one = _mm512_set1_epi32(1);
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
    __m512i code = _mm512_maskz_set1_epi32(_mm512_cmp_ps_mask(val, t0, _CMP_GT_OQ), 1);
    code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(val, t1, _CMP_GT_OQ), code, one);
    code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(val, t2, _CMP_GT_OQ), code, one);
    code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(val, t3, _CMP_GT_OQ), code, one);
    code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(val, t4, _CMP_GT_OQ), code, one);
    code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(val, t5, _CMP_GT_OQ), code, one);
    code = _mm512_mask_add_epi32(code, _mm512_cmp_ps_mask(val, t6, _CMP_GT_OQ), code, one);
    const __m512 level = _mm512_permutexvar_ps(code, levels_vec);
    dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
    norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
  }
}

__attribute__((target("avx512f"))) inline void scale_grid_tier4_avx512(
    const TieredQTier& tier, const ScaleGridRowF32& row, __m512 grid, __m512& dot, __m512& norm) {
  const float* th = row.books->thresholds_f32[4].data();
  const __m512 levels_vec = _mm512_loadu_ps(row.books->small_levels_f32[4].data());
  const __m512 t7 = _mm512_set1_ps(th[7]);
  const __m512 t3 = _mm512_set1_ps(th[3]), t11 = _mm512_set1_ps(th[11]);
  const __m512 t_l2 = _mm512_setr_ps(th[1], th[5], th[9], th[13], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512 t_l3 = _mm512_setr_ps(th[0], th[2], th[4], th[6], th[8], th[10], th[12], th[14], 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i one = _mm512_set1_epi32(1);
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
    const __mmask16 gt0 = _mm512_cmp_ps_mask(val, t7, _CMP_GT_OQ);
    const __mmask16 gt1 = _mm512_cmp_ps_mask(val, _mm512_mask_blend_ps(gt0, t3, t11), _CMP_GT_OQ);
    __m512i idx = _mm512_maskz_set1_epi32(gt0, 2);
    idx = _mm512_mask_add_epi32(idx, gt1, idx, one);
    const __mmask16 gt2 = _mm512_cmp_ps_mask(val, _mm512_permutexvar_ps(idx, t_l2), _CMP_GT_OQ);
    idx = _mm512_slli_epi32(idx, 1);
    idx = _mm512_mask_add_epi32(idx, gt2, idx, one);
    const __mmask16 gt3 = _mm512_cmp_ps_mask(val, _mm512_permutexvar_ps(idx, t_l3), _CMP_GT_OQ);
    idx = _mm512_slli_epi32(idx, 1);
    idx = _mm512_mask_add_epi32(idx, gt3, idx, one);
    const __m512 level = _mm512_permutexvar_ps(idx, levels_vec);
    dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
    norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
__attribute__((target("avx512f"))) inline void scale_grid_wide_avx512_f32(
    const TieredQTier& tier, const std::vector<float>& levels, const ScaleGridRowF32& row,
    __m512 grid, __m512& dot, __m512& norm) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const auto& bucket = row.books->buckets[tier.bits];
  if (bucket.valid && tier.bits > widest_code_bits) {
    const __m512 v_lmin = _mm512_set1_ps(bucket.level_min);
    const __m512 v_lmax = _mm512_set1_ps(bucket.level_max);
    for (size_t j = 0; j < tier.dimensions; ++j) {
      const size_t r = tier.start + j;
      const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
      const __m512 level = _mm512_min_ps(_mm512_max_ps(val, v_lmin), v_lmax);
      dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
      norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
    }
    return;
  }
  if (bucket.valid && !bucket.approx_levels.empty()) {
    const __m512 v_xmin = _mm512_set1_ps(bucket.x_min);
    const __m512 v_inv = _mm512_set1_ps(bucket.approx_inv_step);
    const __m512 v_lo = _mm512_set1_ps(-1.0f);
    const __m512 v_hi = _mm512_set1_ps(static_cast<float>(QuantizeBucketTable::approx_size - 2));
    const __m512i v_one = _mm512_set1_epi32(1);
    const float* lut = bucket.approx_levels.data();
    for (size_t j = 0; j < tier.dimensions; ++j) {
      const size_t r = tier.start + j;
      const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
      const __m512 raw = _mm512_mul_ps(_mm512_sub_ps(val, v_xmin), v_inv);
      const __m512 t = _mm512_min_ps(_mm512_max_ps(raw, v_lo), v_hi);
      const __m512i idx = _mm512_add_epi32(
          _mm512_cvttps_epi32(_mm512_roundscale_ps(t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)), v_one);
      const __m512 level = _mm512_i32gather_ps(idx, lut, 4);
      dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
      norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
    }
    return;
  }
  const auto& th = row.books->thresholds_f32[tier.bits];
  const float* th_ptr = th.data();
  const float* lv_ptr = levels.data();
  const size_t th_count = th.size();
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
    alignas(64) float vals[16], lvs[16];
    _mm512_store_ps(vals, val);
    for (int lane = 0; lane < 16; ++lane) lvs[lane] = lv_ptr[quantize_code_f32(vals[lane], th_ptr, th_count)];
    const __m512 level = _mm512_load_ps(lvs);
    dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
    norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

__attribute__((target("avx512f"))) inline void scale_grid_f32_avx512(
    const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
    const ScaleGridRowF32& row, float* dots, float* norms, const float* scales, size_t points) {
  constexpr size_t lanes = 16;
  for (size_t p = 0; p < points; p += lanes) {
    const __m512 grid = _mm512_loadu_ps(scales + p);
    __m512 dot = _mm512_setzero_ps(), norm = _mm512_setzero_ps();
    if (row.varying_1bit && !row.varying_1bit->empty()) {
      const __m512 t0 = _mm512_set1_ps(row.books->thresholds_f32[1][0]);
      const __m512 l0 = _mm512_set1_ps(levels[1][0]), l1 = _mm512_set1_ps(levels[1][1]);
      for (size_t r : *row.varying_1bit) {
        const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
        const __m512 level = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(val, t0, _CMP_GT_OQ), l0, l1);
        dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
        norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
      }
    }
    for (const auto& tier : tiers) {
      if (tier.bits == 1) {
        if (row.varying_1bit) continue;
        const __m512 t0 = _mm512_set1_ps(row.books->thresholds_f32[1][0]);
        const __m512 l0 = _mm512_set1_ps(levels[1][0]), l1 = _mm512_set1_ps(levels[1][1]);
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const __m512 val = _mm512_mul_ps(_mm512_set1_ps(row.z[r]), grid);
          const __m512 level = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(val, t0, _CMP_GT_OQ), l0, l1);
          dot = _mm512_fmadd_ps(level, _mm512_set1_ps(row.v_sigma[r]), dot);
          norm = _mm512_fmadd_ps(_mm512_mul_ps(level, level), _mm512_set1_ps(row.sigma_sq[r]), norm);
        }
        continue;
      }
      if (tier.bits == 2) { scale_grid_tier2_avx512(tier, row, grid, dot, norm); continue; }
      if (tier.bits == 3) { scale_grid_tier3_avx512(tier, row, grid, dot, norm); continue; }
      if (tier.bits == 4) { scale_grid_tier4_avx512(tier, row, grid, dot, norm); continue; }
      scale_grid_wide_avx512_f32(tier, levels[tier.bits], row, grid, dot, norm);
    }
    _mm512_storeu_ps(dots + p, dot);
    _mm512_storeu_ps(norms + p, norm);
  }
}
#endif

#if defined(__aarch64__)
#include "tieredq_encode_grid_neon.h"
#endif

// Scores scales[0, points) in FP32; buffers must hold points rounded up to scale_grid_f32_lanes.
inline void scale_grid_terms_f32(const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
                                 const ScaleGridRowF32& row, float* dots, float* norms,
                                 TieredQKernel kernel, const float* scales, size_t points) {
  switch (encoding_kernel(kernel)) {
#if defined(__aarch64__)
    case TieredQKernel::neon: return scale_grid_f32_neon(tiers, levels, row, dots, norms, scales, points);
#endif
#ifdef TIEREDQ_ENCODING_X86
    case TieredQKernel::avx512: return scale_grid_f32_avx512(tiers, levels, row, dots, norms, scales, points);
    case TieredQKernel::avx2:
      if (__builtin_cpu_supports("fma")) return scale_grid_f32_avx2(tiers, levels, row, dots, norms, scales, points);
      return scale_grid_f32_scalar(tiers, levels, row, dots, norms, scales, points);
#endif
    default: return scale_grid_f32_scalar(tiers, levels, row, dots, norms, scales, points);
  }
}

// Exact FP64 final quantization at the chosen scale using O(1) bucket lookup for wide tiers.
// When shift is provided, also accumulates decoded_chosen = sum_r chosen[r] * shift[r] in the same pass.
inline double quantize_final_exact(const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
                                   const std::vector<float>& sigma, const ScaleGridCodebooks& books,
                                   const double* v, const double* z, double scale,
                                   uint32_t* chosen_codes, double* chosen,
                                   const double* shift = nullptr, double* decoded_chosen_out = nullptr) {
  double dot = 0.0, decoded = 0.0;
  for (const auto& tier : tiers) {
    const auto& th = books.thresholds_f64[tier.bits];
    const auto& lv = levels[tier.bits];
    const auto& bucket = books.buckets[tier.bits];
    if (tier.bits == 1) {
      const double t0 = th[0], l0 = lv[0], l1 = lv[1];
      for (size_t j = 0; j < tier.dimensions; ++j) {
        const size_t r = tier.start + j;
        const unsigned code = (z[r] * scale) > t0 ? 1u : 0u;
        chosen_codes[r] = code;
        const double rec = (code ? l1 : l0) * sigma[r];
        if (chosen) chosen[r] = rec;
        dot += v[r] * rec;
        if (shift) decoded += rec * shift[r];
      }
      continue;
    }
    if (tier.bits == 2) {
      const double t0 = th[0], t1 = th[1], t2 = th[2];
      for (size_t j = 0; j < tier.dimensions; ++j) {
        const size_t r = tier.start + j;
        const double val = z[r] * scale;
        const unsigned code = static_cast<unsigned>(val > t0) + static_cast<unsigned>(val > t1) +
                              static_cast<unsigned>(val > t2);
        chosen_codes[r] = code;
        const double rec = static_cast<double>(lv[code]) * sigma[r];
        if (chosen) chosen[r] = rec;
        dot += v[r] * rec;
        if (shift) decoded += rec * shift[r];
      }
      continue;
    }
    if (tier.bits == 3) {
      const double* tp = th.data();
      for (size_t j = 0; j < tier.dimensions; ++j) {
        const size_t r = tier.start + j;
        const double val = z[r] * scale;
        unsigned code = val > tp[3] ? 4u : 0u;
        if (val > tp[code + 1]) code += 2u;
        if (val > tp[code]) code += 1u;
        chosen_codes[r] = code;
        const double rec = static_cast<double>(lv[code]) * sigma[r];
        if (chosen) chosen[r] = rec;
        dot += v[r] * rec;
        if (shift) decoded += rec * shift[r];
      }
      continue;
    }
    if (tier.bits == 4) {
      const double* tp = th.data();
      for (size_t j = 0; j < tier.dimensions; ++j) {
        const size_t r = tier.start + j;
        const double val = z[r] * scale;
        unsigned code = val > tp[7] ? 8u : 0u;
        if (val > tp[code + 3]) code += 4u;
        if (val > tp[code + 1]) code += 2u;
        if (val > tp[code]) code += 1u;
        chosen_codes[r] = code;
        const double rec = static_cast<double>(lv[code]) * sigma[r];
        if (chosen) chosen[r] = rec;
        dot += v[r] * rec;
        if (shift) decoded += rec * shift[r];
      }
      continue;
    }
    if (bucket.valid) {
      for (size_t j = 0; j < tier.dimensions; ++j) {
        const size_t r = tier.start + j;
        const unsigned code = bucket.quantize_f64(z[r] * scale, th.data());
        chosen_codes[r] = code;
        const double rec = static_cast<double>(lv[code]) * sigma[r];
        if (chosen) chosen[r] = rec;
        dot += v[r] * rec;
        if (shift) decoded += rec * shift[r];
      }
      continue;
    }
    for (size_t j = 0; j < tier.dimensions; ++j) {
      const size_t r = tier.start + j;
      const unsigned code = quantize_code(z[r] * scale, th);
      chosen_codes[r] = code;
      const double rec = static_cast<double>(lv[code]) * sigma[r];
      if (chosen) chosen[r] = rec;
      dot += v[r] * rec;
      if (shift) decoded += rec * shift[r];
    }
  }
  if (decoded_chosen_out) *decoded_chosen_out = decoded;
  return dot;
}

}  // namespace tq::tieredq_detail
