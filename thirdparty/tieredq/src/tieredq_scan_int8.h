// Shared fast-cache geometry, metadata and builders for nibble lookup.
#pragma once
#include "tieredq_block_array.h"
#include "tieredq_layout.h"
#include "tieredq_lookup_layout.h"
#include "tieredq/tieredq.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include "tieredq_parallel.h"
#include <stdexcept>
#include <vector>

namespace tq::tieredq_detail {
struct FastScanLookupCache;
struct FastScanCache {
  size_t count = 0, dimensions = 0, blocks = 0;
  std::shared_ptr<FastScanLookupCache> lookup; // query-specific byte tables for narrow tiers
  // Per-document scale and correction as binary16 bits (legacy / ListBlocks) or compact per-centroid
  // 8+8 metadata: y = f_lo[cid] + f_step[cid] * factor_q, factor = y * y; correction = c_lo[cid] + c_step[cid] * correction_q.
  bool compact_meta = false;
  BlockArray<uint16_t> factor, correction;
  BlockArray<uint8_t> factor_q, correction_q;
  std::vector<float> f_lo, f_step, c_lo, c_step;
  std::vector<uint8_t> cal_seen;
  float factor_at(size_t doc, int fixed_cid = -1) const {
    if (!compact_meta) return half_decode(factor[doc]);
    const size_t cid = fixed_cid >= 0 ? size_t(fixed_cid) : size_t(centroid[doc]);
    const float y = f_lo[cid] + f_step[cid] * float(factor_q[doc]);
    return y * y;
  }
  float correction_at(size_t doc, int fixed_cid = -1) const {
    if (!compact_meta) return half_decode(correction[doc]);
    const size_t cid = fixed_cid >= 0 ? size_t(fixed_cid) : size_t(centroid[doc]);
    return c_lo[cid] + c_step[cid] * float(correction_q[doc]);
  }
  BlockArray<uint8_t> centroid;
};

inline uint32_t read_code(const uint8_t* doc, uint32_t offset, uint32_t bits) {
  uint32_t value = uint32_t(doc[offset/8]) >> (offset%8);
  if (offset%8 + bits > 8) value |= uint32_t(doc[offset/8+1]) << (8 - offset%8);
  return value & ((1u<<bits)-1);
}

// 16-byte-aligned per-centroid compact metadata folded with a query's centroid_scores and correction_weights.
// Built once per query/list scan in L1 (<= 4 KiB for K <= 256) without mutating query.centroid_scores.
struct alignas(16) CompactCentroidMeta {
  float cen;    // centroid_scores[c] + correction_weights[c] * c_lo[c]
  float cw;     // correction_weights[c] * c_step[c]
  float f_lo;   // cache.f_lo[c]
  float f_step; // cache.f_step[c]
};

constexpr size_t compact_meta_max_centroids = 256;
constexpr float compact_meta_levels = 255.0f;

inline void build_compact_centroid_meta(const FastScanCache& cache, const std::vector<float>& centers,
    const std::vector<float>& corrections, CompactCentroidMeta* out) {
  const size_t k = cache.f_lo.size();
  for (size_t c = 0; c < k; ++c) {
    out[c] = {centers[c] + corrections[c] * cache.c_lo[c],
              corrections[c] * cache.c_step[c],
              cache.f_lo[c],
              cache.f_step[c]};
  }
}

inline CompactCentroidMeta single_compact_centroid_meta(const FastScanCache& cache, const std::vector<float>& centers,
    const std::vector<float>& corrections, size_t cid) {
  return {centers[cid] + corrections[cid] * cache.c_lo[cid],
          corrections[cid] * cache.c_step[cid],
          cache.f_lo[cid],
          cache.f_step[cid]};
}

inline uint8_t quantize_u8_affine(float value, float lo, float inv_step) {
  if (!(inv_step > 0.0f)) return 0;
  const long q = std::lround((value - lo) * inv_step);
  return uint8_t(std::clamp<long>(q, 0L, long(compact_meta_levels)));
}

// Updates per-centroid [lo, step] calibration for incoming rows [base_doc, base_doc + count), re-quantizing
// any previously stored rows whose centroid bounds expanded, and quantizes the new batch into factor_q/correction_q.
// Rows go to documents base_doc.. or, given places, to those among the base_doc existing ones.
inline void calibrate_compact_metadata(FastScanCache& cache, size_t base_doc, size_t count,
    size_t stride, size_t code_bytes, size_t num_centroids, const uint8_t* rows, const uint32_t* places = nullptr) {
  if (cache.f_lo.size() != num_centroids) {
    cache.f_lo.assign(num_centroids, 0.0f);
    cache.f_step.assign(num_centroids, 0.0f);
    cache.c_lo.assign(num_centroids, 0.0f);
    cache.c_step.assign(num_centroids, 0.0f);
    cache.cal_seen.assign(num_centroids, 0);
  }
  if (!count) return;
  const Layout layout{code_bytes};
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<float> b_fmin(num_centroids, inf), b_fmax(num_centroids, -inf);
  std::vector<float> b_cmin(num_centroids, inf), b_cmax(num_centroids, -inf);
  std::vector<uint8_t> b_seen(num_centroids, 0);
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* row = rows + i * stride;
    const uint8_t cid = row[code_bytes];
    if (cid >= num_centroids)
      throw std::runtime_error("TieredQ: invalid centroid id while building fast scan");
    const float f = layout.factor(row);
    const float c = layout.correction(row);
    if (!std::isfinite(f) || !std::isfinite(c))
      throw std::runtime_error("TieredQ: nonfinite fp16 metadata");
    const float sf = std::sqrt(std::max(0.0f, f));
    b_seen[cid] = 1;
    if (sf < b_fmin[cid]) b_fmin[cid] = sf;
    if (sf > b_fmax[cid]) b_fmax[cid] = sf;
    if (c < b_cmin[cid]) b_cmin[cid] = c;
    if (c > b_cmax[cid]) b_cmax[cid] = c;
  }
  std::vector<float> old_flo(num_centroids), old_fstep(num_centroids);
  std::vector<float> old_clo(num_centroids), old_cstep(num_centroids);
  std::vector<uint8_t> need_f(num_centroids, 0), need_c(num_centroids, 0);
  bool any_requant = false;
  for (size_t c = 0; c < num_centroids; ++c) {
    if (!b_seen[c]) continue;
    if (!cache.cal_seen[c]) {
      cache.f_lo[c] = b_fmin[c];
      cache.f_step[c] = b_fmax[c] > b_fmin[c] ? (b_fmax[c] - b_fmin[c]) / compact_meta_levels : 0.0f;
      cache.c_lo[c] = b_cmin[c];
      cache.c_step[c] = b_cmax[c] > b_cmin[c] ? (b_cmax[c] - b_cmin[c]) / compact_meta_levels : 0.0f;
      cache.cal_seen[c] = 1;
      continue;
    }
    const float old_fhi = cache.f_lo[c] + compact_meta_levels * cache.f_step[c];
    if (b_fmin[c] < cache.f_lo[c] || b_fmax[c] > old_fhi) {
      old_flo[c] = cache.f_lo[c]; old_fstep[c] = cache.f_step[c]; need_f[c] = 1; any_requant = true;
      const float lo = std::min(cache.f_lo[c], b_fmin[c]), hi = std::max(old_fhi, b_fmax[c]);
      cache.f_lo[c] = lo;
      cache.f_step[c] = hi > lo ? (hi - lo) / compact_meta_levels : 0.0f;
    }
    const float old_chi = cache.c_lo[c] + compact_meta_levels * cache.c_step[c];
    if (b_cmin[c] < cache.c_lo[c] || b_cmax[c] > old_chi) {
      old_clo[c] = cache.c_lo[c]; old_cstep[c] = cache.c_step[c]; need_c[c] = 1; any_requant = true;
      const float lo = std::min(cache.c_lo[c], b_cmin[c]), hi = std::max(old_chi, b_cmax[c]);
      cache.c_lo[c] = lo;
      cache.c_step[c] = hi > lo ? (hi - lo) / compact_meta_levels : 0.0f;
    }
  }
  std::vector<float> inv_fstep(num_centroids, 0.0f), inv_cstep(num_centroids, 0.0f);
  for (size_t c = 0; c < num_centroids; ++c) {
    if (cache.f_step[c] > 0.0f) inv_fstep[c] = 1.0f / cache.f_step[c];
    if (cache.c_step[c] > 0.0f) inv_cstep[c] = 1.0f / cache.c_step[c];
  }
  if (any_requant && base_doc > 0) {
    if (cache.centroid.empty())
      throw std::runtime_error("TieredQ: cannot append to implicit-centroid compact storage");
    tieredq_detail::parallel_for(base_doc, [&](size_t doc) {
      const uint8_t c = cache.centroid[doc];
      if (need_f[c]) {
        const float sf = old_flo[c] + old_fstep[c] * float(cache.factor_q[doc]);
        cache.factor_q[doc] = quantize_u8_affine(sf, cache.f_lo[c], inv_fstep[c]);
      }
      if (need_c[c]) {
        const float co = old_clo[c] + old_cstep[c] * float(cache.correction_q[doc]);
        cache.correction_q[doc] = quantize_u8_affine(co, cache.c_lo[c], inv_cstep[c]);
      }
    }, base_doc >= 4096 ? 0 : 1);
  }
  tieredq_detail::parallel_for(count, [&](size_t i) {
    const uint8_t* row = rows + i * stride;
    const size_t doc = places ? places[i] : base_doc + i;
    const uint8_t c = row[code_bytes];
    cache.centroid[doc] = c;
    const float sf = std::sqrt(std::max(0.0f, layout.factor(row)));
    const float co = layout.correction(row);
    cache.factor_q[doc] = quantize_u8_affine(sf, cache.f_lo[c], inv_fstep[c]);
    cache.correction_q[doc] = quantize_u8_affine(co, cache.c_lo[c], inv_cstep[c]);
  }, count >= 1024 ? 0 : 1);
}

inline void build_fast_scan_metadata(FastScanCache& cache, size_t padded,
    size_t stride, size_t code_bytes, size_t num_centroids, const uint8_t* rows, bool compact_meta = false) {
  cache.compact_meta = compact_meta;
  cache.centroid.assign(padded, 0);
  if (compact_meta) {
    cache.factor_q.assign(padded, 0);
    cache.correction_q.assign(padded, 0);
    calibrate_compact_metadata(cache, 0, cache.count, stride, code_bytes, num_centroids, rows);
    return;
  }
  cache.factor.assign(padded,0); cache.correction.assign(padded,0);
  const Layout layout{code_bytes};
  for (size_t doc=0;doc<cache.count;++doc) {
    const uint8_t* row=rows+doc*stride;
    if (row[code_bytes]>=num_centroids)
      throw std::runtime_error("TieredQ: invalid centroid id while building fast scan");
    cache.centroid[doc]=row[code_bytes];
    cache.factor[doc]=layout.half(row,layout.factor_offset()); cache.correction[doc]=layout.half(row,layout.correction_offset());
  }
}

} // namespace tq::tieredq_detail
