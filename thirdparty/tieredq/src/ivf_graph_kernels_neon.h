// AArch64 SIMD kernels for IVFGraphIndex's bit planes, navigation codes and final distances.
#pragma once

inline int32_t dot_bytes_neon(uint8x16_t codes, int8x16_t weights) {
  const int8x16_t values = vreinterpretq_s8_u8(codes);
  return vaddlvq_s16(vmull_s8(vget_low_s8(values), vget_low_s8(weights))) +
         vaddlvq_s16(vmull_s8(vget_high_s8(values), vget_high_s8(weights)));
}

inline int32_t plane_dot_neon(const int8_t* weights, const uint8_t* row) {
  int32_t sum = 0;
  const uint8x16_t mask = vdupq_n_u8(3);
  for (size_t j = 0; j < plane_bytes; j += 16) {
    const uint8x16_t codes = vld1q_u8(row + j);
    sum += dot_bytes_neon(vandq_u8(codes, mask), vld1q_s8(weights + j));
    sum += dot_bytes_neon(vandq_u8(vshrq_n_u8(codes, 2), mask), vld1q_s8(weights + plane_bytes + j));
    sum += dot_bytes_neon(vandq_u8(vshrq_n_u8(codes, 4), mask), vld1q_s8(weights + 2 * plane_bytes + j));
    sum += dot_bytes_neon(vshrq_n_u8(codes, 6), vld1q_s8(weights + 3 * plane_bytes + j));
  }
  return sum;
}

inline int32_t nibble_dot_neon(const int8_t* weights, size_t blocks, const uint8_t* codes) {
  int32_t sum = 0;
  const uint8x16_t mask = vdupq_n_u8(15);
  for (size_t b = 0; b < blocks; ++b) {
    for (size_t j = 0; j < block_dims / 2; j += 16) {
      const uint8x16_t packed = vld1q_u8(codes + b * block_dims / 2 + j);
      sum += dot_bytes_neon(vandq_u8(packed, mask), vld1q_s8(weights + b * block_dims + j));
      sum += dot_bytes_neon(vshrq_n_u8(packed, 4), vld1q_s8(weights + b * block_dims + block_dims / 2 + j));
    }
  }
  return sum;
}

inline void plane_rows_neon(const int8_t* w, const uint8_t* base, size_t stride, const uint32_t* index,
                            size_t count, int32_t* out) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_row(base, stride, index, i + rows_ahead, count, plane_bytes);
    out[i] = plane_dot_neon(w, row_at(base, stride, index, i));
  }
}

inline void suffix_rows_neon(const int8_t* w, size_t blocks, const uint8_t* base, size_t stride,
                             const uint32_t* index, size_t count, int32_t* out) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_row(base, stride, index, i + rows_ahead, count, stride);
    const uint8_t* row = row_at(base, stride, index, i);
    out[i] = plane_dot_neon(w, row) + nibble_dot_neon(w + plane_dims, blocks, row + plane_bytes);
  }
}

inline void plane_scores_neon(const int8_t* w, const uint8_t* rows, size_t count, const float* terms, float add,
                              float scale, float resid_weight, int32_t* dots, float* scores) {
  plane_rows_neon(w, rows, plane_bytes, nullptr, count, dots);
  for (size_t i = 0; i < count; ++i)
    scores[i] = terms[2 * i] + add + scale * float(dots[i]) - resid_weight * terms[2 * i + 1];
}

inline void plane_scores_u16_neon(const int8_t* w, const uint8_t* rows, size_t count, const uint16_t* terms,
                                  float t0_step, float add, float scale, float resid_step,
                                  int32_t* dots, float* scores) {
  plane_rows_neon(w, rows, plane_bytes, nullptr, count, dots);
  for (size_t i = 0; i < count; ++i)
    scores[i] = float(terms[2 * i]) * t0_step + add + scale * float(dots[i]) - resid_step * float(terms[2 * i + 1]);
}

inline void nav_scores_batch_neon(const int8_t* w, size_t blocks, const uint8_t* base, size_t stride,
                                  const uint16_t* terms, const uint32_t* index, size_t count, float t0_step,
                                  float offset, float scale, float resid_step, float* out) {
  for (size_t i = 0; i < count; ++i) {
    const size_t rec = index ? size_t(index[i]) : i;
    const int32_t dot = nibble_dot_neon(w, blocks, base + rec * stride);
    out[i] = float(terms[2 * rec]) * t0_step + offset + scale * float(dot) - resid_step * float(terms[2 * rec + 1]);
  }
}

inline int32_t dot_u8_i16_neon(const int16_t* weights, const uint8_t* codes, size_t dims) {
  int32x4_t acc = vdupq_n_s32(0);
  size_t i = 0;
  for (; i + 8 <= dims; i += 8) {
    const int16x8_t c = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(codes + i)));
    const int16x8_t w = vld1q_s16(weights + i);
    acc = vmlal_s16(acc, vget_low_s16(c), vget_low_s16(w));
    acc = vmlal_s16(acc, vget_high_s16(c), vget_high_s16(w));
  }
  int32_t sum = vaddvq_s32(acc);
  for (; i < dims; ++i) sum += int32_t(weights[i]) * int32_t(codes[i]);
  return sum;
}

inline void sq8_scores_batch_neon(const int16_t* w, const uint8_t* base, size_t dims, const float* norm2,
                                  const uint32_t* index, size_t count, float query_norm2, float neg2_scale,
                                  float* out) {
  for (size_t i = 0; i < count; ++i) {
    const size_t rec = index ? size_t(index[i]) : i;
    out[i] = query_norm2 + norm2[rec] + neg2_scale * float(dot_u8_i16_neon(w, base + rec * dims, dims));
  }
}

inline void gemv_abt_neon(const float* a, size_t inner, const float* b, size_t outputs, float* out) {
  for (size_t o = 0; o < outputs; ++o) {
    const float* row = b + o * inner;
    float32x4_t acc = vdupq_n_f32(0);
    size_t k = 0;
    for (; k + 4 <= inner; k += 4) acc = vfmaq_f32(acc, vld1q_f32(a + k), vld1q_f32(row + k));
    float sum = vaddvq_f32(acc);
    for (; k < inner; ++k) sum += a[k] * row[k];
    out[o] = sum;
  }
}

inline float l2_f32_neon(const float* query, const float* row, size_t dims) {
  float32x4_t acc = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= dims; i += 4) {
    const float32x4_t d = vsubq_f32(vld1q_f32(query + i), vld1q_f32(row + i));
    acc = vfmaq_f32(acc, d, d);
  }
  float sum = vaddvq_f32(acc);
  for (; i < dims; ++i) { const float d = query[i] - row[i]; sum += d * d; }
  return sum;
}

inline float l2_fp16_neon(const float* query, const uint16_t* row, size_t dims) {
  float32x4_t acc = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= dims; i += 4) {
    const float16x4_t h = vreinterpret_f16_u16(vld1_u16(row + i));
    const float32x4_t d = vsubq_f32(vld1q_f32(query + i), vcvt_f32_f16(h));
    acc = vfmaq_f32(acc, d, d);
  }
  float sum = vaddvq_f32(acc);
  for (; i < dims; ++i) { const float d = query[i] - tieredq_detail::half_decode(row[i]); sum += d * d; }
  return sum;
}

inline float32x4_t u8_to_f32_neon(const uint8_t* codes) {
  uint32_t bytes;
  std::memcpy(&bytes, codes, sizeof(bytes));
  const uint8x8_t packed = vreinterpret_u8_u32(vdup_n_u32(bytes));
  return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(packed))));
}

inline float l2_sq8_neon(const float* centered, const float* step, const uint8_t* codes, size_t dims) {
  float32x4_t acc = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= dims; i += 4) {
    const float32x4_t d = vsubq_f32(vmulq_f32(vld1q_f32(step + i), u8_to_f32_neon(codes + i)),
                                    vld1q_f32(centered + i));
    acc = vfmaq_f32(acc, d, d);
  }
  float sum = vaddvq_f32(acc);
  for (; i < dims; ++i) { const float d = step[i] * float(codes[i]) - centered[i]; sum += d * d; }
  return sum;
}

inline float l2_sq8_pair_neon(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
  float32x4_t acc = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= dims; i += 4) {
    const float32x4_t d = vmulq_f32(vld1q_f32(step + i), vsubq_f32(u8_to_f32_neon(a + i), u8_to_f32_neon(b + i)));
    acc = vfmaq_f32(acc, d, d);
  }
  float sum = vaddvq_f32(acc);
  for (; i < dims; ++i) { const float d = step[i] * (float(a[i]) - float(b[i])); sum += d * d; }
  return sum;
}

inline float l2_nibble_pair_neon(const float* step, size_t blocks, const uint8_t* a, const uint8_t* b) {
  float32x4_t acc = vdupq_n_f32(0);
  const uint8x8_t mask = vdup_n_u8(15);
  for (size_t blk = 0; blk < blocks; ++blk) {
    for (size_t j = 0; j < block_dims / 2; j += 8) {
      const uint8x8_t av = vld1_u8(a + blk * block_dims / 2 + j);
      const uint8x8_t bv = vld1_u8(b + blk * block_dims / 2 + j);
      const int16x8_t low = vreinterpretq_s16_u16(vsubl_u8(vand_u8(av, mask), vand_u8(bv, mask)));
      const int16x8_t high = vreinterpretq_s16_u16(vsubl_u8(vshr_n_u8(av, 4), vshr_n_u8(bv, 4)));
      const float* s = step + blk * block_dims + j;
      const float32x4_t lo0 = vmulq_f32(vld1q_f32(s), vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))));
      const float32x4_t lo1 = vmulq_f32(vld1q_f32(s + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(low))));
      const float32x4_t hi0 = vmulq_f32(vld1q_f32(s + block_dims / 2), vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))));
      const float32x4_t hi1 = vmulq_f32(vld1q_f32(s + block_dims / 2 + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(high))));
      acc = vfmaq_f32(acc, lo0, lo0);
      acc = vfmaq_f32(acc, lo1, lo1);
      acc = vfmaq_f32(acc, hi0, hi0);
      acc = vfmaq_f32(acc, hi1, hi1);
    }
  }
  return vaddvq_f32(acc);
}

inline float tq_score_neon(const TqPlan& plan, const uint8_t* doc, const TieredQQuery& query) {
  float32x4_t acc = vdupq_n_f32(0);
  float tail = 0;
  for (const auto& tier : plan.tiers) {
    const float* book = plan.levels.data() + tier.table_offset;
    const float* weights = query.weights.data() + tier.rank_start;
    const uint32_t mask = (1u << tier.bits) - 1;
    uint32_t bit = tier.bit_offset;
    uint32_t j = 0;
    for (; j + 4 <= tier.dimensions; j += 4) {
      float levels[4];
      for (size_t lane = 0; lane < 4; ++lane) {
        uint32_t word;
        std::memcpy(&word, doc + (bit >> 3), sizeof(word));
        levels[lane] = book[(word >> (bit & 7)) & mask];
        bit += tier.bits;
      }
      acc = vfmaq_f32(acc, vld1q_f32(weights + j), vld1q_f32(levels));
    }
    for (; j < tier.dimensions; ++j) {
      uint32_t word;
      std::memcpy(&word, doc + (bit >> 3), sizeof(word));
      tail += weights[j] * book[(word >> (bit & 7)) & mask];
      bit += tier.bits;
    }
  }
  const size_t cb = plan.code_bytes;
  const uint8_t cid = uint8_t(doc[cb] - plan.cid_offset);
  const float dot = vaddvq_f32(acc) + tail;
  float factor, corr;
  if (plan.compact_meta) {
    const float yf = plan.f_lo[cid] + plan.f_step[cid] * float(doc[cb + 1]);
    factor = yf * yf;
    corr = plan.c_lo[cid] + plan.c_step[cid] * float(doc[cb + 2]);
  } else {
    factor = tieredq_detail::half_decode(uint16_t(doc[cb + 1]) | (uint16_t(doc[cb + 2]) << 8));
    corr = tieredq_detail::half_decode(uint16_t(doc[cb + 3]) | (uint16_t(doc[cb + 4]) << 8));
  }
  return query.centroid_scores[cid] + query.correction_weights[cid] * corr + factor * dot;
}
