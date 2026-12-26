// AArch64 scale-grid scoring with register lookups and shared wide-tier approximations.
#pragma once

inline uint8x16_t scale_grid_table_indices_neon(uint32x4_t indices) {
  constexpr uint32_t byte_replicator = 0x01010101u, byte_offsets = 0x03020100u;
  return vreinterpretq_u8_u32(vaddq_u32(vmulq_n_u32(vshlq_n_u32(indices, 2), byte_replicator),
                                         vdupq_n_u32(byte_offsets)));
}

template<unsigned Bits>
inline void scale_grid_small_neon(const TieredQTier& tier, const ScaleGridRowF32& row, float32x4_t grid,
                                  float32x4_t& dot, float32x4_t& norm) {
  const float* thresholds = row.books->thresholds_f32[Bits].data();
  const auto* levels = reinterpret_cast<const uint8_t*>(row.books->small_levels_f32[Bits].data());
  const uint8x16x2_t table2{{vld1q_u8(levels), vld1q_u8(levels + 16)}};
  uint8x16x4_t table4{};
  if constexpr (Bits == 4) table4 = {{table2.val[0], table2.val[1], vld1q_u8(levels + 32), vld1q_u8(levels + 48)}};
  const size_t middle = (size_t(1) << (Bits - 1)) - 1;
  const float32x4_t first = vdupq_n_f32(thresholds[middle]);
  const float32x4_t second_lo = vdupq_n_f32(thresholds[(middle - 1) / 2]);
  const float32x4_t second_hi = vdupq_n_f32(thresholds[middle + (middle + 1) / 2]);
  float final_thresholds[8]{};
  for (size_t i = 0; i < (size_t(1) << (Bits - 1)); ++i) final_thresholds[i] = thresholds[2 * i];
  const uint8x16_t final_lo = vreinterpretq_u8_f32(vld1q_f32(final_thresholds));
  uint8x16x2_t final8{};
  uint8x16_t third = vdupq_n_u8(0);
  if constexpr (Bits == 4) {
    final8 = {{final_lo, vreinterpretq_u8_f32(vld1q_f32(final_thresholds + 4))}};
    const float third_thresholds[4] = {thresholds[1], thresholds[5], thresholds[9], thresholds[13]};
    third = vreinterpretq_u8_f32(vld1q_f32(third_thresholds));
  }
  for (size_t j = 0; j < tier.dimensions; ++j) {
    const size_t r = tier.start + j;
    const float32x4_t value = vmulq_f32(vdupq_n_f32(row.z[r]), grid);
    const uint32x4_t high = vcgtq_f32(value, first);
    const uint32x4_t next = vcgtq_f32(value, vbslq_f32(high, second_hi, second_lo));
    uint32x4_t code = vorrq_u32(vandq_u32(high, vdupq_n_u32(2)), vandq_u32(next, vdupq_n_u32(1)));
    if constexpr (Bits == 4) {
      const float32x4_t boundary = vreinterpretq_f32_u8(vqtbl1q_u8(third, scale_grid_table_indices_neon(code)));
      code = vsubq_u32(vshlq_n_u32(code, 1), vcgtq_f32(value, boundary));
    }
    float32x4_t boundary;
    if constexpr (Bits == 3) boundary = vreinterpretq_f32_u8(vqtbl1q_u8(final_lo, scale_grid_table_indices_neon(code)));
    else boundary = vreinterpretq_f32_u8(vqtbl2q_u8(final8, scale_grid_table_indices_neon(code)));
    code = vsubq_u32(vshlq_n_u32(code, 1), vcgtq_f32(value, boundary));
    const uint8x16_t indices = scale_grid_table_indices_neon(code);
    uint8x16_t selected;
    if constexpr (Bits == 3) selected = vqtbl2q_u8(table2, indices);
    else selected = vqtbl4q_u8(table4, indices);
    const float32x4_t level = vreinterpretq_f32_u8(selected);
    dot = vfmaq_f32(dot, level, vdupq_n_f32(row.v_sigma[r]));
    norm = vfmaq_f32(norm, vmulq_f32(level, level), vdupq_n_f32(row.sigma_sq[r]));
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
inline void scale_grid_f32_neon(
    const std::vector<TieredQTier>& tiers, const std::vector<std::vector<float>>& levels,
    const ScaleGridRowF32& row, float* dots, float* norms, const float* scales, size_t points) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr size_t lanes = 4;
  for (size_t p = 0; p < points; p += lanes) {
    const float32x4_t grid = vld1q_f32(scales + p);
    float32x4_t dot = vdupq_n_f32(0.0f), norm = vdupq_n_f32(0.0f);
    if (row.varying_1bit && !row.varying_1bit->empty()) {
      const float32x4_t t0 = vdupq_n_f32(row.books->thresholds_f32[1][0]);
      const float32x4_t l0 = vdupq_n_f32(levels[1][0]), l1 = vdupq_n_f32(levels[1][1]);
      for (size_t r : *row.varying_1bit) {
        const float32x4_t val = vmulq_f32(vdupq_n_f32(row.z[r]), grid);
        const float32x4_t level = vbslq_f32(vcgtq_f32(val, t0), l1, l0);
        dot = vfmaq_f32(dot, level, vdupq_n_f32(row.v_sigma[r]));
        norm = vfmaq_f32(norm, vmulq_f32(level, level), vdupq_n_f32(row.sigma_sq[r]));
      }
    }
    for (const auto& tier : tiers) {
      if (tier.bits == 1 && row.varying_1bit) continue;
      const auto& th = row.books->thresholds_f32[tier.bits];
      const auto& lv_book = levels[tier.bits];
      const auto& bucket = row.books->buckets[tier.bits];
      if (bucket.valid && tier.bits > widest_code_bits) {
        const float32x4_t minimum = vdupq_n_f32(bucket.level_min);
        const float32x4_t maximum = vdupq_n_f32(bucket.level_max);
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const float32x4_t level = vminq_f32(vmaxq_f32(vmulq_f32(vdupq_n_f32(row.z[r]), grid), minimum), maximum);
          dot = vfmaq_f32(dot, level, vdupq_n_f32(row.v_sigma[r]));
          norm = vfmaq_f32(norm, vmulq_f32(level, level), vdupq_n_f32(row.sigma_sq[r]));
        }
        continue;
      }
      if (bucket.valid && !bucket.approx_levels.empty()) {
        const float32x4_t v_xmin = vdupq_n_f32(bucket.x_min);
        const float32x4_t v_lo = vdupq_n_f32(-1.0f);
        const float32x4_t v_hi = vdupq_n_f32(static_cast<float>(QuantizeBucketTable::approx_size - 2));
        const int32x4_t v_one = vdupq_n_s32(1);
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const float32x4_t value = vmulq_f32(vdupq_n_f32(row.z[r]), grid);
          const float32x4_t raw = vmulq_n_f32(vsubq_f32(value, v_xmin), bucket.approx_inv_step);
          const float32x4_t t = vminnmq_f32(vmaxnmq_f32(raw, v_lo), v_hi);
          alignas(16) int32_t indices[4];
          alignas(16) float selected[4];
          vst1q_s32(indices, vaddq_s32(vcvtmq_s32_f32(t), v_one));
          for (size_t lane = 0; lane < 4; ++lane)
            selected[lane] = bucket.approx_levels[static_cast<size_t>(indices[lane])];
          const float32x4_t level = vld1q_f32(selected);
          dot = vfmaq_f32(dot, level, vdupq_n_f32(row.v_sigma[r]));
          norm = vfmaq_f32(norm, vmulq_f32(level, level), vdupq_n_f32(row.sigma_sq[r]));
        }
        continue;
      }
      if (tier.bits == 3) { scale_grid_small_neon<3>(tier, row, grid, dot, norm); continue; }
      if (tier.bits == 4) { scale_grid_small_neon<4>(tier, row, grid, dot, norm); continue; }
      if (tier.bits == 2) {
        const float32x4_t t0 = vdupq_n_f32(th[0]), t1 = vdupq_n_f32(th[1]), t2 = vdupq_n_f32(th[2]);
        const float32x4_t l0 = vdupq_n_f32(lv_book[0]), l1 = vdupq_n_f32(lv_book[1]);
        const float32x4_t l2 = vdupq_n_f32(lv_book[2]), l3 = vdupq_n_f32(lv_book[3]);
        for (size_t j = 0; j < tier.dimensions; ++j) {
          const size_t r = tier.start + j;
          const float32x4_t val = vmulq_f32(vdupq_n_f32(row.z[r]), grid);
          float32x4_t level = vbslq_f32(vcgtq_f32(val, t0), l1, l0);
          level = vbslq_f32(vcgtq_f32(val, t1), l2, level);
          level = vbslq_f32(vcgtq_f32(val, t2), l3, level);
          dot = vfmaq_f32(dot, level, vdupq_n_f32(row.v_sigma[r]));
          norm = vfmaq_f32(norm, vmulq_f32(level, level), vdupq_n_f32(row.sigma_sq[r]));
        }
        continue;
      }
      for (size_t j = 0; j < tier.dimensions; ++j) {
        const size_t r = tier.start + j;
        const float32x4_t val = vmulq_f32(vdupq_n_f32(row.z[r]), grid);
        alignas(16) float vals[4], lvs[4];
        vst1q_f32(vals, val);
        for (int lane = 0; lane < 4; ++lane) {
          const unsigned code = bucket.valid ? bucket.quantize_f32(vals[lane], th.data())
                                             : quantize_code_f32(vals[lane], th.data(), th.size());
          lvs[lane] = lv_book[code];
        }
        const float32x4_t level = vld1q_f32(lvs);
        dot = vfmaq_f32(dot, level, vdupq_n_f32(row.v_sigma[r]));
        norm = vfmaq_f32(norm, vmulq_f32(level, level), vdupq_n_f32(row.sigma_sq[r]));
      }
    }
    vst1q_f32(dots + p, dot);
    vst1q_f32(norms + p, norm);
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
