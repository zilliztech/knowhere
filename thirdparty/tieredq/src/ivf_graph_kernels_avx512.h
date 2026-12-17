// AVX-512F/BW distance kernels for IVFGraphIndex on CPUs including Skylake-X.
#pragma once
#define TQ_IVF_GRAPH_AVX512 __attribute__((target("avx512f,avx512bw,avx2,fma,f16c")))

TQ_IVF_GRAPH_AVX512 inline int32_t dot_u8_i16_avx512(const int16_t* weights, const uint8_t* codes, size_t dims) {
  __m512i acc = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 32 <= dims; i += 32) {
    const __m512i c = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(c, _mm512_loadu_si512(weights + i)));
  }
  int32_t sum = _mm512_reduce_add_epi32(acc);
  for (; i < dims; ++i) sum += int32_t(weights[i]) * int32_t(codes[i]);
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_f32_avx512(const float* query, const float* row, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(query + i), _mm512_loadu_ps(row + i));
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = query[i] - row[i]; sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_fp16_avx512(const float* query, const uint16_t* row, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 value = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(query + i), value);
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = query[i] - tieredq_detail::half_decode(row[i]); sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline __m512 u8_to_f32_avx512(const uint8_t* codes) {
  return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
}

TQ_IVF_GRAPH_AVX512 inline float l2_sq8_avx512(const float* centered, const float* step, const uint8_t* codes, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_fmsub_ps(_mm512_loadu_ps(step + i), u8_to_f32_avx512(codes + i), _mm512_loadu_ps(centered + i));
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = step[i] * float(codes[i]) - centered[i]; sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline float l2_sq8_pair_avx512(const float* step, const uint8_t* a, const uint8_t* b, size_t dims) {
  __m512 acc = _mm512_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= dims; i += 16) {
    const __m512 d = _mm512_mul_ps(_mm512_loadu_ps(step + i), _mm512_sub_ps(u8_to_f32_avx512(a + i), u8_to_f32_avx512(b + i)));
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  float sum = _mm512_reduce_add_ps(acc);
  for (; i < dims; ++i) { const float d = step[i] * (float(a[i]) - float(b[i])); sum += d * d; }
  return sum;
}

TQ_IVF_GRAPH_AVX512 inline void sq8_scores_batch_avx512(const int16_t* w, const uint8_t* base, size_t dims,
                                                        const float* norm2, const uint32_t* index, size_t count,
                                                        float query_norm2, float neg2_scale, float* out) {
  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    const size_t r0 = index ? size_t(index[i]) : i;
    const size_t r1 = index ? size_t(index[i + 1]) : i + 1;
    const size_t r2 = index ? size_t(index[i + 2]) : i + 2;
    const size_t r3 = index ? size_t(index[i + 3]) : i + 3;
    const uint8_t* p0 = base + r0 * dims, *p1 = base + r1 * dims;
    const uint8_t* p2 = base + r2 * dims, *p3 = base + r3 * dims;
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t d = 0;
    for (; d + 32 <= dims; d += 32) {
      const __m512i wv = _mm512_loadu_si512(w + d);
      a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d))), wv));
      a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d))), wv));
      a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + d))), wv));
      a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + d))), wv));
    }
    int32_t d0 = _mm512_reduce_add_epi32(a0), d1 = _mm512_reduce_add_epi32(a1);
    int32_t d2 = _mm512_reduce_add_epi32(a2), d3 = _mm512_reduce_add_epi32(a3);
    for (; d < dims; ++d) {
      const int32_t wd = int32_t(w[d]);
      d0 += wd * int32_t(p0[d]);
      d1 += wd * int32_t(p1[d]);
      d2 += wd * int32_t(p2[d]);
      d3 += wd * int32_t(p3[d]);
    }
    out[i] = query_norm2 + norm2[r0] + neg2_scale * float(d0);
    out[i + 1] = query_norm2 + norm2[r1] + neg2_scale * float(d1);
    out[i + 2] = query_norm2 + norm2[r2] + neg2_scale * float(d2);
    out[i + 3] = query_norm2 + norm2[r3] + neg2_scale * float(d3);
  }
  for (; i < count; ++i) {
    const size_t r = index ? size_t(index[i]) : i;
    out[i] = query_norm2 + norm2[r] + neg2_scale * float(dot_u8_i16_avx512(w, base + r * dims, dims));
  }
}

TQ_IVF_GRAPH_AVX512 inline void gemv_abt_avx512(const float* a, size_t inner, const float* b, size_t outputs,
                                                float* out) {
  size_t o = 0;
  for (; o + 4 <= outputs; o += 4) {
    const float* b0 = b + o * inner, *b1 = b0 + inner, *b2 = b1 + inner, *b3 = b2 + inner;
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    size_t k = 0;
    for (; k + 16 <= inner; k += 16) {
      const __m512 va = _mm512_loadu_ps(a + k);
      s0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b0 + k), s0);
      s1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b1 + k), s1);
      s2 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b2 + k), s2);
      s3 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b3 + k), s3);
    }
    float r0 = _mm512_reduce_add_ps(s0), r1 = _mm512_reduce_add_ps(s1);
    float r2 = _mm512_reduce_add_ps(s2), r3 = _mm512_reduce_add_ps(s3);
    for (; k < inner; ++k) {
      const float ak = a[k];
      r0 += ak * b0[k];
      r1 += ak * b1[k];
      r2 += ak * b2[k];
      r3 += ak * b3[k];
    }
    out[o] = r0;
    out[o + 1] = r1;
    out[o + 2] = r2;
    out[o + 3] = r3;
  }
  for (; o < outputs; ++o) {
    const float* row = b + o * inner;
    __m512 s = _mm512_setzero_ps();
    size_t k = 0;
    for (; k + 16 <= inner; k += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(row + k), s);
    float r = _mm512_reduce_add_ps(s);
    for (; k < inner; ++k) r += a[k] * row[k];
    out[o] = r;
  }
}

inline bool avx512_available() {
  static const bool available = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && avx2_available();
  return available;
}
#undef TQ_IVF_GRAPH_AVX512
