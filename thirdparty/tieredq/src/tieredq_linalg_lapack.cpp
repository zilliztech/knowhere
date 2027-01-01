// Native C++20 LAPACK decompositions and symmetric eigensolvers (column-major Fortran ABI):
// - Cholesky (dpotrf) & lower-triangular inverse (dtrtri)
// - Householder QR (dgeqrf, dorgqr) with AVX-512 / AVX2 / NEON inner loops
// - Blocked Householder tridiagonalization + Cuppen divide-and-conquer (Gu-Eisenstat orthogonal eigenvectors) +
//   blocked WY back-transform (dsyevd, ssyevd, dsyevr), pushing >95% of flops into native SIMD GEMM.
#include "tieredq_linalg_isa.h"
#include "tieredq_linalg_native.h"
#include "tieredq_parallel.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define TQ_LAPACK_X86 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TQ_LAPACK_NEON 1
#endif

namespace tq::tieredq_detail {
namespace {

inline bool is_lower(char c) noexcept { return c == 'L' || c == 'l'; }
inline bool is_unit(char c) noexcept { return c == 'U' || c == 'u'; }
inline bool want_vectors(char c) noexcept { return c == 'V' || c == 'v'; }

inline void call_gemm(char ta, char tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
                      int ldb, float beta, float* c, int ldc) {
  native_sgemm(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

inline void call_gemm(char ta, char tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
                      int ldb, double beta, double* c, int ldc) {
  native_dgemm(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

#ifdef TQ_LAPACK_X86
inline bool lapack_has_avx512() { return linalg_isa_enabled(LinalgIsa::avx512); }
inline bool lapack_has_avx2() { return linalg_isa_enabled(LinalgIsa::avx2); }

__attribute__((target("avx512f,avx2,fma"))) double dot_f64_avx512(const double* a, const double* b, size_t n) {
  __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), s0);
    s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8), s1);
  }
  s0 = _mm512_add_pd(s0, s1);
  for (; i + 8 <= n; i += 8) s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), s0);
  double sum = _mm512_reduce_add_pd(s0);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

__attribute__((target("avx512f,avx2,fma"))) void axpy_f64_avx512(double alpha, const double* x, double* y, size_t n) {
  const __m512d va = _mm512_set1_pd(alpha);
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
    _mm512_storeu_pd(y + i + 8, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 8), _mm512_loadu_pd(y + i + 8)));
  }
  for (; i + 8 <= n; i += 8) {
    _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
  }
  for (; i < n; ++i) y[i] += alpha * x[i];
}

__attribute__((target("avx512f,avx2,fma"))) void symv_lower_col_f64_avx512(size_t m, size_t c, const double* a,
                                                                           size_t lda, const double* x, double* y) {
  const double* col = a + c * lda;
  const double xc = x[c];
  const __m512d vxc = _mm512_set1_pd(xc);
  __m512d d0 = _mm512_setzero_pd(), d1 = _mm512_setzero_pd();
  double acc = col[c] * xc;
  size_t r = c + 1;
  for (; r + 16 <= m; r += 16) {
    const __m512d a0 = _mm512_loadu_pd(col + r);
    const __m512d a1 = _mm512_loadu_pd(col + r + 8);
    _mm512_storeu_pd(y + r, _mm512_fmadd_pd(a0, vxc, _mm512_loadu_pd(y + r)));
    _mm512_storeu_pd(y + r + 8, _mm512_fmadd_pd(a1, vxc, _mm512_loadu_pd(y + r + 8)));
    d0 = _mm512_fmadd_pd(a0, _mm512_loadu_pd(x + r), d0);
    d1 = _mm512_fmadd_pd(a1, _mm512_loadu_pd(x + r + 8), d1);
  }
  d0 = _mm512_add_pd(d0, d1);
  for (; r + 8 <= m; r += 8) {
    const __m512d a0 = _mm512_loadu_pd(col + r);
    _mm512_storeu_pd(y + r, _mm512_fmadd_pd(a0, vxc, _mm512_loadu_pd(y + r)));
    d0 = _mm512_fmadd_pd(a0, _mm512_loadu_pd(x + r), d0);
  }
  acc += _mm512_reduce_add_pd(d0);
  for (; r < m; ++r) {
    const double a_rc = col[r];
    y[r] += a_rc * xc;
    acc += a_rc * x[r];
  }
  y[c] += acc;
}

__attribute__((target("avx512f,avx2,fma"))) void symv_lower_f64_avx512(size_t m, double alpha, const double* a,
                                                                       size_t lda, const double* x, double* y) {
  std::memset(y, 0, m * sizeof(double));
  for (size_t c = 0; c < m; ++c) symv_lower_col_f64_avx512(m, c, a, lda, x, y);
  const __m512d va = _mm512_set1_pd(alpha);
  size_t i = 0;
  for (; i + 8 <= m; i += 8) _mm512_storeu_pd(y + i, _mm512_mul_pd(va, _mm512_loadu_pd(y + i)));
  for (; i < m; ++i) y[i] *= alpha;
}

__attribute__((target("avx512f,avx2,fma"))) void symv_lower_col_f32_avx512(size_t m, size_t c, const float* a,
                                                                           size_t lda, const float* x, float* y) {
  const float* col = a + c * lda;
  const float xc = x[c];
  const __m512 vxc = _mm512_set1_ps(xc);
  __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
  float acc = col[c] * xc;
  size_t r = c + 1;
  for (; r + 32 <= m; r += 32) {
    const __m512 a0 = _mm512_loadu_ps(col + r);
    const __m512 a1 = _mm512_loadu_ps(col + r + 16);
    _mm512_storeu_ps(y + r, _mm512_fmadd_ps(a0, vxc, _mm512_loadu_ps(y + r)));
    _mm512_storeu_ps(y + r + 16, _mm512_fmadd_ps(a1, vxc, _mm512_loadu_ps(y + r + 16)));
    d0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x + r), d0);
    d1 = _mm512_fmadd_ps(a1, _mm512_loadu_ps(x + r + 16), d1);
  }
  d0 = _mm512_add_ps(d0, d1);
  for (; r + 16 <= m; r += 16) {
    const __m512 a0 = _mm512_loadu_ps(col + r);
    _mm512_storeu_ps(y + r, _mm512_fmadd_ps(a0, vxc, _mm512_loadu_ps(y + r)));
    d0 = _mm512_fmadd_ps(a0, _mm512_loadu_ps(x + r), d0);
  }
  acc += _mm512_reduce_add_ps(d0);
  for (; r < m; ++r) {
    const float a_rc = col[r];
    y[r] += a_rc * xc;
    acc += a_rc * x[r];
  }
  y[c] += acc;
}

__attribute__((target("avx512f,avx2,fma"))) void symv_lower_f32_avx512(size_t m, float alpha, const float* a,
                                                                       size_t lda, const float* x, float* y) {
  std::memset(y, 0, m * sizeof(float));
  for (size_t c = 0; c < m; ++c) symv_lower_col_f32_avx512(m, c, a, lda, x, y);
  const __m512 va = _mm512_set1_ps(alpha);
  size_t i = 0;
  for (; i + 16 <= m; i += 16) _mm512_storeu_ps(y + i, _mm512_mul_ps(va, _mm512_loadu_ps(y + i)));
  for (; i < m; ++i) y[i] *= alpha;
}

__attribute__((target("avx2,fma"))) void symv_lower_col_f64_avx2(size_t m, size_t c, const double* a, size_t lda,
                                                                 const double* x, double* y) {
  const double* col = a + c * lda;
  const double xc = x[c];
  const __m256d vxc = _mm256_set1_pd(xc);
  __m256d d0 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
  double acc = col[c] * xc;
  size_t r = c + 1;
  for (; r + 8 <= m; r += 8) {
    const __m256d a0 = _mm256_loadu_pd(col + r);
    const __m256d a1 = _mm256_loadu_pd(col + r + 4);
    _mm256_storeu_pd(y + r, _mm256_fmadd_pd(a0, vxc, _mm256_loadu_pd(y + r)));
    _mm256_storeu_pd(y + r + 4, _mm256_fmadd_pd(a1, vxc, _mm256_loadu_pd(y + r + 4)));
    d0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(x + r), d0);
    d1 = _mm256_fmadd_pd(a1, _mm256_loadu_pd(x + r + 4), d1);
  }
  d0 = _mm256_add_pd(d0, d1);
  for (; r + 4 <= m; r += 4) {
    const __m256d a0 = _mm256_loadu_pd(col + r);
    _mm256_storeu_pd(y + r, _mm256_fmadd_pd(a0, vxc, _mm256_loadu_pd(y + r)));
    d0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(x + r), d0);
  }
  alignas(32) double t[4];
  _mm256_store_pd(t, d0);
  acc += (t[0] + t[2]) + (t[1] + t[3]);
  for (; r < m; ++r) {
    const double a_rc = col[r];
    y[r] += a_rc * xc;
    acc += a_rc * x[r];
  }
  y[c] += acc;
}

__attribute__((target("avx2,fma"))) double dot_f64_avx2(const double* a, const double* b, size_t n) {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
  }
  s0 = _mm256_add_pd(s0, s1);
  for (; i + 4 <= n; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
  alignas(32) double t[4];
  _mm256_store_pd(t, s0);
  double sum = (t[0] + t[2]) + (t[1] + t[3]);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

__attribute__((target("avx2,fma"))) void axpy_f64_avx2(double alpha, const double* x, double* y, size_t n) {
  const __m256d va = _mm256_set1_pd(alpha);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
    _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
  }
  for (; i < n; ++i) y[i] += alpha * x[i];
}

__attribute__((target("avx2,fma"))) void symv_lower_f64_avx2(size_t m, double alpha, const double* a, size_t lda,
                                                             const double* x, double* y) {
  std::memset(y, 0, m * sizeof(double));
  for (size_t c = 0; c < m; ++c) {
    const double* col = a + c * lda;
    const double xc = x[c];
    const __m256d vxc = _mm256_set1_pd(xc);
    __m256d d0 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
    double acc = col[c] * xc;
    size_t r = c + 1;
    for (; r + 8 <= m; r += 8) {
      const __m256d a0 = _mm256_loadu_pd(col + r);
      const __m256d a1 = _mm256_loadu_pd(col + r + 4);
      _mm256_storeu_pd(y + r, _mm256_fmadd_pd(a0, vxc, _mm256_loadu_pd(y + r)));
      _mm256_storeu_pd(y + r + 4, _mm256_fmadd_pd(a1, vxc, _mm256_loadu_pd(y + r + 4)));
      d0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(x + r), d0);
      d1 = _mm256_fmadd_pd(a1, _mm256_loadu_pd(x + r + 4), d1);
    }
    d0 = _mm256_add_pd(d0, d1);
    for (; r + 4 <= m; r += 4) {
      const __m256d a0 = _mm256_loadu_pd(col + r);
      _mm256_storeu_pd(y + r, _mm256_fmadd_pd(a0, vxc, _mm256_loadu_pd(y + r)));
      d0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(x + r), d0);
    }
    alignas(32) double t[4];
    _mm256_store_pd(t, d0);
    acc += (t[0] + t[2]) + (t[1] + t[3]);
    for (; r < m; ++r) {
      const double a_rc = col[r];
      y[r] += a_rc * xc;
      acc += a_rc * x[r];
    }
    y[c] += acc;
  }
  const __m256d va = _mm256_set1_pd(alpha);
  size_t i = 0;
  for (; i + 4 <= m; i += 4) _mm256_storeu_pd(y + i, _mm256_mul_pd(va, _mm256_loadu_pd(y + i)));
  for (; i < m; ++i) y[i] *= alpha;
}

__attribute__((target("avx2,fma"))) void symv_lower_f32_avx2(size_t m, float alpha, const float* a, size_t lda,
                                                             const float* x, float* y) {
  std::memset(y, 0, m * sizeof(float));
  for (size_t c = 0; c < m; ++c) {
    const float* col = a + c * lda;
    const float xc = x[c];
    const __m256 vxc = _mm256_set1_ps(xc);
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    float acc = col[c] * xc;
    size_t r = c + 1;
    for (; r + 16 <= m; r += 16) {
      const __m256 a0 = _mm256_loadu_ps(col + r);
      const __m256 a1 = _mm256_loadu_ps(col + r + 8);
      _mm256_storeu_ps(y + r, _mm256_fmadd_ps(a0, vxc, _mm256_loadu_ps(y + r)));
      _mm256_storeu_ps(y + r + 8, _mm256_fmadd_ps(a1, vxc, _mm256_loadu_ps(y + r + 8)));
      d0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(x + r), d0);
      d1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(x + r + 8), d1);
    }
    d0 = _mm256_add_ps(d0, d1);
    for (; r + 8 <= m; r += 8) {
      const __m256 a0 = _mm256_loadu_ps(col + r);
      _mm256_storeu_ps(y + r, _mm256_fmadd_ps(a0, vxc, _mm256_loadu_ps(y + r)));
      d0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(x + r), d0);
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, d0);
    acc += (t[0] + t[4]) + (t[1] + t[5]) + (t[2] + t[6]) + (t[3] + t[7]);
    for (; r < m; ++r) {
      const float a_rc = col[r];
      y[r] += a_rc * xc;
      acc += a_rc * x[r];
    }
    y[c] += acc;
  }
  const __m256 va = _mm256_set1_ps(alpha);
  size_t i = 0;
  for (; i + 8 <= m; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(va, _mm256_loadu_ps(y + i)));
  for (; i < m; ++i) y[i] *= alpha;
}
#elif defined(TQ_LAPACK_NEON)
inline double dot_f64_neon(const double* a, const double* b, size_t n) {
  float64x2_t s0 = vdupq_n_f64(0), s1 = vdupq_n_f64(0);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 = vfmaq_f64(s0, vld1q_f64(a + i), vld1q_f64(b + i));
    s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
  }
  s0 = vaddq_f64(s0, s1);
  for (; i + 2 <= n; i += 2) s0 = vfmaq_f64(s0, vld1q_f64(a + i), vld1q_f64(b + i));
  double sum = vaddvq_f64(s0);
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline void axpy_f64_neon(double alpha, const double* x, double* y, size_t n) {
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1q_f64(y + i, vfmaq_n_f64(vld1q_f64(y + i), vld1q_f64(x + i), alpha));
    vst1q_f64(y + i + 2, vfmaq_n_f64(vld1q_f64(y + i + 2), vld1q_f64(x + i + 2), alpha));
  }
  for (; i + 2 <= n; i += 2) {
    vst1q_f64(y + i, vfmaq_n_f64(vld1q_f64(y + i), vld1q_f64(x + i), alpha));
  }
  for (; i < n; ++i) y[i] += alpha * x[i];
}

inline void symv_lower_col_f64_neon(size_t m, size_t c, const double* a, size_t lda, const double* x, double* y) {
  const double* col = a + c * lda;
  const double xc = x[c];
  float64x2_t d0 = vdupq_n_f64(0), d1 = vdupq_n_f64(0);
  double acc = col[c] * xc;
  size_t r = c + 1;
  for (; r + 4 <= m; r += 4) {
    const float64x2_t a0 = vld1q_f64(col + r);
    const float64x2_t a1 = vld1q_f64(col + r + 2);
    vst1q_f64(y + r, vfmaq_n_f64(vld1q_f64(y + r), a0, xc));
    vst1q_f64(y + r + 2, vfmaq_n_f64(vld1q_f64(y + r + 2), a1, xc));
    d0 = vfmaq_f64(d0, a0, vld1q_f64(x + r));
    d1 = vfmaq_f64(d1, a1, vld1q_f64(x + r + 2));
  }
  d0 = vaddq_f64(d0, d1);
  for (; r + 2 <= m; r += 2) {
    const float64x2_t a0 = vld1q_f64(col + r);
    vst1q_f64(y + r, vfmaq_n_f64(vld1q_f64(y + r), a0, xc));
    d0 = vfmaq_f64(d0, a0, vld1q_f64(x + r));
  }
  acc += vaddvq_f64(d0);
  for (; r < m; ++r) {
    const double a_rc = col[r];
    y[r] += a_rc * xc;
    acc += a_rc * x[r];
  }
  y[c] += acc;
}

inline void symv_lower_f64_neon(size_t m, double alpha, const double* a, size_t lda, const double* x, double* y) {
  std::memset(y, 0, m * sizeof(double));
  for (size_t c = 0; c < m; ++c) symv_lower_col_f64_neon(m, c, a, lda, x, y);
  size_t i = 0;
  for (; i + 2 <= m; i += 2) vst1q_f64(y + i, vmulq_n_f64(vld1q_f64(y + i), alpha));
  for (; i < m; ++i) y[i] *= alpha;
}

inline void symv_lower_col_f32_neon(size_t m, size_t c, const float* a, size_t lda, const float* x, float* y) {
  const float* col = a + c * lda;
  const float xc = x[c];
  float32x4_t d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
  float acc = col[c] * xc;
  size_t r = c + 1;
  for (; r + 8 <= m; r += 8) {
    const float32x4_t a0 = vld1q_f32(col + r);
    const float32x4_t a1 = vld1q_f32(col + r + 4);
    vst1q_f32(y + r, vfmaq_n_f32(vld1q_f32(y + r), a0, xc));
    vst1q_f32(y + r + 4, vfmaq_n_f32(vld1q_f32(y + r + 4), a1, xc));
    d0 = vfmaq_f32(d0, a0, vld1q_f32(x + r));
    d1 = vfmaq_f32(d1, a1, vld1q_f32(x + r + 4));
  }
  d0 = vaddq_f32(d0, d1);
  for (; r + 4 <= m; r += 4) {
    const float32x4_t a0 = vld1q_f32(col + r);
    vst1q_f32(y + r, vfmaq_n_f32(vld1q_f32(y + r), a0, xc));
    d0 = vfmaq_f32(d0, a0, vld1q_f32(x + r));
  }
  acc += vaddvq_f32(d0);
  for (; r < m; ++r) {
    const float a_rc = col[r];
    y[r] += a_rc * xc;
    acc += a_rc * x[r];
  }
  y[c] += acc;
}

inline void symv_lower_f32_neon(size_t m, float alpha, const float* a, size_t lda, const float* x, float* y) {
  std::memset(y, 0, m * sizeof(float));
  for (size_t c = 0; c < m; ++c) symv_lower_col_f32_neon(m, c, a, lda, x, y);
  size_t i = 0;
  for (; i + 4 <= m; i += 4) vst1q_f32(y + i, vmulq_n_f32(vld1q_f32(y + i), alpha));
  for (; i < m; ++i) y[i] *= alpha;
}
#endif

inline void symv_lower_range_f64(size_t m, size_t c0, size_t c1, const double* a, size_t lda, const double* x,
                                 double* y) {
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx512() && m >= 16) {
    for (size_t c = c0; c < c1; ++c) symv_lower_col_f64_avx512(m, c, a, lda, x, y);
    return;
  }
  if (lapack_has_avx2() && m >= 8) {
    for (size_t c = c0; c < c1; ++c) symv_lower_col_f64_avx2(m, c, a, lda, x, y);
    return;
  }
#elif defined(TQ_LAPACK_NEON)
  if (linalg_isa_enabled(LinalgIsa::neon) && m >= 4) {
    for (size_t c = c0; c < c1; ++c) symv_lower_col_f64_neon(m, c, a, lda, x, y);
    return;
  }
#endif
  for (size_t c = c0; c < c1; ++c) {
    const double* col = a + c * lda;
    const double xc = x[c];
    double acc = col[c] * xc;
    for (size_t r = c + 1; r < m; ++r) {
      const double a_rc = col[r];
      y[r] += a_rc * xc;
      acc += a_rc * x[r];
    }
    y[c] += acc;
  }
}

inline void symv_lower(size_t m, double alpha, const double* a, size_t lda, const double* x, double* y) {
  if (!in_parallel() && m >= 192 && max_threads() > 1) {
    const size_t stripes = choose_workers(m / 32);
    std::vector<double> partials(stripes * m, 0.0);
    // Cyclic column striping balances triangular column lengths. Stripes are loop items, not worker ids: a pool held
    // by another caller runs the whole loop inline and must still cover every column.
    parallel_for(stripes, [&](size_t stripe) {
      double* yl = partials.data() + stripe * m;
      for (size_t c = stripe; c < m; c += stripes) symv_lower_range_f64(m, c, c + 1, a, lda, x, yl);
    });
    std::memset(y, 0, m * sizeof(double));
    for (size_t w = 0; w < stripes; ++w) {
      const double* yl = partials.data() + w * m;
      for (size_t i = 0; i < m; ++i) y[i] += yl[i];
    }
    for (size_t i = 0; i < m; ++i) y[i] *= alpha;
    return;
  }
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx512() && m >= 16) {
    symv_lower_f64_avx512(m, alpha, a, lda, x, y);
    return;
  }
  if (lapack_has_avx2() && m >= 8) {
    symv_lower_f64_avx2(m, alpha, a, lda, x, y);
    return;
  }
#elif defined(TQ_LAPACK_NEON)
  if (linalg_isa_enabled(LinalgIsa::neon) && m >= 4) {
    symv_lower_f64_neon(m, alpha, a, lda, x, y);
    return;
  }
#endif
  std::memset(y, 0, m * sizeof(double));
  symv_lower_range_f64(m, 0, m, a, lda, x, y);
  for (size_t i = 0; i < m; ++i) y[i] *= alpha;
}

#ifdef TQ_LAPACK_X86
__attribute__((target("avx2,fma"))) void symv_lower_col_f32_avx2(size_t m, size_t c, const float* a, size_t lda,
                                                                 const float* x, float* y) {
  const float* col = a + c * lda;
  const float xc = x[c];
  const __m256 vxc = _mm256_set1_ps(xc);
  __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
  float acc = col[c] * xc;
  size_t r = c + 1;
  for (; r + 16 <= m; r += 16) {
    const __m256 a0 = _mm256_loadu_ps(col + r);
    const __m256 a1 = _mm256_loadu_ps(col + r + 8);
    _mm256_storeu_ps(y + r, _mm256_fmadd_ps(a0, vxc, _mm256_loadu_ps(y + r)));
    _mm256_storeu_ps(y + r + 8, _mm256_fmadd_ps(a1, vxc, _mm256_loadu_ps(y + r + 8)));
    d0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(x + r), d0);
    d1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(x + r + 8), d1);
  }
  d0 = _mm256_add_ps(d0, d1);
  for (; r + 8 <= m; r += 8) {
    const __m256 a0 = _mm256_loadu_ps(col + r);
    _mm256_storeu_ps(y + r, _mm256_fmadd_ps(a0, vxc, _mm256_loadu_ps(y + r)));
    d0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(x + r), d0);
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, d0);
  acc += (t[0] + t[4]) + (t[1] + t[5]) + (t[2] + t[6]) + (t[3] + t[7]);
  for (; r < m; ++r) {
    const float a_rc = col[r];
    y[r] += a_rc * xc;
    acc += a_rc * x[r];
  }
  y[c] += acc;
}
#endif

inline void symv_lower(size_t m, float alpha, const float* a, size_t lda, const float* x, float* y) {
  if (!in_parallel() && m >= 256 && max_threads() > 1) {
    const size_t stripes = choose_workers(m / 32);
    std::vector<float> partials(stripes * m, 0.0f);
    parallel_for(stripes, [&](size_t stripe) {
      float* yl = partials.data() + stripe * m;
      for (size_t c = stripe; c < m; c += stripes) {
#ifdef TQ_LAPACK_X86
        if (lapack_has_avx512()) {
          symv_lower_col_f32_avx512(m, c, a, lda, x, yl);
          continue;
        }
        if (lapack_has_avx2()) {
          symv_lower_col_f32_avx2(m, c, a, lda, x, yl);
          continue;
        }
#elif defined(TQ_LAPACK_NEON)
        if (linalg_isa_enabled(LinalgIsa::neon)) {
          symv_lower_col_f32_neon(m, c, a, lda, x, yl);
          continue;
        }
#endif
        const float* col = a + c * lda;
        const float xc = x[c];
        float acc = col[c] * xc;
        for (size_t r = c + 1; r < m; ++r) {
          const float a_rc = col[r];
          yl[r] += a_rc * xc;
          acc += a_rc * x[r];
        }
        yl[c] += acc;
      }
    });
    std::memset(y, 0, m * sizeof(float));
    for (size_t w = 0; w < stripes; ++w) {
      const float* yl = partials.data() + w * m;
      for (size_t i = 0; i < m; ++i) y[i] += yl[i];
    }
    for (size_t i = 0; i < m; ++i) y[i] *= alpha;
    return;
  }
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx512() && m >= 32) {
    symv_lower_f32_avx512(m, alpha, a, lda, x, y);
    return;
  }
  if (lapack_has_avx2() && m >= 16) {
    symv_lower_f32_avx2(m, alpha, a, lda, x, y);
    return;
  }
#elif defined(TQ_LAPACK_NEON)
  if (linalg_isa_enabled(LinalgIsa::neon) && m >= 8) {
    symv_lower_f32_neon(m, alpha, a, lda, x, y);
    return;
  }
#endif
  std::memset(y, 0, m * sizeof(float));
  for (size_t c = 0; c < m; ++c) {
    const float* col = a + c * lda;
    const float xc = x[c];
    float acc = col[c] * xc;
    for (size_t r = c + 1; r < m; ++r) {
      const float a_rc = col[r];
      y[r] += a_rc * xc;
      acc += a_rc * x[r];
    }
    y[c] += acc;
  }
  for (size_t i = 0; i < m; ++i) y[i] *= alpha;
}

inline double dot_f64(const double* a, const double* b, size_t n) {
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx512() && n >= 16) return dot_f64_avx512(a, b, n);
  if (lapack_has_avx2() && n >= 8) return dot_f64_avx2(a, b, n);
#elif defined(TQ_LAPACK_NEON)
  if (linalg_isa_enabled(LinalgIsa::neon) && n >= 4) return dot_f64_neon(a, b, n);
#endif
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline void axpy_f64(double alpha, const double* x, double* y, size_t n) {
#ifdef TQ_LAPACK_X86
  if (lapack_has_avx512() && n >= 16) {
    axpy_f64_avx512(alpha, x, y, n);
    return;
  }
  if (lapack_has_avx2() && n >= 8) {
    axpy_f64_avx2(alpha, x, y, n);
    return;
  }
#elif defined(TQ_LAPACK_NEON)
  if (linalg_isa_enabled(LinalgIsa::neon) && n >= 4) {
    axpy_f64_neon(alpha, x, y, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

// Blocked in-place Householder tridiagonalization of a symmetric n x n matrix stored in `a` (col-major, stride `lda`).
// Reflectors are written in-place into the strictly lower triangle of `a` (eliminating `sym` and `panels` copies),
// and trailing rank-2k updates touch only the lower triangle (syr2k, halving trailing GEMM flops).
template <class Real>
void tridiagonalize_lower_inplace(Real* a, size_t lda, size_t n, bool lower, std::vector<double>& diag,
                                  std::vector<double>& subdiag, std::vector<Real>& tau_all,
                                  std::vector<std::pair<size_t, size_t>>& panel_ranges) {
  diag.assign(n, 0.0);
  subdiag.assign(n, 0.0);
  tau_all.assign(n, Real(0));
  panel_ranges.clear();
  if (n == 0) return;
  if (n == 1) {
    diag[0] = double(a[0]);
    return;
  }
  if (!lower) {
    for (size_t j = 0; j < n; ++j) {
      for (size_t i = j + 1; i < n; ++i) a[i + j * lda] = a[j + i * lda];
    }
  }

  constexpr size_t block_size = 32;
  constexpr size_t syr2k_tile = 64;
  std::vector<Real> v_panel, w_panel, tmp_t1(block_size), tmp_t2(block_size);

  size_t k0 = 0;
  while (k0 + 1 < n) {
    const size_t rem = n - k0;
    const size_t nb = (rem > block_size + 1) ? block_size : (rem - 1);
    const bool has_trailing = (k0 + nb < n);
    panel_ranges.push_back({k0, nb});

    v_panel.assign(rem * nb, Real(0));
    w_panel.assign(rem * nb, Real(0));

    for (size_t j = 0; j < nb; ++j) {
      const size_t col = k0 + j;
      Real* a_col = a + col * lda + k0;

      for (size_t p = 0; p < j; ++p) {
        const Real wp = w_panel[j + p * rem];
        const Real vp = v_panel[j + p * rem];
        const Real* v_p = v_panel.data() + p * rem;
        const Real* w_p = w_panel.data() + p * rem;
        for (size_t r = j; r < rem; ++r) a_col[r] -= v_p[r] * wp + w_p[r] * vp;
      }

      diag[col] = double(a_col[j]);
      const size_t sub_start = j + 1;
      const size_t m_sub = rem - sub_start;
      if (m_sub == 0) continue;

      double scale = 0.0;
      for (size_t r = sub_start; r < rem; ++r) scale = std::max(scale, std::abs(double(a_col[r])));
      if (scale == 0.0) {
        subdiag[col] = 0.0;
        tau_all[col] = Real(0);
        continue;
      }

      if (m_sub == 1) {
        subdiag[col] = double(a_col[sub_start]);
        tau_all[col] = Real(0);
        continue;
      }

      double norm2 = 0.0;
      for (size_t r = sub_start; r < rem; ++r) {
        const double scaled = double(a_col[r]) / scale;
        norm2 += scaled * scaled;
      }
      const double norm = scale * std::sqrt(norm2);
      const double alpha = double(a_col[sub_start]);
      const double beta = (alpha >= 0.0) ? -norm : norm;
      subdiag[col] = beta;

      const double tau_d = (beta - alpha) / beta;
      const double inv = 1.0 / (alpha - beta);
      tau_all[col] = Real(tau_d);

      Real* vj = v_panel.data() + j * rem;
      vj[sub_start] = Real(1);
      for (size_t r = sub_start + 1; r < rem; ++r) {
        const Real vr = Real(double(a_col[r]) * inv);
        vj[r] = vr;
        a_col[r] = vr;  // Persist Householder reflector in-place in strictly lower triangle of `a`.
      }

      const Real* a_sub = a + (k0 + sub_start) + (k0 + sub_start) * lda;
      Real* wj_sub = w_panel.data() + j * rem + sub_start;
      symv_lower(m_sub, Real(tau_d), a_sub, lda, vj + sub_start, wj_sub);

      if (j > 0) {
        for (size_t p = 0; p < j; ++p) {
          const Real* vp = v_panel.data() + p * rem + sub_start;
          const Real* wp = w_panel.data() + p * rem + sub_start;
          double d1 = 0.0, d2 = 0.0;
          for (size_t r = 0; r < m_sub; ++r) {
            const double vr = double(vj[sub_start + r]);
            d1 += double(wp[r]) * vr;
            d2 += double(vp[r]) * vr;
          }
          tmp_t1[p] = Real(tau_d * d1);
          tmp_t2[p] = Real(tau_d * d2);
        }
        for (size_t p = 0; p < j; ++p) {
          const Real* vp = v_panel.data() + p * rem + sub_start;
          const Real* wp = w_panel.data() + p * rem + sub_start;
          const Real t1 = tmp_t1[p], t2 = tmp_t2[p];
          for (size_t r = 0; r < m_sub; ++r) wj_sub[r] -= vp[r] * t1 + wp[r] * t2;
        }
      }

      double wv = 0.0;
      for (size_t r = 0; r < m_sub; ++r) wv += double(wj_sub[r]) * double(vj[sub_start + r]);
      const Real shift = Real(-0.5 * tau_d * wv);
      for (size_t r = 0; r < m_sub; ++r) wj_sub[r] += shift * vj[sub_start + r];
    }

    if (has_trailing && rem > nb) {
      const size_t tr_n = rem - nb;
      const int nbi = int(nb), remi = int(rem), ldai = int(lda);
      Real* a_tr = a + (k0 + nb) + (k0 + nb) * lda;
      const Real* v_tr = v_panel.data() + nb;
      const Real* w_tr = w_panel.data() + nb;
      const size_t tiles = (tr_n + syr2k_tile - 1) / syr2k_tile;
      struct Tile { size_t tr, tc; };
      std::vector<Tile> tasks;
      tasks.reserve((tiles * (tiles + 1)) / 2);
      for (size_t tc = 0; tc < tr_n; tc += syr2k_tile) {
        for (size_t tr = tc; tr < tr_n; tr += syr2k_tile) tasks.push_back({tr, tc});
      }
      auto run_tile = [&](size_t idx) {
        const size_t tr = tasks[idx].tr, tc = tasks[idx].tc;
        const size_t mr = std::min(syr2k_tile, tr_n - tr);
        const size_t nc = std::min(syr2k_tile, tr_n - tc);
        const int mri = int(mr), nci = int(nc);
        if (tr > tc) {
          Real* dst = a_tr + tr + tc * lda;
          call_gemm('N', 'T', mri, nci, nbi, Real(-1), v_tr + tr, remi, w_tr + tc, remi, Real(1), dst, ldai);
          call_gemm('N', 'T', mri, nci, nbi, Real(-1), w_tr + tr, remi, v_tr + tc, remi, Real(1), dst, ldai);
        } else {
          Real local_diag[syr2k_tile * syr2k_tile];
          call_gemm('N', 'T', mri, nci, nbi, Real(-1), v_tr + tr, remi, w_tr + tc, remi, Real(0), local_diag, mri);
          call_gemm('N', 'T', mri, nci, nbi, Real(-1), w_tr + tr, remi, v_tr + tc, remi, Real(1), local_diag, mri);
          Real* dst = a_tr + tr + tc * lda;
          for (size_t jj = 0; jj < nc; ++jj) {
            for (size_t ii = jj; ii < mr; ++ii) dst[ii + jj * lda] += local_diag[ii + jj * mr];
          }
        }
      };
      if (!in_parallel() && tasks.size() > 1 && tr_n >= 128) {
        parallel_for_dynamic(tasks.size(), 1, run_tile);
      } else {
        for (size_t idx = 0; idx < tasks.size(); ++idx) run_tile(idx);
      }
    }

    k0 += nb;
  }

  diag[n - 1] = double(a[(n - 1) + (n - 1) * lda]);
}

// Small-matrix / eigenvalues-only implicit QL with Wilkinson shift (base case for divide-and-conquer).
int tql_tridiag(size_t n, double* d, double* e, bool compute_z, double* z, size_t ldz) {
  if (n == 0) return 0;
  if (compute_z) {
    for (size_t j = 0; j < n; ++j) {
      std::memset(z + j * ldz, 0, n * sizeof(double));
      z[j + j * ldz] = 1.0;
    }
  }
  if (n == 1) return 0;
  e[n - 1] = 0.0;

  constexpr int max_iter = 120;
  const double eps = std::numeric_limits<double>::epsilon();
  double anorm = 0.0;
  for (size_t i = 0; i < n; ++i) anorm = std::max(anorm, std::abs(d[i]) + (i + 1 < n ? std::abs(e[i]) : 0.0));
  if (anorm == 0.0) return 0;
  const double zero_tol = 32.0 * eps * anorm;

  for (size_t l = 0; l < n; ++l) {
    int iter = 0;
    while (true) {
      size_t m = l;
      for (; m + 1 < n; ++m) {
        const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
        const double thresh = (dd <= zero_tol) ? zero_tol : (eps * dd);
        if (std::abs(e[m]) <= thresh) break;
      }
      if (m == l) break;
      if (++iter > max_iter) return int(l + 1);

      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
      double s = 1.0, c = 1.0, p = 0.0;

      for (size_t i = m; i-- > l;) {
        const double f = s * e[i];
        const double b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0.0) {
          d[i + 1] -= p;
          e[m] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;

        if (compute_z) {
          double* zi = z + i * ldz;
          double* zip1 = z + (i + 1) * ldz;
          for (size_t row = 0; row < n; ++row) {
            const double a = zi[row], h = zip1[row];
            zip1[row] = s * a + c * h;
            zi[row] = c * a - s * h;
          }
        }
      }
      if (r == 0.0) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
  return 0;
}

// Solve the secular equation: 1 + rho * sum_{j=0}^{k-1} w[j] / (delta[j] - lambda) = 0, with rho > 0, w[j] > 0,
// and strictly increasing delta[0] < delta[1] < ... < delta[k-1]. Returns shifted root `tau` relative to `orig`
// (either delta[idx] or delta[idx+1]), plus `lambda = orig + tau` and exact `(delta[j] - lambda)` differences.
// Roots next to a pole need `tau` to full relative precision: z_hat scales with sqrt(tau), so an absolute tolerance
// would leave sqrt(eps)-sized eigenvector residuals.
double solve_secular_root(size_t k, size_t idx, double rho, const double* delta, const double* w, double w_sum,
                          double& origin_out) {
  const double eps = std::numeric_limits<double>::epsilon();
  constexpr int max_iter = 128;
  const auto bracket_converged = [eps](double lo, double hi) {
    return hi - lo <= 4.0 * eps * std::min(std::abs(lo), std::abs(hi));
  };

  if (idx + 1 == k) {
    // Uppermost root in (delta[k-1], delta[k-1] + rho * w_sum). Origin is delta[k-1], tau > 0.
    origin_out = delta[k - 1];
    double lo = 0.0;
    double hi = rho * w_sum;
    // Tight initial guess from two-term upper bound.
    double tau = (k == 1) ? rho * w[0] : 0.5 * hi;
    if (k == 1) return tau;
    for (int iter = 0; iter < max_iter; ++iter) {
      double f = 1.0, df = 0.0;
      for (size_t j = 0; j < k; ++j) {
        const double diff = (delta[j] - origin_out) - tau;
        const double term = w[j] / diff;
        f += rho * term;
        df += rho * (term / diff);
      }
      if (f > 0.0) hi = tau;
      else lo = tau;
      if (std::abs(f) <= 16.0 * eps * (1.0 + std::abs(f - 1.0)) || bracket_converged(lo, hi)) break;
      // Rational step on the rightmost pole delta[k-1]: f(t) ~ a - b / t matched to f and df (safeguarded).
      const double a = f + df * tau;
      double next = (a > 0.0) ? (df * tau * tau / a) : 0.5 * (lo + hi);
      if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
      tau = next;
    }
    return tau;
  }

  // Interior root in (delta[idx], delta[idx+1]).
  const double gap = delta[idx + 1] - delta[idx];
  const double mid_val = 0.5 * gap;
  // Evaluate f at midpoint relative to delta[idx] to choose which pole is closer.
  double f_mid = 1.0;
  for (size_t j = 0; j < k; ++j) f_mid += rho * w[j] / ((delta[j] - delta[idx]) - mid_val);

  // If f_mid >= 0, root lies in (delta[idx], mid) -> origin = delta[idx], tau in (0, mid_val].
  // If f_mid <  0, root lies in (mid, delta[idx+1]) -> origin = delta[idx+1], tau in [-mid_val, 0).
  const bool left_half = (f_mid >= 0.0);
  origin_out = left_half ? delta[idx] : delta[idx + 1];
  double lo = left_half ? 0.0 : -mid_val;
  double hi = left_half ? mid_val : 0.0;

  // Smaller root of c t^2 - a t + b = 0, written to avoid cancellation. Requires a real discriminant and c != 0.
  const auto quadratic_root = [](double a, double b, double c, double disc) {
    const double sq = std::sqrt(disc);
    return (a <= 0.0) ? ((a - sq) / (2.0 * c)) : ((2.0 * b) / (a + sq));
  };

  // Start from the two enclosing poles with every other term frozen at the midpoint.
  double tau = 0.5 * (lo + hi);
  {
    const double p0 = rho * w[idx], p1 = rho * w[idx + 1];
    const double c = f_mid + (p0 - p1) / mid_val;
    const double a = (left_half ? c * gap : -c * gap) + p0 + p1;
    const double b = left_half ? p0 * gap : -p1 * gap;
    const double disc = a * a - 4.0 * b * c;
    if (disc >= 0.0 && c != 0.0) {
      const double guess = quadratic_root(a, b, c, disc);
      if (guess > lo && guess < hi) tau = guess;
    }
  }

  const double d0 = delta[idx] - origin_out;
  const double d1 = delta[idx + 1] - origin_out;

  for (int iter = 0; iter < max_iter; ++iter) {
    double psi = 0.0, dpsi = 0.0;  // j <= idx
    double phi = 0.0, dphi = 0.0;  // j > idx
    for (size_t j = 0; j <= idx; ++j) {
      const double diff = (delta[j] - origin_out) - tau;
      const double term = w[j] / diff;
      psi += rho * term;
      dpsi += rho * (term / diff);
    }
    for (size_t j = idx + 1; j < k; ++j) {
      const double diff = (delta[j] - origin_out) - tau;
      const double term = w[j] / diff;
      phi += rho * term;
      dphi += rho * (term / diff);
    }
    const double f = 1.0 + psi + phi;
    const double df = dpsi + dphi;
    if (f > 0.0) hi = tau;
    else lo = tau;
    const double f_scale = 1.0 + std::abs(psi) + std::abs(phi);
    if (std::abs(f) <= 16.0 * eps * f_scale || bracket_converged(lo, hi)) break;

    // Two-pole rational interpolation (Borges-Gragg / Li 1994): approximate f(t) = c1/(d0-t) + c2/(d1-t) + c3.
    const double t0 = d0 - tau;
    const double t1 = d1 - tau;
    const double a = (t0 + t1) * f - t0 * t1 * df;
    const double b = t0 * t1 * f;
    const double c = f - t0 * dpsi - t1 * dphi;
    double step = 0.0;
    const double disc = a * a - 4.0 * b * c;
    if (disc >= 0.0 && c != 0.0) {
      step = quadratic_root(a, b, c, disc);
    } else if (df > 0.0) {
      step = -f / df;
    } else {
      step = 0.5 * (lo + hi) - tau;
    }
    double next = tau + step;
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    tau = next;
  }
  return tau;
}

// Cuppen Divide-and-Conquer for symmetric tridiagonal matrix (d[0..n-1], e[0..n-2]).
// Writes sorted eigenvalues into `d` and orthogonal eigenvectors into `q` (n x n, column-major, in Real precision).
template <class Real>
int stedc_tridiag(size_t n, double* d, double* e, std::vector<Real>& q) {
  constexpr size_t base_limit = 32;
  if (n <= base_limit) {
    std::vector<double> qd(n * n);
    const int err = tql_tridiag(n, d, e, true, qd.data(), n);
    if (err != 0) return err;
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
    std::vector<double> d_sorted(n);
    q.resize(n * n);
    for (size_t j = 0; j < n; ++j) {
      d_sorted[j] = d[order[j]];
      const double* src = qd.data() + order[j] * n;
      Real* dst = q.data() + j * n;
      for (size_t i = 0; i < n; ++i) dst[i] = Real(src[i]);
    }
    std::memcpy(d, d_sorted.data(), n * sizeof(double));
    return 0;
  }

  const size_t n1 = n / 2;
  const size_t n2 = n - n1;
  const double beta = e[n1 - 1];
  const double rho = std::abs(beta);
  const double sign = (beta >= 0.0) ? 1.0 : -1.0;

  if (rho == 0.0) {
    std::vector<Real> q1, q2;
    int err = stedc_tridiag(n1, d, e, q1);
    if (err) return err;
    err = stedc_tridiag(n2, d + n1, e + n1, q2);
    if (err) return err;
    // Merge already-sorted halves.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
    std::vector<double> d_sorted(n);
    q.assign(n * n, Real(0));
    for (size_t j = 0; j < n; ++j) {
      const size_t src_idx = order[j];
      d_sorted[j] = d[src_idx];
      if (src_idx < n1) std::memcpy(q.data() + j * n, q1.data() + src_idx * n1, n1 * sizeof(Real));
      else std::memcpy(q.data() + n1 + j * n, q2.data() + (src_idx - n1) * n2, n2 * sizeof(Real));
    }
    std::memcpy(d, d_sorted.data(), n * sizeof(double));
    return 0;
  }

  d[n1 - 1] -= rho;
  d[n1] -= rho;

  std::vector<Real> q1, q2;
  int err = stedc_tridiag(n1, d, e, q1);
  if (err) return err;
  err = stedc_tridiag(n2, d + n1, e + n1, q2);
  if (err) return err;

  // Coupling vector z = [last row of Q1, sign * first row of Q2].
  std::vector<double> z_raw(n);
  for (size_t j = 0; j < n1; ++j) z_raw[j] = double(q1[(n1 - 1) + j * n1]);
  for (size_t j = 0; j < n2; ++j) z_raw[n1 + j] = sign * double(q2[0 + j * n2]);

  // Sort combined eigenvalues ascending (merge two sorted halves in O(n)).
  std::vector<size_t> perm(n);
  {
    size_t i1 = 0, i2 = 0, p = 0;
    while (i1 < n1 && i2 < n2) perm[p++] = (d[i1] <= d[n1 + i2]) ? i1++ : (n1 + i2++);
    while (i1 < n1) perm[p++] = i1++;
    while (i2 < n2) perm[p++] = n1 + i2++;
  }

  std::vector<double> d_sort(n), z_sort(n);
  double max_d = 0.0, max_z = 0.0;
  for (size_t i = 0; i < n; ++i) {
    d_sort[i] = d[perm[i]];
    z_sort[i] = z_raw[perm[i]];
    max_d = std::max(max_d, std::abs(d_sort[i]));
    max_z = std::max(max_z, std::abs(z_sort[i]));
  }

  const double eps = std::numeric_limits<double>::epsilon();
  const double scale = std::max(max_d, rho * max_z * max_z);
  if (scale == 0.0) {
    std::fill_n(d, n, 0.0);
    q.assign(n * n, Real(0));
    for (size_t i = 0; i < n; ++i) q[i + i * n] = Real(1);
    return 0;
  }
  const double tol = 8.0 * eps * scale;

  // Build dense permuted Q_work (n x n) only for columns that undergo Givens deflation, or keep Q1/Q2 compact!
  // Keeping track of deflated Givens rotations lets us separate active vs deflated columns cleanly:
  // Any Givens rotation between two columns mixes them into `q_rot` if they came from different halves;
  // simpler and cache-clean: build `q_perm` (n x n) in Real precision? Wait: keeping Q1 (n1 x k1) and Q2 (n2 x k2)
  // separate cuts the GEMM flops in HALF (2x speedup!) unless a cross-half Givens rotation mixes them.
  // So we track column origin: 0 = Q1, 1 = Q2, 2 = mixed (full column stored in `q_mixed`).
  struct ColRef {
    uint8_t kind;   // 0: Q1[idx], 1: Q2[idx], 2: q_mixed[idx]
    uint32_t idx;
  };
  std::vector<ColRef> col_ref(n);
  for (size_t i = 0; i < n; ++i) {
    if (perm[i] < n1) col_ref[i] = {0, uint32_t(perm[i])};
    else col_ref[i] = {1, uint32_t(perm[i] - n1)};
  }
  std::vector<Real> q_mixed;  // columns of length n

  auto promote_mixed = [&](size_t pos) -> Real* {
    if (col_ref[pos].kind == 2) return q_mixed.data() + size_t(col_ref[pos].idx) * n;
    const uint32_t new_id = uint32_t(q_mixed.size() / n);
    q_mixed.resize(q_mixed.size() + n, Real(0));
    Real* dst = q_mixed.data() + size_t(new_id) * n;
    if (col_ref[pos].kind == 0) std::memcpy(dst, q1.data() + size_t(col_ref[pos].idx) * n1, n1 * sizeof(Real));
    else std::memcpy(dst + n1, q2.data() + size_t(col_ref[pos].idx) * n2, n2 * sizeof(Real));
    col_ref[pos] = {2, new_id};
    return dst;
  };

  // Deflation pass: zero small z_i and merge close eigenvalues via Givens rotations.
  std::vector<size_t> active, deflated;
  active.reserve(n);
  deflated.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (rho * std::abs(z_sort[i]) <= tol) {
      deflated.push_back(i);
      continue;
    }
    if (!active.empty() && (d_sort[i] - d_sort[active.back()]) <= tol) {
      const size_t prev = active.back();
      const double zi = z_sort[prev], zj = z_sort[i];
      const double r = std::hypot(zi, zj);
      const double c = zj / r;
      const double s = -zi / r;
      // Rotate [col_prev, col_i] by [[c, -s], [s, c]] so z_prev' = c*zi + s*zj = 0 and z_i' = -s*zi + c*zj = r.
      const Real cr = Real(c), sr = Real(s);
      if (col_ref[prev].kind == 0 && col_ref[i].kind == 0) {
        Real* a = q1.data() + size_t(col_ref[prev].idx) * n1;
        Real* b = q1.data() + size_t(col_ref[i].idx) * n1;
        for (size_t row = 0; row < n1; ++row) {
          const Real va = a[row], vb = b[row];
          a[row] = cr * va + sr * vb;
          b[row] = -sr * va + cr * vb;
        }
      } else if (col_ref[prev].kind == 1 && col_ref[i].kind == 1) {
        Real* a = q2.data() + size_t(col_ref[prev].idx) * n2;
        Real* b = q2.data() + size_t(col_ref[i].idx) * n2;
        for (size_t row = 0; row < n2; ++row) {
          const Real va = a[row], vb = b[row];
          a[row] = cr * va + sr * vb;
          b[row] = -sr * va + cr * vb;
        }
      } else {
        // Note: second promote_mixed may reallocate q_mixed, so obtain indices first!
        promote_mixed(prev);
        promote_mixed(i);
        Real* a = q_mixed.data() + size_t(col_ref[prev].idx) * n;
        Real* b = q_mixed.data() + size_t(col_ref[i].idx) * n;
        for (size_t row = 0; row < n; ++row) {
          const Real va = a[row], vb = b[row];
          a[row] = cr * va + sr * vb;
          b[row] = -sr * va + cr * vb;
        }
      }
      z_sort[prev] = 0.0;
      z_sort[i] = r;
      deflated.push_back(prev);
      active.back() = i;
    } else {
      active.push_back(i);
    }
  }

  const size_t k = active.size();
  std::vector<double> d_new(n);
  std::vector<Real> q_new(n * n, Real(0));

  // Copy deflated eigenvalues and columns into q_new[:, k..n-1] first so q1/q2/q_mixed can be freed early.
  for (size_t idx = 0; idx < deflated.size(); ++idx) {
    const size_t pos = deflated[idx];
    d_new[k + idx] = d_sort[pos];
    const auto ref = col_ref[pos];
    Real* dst = q_new.data() + (k + idx) * n;
    if (ref.kind == 0) std::memcpy(dst, q1.data() + size_t(ref.idx) * n1, n1 * sizeof(Real));
    else if (ref.kind == 1) std::memcpy(dst + n1, q2.data() + size_t(ref.idx) * n2, n2 * sizeof(Real));
    else std::memcpy(dst, q_mixed.data() + size_t(ref.idx) * n, n * sizeof(Real));
  }

  if (k > 0) {
    std::vector<double> delta(k), z_act(k), w(k);
    double w_sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
      delta[i] = d_sort[active[i]];
      z_act[i] = z_sort[active[i]];
      w[i] = z_act[i] * z_act[i];
      w_sum += w[i];
    }

    // Solve k independent secular equations in parallel.
    std::vector<double> origins(k), taus(k), inv_norms(k);
    parallel_for(k, [&](size_t j) {
      double orig = 0.0;
      const double tau = solve_secular_root(k, j, rho, delta.data(), w.data(), w_sum, orig);
      origins[j] = orig;
      taus[j] = tau;
      d_new[j] = orig + tau;
    }, k >= 64 ? 0 : 1);

    // Gu-Eisenstat exact z_hat[i] (log-sum-exp product guarantees zero overflow/underflow for any k).
    std::vector<double> z_hat(k);
    parallel_for(k, [&](size_t i) {
      double log_prod = std::log(std::max(1e-300, (origins[i] - delta[i]) + taus[i]));
      for (size_t j = 0; j < k; ++j) {
        if (j == i) continue;
        const double num = std::abs((origins[j] - delta[i]) + taus[j]);
        const double den = std::abs(delta[j] - delta[i]);
        log_prod += std::log(std::max(1e-300, num / den));
      }
      z_hat[i] = std::copysign(std::sqrt(std::exp(log_prod) / rho), z_act[i]);
    }, k >= 64 ? 0 : 1);

    // Precompute column normalization factors once so U strips can be streamed one origin at a time.
    parallel_for(k, [&](size_t j) {
      double norm2 = 0.0;
      const double orig_j = origins[j], tau_j = taus[j];
      for (size_t i = 0; i < k; ++i) {
        const double val = z_hat[i] / ((delta[i] - orig_j) - tau_j);
        norm2 += val * val;
      }
      inv_norms[j] = (norm2 > 0.0) ? (1.0 / std::sqrt(norm2)) : 0.0;
    }, k >= 64 ? 0 : 1);

    // Partition active columns by origin (0=Q1, 1=Q2, 2=mixed) so GEMM exploits block-diagonal structure.
    std::vector<size_t> rows_q1, rows_q2, rows_mix;
    rows_q1.reserve(k); rows_q2.reserve(k); rows_mix.reserve(k);
    for (size_t i = 0; i < k; ++i) {
      const auto kind = col_ref[active[i]].kind;
      if (kind == 0) rows_q1.push_back(i);
      else if (kind == 1) rows_q2.push_back(i);
      else rows_mix.push_back(i);
    }

    // Stream U in L2-friendly column strips and release each half's Q buffer immediately to minimize peak RSS.
    constexpr size_t u_strip_cols = 128;
    std::vector<Real> u_strip;
    auto multiply_origin = [&](const std::vector<size_t>& row_ids, size_t m_rows, Real* q_src, size_t q_src_ld,
                               Real* q_dst, Real beta_val) {
      const size_t k_part = row_ids.size();
      if (k_part == 0) return;
      std::vector<Real> q_act(m_rows * k_part);
      for (size_t r = 0; r < k_part; ++r) {
        std::memcpy(q_act.data() + r * m_rows, q_src + size_t(col_ref[active[row_ids[r]]].idx) * q_src_ld,
                    m_rows * sizeof(Real));
      }
      for (size_t j0 = 0; j0 < k; j0 += u_strip_cols) {
        const size_t jb = std::min(u_strip_cols, k - j0);
        u_strip.resize(k_part * jb);
        parallel_for(jb, [&](size_t jj) {
          const size_t j = j0 + jj;
          const double orig_j = origins[j], tau_j = taus[j], inv_n = inv_norms[j];
          Real* col = u_strip.data() + jj * k_part;
          for (size_t r = 0; r < k_part; ++r) {
            const size_t i = row_ids[r];
            col[r] = Real((z_hat[i] / ((delta[i] - orig_j) - tau_j)) * inv_n);
          }
        }, jb >= 32 && k_part >= 32 ? 0 : 1);
        call_gemm('N', 'N', int(m_rows), int(jb), int(k_part), Real(1), q_act.data(), int(m_rows), u_strip.data(),
                  int(k_part), beta_val, q_dst + j0 * n, int(n));
      }
    };

    if (!rows_q1.empty()) {
      multiply_origin(rows_q1, n1, q1.data(), n1, q_new.data(), Real(0));
    }
    q1 = {};
    if (!rows_q2.empty()) {
      multiply_origin(rows_q2, n2, q2.data(), n2, q_new.data() + n1, Real(0));
    }
    q2 = {};
    if (!rows_mix.empty()) {
      multiply_origin(rows_mix, n, q_mixed.data(), n, q_new.data(), Real(1));
    }
    q_mixed = {};
  } else {
    q1 = {};
    q2 = {};
    q_mixed = {};
  }

  // Final ascending sort in-place via cycle permutation (avoids allocating a second n x n eigenvector matrix).
  std::vector<size_t> final_order(n);
  std::iota(final_order.begin(), final_order.end(), size_t(0));
  std::sort(final_order.begin(), final_order.end(), [&](size_t a, size_t b) { return d_new[a] < d_new[b]; });
  for (size_t j = 0; j < n; ++j) d[j] = d_new[final_order[j]];

  std::vector<uint8_t> visited(n, 0);
  std::vector<Real> tmp_col(n);
  for (size_t start = 0; start < n; ++start) {
    if (visited[start] || final_order[start] == start) {
      visited[start] = 1;
      continue;
    }
    std::memcpy(tmp_col.data(), q_new.data() + start * n, n * sizeof(Real));
    size_t cur = start;
    while (true) {
      visited[cur] = 1;
      const size_t next = final_order[cur];
      if (next == start) {
        std::memcpy(q_new.data() + cur * n, tmp_col.data(), n * sizeof(Real));
        break;
      }
      std::memcpy(q_new.data() + cur * n, q_new.data() + next * n, n * sizeof(Real));
      cur = next;
    }
  }
  q = std::move(q_new);
  return 0;
}

// Apply in-place Householder reflectors stored in strictly lower triangle of `a` in reverse panel order to Z (n x kept)
// via compact WY: H_0 H_1 ... H_{nb-1} = I - V * T * V^T, reusing one panel scratch buffer across all panels.
template <class Real>
void apply_householder_inplace(const Real* a, size_t lda, const std::vector<Real>& tau_all,
                               const std::vector<std::pair<size_t, size_t>>& panel_ranges, size_t n, size_t kept,
                               std::vector<Real>& z) {
  if (kept == 0 || panel_ranges.empty()) return;
  std::vector<Real> v_panel, t_mat, w_mat, w2_mat;

  for (size_t pi = panel_ranges.size(); pi-- > 0;) {
    const size_t k0 = panel_ranges[pi].first;
    const size_t nb = panel_ranges[pi].second;
    const size_t rem = n - k0;
    if (nb == 0) continue;

    v_panel.assign(rem * nb, Real(0));
    for (size_t j = 0; j < nb; ++j) {
      if (tau_all[k0 + j] == Real(0)) continue;
      Real* vj = v_panel.data() + j * rem;
      vj[j + 1] = Real(1);
      if (j + 2 < rem) {
        const Real* a_col = a + (k0 + j) * lda + k0;
        std::memcpy(vj + j + 2, a_col + j + 2, (rem - (j + 2)) * sizeof(Real));
      }
    }

    t_mat.assign(nb * nb, Real(0));
    for (size_t j = 0; j < nb; ++j) {
      const Real tau_j = tau_all[k0 + j];
      if (tau_j == Real(0)) continue;
      const Real* vj = v_panel.data() + j * rem;
      for (size_t p = 0; p < j; ++p) {
        if (tau_all[k0 + p] == Real(0)) continue;
        const Real* vp = v_panel.data() + p * rem;
        double dot = 0.0;
        for (size_t r = j + 1; r < rem; ++r) dot += double(vp[r]) * double(vj[r]);
        t_mat[p + j * nb] = Real(-double(tau_j) * dot);
      }
      for (size_t r = 0; r < j; ++r) {
        double sum = 0.0;
        for (size_t c = r; c < j; ++c) sum += double(t_mat[r + c * nb]) * double(t_mat[c + j * nb]);
        t_mat[r + j * nb] = Real(sum);
      }
      t_mat[j + j * nb] = tau_j;
    }

    w_mat.resize(nb * kept);
    w2_mat.resize(nb * kept);
    Real* z_sub = z.data() + k0;
    call_gemm('T', 'N', int(nb), int(kept), int(rem), Real(1), v_panel.data(), int(rem), z_sub, int(n), Real(0),
              w_mat.data(), int(nb));
    call_gemm('N', 'N', int(nb), int(kept), int(nb), Real(1), t_mat.data(), int(nb), w_mat.data(), int(nb), Real(0),
              w2_mat.data(), int(nb));
    call_gemm('N', 'N', int(rem), int(kept), int(nb), Real(-1), v_panel.data(), int(rem), w2_mat.data(), int(nb),
              Real(1), z_sub, int(n));
  }
}

template <class Real>
void syev_impl(bool compute_z, bool lower, size_t n, Real* a, size_t lda, Real* w_out, Real* z_out, size_t ldz,
               size_t first_idx, size_t last_idx, int* m_found, int* info) {
  *info = 0;
  if (m_found) *m_found = 0;
  if (n == 0) return;

  std::vector<double> diag, subdiag;
  std::vector<Real> tau_all;
  std::vector<std::pair<size_t, size_t>> panel_ranges;
  tridiagonalize_lower_inplace(a, lda, n, lower, diag, subdiag, tau_all, panel_ranges);

  if (!compute_z) {
    const int err = tql_tridiag(n, diag.data(), subdiag.data(), false, nullptr, 0);
    if (err != 0) {
      *info = err;
      return;
    }
    std::sort(diag.begin(), diag.end());
    const size_t kept = last_idx - first_idx;
    for (size_t p = 0; p < kept; ++p) w_out[p] = Real(diag[first_idx + p]);
    if (m_found) *m_found = int(kept);
    return;
  }

  std::vector<Real> z_tri;
  const int err = stedc_tridiag<Real>(n, diag.data(), subdiag.data(), z_tri);
  if (err != 0) {
    *info = err;
    return;
  }

  const size_t kept = last_idx - first_idx;
  for (size_t p = 0; p < kept; ++p) w_out[p] = Real(diag[first_idx + p]);
  if (m_found) *m_found = int(kept);

  std::vector<Real> z_kept;
  if (first_idx == 0 && kept == n) {
    z_kept = std::move(z_tri);
  } else {
    z_kept.resize(n * kept);
    std::memcpy(z_kept.data(), z_tri.data() + first_idx * n, n * kept * sizeof(Real));
    z_tri = {};
  }

  apply_householder_inplace(a, lda, tau_all, panel_ranges, n, kept, z_kept);

  for (size_t p = 0; p < kept; ++p) {
    std::memcpy(z_out + p * ldz, z_kept.data() + p * n, n * sizeof(Real));
  }
}

}  // namespace

void native_dpotrf(const char* uplo, const int* n_ptr, double* a, const int* lda_ptr, int* info) {
  *info = 0;
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  if (is_lower(*uplo)) {
    for (size_t j = 0; j < n; ++j) {
      double diag = a[j + j * lda];
      for (size_t k = 0; k < j; ++k) {
        const double v = a[j + k * lda];
        diag -= v * v;
      }
      if (!(diag > 0.0) || !std::isfinite(diag)) {
        *info = int(j + 1);
        return;
      }
      const double ljj = std::sqrt(diag);
      a[j + j * lda] = ljj;
      const double inv = 1.0 / ljj;
      for (size_t i = j + 1; i < n; ++i) {
        double s = a[i + j * lda];
        for (size_t k = 0; k < j; ++k) s -= a[i + k * lda] * a[j + k * lda];
        a[i + j * lda] = s * inv;
      }
    }
  } else {
    for (size_t j = 0; j < n; ++j) {
      for (size_t i = 0; i < j; ++i) {
        double s = a[i + j * lda];
        for (size_t k = 0; k < i; ++k) s -= a[k + i * lda] * a[k + j * lda];
        a[i + j * lda] = s / a[i + i * lda];
      }
      double diag = a[j + j * lda];
      for (size_t k = 0; k < j; ++k) {
        const double v = a[k + j * lda];
        diag -= v * v;
      }
      if (!(diag > 0.0) || !std::isfinite(diag)) {
        *info = int(j + 1);
        return;
      }
      a[j + j * lda] = std::sqrt(diag);
    }
  }
}

void native_dtrtri(const char* uplo, const char* diag_c, const int* n_ptr, double* a, const int* lda_ptr, int* info) {
  *info = 0;
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  const bool unit = is_unit(*diag_c);
  if (is_lower(*uplo)) {
    for (size_t j = n; j-- > 0;) {
      double ajj = -1.0;
      if (!unit) {
        if (a[j + j * lda] == 0.0) {
          *info = int(j + 1);
          return;
        }
        a[j + j * lda] = 1.0 / a[j + j * lda];
        ajj = -a[j + j * lda];
      }
      if (j + 1 < n) {
        for (size_t i = n; i-- > j + 1;) {
          double sum = unit ? a[i + j * lda] : a[i + i * lda] * a[i + j * lda];
          for (size_t k = j + 1; k < i; ++k) sum += a[i + k * lda] * a[k + j * lda];
          a[i + j * lda] = ajj * sum;
        }
      }
    }
  } else {
    for (size_t j = 0; j < n; ++j) {
      double ajj = -1.0;
      if (!unit) {
        if (a[j + j * lda] == 0.0) {
          *info = int(j + 1);
          return;
        }
        a[j + j * lda] = 1.0 / a[j + j * lda];
        ajj = -a[j + j * lda];
      }
      for (size_t i = 0; i < j; ++i) {
        double sum = unit ? a[i + j * lda] : a[i + i * lda] * a[i + j * lda];
        for (size_t k = i + 1; k < j; ++k) sum += a[i + k * lda] * a[k + j * lda];
        a[i + j * lda] = ajj * sum;
      }
    }
  }
}

void native_dgeqrf(const int* m_ptr, const int* n_ptr, double* a, const int* lda_ptr, double* tau,
                   double* work, const int* lwork, int* info) {
  *info = 0;
  const size_t m = size_t(*m_ptr), n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  if (*lwork == -1) {
    work[0] = double(std::max<size_t>(1, n));
    return;
  }
  const size_t k = std::min(m, n);
  for (size_t j = 0; j < k; ++j) {
    double* col = a + j * lda;
    const size_t tail = m - j - 1;
    const double norm2 = tail ? dot_f64(col + j + 1, col + j + 1, tail) : 0.0;
    if (norm2 == 0.0) {
      tau[j] = 0.0;
      continue;
    }
    const double alpha = col[j];
    const double norm = std::hypot(alpha, std::sqrt(norm2));
    const double beta = -std::copysign(norm, alpha);
    const double tj = (beta - alpha) / beta;
    const double inv = 1.0 / (alpha - beta);
    tau[j] = tj;
    col[j] = beta;
    for (size_t i = j + 1; i < m; ++i) col[i] *= inv;

    for (size_t c = j + 1; c < n; ++c) {
      double* ac = a + c * lda;
      const double dot = ac[j] + dot_f64(col + j + 1, ac + j + 1, tail);
      const double w = tj * dot;
      ac[j] -= w;
      axpy_f64(-w, col + j + 1, ac + j + 1, tail);
    }
  }
}

void native_dorgqr(const int* m_ptr, const int* n_ptr, const int* k_ptr, double* a, const int* lda_ptr,
                   const double* tau, double* work, const int* lwork, int* info) {
  *info = 0;
  const size_t m = size_t(*m_ptr), n = size_t(*n_ptr), k = size_t(*k_ptr), lda = size_t(*lda_ptr);
  if (*lwork == -1) {
    work[0] = double(std::max<size_t>(1, n));
    return;
  }
  for (size_t j = k; j < n; ++j) {
    double* col = a + j * lda;
    std::memset(col, 0, m * sizeof(double));
    if (j < m) col[j] = 1.0;
  }
  for (size_t j = k; j-- > 0;) {
    double* col = a + j * lda;
    const double tj = tau[j];
    const size_t tail = m - j - 1;
    if (tj != 0.0 && tail > 0) {
      for (size_t c = j + 1; c < n; ++c) {
        double* ac = a + c * lda;
        const double dot = ac[j] + dot_f64(col + j + 1, ac + j + 1, tail);
        const double w = tj * dot;
        ac[j] -= w;
        axpy_f64(-w, col + j + 1, ac + j + 1, tail);
      }
    }
    if (j > 0) std::memset(col, 0, j * sizeof(double));
    col[j] = 1.0 - tj;
    for (size_t i = j + 1; i < m; ++i) col[i] *= -tj;
  }
}

void native_dsyevd(const char* jobz, const char* uplo, const int* n_ptr, double* a, const int* lda_ptr,
                   double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info) {
  if (*lwork == -1 || *liwork == -1) {
    work[0] = 1.0;
    iwork[0] = 1;
    *info = 0;
    return;
  }
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  syev_impl<double>(want_vectors(*jobz), is_lower(*uplo), n, a, lda, w, a, lda, 0, n, nullptr, info);
}

void native_ssyevd(const char* jobz, const char* uplo, const int* n_ptr, float* a, const int* lda_ptr,
                   float* w, float* work, const int* lwork, int* iwork, const int* liwork, int* info) {
  if (*lwork == -1 || *liwork == -1) {
    work[0] = 1.0f;
    iwork[0] = 1;
    *info = 0;
    return;
  }
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr);
  syev_impl<float>(want_vectors(*jobz), is_lower(*uplo), n, a, lda, w, a, lda, 0, n, nullptr, info);
}

void native_dsyevr(const char* jobz, const char* range, const char* uplo, const int* n_ptr, double* a,
                   const int* lda_ptr, const double*, const double*, const int* il, const int* iu, const double*,
                   int* m_found, double* w, double* z, const int* ldz_ptr, int*,
                   double* work, const int* lwork, int* iwork, const int* liwork, int* info) {
  if (*lwork == -1 || *liwork == -1) {
    work[0] = 1.0;
    iwork[0] = 1;
    *info = 0;
    return;
  }
  const size_t n = size_t(*n_ptr), lda = size_t(*lda_ptr), ldz = size_t(*ldz_ptr);
  size_t first = 0, last = n;
  if (*range == 'I' || *range == 'i') {
    first = size_t(std::max(1, *il) - 1);
    last = size_t(std::min(int(n), *iu));
  }
  syev_impl<double>(want_vectors(*jobz), is_lower(*uplo), n, a, lda, w, z, ldz, first, last, m_found, info);
}

}  // namespace tq::tieredq_detail
