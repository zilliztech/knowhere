// Native C++20 BLAS/LAPACK routines (column-major Fortran ABI) replacing external OpenBLAS/LAPACK.
// Implements cache-blocked SIMD GEMM/SYRK, fused argmax/SQ8-decode GEMM, Cholesky, triangular inverse,
// Householder QR, and in-place blocked tridiagonalization + Cuppen divide-and-conquer symmetric eigensolvers.
#pragma once
#include <cstddef>
#include <cstdint>

namespace tq::tieredq_detail {

// BLAS-3 (src/tieredq_linalg_gemm.cpp)
void native_sgemm(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                  const float* alpha, const float* a, const int* lda, const float* b, const int* ldb,
                  const float* beta, float* c, const int* ldc);
void native_dgemm(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                  const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
                  const double* beta, double* c, const int* ldc);
void native_ssyrk(const char* uplo, const char* trans, const int* n, const int* k,
                  const float* alpha, const float* a, const int* lda,
                  const float* beta, float* c, const int* ldc);
void native_dsyrk(const char* uplo, const char* trans, const int* n, const int* k,
                  const double* alpha, const double* a, const int* lda,
                  const double* beta, double* c, const int* ldc);

// Fused BLAS-3 kernels (src/tieredq_linalg_gemm.cpp)
// Computes best_ids[j] = argmax_i (dot(a_i, b_j) - bias[i]) for row-major a (m x k) and b (n x k); ties keep lowest i.
void native_sgemm_tn_argmax(size_t m, size_t n, size_t k, const float* a, size_t lda,
                            const float* b, size_t ldb, const float* bias, uint32_t* best_ids);
// Computes column-major out (m x n) = A_sq8 * B^T with on-the-fly int8 -> float32 decode (code * scale + offset).
void native_sgemm_sq8_tn(size_t m, size_t n, size_t k, const int8_t* codes, size_t lda,
                         const float* scales, const float* offsets, const float* b, size_t ldb,
                         float* out, size_t ldc);

// LAPACK decompositions and symmetric eigensolvers (src/tieredq_linalg_lapack.cpp)
void native_dpotrf(const char* uplo, const int* n, double* a, const int* lda, int* info);
void native_dtrtri(const char* uplo, const char* diag, const int* n, double* a, const int* lda, int* info);
void native_dgeqrf(const int* m, const int* n, double* a, const int* lda, double* tau,
                   double* work, const int* lwork, int* info);
void native_dorgqr(const int* m, const int* n, const int* k, double* a, const int* lda, const double* tau,
                   double* work, const int* lwork, int* info);
void native_dsyevd(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
                   double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void native_ssyevd(const char* jobz, const char* uplo, const int* n, float* a, const int* lda,
                   float* w, float* work, const int* lwork, int* iwork, const int* liwork, int* info);
void native_dsyevr(const char* jobz, const char* range, const char* uplo, const int* n, double* a, const int* lda,
                   const double* vl, const double* vu, const int* il, const int* iu, const double* abstol,
                   int* m_found, double* w, double* z, const int* ldz, int* isuppz,
                   double* work, const int* lwork, int* iwork, const int* liwork, int* info);

}  // namespace tq::tieredq_detail
