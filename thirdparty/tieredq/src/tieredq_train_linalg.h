// Linear algebra dispatch shared across training, metric lifting, and query GEMMs.
// Backed entirely by TieredQ's native C++20 SIMD GEMM/SYRK and LAPACK decompositions (tieredq_linalg_native.h).
#pragma once
#include <algorithm>
#include <vector>
#include "tieredq_linalg_native.h"
#include "tieredq_parallel.h"
#include "tieredq_profile.h"
#include "tieredq_train_covariance.h"

namespace tq::tieredq_detail {
class TrainingLinalg {
 public:
  decltype(&native_dsyevd) eigen=&native_dsyevd;
  decltype(&native_ssyevd) eigen_f32=&native_ssyevd;
  decltype(&native_dsyevr) eigen_range=&native_dsyevr;
  decltype(&native_dgeqrf) qr=&native_dgeqrf;
  decltype(&native_dorgqr) generate_q=&native_dorgqr;
  decltype(&native_dsyrk) syrk=&native_dsyrk;
  decltype(&native_ssyrk) syrk_f32=&native_ssyrk;
  decltype(&native_sgemm) gemm=&native_sgemm;
  decltype(&native_dgemm) covariance_gemm=&native_dgemm;
  decltype(&native_dpotrf) cholesky=&native_dpotrf;
  decltype(&native_dtrtri) tri_inverse=&native_dtrtri;

  std::vector<double> covariance(const std::vector<double>& residual,const std::vector<double>& mean,
                                 int dimensions,int rows,StageProfile& profile) const {
    std::vector<double> centered(residual.size());
    for (int i=0;i<rows;++i) for (int j=0;j<dimensions;++j)
      centered[size_t(i)*dimensions+j]=residual[size_t(i)*dimensions+j]-mean[j];
    profile.mark("residual");
    return covariance_centered(centered,dimensions,rows);
  }

  // Up to this width the AVX-512 kernel covers covariance over the whole centered sample.
  static constexpr int small_covariance_dimensions=200;
  static bool small_covariance(int dimensions) {
#if defined(__x86_64__) || defined(__i386__)
    return dimensions<=small_covariance_dimensions && __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
  }

  template<class Fill> std::vector<double> covariance_chunked(int dimensions,size_t rows,Fill fill) const {
    constexpr size_t chunk_rows=1024;
    std::vector<double> result(size_t(dimensions)*dimensions,0),chunk(std::min(rows,chunk_rows)*dimensions);
    const char lower='L',normal='N'; const double alpha=1.0/double(rows-1),one=1;
    for (size_t r0=0;r0<rows;r0+=chunk_rows) {
      const int n=int(std::min(chunk_rows,rows-r0));
      fill(r0,size_t(n),chunk.data());
      syrk(&lower,&normal,&dimensions,&n,&alpha,chunk.data(),&dimensions,&one,result.data(),&dimensions);
    }
    return result;
  }

  // Adds alpha * sum x x^T of row-major rows to the lower triangle of result. Each worker owns disjoint tiles and
  // calls single-threaded GEMM inside the thread pool.
  template<class Real,class Gemm> static void accumulate_scatter(Gemm gemm,int dimensions,int rows,Real alpha,
                                                                 const Real* block,Real* result) {
    constexpr size_t tile_dimensions=128;
    const char normal='N',transpose='T'; const Real one=1;
    const size_t tiles=(size_t(dimensions)+tile_dimensions-1)/tile_dimensions;
    tieredq_detail::parallel_for_dynamic(tiles*tiles, 1, [&](size_t task) {
      const size_t row=(task%tiles)*tile_dimensions,col=(task/tiles)*tile_dimensions;
      if (row<col) return;
      const int height=int(std::min(tile_dimensions,size_t(dimensions)-row));
      const int width=int(std::min(tile_dimensions,size_t(dimensions)-col));
      gemm(&normal,&transpose,&height,&width,&rows,&alpha,block+row,&dimensions,block+col,&dimensions,
           &one,result+col*size_t(dimensions)+row,&dimensions);
    });
  }

  bool supports_worker_blas() const { return !in_parallel() && max_threads()>1; }
  bool supports_worker_dgemm() const { return !in_parallel() && max_threads()>1; }

  template<class Real,class Gemm,class Fill>
  static std::vector<Real> covariance_tiled(Gemm gemm,int dimensions,size_t rows,size_t chunk_rows,Fill fill) {
    std::vector<Real> result(size_t(dimensions)*dimensions,0),chunk(std::min(rows,chunk_rows)*dimensions);
    const Real alpha=Real(1)/Real(rows-1);
    for (size_t r0=0;r0<rows;r0+=chunk_rows) {
      const int n=int(std::min(chunk_rows,rows-r0));
      fill(r0,size_t(n),chunk.data());
      accumulate_scatter(gemm,dimensions,n,alpha,chunk.data(),result.data());
    }
    return result;
  }
  template<class Fill> std::vector<double> covariance_parallel(int dimensions,size_t rows,Fill fill) const {
    return covariance_tiled<double>(covariance_gemm,dimensions,rows,1024,fill);
  }
  template<class Fill> std::vector<float> covariance_parallel_f32(int dimensions,size_t rows,Fill fill) const {
    return covariance_tiled<float>(gemm,dimensions,rows,4096,fill);
  }

  template<class Fill> std::vector<float> covariance_chunked_f32(int dimensions,size_t rows,Fill fill) const {
    constexpr size_t chunk_rows=4096;
    std::vector<float> result(size_t(dimensions)*dimensions,0.0f),chunk(std::min(rows,chunk_rows)*dimensions);
    const char lower='L',normal='N'; const float alpha=1.0f/float(rows-1),one=1.0f;
    for (size_t r0=0;r0<rows;r0+=chunk_rows) {
      const int n=int(std::min(chunk_rows,rows-r0));
      fill(r0,size_t(n),chunk.data());
      syrk_f32(&lower,&normal,&dimensions,&n,&alpha,chunk.data(),&dimensions,&one,result.data(),&dimensions);
    }
    return result;
  }

  std::vector<double> covariance_centered(const std::vector<double>& centered,int dimensions,int rows) const {
#if defined(__x86_64__) || defined(__i386__)
    if (small_covariance(dimensions))
      return small_covariance_avx512(centered,dimensions,rows);
#endif
    std::vector<double> result(size_t(dimensions)*dimensions);
    const char lower='L',normal='N'; const double alpha=1.0/double(rows-1),zero=0;
    syrk(&lower,&normal,&dimensions,&rows,&alpha,centered.data(),&dimensions,&zero,result.data(),&dimensions);
    return result;
  }

  static const TrainingLinalg& get() {
    static const TrainingLinalg instance{};
    return instance;
  }
};
} // namespace tq::tieredq_detail
