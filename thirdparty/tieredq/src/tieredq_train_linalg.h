// Training's BLAS/LAPACK routines: the linked ones, or a backend loaded at run time from TIEREDQ_BLAS.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "tieredq_profile.h"
#include "tieredq_train_covariance.h"
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

extern "C" {
void dgemm_(const char*,const char*,const int*,const int*,const int*,const double*,const double*,const int*,const double*,
            const int*,const double*,double*,const int*);
void dsyevd_(const char*,const char*,const int*,double*,const int*,double*,double*,const int*,int*,const int*,int*);
void ssyevd_(const char*,const char*,const int*,float*,const int*,float*,float*,const int*,int*,const int*,int*);
void dgeqrf_(const int*,const int*,double*,const int*,double*,double*,const int*,int*);
void dorgqr_(const int*,const int*,const int*,double*,const int*,const double*,double*,const int*,int*);
void dsyrk_(const char*,const char*,const int*,const int*,const double*,const double*,const int*,const double*,double*,const int*);
void ssyrk_(const char*,const char*,const int*,const int*,const float*,const float*,const int*,const float*,float*,const int*);
void sgemm_(const char*,const char*,const int*,const int*,const int*,const float*,const float*,const int*,const float*,
            const int*,const float*,float*,const int*);
}

namespace tq::tieredq_detail {
class TrainingLinalg {
 public:
  decltype(&dsyevd_) eigen=&dsyevd_;
  decltype(&ssyevd_) eigen_f32=&ssyevd_;
  decltype(&dgeqrf_) qr=&dgeqrf_;
  decltype(&dorgqr_) generate_q=&dorgqr_;
  decltype(&dsyrk_) syrk=&dsyrk_;
  decltype(&ssyrk_) syrk_f32=&ssyrk_;
  decltype(&sgemm_) gemm=&sgemm_;
  decltype(&dgemm_) covariance_gemm=&dgemm_;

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
  // syrk accumulated over row chunks: fill(r0, n, out) writes centered rows [r0, r0 + n) row-major, so no rows x d
  // copy of the sample exists.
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

  // Each worker accumulates a disjoint lower-triangular tile with single-threaded BLAS.
  template<class Fill> std::vector<double> covariance_parallel(int dimensions,size_t rows,Fill fill) const {
    constexpr size_t chunk_rows=1024, tile_dimensions=128;
    std::vector<double> result(size_t(dimensions)*dimensions,0),chunk(std::min(rows,chunk_rows)*dimensions);
    const char normal='N',transpose='T'; const double alpha=1.0/double(rows-1),one=1;
    const size_t tiles=(size_t(dimensions)+tile_dimensions-1)/tile_dimensions;
    for (size_t r0=0;r0<rows;r0+=chunk_rows) {
      const int n=int(std::min(chunk_rows,rows-r0));
      fill(r0,size_t(n),chunk.data());
#pragma omp parallel for schedule(dynamic)
      for (size_t task=0;task<tiles*tiles;++task) {
        const size_t row=(task%tiles)*tile_dimensions,col=(task/tiles)*tile_dimensions;
        if (row<col) continue;
        const int height=int(std::min(tile_dimensions,size_t(dimensions)-row));
        const int width=int(std::min(tile_dimensions,size_t(dimensions)-col));
        covariance_gemm(&normal,&transpose,&height,&width,&n,&alpha,chunk.data()+row,&dimensions,
                        chunk.data()+col,&dimensions,&one,result.data()+col*size_t(dimensions)+row,&dimensions);
      }
    }
    return result;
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
    static const TrainingLinalg selected=load();
    return selected;
  }

 private:
  static TrainingLinalg load() {
    TrainingLinalg result;
    const char* path=std::getenv("TIEREDQ_BLAS");
    if (!path || !*path) return result;
    const char* stage=std::getenv("TIEREDQ_BLAS_STAGE");
    const std::string selection=stage ? stage : "all";
    if (selection!="all" && selection!="covariance" && selection!="eigen" && selection!="qr" && selection!="gemm")
      throw std::runtime_error("TieredQ: BLAS stage must be all, covariance, eigen, qr or gemm");
#if defined(__unix__) || defined(__APPLE__)
    int flags=RTLD_NOW|RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
    flags|=RTLD_DEEPBIND;
#endif
    // The backend must use LP64 Fortran integers. Keep it loaded for the cached function pointers.
    void* handle=dlopen(path,flags);
    if (!handle) throw std::runtime_error(std::string("TieredQ: cannot load BLAS: ")+dlerror());
    try {
      result.eigen=symbol<decltype(result.eigen)>(handle,"dsyevd_");
      result.eigen_f32=symbol<decltype(result.eigen_f32)>(handle,"ssyevd_");
      result.qr=symbol<decltype(result.qr)>(handle,"dgeqrf_");
      result.generate_q=symbol<decltype(result.generate_q)>(handle,"dorgqr_");
      result.syrk=symbol<decltype(result.syrk)>(handle,"dsyrk_");
      result.syrk_f32=symbol<decltype(result.syrk_f32)>(handle,"ssyrk_");
      result.gemm=symbol<decltype(result.gemm)>(handle,"sgemm_");
      result.covariance_gemm=reinterpret_cast<decltype(result.covariance_gemm)>(dlsym(handle,"dgemm_"));
    } catch (...) { dlclose(handle); throw; }
    if (selection=="all") return result;
    if (selection!="covariance") { result.syrk=&dsyrk_; result.syrk_f32=&ssyrk_; result.covariance_gemm=&dgemm_; }
    if (selection!="eigen") { result.eigen=&dsyevd_; result.eigen_f32=&ssyevd_; }
    if (selection!="qr") { result.qr=&dgeqrf_; result.generate_q=&dorgqr_; }
    if (selection!="gemm") result.gemm=&sgemm_;
    return result;
#else
    throw std::runtime_error("TieredQ: dynamic BLAS is unavailable on this platform");
#endif
  }
#if defined(__unix__) || defined(__APPLE__)
  template<class Function> static Function symbol(void* handle,const char* name) {
    auto value=reinterpret_cast<Function>(dlsym(handle,name));
    if (!value) throw std::runtime_error(std::string("TieredQ: BLAS is missing ")+name);
    return value;
  }
#endif
};
} // namespace tq::tieredq_detail
