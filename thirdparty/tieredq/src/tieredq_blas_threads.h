// BLAS thread control shared by build-time assignment and query-time GEMMs. OpenBLAS sizes its own thread pool;
// its OpenMP build runs a call's partitions on the caller's OpenMP team and, given more BLAS threads than that team
// has (e.g. after omp_set_num_threads(1)), spins forever waiting for the missing partitions.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <omp.h>
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

extern "C" void sgemm_(const char*,const char*,const int*,const int*,const int*,const float*,const float*,const int*,
                       const float*,const int*,const float*,float*,const int*);

namespace tq::tieredq_detail {
// Thread cap for the calling thread's multi-threaded BLAS calls, set per index call from its config (0: unset).
inline int& blas_thread_cap() {
  static thread_local int cap=0;
  return cap;
}
class BlasThreadCap {
 public:
  explicit BlasThreadCap(int cap): previous_(blas_thread_cap()) { if (cap>0) blas_thread_cap()=cap; }
  ~BlasThreadCap() { blas_thread_cap()=previous_; }
  BlasThreadCap(const BlasThreadCap&)=delete;
  BlasThreadCap& operator=(const BlasThreadCap&)=delete;
 private:
  int previous_;
};

// Thread count for BLAS calls made outside an OpenMP region: the config cap, else TIEREDQ_BLAS_THREADS, else
// OPENBLAS_NUM_THREADS, else the OpenMP thread count (so builds keep their thread budget).
inline int default_blas_threads() {
  if (blas_thread_cap()>0) return blas_thread_cap();
  for (const char* name : {"TIEREDQ_BLAS_THREADS","OPENBLAS_NUM_THREADS"}) {
    const char* value=std::getenv(name);
    const long parsed=value ? std::strtol(value,nullptr,10) : 0;
    if (parsed>0) return int(std::min<long>(parsed,std::numeric_limits<int>::max()));
  }
  return omp_get_max_threads();
}

// Threads for a query-time GEMM: never more than the caller's OpenMP team (see the file comment), one inside a
// parallel region.
inline int query_blas_threads() {
  return omp_in_parallel() ? 1 : std::max(1,std::min(default_blas_threads(),omp_get_max_threads()));
}

// Sets OpenBLAS's thread count for one scope (a no-op with other BLAS libraries). BlasThreads(1) keeps each call on
// its caller's thread, for GEMMs issued from inside an OpenMP parallel region.
class BlasThreads {
 public:
  explicit BlasThreads(int threads=default_blas_threads()) {
    const auto& api=openblas();
    if (!api.set || !api.get) return;
    set_=api.set;
    previous_=api.get();
    if (previous_!=threads) set_(threads); else set_=nullptr;
  }
  ~BlasThreads() { if (set_) set_(previous_); }
  BlasThreads(const BlasThreads&)=delete;
  BlasThreads& operator=(const BlasThreads&)=delete;
  static bool can_limit() {
    const auto& api=openblas();
    return api.set && api.get;
  }
 private:
  struct OpenBlasApi { void (*set)(int)=nullptr; int (*get)()=nullptr; };
  // Resolved once: per-query GEMMs construct a BlasThreads on every search call.
  static const OpenBlasApi& openblas() {
    static const OpenBlasApi api=[] {
      OpenBlasApi found;
#if defined(__unix__) || defined(__APPLE__)
      Dl_info info{};
      void* library=nullptr;
      if (dladdr(reinterpret_cast<const void*>(&sgemm_),&info) && info.dli_fname)
        library=dlopen(info.dli_fname,RTLD_LAZY|RTLD_LOCAL);
      void* scope=library ? library : RTLD_DEFAULT;
      found.set=reinterpret_cast<void(*)(int)>(dlsym(scope,"openblas_set_num_threads"));
      found.get=reinterpret_cast<int(*)()>(dlsym(scope,"openblas_get_num_threads"));
      if (library) dlclose(library);
#endif
      return found;
    }();
    return api;
  }
  void (*set_)(int)=nullptr;
  int previous_=1;
};
} // namespace tq::tieredq_detail
