// Instruction-set selection shared by the native GEMM and LAPACK kernels.
// Production code always runs the best supported set; tests lower the limit to cover every kernel in one process.
#pragma once
#include <atomic>

namespace tq::tieredq_detail {

enum class LinalgIsa { scalar, neon, avx2, avx512 };

inline LinalgIsa detected_linalg_isa() {
  static const LinalgIsa detected = [] {
#if defined(__x86_64__) || defined(__i386__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return LinalgIsa::scalar;
    return __builtin_cpu_supports("avx512f") ? LinalgIsa::avx512 : LinalgIsa::avx2;
#elif defined(__aarch64__)
    return LinalgIsa::neon;
#else
    return LinalgIsa::scalar;
#endif
  }();
  return detected;
}

// Highest instruction set the kernels may use. Change it only while no linear algebra is running.
inline std::atomic<LinalgIsa>& linalg_isa_limit() {
  static std::atomic<LinalgIsa> limit{LinalgIsa::avx512};
  return limit;
}

inline bool linalg_isa_enabled(LinalgIsa isa) {
  return detected_linalg_isa() >= isa && linalg_isa_limit().load(std::memory_order_relaxed) >= isa;
}

}  // namespace tq::tieredq_detail
