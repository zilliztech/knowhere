// Shared fast-kernel selection for query execution and user-visible fallback diagnostics.
#pragma once
#include "tieredq_scan_int8.h"
namespace tq::tieredq_detail {
enum class FastScanBackend { scalar, neon, avx2, avx512 };
inline bool native_fast_scan_available() {
#if defined(__aarch64__) || defined(_M_ARM64)
  return true;
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  return (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) ||
      (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"));
#else
  return false;
#endif
}
inline bool fast_scan_available() { return native_fast_scan_available(); }
inline FastScanBackend fast_scan_backend(const FastScanCache&) {
#if defined(__aarch64__) || defined(_M_ARM64)
  return FastScanBackend::neon;
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
    return FastScanBackend::avx512;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) return FastScanBackend::avx2;
#endif
  return FastScanBackend::scalar;
}
} // namespace tq::tieredq_detail
