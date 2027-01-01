#pragma once
#include <cstddef>
#include <cmath>
#include <limits>

namespace tq::tieredq_detail {
constexpr std::size_t fast_range_prefix_tiers=4;
struct FastRangeBounds { float high,low,magnitude,allowance_scale; };

inline float range_round_up(double value) {
  const float converted=float(value);
  return double(converted)<value ? std::nextafter(converted,std::numeric_limits<float>::infinity()) : converted;
}
inline float range_round_down(double value) {
  const float converted=float(value);
  return double(converted)>value ? std::nextafter(converted,-std::numeric_limits<float>::infinity()) : converted;
}
} // namespace tq::tieredq_detail
