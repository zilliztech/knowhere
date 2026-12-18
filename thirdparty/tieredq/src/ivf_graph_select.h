// Selection of the n smallest scores (unordered) for IVFGraphIndex queries, where candidate lists run to
// thousands: a threshold is estimated from every stride-th score with slack, the scores at or below it are gathered in
// one (AVX2 when available) pass, and the exact n are picked among those ~1.5 n survivors by an MSB radix select on
// order-preserving int32 keys. Falls back to selecting over everything when the sample threshold was too tight.
// Ties at the cut go to the lowest positions, so results are deterministic. Scores must not be NaN.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tq::ivf_graph {
struct SelectScratch {
  std::vector<int32_t> sample, keys;
  std::vector<uint32_t> positions, bucket;
};

namespace select_detail {
constexpr size_t stride = 17;       // prime: coprime to the cells per list, so chain-ordered cells sample evenly
constexpr size_t min_sampled = 512;  // below this, selecting over everything is cheapest
constexpr float slack = 1.5f;
constexpr size_t slack_rows = 8;
constexpr size_t lanes = 8;
constexpr size_t nth_cutoff = 96;  // radix passes stop at this many candidates

// Order-preserving int32 key of a float: a < b <=> key(a) < key(b) for non-NaN floats.
inline int32_t float_key(float value) {
  const auto bits = std::bit_cast<int32_t>(value);
  return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}
inline float key_float(int32_t key) { return std::bit_cast<float>(key ^ ((key >> 31) & 0x7FFFFFFF)); }

inline size_t positions_at_most_scalar(const float* scores, size_t count, float threshold, uint32_t* out) {
  size_t kept = 0;
  for (size_t i = 0; i < count; ++i) {
    out[kept] = uint32_t(i);
    kept += scores[i] <= threshold;
  }
  return kept;
}
#if defined(__x86_64__) || defined(__i386__)
// For each 8-lane mask: its set lanes packed to the front.
inline const std::array<std::array<uint32_t, lanes>, 256>& compress_table() {
  static const auto table = [] {
    std::array<std::array<uint32_t, lanes>, 256> t{};
    for (unsigned mask = 0; mask < 256; ++mask) {
      size_t k = 0;
      for (uint32_t lane = 0; lane < lanes; ++lane)
        if (mask >> lane & 1) t[mask][k++] = lane;
    }
    return t;
  }();
  return table;
}
// Whole groups of 8 scores only; the caller handles the tail.
__attribute__((target("avx2"))) inline size_t positions_at_most_avx2(const float* scores, size_t count,
                                                                     float threshold, uint32_t* out) {
  const auto& table = compress_table();
  const __m256 limit = _mm256_set1_ps(threshold);
  const __m256i lane_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  size_t kept = 0, i = 0;
  for (; i + lanes <= count; i += lanes) {
    const unsigned mask = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(scores + i), limit, _CMP_LE_OQ)));
    const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(table[mask].data()));
    const __m256i positions = _mm256_add_epi32(_mm256_permutevar8x32_epi32(lane_ids, order), _mm256_set1_epi32(int(i)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + kept), positions);
    kept += size_t(std::popcount(mask));
  }
  return kept;
}
#endif
// Positions i with scores[i] <= threshold, ascending (out needs count + lanes capacity); returns how many.
inline size_t positions_at_most(const float* scores, size_t count, float threshold, uint32_t* out) {
#if defined(__x86_64__) || defined(__i386__)
  static const bool avx2 = __builtin_cpu_supports("avx2");
  if (avx2) {
    const size_t body = count / lanes * lanes;
    size_t kept = positions_at_most_avx2(scores, body, threshold, out);
    for (size_t i = body; i < count; ++i) {
      out[kept] = uint32_t(i);
      kept += scores[i] <= threshold;
    }
    return kept;
  }
#endif
  return positions_at_most_scalar(scores, count, threshold, out);
}

// Exact rank-th smallest key (0-based) by 8-bit MSB radix passes, then nth_element on the last few. keys unchanged.
inline int32_t kth_key(const int32_t* keys, size_t count, size_t rank, std::vector<uint32_t>& bucket) {
  constexpr uint32_t sign_flip = 0x80000000u;
  bucket.resize(count);
  uint32_t low = ~uint32_t{0}, high = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t u = uint32_t(keys[i]) ^ sign_flip;
    bucket[i] = u;
    low = std::min(low, u);
    high = std::max(high, u);
  }
  uint32_t* data = bucket.data();
  while (count > nth_cutoff && low < high) {
    const unsigned top = 31u - unsigned(std::countl_zero(low ^ high));
    const unsigned shift = top >= 7u ? top - 7u : 0u;
    uint32_t histogram[256]{};
    for (size_t i = 0; i < count; ++i) ++histogram[(data[i] >> shift) & 0xFFu];
    size_t below = 0;
    unsigned digit = 0;
    for (; digit < 256 && below + histogram[digit] <= rank; ++digit) below += histogram[digit];
    rank -= below;
    size_t next = 0;
    low = ~uint32_t{0}, high = 0;
    for (size_t i = 0; i < count; ++i)
      if (((data[i] >> shift) & 0xFFu) == digit) {
        data[next++] = data[i];
        low = std::min(low, data[i]);
        high = std::max(high, data[i]);
      }
    count = next;
  }
  if (low == high) return int32_t(low ^ sign_flip);
  std::nth_element(data, data + rank, data + count);
  return int32_t(data[rank] ^ sign_flip);
}

// The threshold below which about `rank` of every stride-th score lie.
inline float sampled_threshold(const float* scores, size_t count, size_t n, float extra, size_t extra_rows,
                               SelectScratch& s) {
  const size_t sampled = count / stride;
  const size_t rank = std::min(sampled - 1, size_t(extra * float(n) * float(sampled) / float(count)) + extra_rows);
  s.sample.resize(sampled);
  for (size_t j = 0; j < sampled; ++j) s.sample[j] = float_key(scores[j * stride]);
  return key_float(kth_key(s.sample.data(), sampled, rank, s.bucket));
}
}  // namespace select_detail

// Positions of the n smallest scores (unordered); ties at the cut go to the lowest positions.
inline void select_smallest(const float* scores, size_t count, size_t n, std::vector<uint32_t>& out,
                            SelectScratch& s) {
  using namespace select_detail;
  out.clear();
  if (n >= count) {
    for (size_t i = 0; i < count; ++i) out.push_back(uint32_t(i));
    return;
  }
  if (n == 0) return;
  auto pick = [&](const uint32_t* positions, size_t m) {
    auto at = [positions](size_t j) { return positions ? positions[j] : uint32_t(j); };
    s.keys.resize(m);
    for (size_t j = 0; j < m; ++j) s.keys[j] = float_key(scores[at(j)]);
    const int32_t cut = kth_key(s.keys.data(), m, n - 1, s.bucket);
    for (size_t j = 0; j < m; ++j)
      if (s.keys[j] < cut) out.push_back(at(j));
    for (size_t j = 0; j < m && out.size() < n; ++j)
      if (s.keys[j] == cut) out.push_back(at(j));
  };
  if (count >= min_sampled) {
    const float threshold = sampled_threshold(scores, count, n, slack, slack_rows, s);
    s.positions.resize(count + lanes);
    const size_t kept = positions_at_most(scores, count, threshold, s.positions.data());
    if (kept >= n) return pick(s.positions.data(), kept);
  }
  pick(nullptr, count);
}

// About the n smallest (every score at or below the sampled rank-n quantile), for widths that are only a tuning knob;
// exact below min_sampled.
inline void select_about(const float* scores, size_t count, size_t n, std::vector<uint32_t>& out, SelectScratch& s) {
  using namespace select_detail;
  if (n == 0 || n >= count || count < min_sampled) return select_smallest(scores, count, n, out, s);
  const float threshold = sampled_threshold(scores, count, n, 1.0f, 0, s);
  out.resize(count + lanes);
  out.resize(positions_at_most(scores, count, threshold, out.data()));
}
}  // namespace tq::ivf_graph
