// Incremental deterministic top-k selection and exception-safe parallel query preparation.
#pragma once
#include "tieredq/tieredq.h"
#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include "tieredq_parallel.h"
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
namespace tq::tieredq_detail {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
// Positions i < n with scores[i] > threshold, in order; returns how many were written to out.
__attribute__((target("avx512f"))) inline size_t above_threshold(const float* scores,size_t n,float threshold,uint32_t* out) {
  constexpr size_t selection_lanes=16;
  const __m512 limit=_mm512_set1_ps(threshold);
  const __m512i step=_mm512_set1_epi32(int(selection_lanes));
  __m512i positions=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
  size_t found=0,i=0;
  for (;i+selection_lanes<=n;i+=selection_lanes,positions=_mm512_add_epi32(positions,step)) {
    const __mmask16 above=_mm512_cmp_ps_mask(_mm512_loadu_ps(scores+i),limit,_CMP_GT_OQ);
    if (!above) continue;
    _mm512_mask_compressstoreu_epi32(out+found,above,positions);
    found+=size_t(__builtin_popcount(above));
  }
  for (;i<n;++i) if (scores[i]>threshold) out[found++]=uint32_t(i);
  return found;
}
#elif defined(__aarch64__)
// Few scores pass once the heap is warm, so whole blocks are rejected with one test.
inline size_t above_threshold_neon(const float* scores,size_t n,float threshold,uint32_t* out) {
  constexpr size_t lanes=4,vectors=4,selection_lanes=lanes*vectors;
  const float32x4_t limit=vdupq_n_f32(threshold);
  size_t found=0,i=0;
  for (;i+selection_lanes<=n;i+=selection_lanes) {
    uint32x4_t any=vdupq_n_u32(0);
    for (size_t v=0;v<vectors;++v) any=vorrq_u32(any,vcgtq_f32(vld1q_f32(scores+i+v*lanes),limit));
    if (!vmaxvq_u32(any)) continue;
    for (size_t j=i;j<i+selection_lanes;++j) { out[found]=uint32_t(j); found+=scores[j]>threshold; }
  }
  for (;i<n;++i) if (scores[i]>threshold) out[found++]=uint32_t(i);
  return found;
}
#endif
inline size_t select_above(const float* scores,size_t n,float threshold,uint32_t* out) {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx512=__builtin_cpu_supports("avx512f");
  if (has_avx512) return tieredq_detail::above_threshold(scores,n,threshold,out);
#elif defined(__aarch64__)
  return above_threshold_neon(scores,n,threshold,out);
#endif
  size_t found=0;
  for (size_t i=0;i<n;++i) if (scores[i]>threshold) out[found++]=uint32_t(i);
  return found;
}
constexpr size_t selection_block = 256;
inline bool better_hit(const TieredQHit& a,const TieredQHit& b) {
  return a.score>b.score || (a.score==b.score && a.id<b.id);
}
// Incremental top-k over fixed-size score blocks; ids grow with the block base so ties keep
// the lowest id exactly like the original search loop.
class TopK {
 public:
  explicit TopK(size_t k) : k_(k) { hits_.reserve(k); }
  // allowed: a bit per id, tested only on scores that would enter (null: every id).
  void add(const float* scores,size_t n,size_t base,const uint64_t* allowed=nullptr) {
    const size_t found=hits_.size()<k_ ? (std::iota(candidates_.begin(),candidates_.begin()+n,0u),n)
                                       : select_above(scores,n,hits_.front().score,candidates_.data());
    for (size_t c=0;c<found;++c) {
      TieredQHit hit{scores[candidates_[c]],uint32_t(base+candidates_[c])};
      if (allowed && !test_bit(allowed,hit.id)) continue;
      if (hits_.size()<k_) { hits_.push_back(hit); std::push_heap(hits_.begin(),hits_.end(),better_hit); }
      else if (better_hit(hit,hits_.front())) {
        std::pop_heap(hits_.begin(),hits_.end(),better_hit); hits_.back()=hit; std::push_heap(hits_.begin(),hits_.end(),better_hit);
      }
    }
  }
  // Until the heap is full, every document remains eligible.
  float threshold() const {
    return hits_.size()<k_ ? -std::numeric_limits<float>::infinity() : hits_.front().score;
  }
  std::vector<TieredQHit> finish() { std::sort(hits_.begin(),hits_.end(),better_hit); return std::move(hits_); }
 private:
  size_t k_;
  std::vector<TieredQHit> hits_;
  std::array<uint32_t,selection_block> candidates_;
};
// Query preparation is shared by exact and fast batches; exceptions must leave the worker region safely.
template<class Prepare>
auto prepare_search_queries(const float* queries,size_t rows,size_t dimensions,Prepare prepare) {
  using Prepared=decltype(prepare(queries));
  std::vector<Prepared> prepared(rows);
  if (!rows) return prepared;
  std::exception_ptr failure; std::mutex failure_mutex;
  tieredq_detail::parallel_for(rows, [&](size_t row) {
    try { prepared[row]=prepare(queries+row*dimensions); }
    catch (...) {
      std::lock_guard<std::mutex> lock(failure_mutex);
      if (!failure) failure=std::current_exception();
    }
  }, rows>1 ? std::min(rows,tieredq_detail::max_threads()) : 1);
  if (failure) std::rethrow_exception(failure);
  return prepared;
}
// Rows per preparation tile: as tall as `tallest` (sharing basis traffic) while still giving every worker a tile.
inline size_t query_tile_height(size_t rows,size_t tallest) {
  const size_t workers=tieredq_detail::in_parallel() ? 1 : std::max<size_t>(1,tieredq_detail::max_threads());
  return std::clamp<size_t>((rows+workers-1)/workers,1,tallest);
}
// Runs task(i) for i in [0, count) in parallel (serially inside a parallel region); rethrows the first failure.
template<class Task>
void parallel_tasks(size_t count,Task task) {
  std::exception_ptr failure; std::mutex failure_mutex;
  tieredq_detail::parallel_for(count, [&](size_t i) {
    try { task(i); }
    catch (...) {
      std::lock_guard<std::mutex> lock(failure_mutex);
      if (!failure) failure=std::current_exception();
    }
  }, count>1 ? std::max<size_t>(1,std::min(count,tieredq_detail::max_threads())) : 1);
  if (failure) std::rethrow_exception(failure);
}
// Prepares queries in tiles of up to `tile` rows, tiles in parallel: prepare_tile(first_query, rows, out).
template<class Prepared,class PrepareTile>
std::vector<Prepared> prepare_search_tiles(const float* queries,size_t rows,size_t dimensions,size_t tile,PrepareTile prepare_tile) {
  std::vector<Prepared> prepared(rows);
  parallel_tasks((rows+tile-1)/tile,[&](size_t t) {
    prepare_tile(queries+t*tile*dimensions,std::min(tile,rows-t*tile),prepared.data()+t*tile);
  });
  return prepared;
}
} // namespace tq::tieredq_detail
