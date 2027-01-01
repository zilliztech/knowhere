// Query-centroid dot products for query preparation. Every kernel sums input dimensions in ascending order with
// separately rounded products, so a query gets identical bits alone, in any batch and on any instruction set.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define TQ_CENTROID_DOTS_X86 1
#define TQ_CENTROID_DOTS_LANES 1
#include <immintrin.h>
#elif defined(__aarch64__)
#define TQ_CENTROID_DOTS_LANES 1
#include <arm_neon.h>
#endif

namespace tq::tieredq_detail {
constexpr size_t centroid_query_lanes=8,centroid_chains=4;
constexpr size_t centroid_fill_tile=16;  // centroids one listed-dots pass computes

// dots[chain][lane] = <query lane, centroid first + chain>; lanes: d x centroid_query_lanes, zero padded.
template<size_t Chains>
void centroid_dot_tile(const float* lanes,const float* centroids,size_t d,size_t first,
                       float (&dots)[Chains][centroid_query_lanes]) {
  for (auto& chain:dots) std::fill(std::begin(chain),std::end(chain),0.0f);
  for (size_t i=0;i<d;++i) {
    const float* lane=lanes+i*centroid_query_lanes;
    for (size_t chain=0;chain<Chains;++chain) {
      const float value=centroids[(first+chain)*d+i];
      for (size_t row=0;row<centroid_query_lanes;++row) dots[chain][row]+=lane[row]*value;
    }
  }
}

constexpr size_t single_query_centroids=centroid_fill_tile;
constexpr size_t single_query_rows=4;  // up to here, one query at a time beats a mostly padded tile
#ifdef TQ_CENTROID_DOTS_X86
inline bool single_query_dots_supported() {
  static const bool supported=__builtin_cpu_supports("avx2");
  return supported;
}
// One query against single_query_centroids centroids given by their rows: SIMD lanes run across centroids, whose rows are
// transposed four dimensions at a time. Two groups of eight hide the latency of the ordered additions.
__attribute__((target("avx2"))) inline void single_query_dots(const float* query,const float* const* centroids,size_t d,
                                                              float* dots) {
  constexpr size_t groups=2,lanes=8,dims=4;
  __m256 sum[groups]={_mm256_setzero_ps(),_mm256_setzero_ps()};
  size_t i=0;
  for (;i+dims<=d;i+=dims) {
    const __m256 q0=_mm256_broadcast_ss(query+i),q1=_mm256_broadcast_ss(query+i+1);
    const __m256 q2=_mm256_broadcast_ss(query+i+2),q3=_mm256_broadcast_ss(query+i+3);
    for (size_t group=0;group<groups;++group) {
      const float* const* base=centroids+group*lanes;
      const auto pair=[&](size_t row) __attribute__((target("avx2"),always_inline)) {
        return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(base[row]+i)),_mm_loadu_ps(base[row+dims]+i),1);
      };
      const __m256 r0=pair(0),r1=pair(1),r2=pair(2),r3=pair(3);
      const __m256 low01=_mm256_unpacklo_ps(r0,r1),high01=_mm256_unpackhi_ps(r0,r1);
      const __m256 low23=_mm256_unpacklo_ps(r2,r3),high23=_mm256_unpackhi_ps(r2,r3);
      __m256 s=sum[group];
      s=_mm256_add_ps(s,_mm256_mul_ps(q0,_mm256_shuffle_ps(low01,low23,0x44)));
      s=_mm256_add_ps(s,_mm256_mul_ps(q1,_mm256_shuffle_ps(low01,low23,0xEE)));
      s=_mm256_add_ps(s,_mm256_mul_ps(q2,_mm256_shuffle_ps(high01,high23,0x44)));
      s=_mm256_add_ps(s,_mm256_mul_ps(q3,_mm256_shuffle_ps(high01,high23,0xEE)));
      sum[group]=s;
    }
  }
  for (size_t group=0;group<groups;++group) _mm256_storeu_ps(dots+group*lanes,sum[group]);
  for (;i<d;++i) for (size_t id=0;id<single_query_centroids;++id) dots[id]+=query[i]*centroids[id][i];
}
#elif defined(TQ_CENTROID_DOTS_LANES)
inline bool single_query_dots_supported() { return true; }
// Same layout in four groups of four centroids.
inline void single_query_dots(const float* query,const float* const* centroids,size_t d,float* dots) {
  constexpr size_t lanes=4,groups=single_query_centroids/lanes,dims=4;
  float32x4_t sum[groups];
  for (auto& group:sum) group=vdupq_n_f32(0);
  size_t i=0;
  for (;i+dims<=d;i+=dims) {
    const float32x4_t q=vld1q_f32(query+i);
    for (size_t group=0;group<groups;++group) {
      const float* const* base=centroids+group*lanes;
      const float32x4x2_t low=vzipq_f32(vld1q_f32(base[0]+i),vld1q_f32(base[2]+i));
      const float32x4x2_t high=vzipq_f32(vld1q_f32(base[1]+i),vld1q_f32(base[3]+i));
      const float32x4x2_t first=vzipq_f32(low.val[0],high.val[0]),last=vzipq_f32(low.val[1],high.val[1]);
      // Separate multiplies and adds: a fused product would change the bits.
      float32x4_t s=sum[group];
      s=vaddq_f32(s,vmulq_laneq_f32(first.val[0],q,0));
      s=vaddq_f32(s,vmulq_laneq_f32(first.val[1],q,1));
      s=vaddq_f32(s,vmulq_laneq_f32(last.val[0],q,2));
      s=vaddq_f32(s,vmulq_laneq_f32(last.val[1],q,3));
      sum[group]=s;
    }
  }
  for (size_t group=0;group<groups;++group) vst1q_f32(dots+group*lanes,sum[group]);
  for (;i<d;++i) for (size_t id=0;id<single_query_centroids;++id) dots[id]+=query[i]*centroids[id][i];
}
#else
inline bool single_query_dots_supported() { return false; }
#endif

// Calls emit(id, dot) for each of the listed centroids; needs single_query_dots_supported().
template<class Emit>
void for_listed_centroid_dots(const float* query,const float* centroids,size_t d,const uint8_t* ids,size_t count,Emit emit) {
#ifdef TQ_CENTROID_DOTS_LANES
  for (size_t first=0;first<count;first+=single_query_centroids) {
    const size_t live=std::min(single_query_centroids,count-first);
    const float* rows[single_query_centroids]; float dots[single_query_centroids];
    for (size_t lane=0;lane<single_query_centroids;++lane) rows[lane]=centroids+size_t(ids[first+std::min(lane,live-1)])*d;
    single_query_dots(query,rows,d,dots);
    for (size_t lane=0;lane<live;++lane) emit(size_t(ids[first+lane]),dots[lane]);
  }
#else
  (void)query; (void)centroids; (void)d; (void)ids; (void)count; (void)emit;
#endif
}

// Calls emit(id, row, dot) for every centroid and each of rows <= centroid_query_lanes queries.
template<class Emit>
void for_each_centroid_dot(const float* queries,size_t rows,const float* centroids,size_t count,size_t d,Emit emit) {
  size_t id=0;
#ifdef TQ_CENTROID_DOTS_LANES
  if (rows<=single_query_rows && single_query_dots_supported()) {
    float dots[single_query_centroids];
    for (;id+single_query_centroids<=count;id+=single_query_centroids) {
      const float* tile[single_query_centroids];
      for (size_t lane=0;lane<single_query_centroids;++lane) tile[lane]=centroids+(id+lane)*d;
      for (size_t row=0;row<rows;++row) {
        single_query_dots(queries+row*d,tile,d,dots);
        for (size_t lane=0;lane<single_query_centroids;++lane) emit(id+lane,row,dots[lane]);
      }
    }
    if (id==count) return;
  }
#endif
  std::vector<float> lanes(d*centroid_query_lanes,0); // input dimension major, zero padded query lanes
  for (size_t row=0;row<rows;++row) for (size_t i=0;i<d;++i) lanes[i*centroid_query_lanes+row]=queries[row*d+i];
  for (;id+centroid_chains<=count;id+=centroid_chains) {
    float dots[centroid_chains][centroid_query_lanes];
    centroid_dot_tile(lanes.data(),centroids,d,id,dots);
    for (size_t chain=0;chain<centroid_chains;++chain)
      for (size_t row=0;row<rows;++row) emit(id+chain,row,dots[chain][row]);
  }
  for (;id<count;++id) {
    float dots[1][centroid_query_lanes];
    centroid_dot_tile(lanes.data(),centroids,d,id,dots);
    for (size_t row=0;row<rows;++row) emit(id,row,dots[0][row]);
  }
}
} // namespace tq::tieredq_detail
