// x86 fast-scan dispatch: narrow models use compact query-specific byte lookup tables.
// Wider models retain the AVX-512BW level-dot fallback with a bias removed per query;
// vpmaddubsw/vpmaddwd support CPUs without VNNI.
#pragma once
#include "tieredq_scan_int8.h"
#include "tieredq_scan_query_x86.h"
#include "tieredq_scan_lookup_avx512.h"
#include <immintrin.h>
#include "tieredq_parallel.h"

namespace tq::tieredq_detail {
__attribute__((target("avx512f,avx512bw")))
inline __mmask16 fast_mask(size_t n) {
  return n >= 16 ? __mmask16(0xFFFF) : __mmask16((1u<<n)-1);
}

// Tile boundaries are multiples of lookup_block_docs; only the final tile may be short.
constexpr size_t fast_scan_query_tile_x86 = 16;
inline void scan_fast_avx512_tile_cid(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t query_count,size_t first,size_t count,float* scores,size_t stride,int fixed_cid) {
  scan_lookup_query_group(query_count,first,count,scores,stride,[&](size_t row,size_t begin,size_t documents,float* out) {
    scan_fast_lookup_avx512_range_cid(cache,queries[row].lookup,begin,documents,out,fixed_cid);
  });
}
inline void scan_fast_avx512_tile(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t query_count,size_t first,size_t count,float* scores,size_t stride) {
  scan_fast_avx512_tile_cid(cache,queries,query_count,first,count,scores,stride,-1);
}
inline void scan_fast_avx512(const FastScanCache& cache, const FastScanQueryX86& query, float* scores) {
  scan_fast_avx512_tile(cache,&query,1,0,cache.count,scores,cache.count);
}
inline void scan_fast_avx512_batch(const FastScanCache& cache,
    const std::vector<FastScanQueryX86>& queries,float* scores) {
  const size_t tile=fast_scan_query_tile_x86;
  tieredq_detail::parallel_for_chunks((queries.size() + tile - 1) / tile, [&](size_t chunk_begin, size_t chunk_end, size_t) {
    for (size_t first = chunk_begin * tile; first < chunk_end * tile; first+=tile) scan_fast_avx512_tile(cache,queries.data()+first,std::min(tile,queries.size()-first),
          0,cache.count,scores+first*cache.count,cache.count);
  }, queries.size()>tile ? 0 : 1);
}
} // namespace tq::tieredq_detail
