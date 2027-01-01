#pragma once
#include "tieredq_scan_int8.h"
#include "tieredq_fast_dispatch.h"
#include "tieredq_scan_lookup_neon.h"
#include <arm_neon.h>
#include "tieredq_parallel.h"

namespace tq::tieredq_detail {
struct FastScanQuery {
  FastScanLookupQuery lookup;
};
constexpr size_t fast_scan_query_tile_neon = 4;
inline void scan_fast_neon_tile_cid(const FastScanCache& cache,const FastScanQuery* queries,
    size_t query_count,size_t first,size_t count,float* scores,size_t stride,int fixed_cid) {
  scan_lookup_query_group(query_count,first,count,scores,stride,[&](size_t row,size_t begin,size_t documents,float* out) {
    scan_fast_lookup_neon_range_cid(cache,queries[row].lookup,begin,documents,out,fixed_cid);
  });
}
inline void scan_fast_neon_tile(const FastScanCache& cache,const FastScanQuery* queries,
    size_t query_count,size_t first,size_t count,float* scores,size_t stride) {
  scan_fast_neon_tile_cid(cache,queries,query_count,first,count,scores,stride,-1);
}
inline void scan_fast_neon(const FastScanCache& cache,const FastScanQuery& query,float* scores) {
  scan_fast_neon_tile(cache,&query,1,0,cache.count,scores,cache.count);
}
inline void scan_fast_neon_batch(const FastScanCache& cache,
    const std::vector<FastScanQuery>& queries,float* scores) {
  tieredq_detail::parallel_for_chunks((queries.size() + fast_scan_query_tile_neon - 1) / fast_scan_query_tile_neon, [&](size_t chunk_begin, size_t chunk_end, size_t) {
    for (size_t first = chunk_begin * fast_scan_query_tile_neon; first < chunk_end * fast_scan_query_tile_neon; first+=fast_scan_query_tile_neon) scan_fast_neon_tile(cache,queries.data()+first,std::min(fast_scan_query_tile_neon,queries.size()-first),
          0,cache.count,scores+first*cache.count,cache.count);
  }, queries.size()>fast_scan_query_tile_neon ? 0 : 1);
}
} // namespace tq::tieredq_detail
