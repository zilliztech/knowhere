// Fast-scan backend dispatch shared by flat and IVF search: per-backend query preparation and range scanners.
// with_fast_scan hands the caller the prepared queries, the backend's query tile and a scanner over any document
// range [first, first + documents) whose start is aligned to fast_list_alignment.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_search.h"
#include "tieredq_scan_int8.h"
#include "tieredq_fast_dispatch.h"
#include "tieredq_scan_fast_scalar.h"
#include "tieredq_lookup_range.h"
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define TQ_X86 1
#include "tieredq_scan_int8_avx512.h"
#include "tieredq_scan_int8_avx2.h"
#include "tieredq_lookup_range_avx512.h"
#include "tieredq_lookup_range_avx2.h"
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#define TQ_NEON 1
#include "tieredq_scan_int8_neon.h"
#include "tieredq_lookup_range_neon.h"
#endif

namespace tq::tieredq_detail {
// Range starts every fast kernel accepts: 16-document int8/code blocks and the 32-document AVX2 lookup chunks.
constexpr size_t fast_list_alignment = 32;

// The project_fast_queries layout of a query's weights, centroid scores and correction weights.
// Narrow bit-split models (#86) pass full-model weights (size >= cache.dimensions); Pass 1 consumes the leading prefix.
inline std::vector<float> fast_query_output(const FastScanCache& cache,const TieredQQuery& q) {
  if (q.weights.size()<cache.dimensions || q.centroid_scores.size()!=q.correction_weights.size())
    throw std::runtime_error("TieredQ: prepared query weight shape mismatch");
  std::vector<float> output(q.weights.begin(),q.weights.begin()+ptrdiff_t(cache.dimensions));
  output.insert(output.end(),q.centroid_scores.begin(),q.centroid_scores.end());
  output.insert(output.end(),q.correction_weights.begin(),q.correction_weights.end());
  return output;
}
template<class Prepared>
auto fast_search_queries(const FastScanCache& cache,const TieredQ& codec,const float* queries,size_t rows,
                         const TieredQQuery* prepared_weights) {
  if (prepared_weights) {
    std::vector<Prepared> prepared(rows);
    parallel_tasks(rows,[&](size_t row) {
      prepared[row].lookup=fast_lookup_query(*cache.lookup,fast_query_output(cache,prepared_weights[row]));
    });
    return prepared;
  }
  return prepare_search_tiles<Prepared>(queries,rows,codec.model_dimensions(),query_tile_height(rows,basis_query_tile),
      [&](const float* first,size_t count,Prepared* out) {
        // A learned decoder replaces the baked basis. Its output matches project_fast_queries' layout.
        if (codec.has_query_decoder()) {
          const auto weights=codec.model_query_weights(first,count);
          for (size_t row=0;row<count;++row) out[row].lookup=fast_lookup_query(*cache.lookup,fast_query_output(cache,weights[row]));
          return;
        }
        const auto outputs=project_fast_queries(cache.lookup->projection,first,count,FastQueryBasis::from(codec));
        for (size_t row=0;row<count;++row) out[row].lookup=fast_lookup_query(*cache.lookup,outputs[row]);
      });
}

template<class Prepared>
const std::vector<float>& prepared_centroid_scores(const Prepared& query) {
  return query.lookup.centroid_scores;
}

// Whether this backend has a pruned nibble-table scan and the prefix leaves a suffix (see lookup_prefix_sections).
inline bool lookup_range_scan_supported(const FastScanCache& cache,const std::vector<TieredQTier>& tiers,
    size_t prefix_tiers=TieredQPruning::automatic_prefix,double confidence=0) {
  const auto backend=fast_scan_backend(cache);
  const bool kernel=backend==FastScanBackend::avx512 || backend==FastScanBackend::avx2 || backend==FastScanBackend::neon;
  return kernel && lookup_range_checkpoint_supported(cache,tiers,prefix_tiers,confidence);
}
// The backend's pruned nibble-table scan of [first, first + count) (start aligned to fast_list_alignment):
// rejected documents score -inf, every other score equals the unpruned scan of that backend.
inline void scan_range_lookup([[maybe_unused]] const FastScanCache& cache,[[maybe_unused]] const FastScanLookupQuery& q,
    [[maybe_unused]] size_t first,[[maybe_unused]] size_t count,[[maybe_unused]] float* scores,
    [[maybe_unused]] const LookupRangeCheckpoint& checkpoint,[[maybe_unused]] int fixed_cid=-1) {
#ifdef TQ_NEON
  scan_range_lookup_neon_cid(cache,q,first,count,scores,checkpoint,fixed_cid);
#elif defined(TQ_X86)
  if (fast_scan_backend(cache)==FastScanBackend::avx512) scan_range_lookup_avx512_cid(cache,q,first,count,scores,checkpoint,fixed_cid);
  else scan_range_lookup_avx2_cid(cache,q,first,count,scores,checkpoint,fixed_cid);
#else
  throw std::logic_error("TieredQ: no pruned lookup scan on this platform");
#endif
}

// Calls run(prepared, query_tile, scan) for model-space queries, where
// scan(const Prepared* queries, size_t count, size_t first, size_t documents, float* scores, size_t stride, int fixed_cid = -1).
// weights (optional) are the rows' model_query_weights.
template<class Run>
void with_fast_scan(const FastScanCache& cache,const TieredQ& codec,const float* queries,size_t rows,Run run,
                    const TieredQQuery* weights=nullptr) {
  [[maybe_unused]] const auto backend=fast_scan_backend(cache);
#ifdef TQ_NEON
  if (backend==FastScanBackend::neon) {
    auto scan=[&cache](const auto* prepared,size_t count,size_t first,size_t documents,float* scores,size_t stride,int fixed_cid=-1) {
      scan_fast_neon_tile_cid(cache,prepared,count,first,documents,scores,stride,fixed_cid);
    };
    run(fast_search_queries<FastScanQuery>(cache,codec,queries,rows,weights),
        fast_scan_query_tile_neon,scan);
    return;
  }
#endif
#ifdef TQ_X86
  if (backend==FastScanBackend::avx512 || backend==FastScanBackend::avx2) {
    // Captures by value except the cache, so callers may keep the scanner while the cache lives.
    auto scan=[&cache,backend](const auto* prepared,size_t count,size_t first,size_t documents,float* scores,size_t stride,int fixed_cid=-1) {
      if (backend==FastScanBackend::avx512) scan_fast_avx512_tile_cid(cache,prepared,count,first,documents,scores,stride,fixed_cid);
      else scan_fast_avx2_tile_cid(cache,prepared,count,first,documents,scores,stride,fixed_cid);
    };
    const size_t query_tile=backend==FastScanBackend::avx512 ? fast_scan_query_tile_x86 : fast_scan_query_tile_avx2;
    run(fast_search_queries<FastScanQueryX86>(cache,codec,queries,rows,weights),query_tile,scan);
    return;
  }
#endif
  auto scan=[&cache](const auto* prepared,size_t count,size_t first,size_t documents,float* scores,size_t stride,int fixed_cid=-1) {
    scan_fast_scalar_tile(cache,prepared,count,first,documents,scores,stride,fixed_cid);
  };
  run(fast_search_queries<FastScanScalarQuery>(cache,codec,queries,rows,weights),size_t(1),scan);
}
} // namespace tq::tieredq_detail
