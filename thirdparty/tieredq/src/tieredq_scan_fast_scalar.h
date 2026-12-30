// Portable execution of persisted fast representations; preserves fast storage without exact fallback.
#pragma once
#include "tieredq_scan_lookup_x86.h"
#include <bit>

namespace tq::tieredq_detail {
struct FastScanScalarQuery {
  FastScanLookupQuery lookup;
};
inline FastScanScalarQuery fast_scan_query_scalar(const FastScanCache& cache,const TieredQ& codec,const float* vector) {
  FastScanScalarQuery result;
  result.lookup=codec.has_query_decoder() ? fast_lookup_query(*cache.lookup,codec.learned_query_output(vector))
                                          : prepare_fast_lookup_query(*cache.lookup,vector,FastQueryBasis::from(codec));
  return result;
}
inline void scan_fast_scalar_tile(const FastScanCache& cache,const FastScanScalarQuery* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride,int fixed_cid=-1) {
  for (size_t row=0;row<rows;++row) for (size_t doc=first;doc<first+count;++doc) {
    const auto& q=queries[row];
    float dot=0;
    const auto& lookup=*cache.lookup;
    for (size_t section=0,start=0;section<lookup.section_ends.size();start=lookup.section_ends[section++]) {
      int sum=0;
      for (size_t group=start;group<lookup.section_ends[section];++group) {
        const size_t position=fast_lookup_position(lookup,doc,group);
        const size_t code=(lookup.codes[position]>>(group%lookup_pair_groups*lookup_code_bits))&(lookup_table_entries-1);
        sum+=q.lookup.tables[group*lookup_table_entries+code];
      }
      dot+=float(sum)*q.lookup.scales[section];
    }
    const size_t cid=fixed_cid>=0 ? size_t(fixed_cid) : size_t(cache.centroid[doc]);
    const auto& centers=q.lookup.centroid_scores;
    const auto& corrections=q.lookup.correction_weights;
    float score;
    if (cache.compact_meta) {
      const float cen=centers[cid]+corrections[cid]*cache.c_lo[cid];
      const float cw=corrections[cid]*cache.c_step[cid];
      const float y=cache.f_lo[cid]+cache.f_step[cid]*float(cache.factor_q[doc]);
      const float factor=y*y;
      score=cen+cw*float(cache.correction_q[doc]);
      score+=factor*dot;
    } else {
      score=centers[cid];
      score+=corrections[cid]*cache.correction_at(doc);
      score+=cache.factor_at(doc)*dot;
    }
    scores[row*stride+doc-first]=score;
  }
}
} // namespace tq::tieredq_detail
