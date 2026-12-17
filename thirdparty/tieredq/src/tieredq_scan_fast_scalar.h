// Portable execution of persisted fast representations; preserves fast storage without exact fallback.
#pragma once
#include "tieredq_scan_lookup_x86.h"
#include "tieredq_scan_codes.h"
#include <bit>

namespace tq::tieredq_detail {
struct FastScanScalarQuery {
  TieredQQuery codes;
  FastScanLookupQuery lookup;
  std::vector<int8_t> weights;
  std::vector<float> centroid_scores,correction_weights;
  float scale=1;
};
// Code-lookup and int8 representations from a query's model_query_weights.
inline FastScanScalarQuery fast_scan_query_scalar(const FastScanCache& cache,const TieredQQuery& query) {
  if (query.weights.size()!=cache.dimensions) throw std::runtime_error("TieredQ: int8 query weight shape mismatch");
  FastScanScalarQuery result;
  if (cache.code_lookup()) { result.codes=query; return result; }
  float peak=0;
  for (size_t rank=0;rank<cache.dimensions;++rank)
    peak=std::max(peak,std::fabs(query.weights[rank]*cache.level_scale[cache.tier_of[rank]]));
  result.scale=peak>0 ? peak/float(fast_scan_quant_max) : 1;
  result.weights.assign(cache.groups*4,0);
  for (size_t rank=0;rank<cache.dimensions;++rank)
    result.weights[rank]=int8_t(std::clamp<long>(std::lround(query.weights[rank]*cache.level_scale[cache.tier_of[rank]]/result.scale),-long(fast_scan_quant_max),long(fast_scan_quant_max)));
  result.centroid_scores=query.centroid_scores;result.correction_weights=query.correction_weights;
  return result;
}
inline FastScanScalarQuery fast_scan_query_scalar(const FastScanCache& cache,const TieredQ& codec,const float* vector) {
  if (cache.code_lookup() || !cache.lookup) return fast_scan_query_scalar(cache,codec.model_query_weights(vector));
  FastScanScalarQuery result;
  result.lookup=codec.has_query_decoder() ? fast_lookup_query(*cache.lookup,codec.learned_query_output(vector))
                                          : prepare_fast_lookup_query(*cache.lookup,vector,FastQueryBasis::from(codec));
  return result;
}
inline void scan_fast_scalar_tile(const FastScanCache& cache,const FastScanScalarQuery* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride,int fixed_cid=-1) {
  for (size_t row=0;row<rows;++row) for (size_t doc=first;doc<first+count;++doc) {
    const auto& q=queries[row];
    if (cache.code_lookup()) {
      scores[row*stride+doc-first]=fast_code_score(cache,q.codes,doc,fixed_cid);
      continue;
    }
    float dot=0;
    if (cache.lookup) {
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
    } else {
      int32_t sum=0;
      for (size_t rank=0;rank<cache.dimensions;++rank) {
        const size_t position=fast_level_position(cache.groups,doc,rank);
        sum+=int32_t(cache.levels[position])*q.weights[rank];
      }
      dot=float(sum)*q.scale;
    }
    const size_t cid=fixed_cid>=0 ? size_t(fixed_cid) : size_t(cache.centroid[doc]);
    const auto& centers=cache.lookup ? q.lookup.centroid_scores : q.centroid_scores;
    const auto& corrections=cache.lookup ? q.lookup.correction_weights : q.correction_weights;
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
