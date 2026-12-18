// AVX2 fast scans over the persisted lookup and int8-level layouts, with bounded tail stores.
#pragma once
#include "tieredq_scan_query_x86.h"
#include "tieredq_scan_codes_x86.h"
#include <immintrin.h>

namespace tq::tieredq_detail {
constexpr size_t fast_scan_avx2_lanes=8,fast_lookup_avx2_docs=32;
constexpr size_t fast_scan_avx2_group_bytes=fast_scan_block_docs*sizeof(int32_t);

__attribute__((target("avx2,f16c"),always_inline))
inline void fast_epilogue_avx2_compact(const FastScanCache& cache,const CompactCentroidMeta* meta,
    size_t doc,__m256 dot,float* out,size_t count,int fixed_cid=-1) {
  __m256 cen,cw,flo,fstep;
  if (fixed_cid>=0) {
    cen=_mm256_set1_ps(meta->cen); cw=_mm256_set1_ps(meta->cw);
    flo=_mm256_set1_ps(meta->f_lo); fstep=_mm256_set1_ps(meta->f_step);
  } else {
    load_compact_meta8_avx2(meta,cache.centroid.data()+doc,cen,cw,flo,fstep);
  }
  const __m256 fq=load_u8_to_f32_avx2(cache.factor_q.data()+doc);
  const __m256 cq=load_u8_to_f32_avx2(cache.correction_q.data()+doc);
  const __m256 y=_mm256_add_ps(flo,_mm256_mul_ps(fstep,fq));
  const __m256 factor=_mm256_mul_ps(y,y);
  __m256 score=_mm256_add_ps(cen,_mm256_mul_ps(cw,cq));
  score=_mm256_add_ps(score,_mm256_mul_ps(factor,dot));
  if (count>=fast_scan_avx2_lanes) { _mm256_storeu_ps(out,score); return; }
  alignas(32) float tail[fast_scan_avx2_lanes];
  _mm256_store_ps(tail,score);
  std::copy_n(tail,count,out);
}

__attribute__((target("avx2,f16c")))
inline void fast_epilogue_avx2(const FastScanCache& cache,const std::vector<float>& centers,
    const std::vector<float>& corrections,size_t doc,__m256 dot,float* out,size_t count,int fixed_cid=-1) {
  __m256 score, corr_weight;
  if (fixed_cid>=0) {
    // Centroid-grouped IVF lists share one centroid: broadcast avoids per-document centroid table loads.
    score=_mm256_set1_ps(centers[size_t(fixed_cid)]);
    corr_weight=_mm256_set1_ps(corrections[size_t(fixed_cid)]);
  } else {
    // Scalar L1 table loads avoid microcoded vgatherdps penalties on GDS-mitigated Intel and AMD Zen CPUs.
    const uint8_t* cids=cache.centroid.data()+doc;
    score=gather_u8_f32_avx2(centers.data(),cids);
    corr_weight=gather_u8_f32_avx2(corrections.data(),cids);
  }
  score=_mm256_add_ps(score,_mm256_mul_ps(corr_weight,
      _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cache.correction.data()+doc)))));
  score=_mm256_add_ps(score,_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cache.factor.data()+doc))),dot));
  if (count>=fast_scan_avx2_lanes) { _mm256_storeu_ps(out,score); return; }
  alignas(32) float tail[fast_scan_avx2_lanes];
  _mm256_store_ps(tail,score);
  std::copy_n(tail,count,out);
}

constexpr size_t fast_lookup_avx2_vectors=fast_lookup_avx2_docs/fast_scan_avx2_lanes;
// Adds sections [section_begin, section_end) to the dots of the 32 documents whose pair-0 codes start at base;
// dots[v] holds documents 8v to 8v+7.
__attribute__((target("avx2,f16c"),always_inline))
inline void lookup_sections_avx2(const FastScanLookupCache& lookup,const FastScanLookupQuery& q,const uint8_t* base,
    size_t section_begin,size_t section_end,__m256 (&dots)[fast_lookup_avx2_vectors],size_t stride=lookup_block_docs) {
  const auto mask=_mm256_set1_epi8(lookup_table_entries-1),ones=_mm256_set1_epi8(1);
  for (size_t section=section_begin,start=section ? lookup.section_ends[section-1] : 0;section<section_end;
       start=lookup.section_ends[section++]) {
    auto low=_mm256_setzero_si256(),high=_mm256_setzero_si256();
    const size_t end=lookup.section_ends[section];
    for (size_t g=start;g<end;g+=lookup_pair_groups) {
      const auto t0=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.tables.data()+g*lookup_table_entries)));
      const auto t1=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.tables.data()+(g+1)*lookup_table_entries)));
      const auto packed=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base+g/lookup_pair_groups*stride));
      const auto v0=_mm256_shuffle_epi8(t0,_mm256_and_si256(packed,mask));
      const auto v1=_mm256_shuffle_epi8(t1,_mm256_and_si256(_mm256_srli_epi16(packed,lookup_code_bits),mask));
      low=_mm256_add_epi16(low,_mm256_maddubs_epi16(ones,_mm256_unpacklo_epi8(v0,v1)));
      high=_mm256_add_epi16(high,_mm256_maddubs_epi16(ones,_mm256_unpackhi_epi8(v0,v1)));
    }
    const auto scale=_mm256_set1_ps(q.scales[section]);
    // Unpack is lane-local: low contains documents 0..7 and 16..23, high the other two vectors.
    const __m128i sums[fast_lookup_avx2_vectors]={_mm256_castsi256_si128(low),_mm256_castsi256_si128(high),
        _mm256_extracti128_si256(low,1),_mm256_extracti128_si256(high,1)};
    for (size_t v=0;v<fast_lookup_avx2_vectors;++v)
      dots[v]=_mm256_add_ps(dots[v],_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(sums[v])),scale));
  }
}
// Codes of the pair-0 rows of the 32 documents from doc.
inline const uint8_t* lookup_codes_avx2(const FastScanLookupCache& lookup,size_t doc) {
  return lookup.codes.data()+doc/lookup_block_docs*lookup.pairs()*lookup_block_docs+doc%lookup_block_docs;
}
// Scores the documents of the 32-document chunk at doc that lie before end into scores + (doc - first).
__attribute__((target("avx2,f16c"),always_inline))
inline void lookup_chunk_epilogue_avx2(const FastScanCache& cache,const FastScanLookupQuery& q,size_t doc,size_t first,
    size_t end,const __m256 (&dots)[fast_lookup_avx2_vectors],float* scores,int fixed_cid=-1,
    const CompactCentroidMeta* compact_meta=nullptr) {
  if (compact_meta) {
    for (size_t v=0;v<fast_lookup_avx2_vectors && doc+v*fast_scan_avx2_lanes<end;++v) {
      const size_t begin=doc+v*fast_scan_avx2_lanes;
      fast_epilogue_avx2_compact(cache,compact_meta,begin,dots[v],scores+begin-first,
          std::min(fast_scan_avx2_lanes,end-begin),fixed_cid);
    }
    return;
  }
  for (size_t v=0;v<fast_lookup_avx2_vectors && doc+v*fast_scan_avx2_lanes<end;++v) {
    const size_t begin=doc+v*fast_scan_avx2_lanes;
    fast_epilogue_avx2(cache,q.centroid_scores,q.correction_weights,begin,dots[v],scores+begin-first,
        std::min(fast_scan_avx2_lanes,end-begin),fixed_cid);
  }
}
// Range starts are aligned to fast_lookup_avx2_docs (a chunk never crosses a lookup block); the final chunk may be partial.
__attribute__((target("avx2,f16c")))
inline void scan_fast_lookup_avx2_range_cid(const FastScanCache& cache,const FastScanLookupQuery& q,
    size_t first,size_t count,float* scores,int fixed_cid) {
  const auto& lookup=*cache.lookup;
  alignas(16) CompactCentroidMeta meta[compact_meta_max_centroids];
  const CompactCentroidMeta* compact_ptr=nullptr;
  if (cache.compact_meta) {
    if (fixed_cid>=0) meta[0]=single_compact_centroid_meta(cache,q.centroid_scores,q.correction_weights,size_t(fixed_cid));
    else build_compact_centroid_meta(cache,q.centroid_scores,q.correction_weights,meta);
    compact_ptr=meta;
  }
  for (size_t doc=first;doc<first+count;doc+=fast_lookup_avx2_docs) {
    __m256 dots[fast_lookup_avx2_vectors];
    for (auto& dot:dots) dot=_mm256_setzero_ps();
    lookup_sections_avx2(lookup,q,lookup_codes_avx2(lookup,doc),0,lookup.section_ends.size(),dots,
                         lookup.stride(doc/lookup_block_docs));
    lookup_chunk_epilogue_avx2(cache,q,doc,first,first+count,dots,scores,fixed_cid,compact_ptr);
  }
}
inline void scan_fast_lookup_avx2_range(const FastScanCache& cache,const FastScanLookupQuery& q,
    size_t first,size_t count,float* scores) {
  scan_fast_lookup_avx2_range_cid(cache,q,first,count,scores,-1);
}

constexpr size_t fast_scan_query_tile_avx2=8;
template<size_t query_tile>
__attribute__((target("avx2,f16c")))
inline void scan_fast_avx2_tile_impl(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride,int fixed_cid=-1) {
  if (cache.code_lookup()) {
    scan_codes_avx2_tile(cache,rows,first,count,scores,stride,
        [&](size_t row)->const TieredQQuery& {return queries[row].codes;},fixed_cid);
    return;
  }
  if (cache.lookup) {
    scan_lookup_query_group(rows,first,count,scores,stride,[&](size_t row,size_t begin,size_t documents,float* out) {
      scan_fast_lookup_avx2_range_cid(cache,queries[row].lookup,begin,documents,out,fixed_cid);
    });
    return;
  }
  const auto ones=_mm256_set1_epi16(1),bias=_mm256_set1_epi8(char(cache.level_max+1));
  alignas(16) CompactCentroidMeta meta[query_tile][compact_meta_max_centroids];
  if (cache.compact_meta) {
    for (size_t row=0;row<rows;++row) {
      const auto& q=queries[row];
      if (fixed_cid>=0) meta[row][0]=single_compact_centroid_meta(cache,q.centroid_scores,q.correction_weights,size_t(fixed_cid));
      else build_compact_centroid_meta(cache,q.centroid_scores,q.correction_weights,meta[row]);
    }
  }
  for (size_t doc=first;doc<first+count;doc+=fast_scan_avx2_lanes) {
    __m256i sums[query_tile];
    for (size_t row=0;row<rows;++row) sums[row]=_mm256_setzero_si256();
    const auto* base=cache.levels.data()+doc/fast_scan_block_docs*cache.groups*fast_scan_avx2_group_bytes+doc%fast_scan_block_docs*sizeof(int32_t);
    for (size_t g=0;g<cache.groups;++g) {
      const auto levels=_mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base+g*fast_scan_avx2_group_bytes)),bias);
      for (size_t row=0;row<rows;++row)
        sums[row]=_mm256_add_epi32(sums[row],_mm256_madd_epi16(
            _mm256_maddubs_epi16(levels,_mm256_set1_epi32(queries[row].qwords[g])),ones));
    }
    for (size_t row=0;row<rows;++row) {
      const auto& q=queries[row];
      const auto dot=_mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(sums[row]),_mm256_set1_ps(q.offset)),_mm256_set1_ps(q.scale));
      if (cache.compact_meta)
        fast_epilogue_avx2_compact(cache,meta[row],doc,dot,scores+row*stride+doc-first,
            std::min(fast_scan_avx2_lanes,first+count-doc),fixed_cid);
      else
        fast_epilogue_avx2(cache,q.centroid_scores,q.correction_weights,doc,dot,scores+row*stride+doc-first,
            std::min(fast_scan_avx2_lanes,first+count-doc),fixed_cid);
    }
  }
}
inline void scan_fast_avx2_tile_cid(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride,int fixed_cid) {
  if (rows==1) scan_fast_avx2_tile_impl<1>(cache,queries,rows,first,count,scores,stride,fixed_cid);
  else scan_fast_avx2_tile_impl<fast_scan_query_tile_avx2>(cache,queries,rows,first,count,scores,stride,fixed_cid);
}
inline void scan_fast_avx2_tile(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride) {
  scan_fast_avx2_tile_cid(cache,queries,rows,first,count,scores,stride,-1);
}
} // namespace tq::tieredq_detail
