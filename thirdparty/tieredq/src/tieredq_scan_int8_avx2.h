// AVX2 fast scans over the persisted nibble lookup layout, with bounded tail stores.
#pragma once
#include "tieredq_scan_query_x86.h"
#include <immintrin.h>

namespace tq::tieredq_detail {
constexpr size_t fast_scan_avx2_lanes=8,fast_lookup_avx2_docs=32;

__attribute__((target("avx2,f16c"),always_inline))
inline __m256 gather_u8_f32_avx2(const float* table,const uint8_t* idx) {
  return _mm256_set_ps(table[idx[7]],table[idx[6]],table[idx[5]],table[idx[4]],
                       table[idx[3]],table[idx[2]],table[idx[1]],table[idx[0]]);
}
static_assert(sizeof(CompactCentroidMeta)==16 && alignof(CompactCentroidMeta)==16);
// Loads 8 docs' folded CompactCentroidMeta via 8 aligned L1 loads + in-lane 4x4 transpose (no vgatherdps).
__attribute__((target("avx2,f16c"),always_inline))
inline void load_compact_meta8_avx2(const CompactCentroidMeta* meta,const uint8_t* cids,
    __m256& v_cen,__m256& v_cw,__m256& v_flo,__m256& v_fstep) {
  const __m256 a0=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(&meta[cids[0]].cen)),
                                       _mm_load_ps(&meta[cids[4]].cen),1);
  const __m256 a1=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(&meta[cids[1]].cen)),
                                       _mm_load_ps(&meta[cids[5]].cen),1);
  const __m256 a2=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(&meta[cids[2]].cen)),
                                       _mm_load_ps(&meta[cids[6]].cen),1);
  const __m256 a3=_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(&meta[cids[3]].cen)),
                                       _mm_load_ps(&meta[cids[7]].cen),1);
  const __m256 t0=_mm256_unpacklo_ps(a0,a1);
  const __m256 t1=_mm256_unpackhi_ps(a0,a1);
  const __m256 t2=_mm256_unpacklo_ps(a2,a3);
  const __m256 t3=_mm256_unpackhi_ps(a2,a3);
  v_cen  =_mm256_shuffle_ps(t0,t2,0x44);
  v_cw   =_mm256_shuffle_ps(t0,t2,0xEE);
  v_flo  =_mm256_shuffle_ps(t1,t3,0x44);
  v_fstep=_mm256_shuffle_ps(t1,t3,0xEE);
}
__attribute__((target("avx2,f16c"),always_inline))
inline __m256 load_u8_to_f32_avx2(const uint8_t* ptr) {
  return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr))));
}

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
  const int8_t* tables=q.tables.data();
  for (size_t section=section_begin,start=section ? lookup.section_ends[section-1] : 0;section<section_end;
       start=lookup.section_ends[section++]) {
    auto low=_mm256_setzero_si256(),high=_mm256_setzero_si256();
    const size_t end=lookup.section_ends[section];
    const uint8_t* pair=base+(start/lookup_pair_groups)*stride;
    const int8_t* tbl=tables+start*lookup_table_entries;
    for (size_t g=start;g<end;g+=lookup_pair_groups,pair+=stride,tbl+=2*lookup_table_entries) {
      const auto t0=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl)));
      const auto t1=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl+lookup_table_entries)));
      const auto packed=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair));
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
// Scores two consecutive 32-document chunks (64 docs) for one query, sharing table broadcasts and breaking vpaddw latency.
__attribute__((target("avx2,f16c"),always_inline))
inline void lookup_sections_avx2_64(const FastScanLookupCache& lookup,const FastScanLookupQuery& q,const uint8_t* base,
    size_t section_begin,size_t section_end,__m256 (&dots0)[fast_lookup_avx2_vectors],
    __m256 (&dots1)[fast_lookup_avx2_vectors],size_t stride=lookup_block_docs) {
  const auto mask=_mm256_set1_epi8(lookup_table_entries-1),ones=_mm256_set1_epi8(1);
  const int8_t* tables=q.tables.data();
  for (size_t section=section_begin,start=section ? lookup.section_ends[section-1] : 0;section<section_end;
       start=lookup.section_ends[section++]) {
    auto low0=_mm256_setzero_si256(),high0=_mm256_setzero_si256();
    auto low1=_mm256_setzero_si256(),high1=_mm256_setzero_si256();
    const size_t end=lookup.section_ends[section];
    const uint8_t* pair=base+(start/lookup_pair_groups)*stride;
    const int8_t* tbl=tables+start*lookup_table_entries;
    for (size_t g=start;g<end;g+=lookup_pair_groups,pair+=stride,tbl+=2*lookup_table_entries) {
      const auto t0=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl)));
      const auto t1=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl+lookup_table_entries)));
      const auto p0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair));
      const auto p1=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair+fast_lookup_avx2_docs));
      const auto v00=_mm256_shuffle_epi8(t0,_mm256_and_si256(p0,mask));
      const auto v01=_mm256_shuffle_epi8(t1,_mm256_and_si256(_mm256_srli_epi16(p0,lookup_code_bits),mask));
      low0=_mm256_add_epi16(low0,_mm256_maddubs_epi16(ones,_mm256_unpacklo_epi8(v00,v01)));
      high0=_mm256_add_epi16(high0,_mm256_maddubs_epi16(ones,_mm256_unpackhi_epi8(v00,v01)));
      const auto v10=_mm256_shuffle_epi8(t0,_mm256_and_si256(p1,mask));
      const auto v11=_mm256_shuffle_epi8(t1,_mm256_and_si256(_mm256_srli_epi16(p1,lookup_code_bits),mask));
      low1=_mm256_add_epi16(low1,_mm256_maddubs_epi16(ones,_mm256_unpacklo_epi8(v10,v11)));
      high1=_mm256_add_epi16(high1,_mm256_maddubs_epi16(ones,_mm256_unpackhi_epi8(v10,v11)));
    }
    const auto scale=_mm256_set1_ps(q.scales[section]);
    const __m128i s0[fast_lookup_avx2_vectors]={_mm256_castsi256_si128(low0),_mm256_castsi256_si128(high0),
        _mm256_extracti128_si256(low0,1),_mm256_extracti128_si256(high0,1)};
    const __m128i s1[fast_lookup_avx2_vectors]={_mm256_castsi256_si128(low1),_mm256_castsi256_si128(high1),
        _mm256_extracti128_si256(low1,1),_mm256_extracti128_si256(high1,1)};
    for (size_t v=0;v<fast_lookup_avx2_vectors;++v) {
      dots0[v]=_mm256_add_ps(dots0[v],_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s0[v])),scale));
      dots1[v]=_mm256_add_ps(dots1[v],_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s1[v])),scale));
    }
  }
}
// Scores two queries simultaneously over one 32-document chunk, sharing code loads and nibble extraction (12/16 YMM regs).
__attribute__((target("avx2,f16c"),always_inline))
inline void lookup_sections_avx2_2q(const FastScanLookupCache& lookup,const FastScanLookupQuery& q0,
    const FastScanLookupQuery& q1,const uint8_t* base,size_t section_begin,size_t section_end,
    __m256 (&dots0)[fast_lookup_avx2_vectors],__m256 (&dots1)[fast_lookup_avx2_vectors],
    size_t stride=lookup_block_docs) {
  const auto mask=_mm256_set1_epi8(lookup_table_entries-1),ones=_mm256_set1_epi8(1);
  const int8_t* tables0=q0.tables.data();
  const int8_t* tables1=q1.tables.data();
  for (size_t section=section_begin,start=section ? lookup.section_ends[section-1] : 0;section<section_end;
       start=lookup.section_ends[section++]) {
    auto low0=_mm256_setzero_si256(),high0=_mm256_setzero_si256();
    auto low1=_mm256_setzero_si256(),high1=_mm256_setzero_si256();
    const size_t end=lookup.section_ends[section];
    const uint8_t* pair=base+(start/lookup_pair_groups)*stride;
    const int8_t* tbl0=tables0+start*lookup_table_entries;
    const int8_t* tbl1=tables1+start*lookup_table_entries;
    for (size_t g=start;g<end;g+=lookup_pair_groups,pair+=stride,
         tbl0+=2*lookup_table_entries,tbl1+=2*lookup_table_entries) {
      const auto packed=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair));
      const auto lo_nib=_mm256_and_si256(packed,mask);
      const auto hi_nib=_mm256_and_si256(_mm256_srli_epi16(packed,lookup_code_bits),mask);
      const auto v00=_mm256_shuffle_epi8(
          _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl0))),lo_nib);
      const auto v01=_mm256_shuffle_epi8(
          _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl0+lookup_table_entries))),hi_nib);
      low0=_mm256_add_epi16(low0,_mm256_maddubs_epi16(ones,_mm256_unpacklo_epi8(v00,v01)));
      high0=_mm256_add_epi16(high0,_mm256_maddubs_epi16(ones,_mm256_unpackhi_epi8(v00,v01)));
      const auto v10=_mm256_shuffle_epi8(
          _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl1))),lo_nib);
      const auto v11=_mm256_shuffle_epi8(
          _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl1+lookup_table_entries))),hi_nib);
      low1=_mm256_add_epi16(low1,_mm256_maddubs_epi16(ones,_mm256_unpacklo_epi8(v10,v11)));
      high1=_mm256_add_epi16(high1,_mm256_maddubs_epi16(ones,_mm256_unpackhi_epi8(v10,v11)));
    }
    const auto sc0=_mm256_set1_ps(q0.scales[section]),sc1=_mm256_set1_ps(q1.scales[section]);
    const __m128i s0[fast_lookup_avx2_vectors]={_mm256_castsi256_si128(low0),_mm256_castsi256_si128(high0),
        _mm256_extracti128_si256(low0,1),_mm256_extracti128_si256(high0,1)};
    const __m128i s1[fast_lookup_avx2_vectors]={_mm256_castsi256_si128(low1),_mm256_castsi256_si128(high1),
        _mm256_extracti128_si256(low1,1),_mm256_extracti128_si256(high1,1)};
    for (size_t v=0;v<fast_lookup_avx2_vectors;++v) {
      dots0[v]=_mm256_add_ps(dots0[v],_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s0[v])),sc0));
      dots1[v]=_mm256_add_ps(dots1[v],_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s1[v])),sc1));
    }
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
  const size_t end=first+count;
  const size_t sections=lookup.section_ends.size();
  for (size_t doc=first;doc<end;) {
    const size_t block=doc/lookup_block_docs;
    const size_t block_end=std::min(end,(block+1)*lookup_block_docs);
    // Whole blocks keep their compile-time stride in the inlined loops; only a short tail block passes its own.
    const size_t block_stride=lookup.stride(block);
    const bool whole=block_stride==lookup_block_docs;
    const uint8_t* codes=lookup_codes_avx2(lookup,doc);
    if (doc+2*fast_lookup_avx2_docs<=block_end) {
      __m256 dots0[fast_lookup_avx2_vectors],dots1[fast_lookup_avx2_vectors];
      for (auto& dot:dots0) dot=_mm256_setzero_ps();
      for (auto& dot:dots1) dot=_mm256_setzero_ps();
      if (whole) lookup_sections_avx2_64(lookup,q,codes,0,sections,dots0,dots1);
      else lookup_sections_avx2_64(lookup,q,codes,0,sections,dots0,dots1,block_stride);
      lookup_chunk_epilogue_avx2(cache,q,doc,first,end,dots0,scores,fixed_cid,compact_ptr);
      lookup_chunk_epilogue_avx2(cache,q,doc+fast_lookup_avx2_docs,first,end,dots1,scores,fixed_cid,compact_ptr);
      doc+=2*fast_lookup_avx2_docs;
    } else {
      __m256 dots[fast_lookup_avx2_vectors];
      for (auto& dot:dots) dot=_mm256_setzero_ps();
      if (whole) lookup_sections_avx2(lookup,q,codes,0,sections,dots);
      else lookup_sections_avx2(lookup,q,codes,0,sections,dots,block_stride);
      lookup_chunk_epilogue_avx2(cache,q,doc,first,end,dots,scores,fixed_cid,compact_ptr);
      doc+=fast_lookup_avx2_docs;
    }
  }
}
__attribute__((target("avx2,f16c")))
inline void scan_fast_lookup_avx2_range2_cid(const FastScanCache& cache,const FastScanLookupQuery& q0,
    const FastScanLookupQuery& q1,size_t first,size_t count,float* scores0,float* scores1,int fixed_cid) {
  const auto& lookup=*cache.lookup;
  alignas(16) CompactCentroidMeta meta0[compact_meta_max_centroids],meta1[compact_meta_max_centroids];
  const CompactCentroidMeta *cp0=nullptr,*cp1=nullptr;
  if (cache.compact_meta) {
    if (fixed_cid>=0) {
      meta0[0]=single_compact_centroid_meta(cache,q0.centroid_scores,q0.correction_weights,size_t(fixed_cid));
      meta1[0]=single_compact_centroid_meta(cache,q1.centroid_scores,q1.correction_weights,size_t(fixed_cid));
    } else {
      build_compact_centroid_meta(cache,q0.centroid_scores,q0.correction_weights,meta0);
      build_compact_centroid_meta(cache,q1.centroid_scores,q1.correction_weights,meta1);
    }
    cp0=meta0; cp1=meta1;
  }
  const size_t end=first+count;
  const size_t sections=lookup.section_ends.size();
  for (size_t doc=first;doc<end;doc+=fast_lookup_avx2_docs) {
    __m256 dots0[fast_lookup_avx2_vectors],dots1[fast_lookup_avx2_vectors];
    for (auto& dot:dots0) dot=_mm256_setzero_ps();
    for (auto& dot:dots1) dot=_mm256_setzero_ps();
    const size_t block_stride=lookup.stride(doc/lookup_block_docs);
    if (block_stride==lookup_block_docs) lookup_sections_avx2_2q(lookup,q0,q1,lookup_codes_avx2(lookup,doc),0,sections,dots0,dots1);
    else lookup_sections_avx2_2q(lookup,q0,q1,lookup_codes_avx2(lookup,doc),0,sections,dots0,dots1,block_stride);
    lookup_chunk_epilogue_avx2(cache,q0,doc,first,end,dots0,scores0,fixed_cid,cp0);
    lookup_chunk_epilogue_avx2(cache,q1,doc,first,end,dots1,scores1,fixed_cid,cp1);
  }
}
inline void scan_fast_lookup_avx2_range(const FastScanCache& cache,const FastScanLookupQuery& q,
    size_t first,size_t count,float* scores) {
  scan_fast_lookup_avx2_range_cid(cache,q,first,count,scores,-1);
}

constexpr size_t fast_scan_query_tile_avx2=8;
inline void scan_fast_avx2_tile_cid(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride,int fixed_cid) {
  for (size_t begin=first,end=first+count;begin<end;) {
    const size_t documents=std::min((begin/lookup_block_docs+1)*lookup_block_docs,end)-begin;
    size_t row=0;
    for (;row+2<=rows;row+=2) {
      scan_fast_lookup_avx2_range2_cid(cache,queries[row].lookup,queries[row+1].lookup,begin,documents,
          scores+row*stride+(begin-first),scores+(row+1)*stride+(begin-first),fixed_cid);
    }
    if (row<rows) {
      scan_fast_lookup_avx2_range_cid(cache,queries[row].lookup,begin,documents,
          scores+row*stride+(begin-first),fixed_cid);
    }
    begin+=documents;
  }
}
inline void scan_fast_avx2_tile(const FastScanCache& cache,const FastScanQueryX86* queries,
    size_t rows,size_t first,size_t count,float* scores,size_t stride) {
  scan_fast_avx2_tile_cid(cache,queries,rows,first,count,scores,stride,-1);
}
} // namespace tq::tieredq_detail
