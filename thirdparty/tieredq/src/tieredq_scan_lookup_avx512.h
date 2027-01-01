// AVX-512BW byte-table full scan: two shuffles score a pair of groups for 64 documents.
// Pair sums and scaled sections fit signed int16; conversion to float occurs once per section.
#pragma once
#include "tieredq_scan_lookup_x86.h"

namespace tq::tieredq_detail {
__attribute__((target("avx512f,avx512bw")))
inline void lookup_epilogue(const FastScanCache& c, const FastScanLookupQuery& q, size_t first, __m512 dot, float* out, size_t output_first, size_t output_end, int fixed_cid = -1) {
  __m512 score;
  if (c.compact_meta) {
    __m512 cen, cw, flo, fstep;
    if (fixed_cid >= 0) {
      const auto m = single_compact_centroid_meta(c, q.centroid_scores, q.correction_weights, size_t(fixed_cid));
      cen = _mm512_set1_ps(m.cen); cw = _mm512_set1_ps(m.cw);
      flo = _mm512_set1_ps(m.f_lo); fstep = _mm512_set1_ps(m.f_step);
    } else {
      const auto cid = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.centroid.data() + first)));
      const __m512 cen0 = _mm512_i32gather_ps(cid, q.centroid_scores.data(), sizeof(float));
      const __m512 cw0 = _mm512_i32gather_ps(cid, q.correction_weights.data(), sizeof(float));
      const __m512 clo = _mm512_i32gather_ps(cid, c.c_lo.data(), sizeof(float));
      const __m512 cstep = _mm512_i32gather_ps(cid, c.c_step.data(), sizeof(float));
      cen = _mm512_add_ps(cen0, _mm512_mul_ps(cw0, clo));
      cw = _mm512_mul_ps(cw0, cstep);
      flo = _mm512_i32gather_ps(cid, c.f_lo.data(), sizeof(float));
      fstep = _mm512_i32gather_ps(cid, c.f_step.data(), sizeof(float));
    }
    const __m512 fq = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.factor_q.data() + first))));
    const __m512 cq = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.correction_q.data() + first))));
    const __m512 y = _mm512_add_ps(flo, _mm512_mul_ps(fstep, fq));
    const __m512 factor = _mm512_mul_ps(y, y);
    score = _mm512_add_ps(cen, _mm512_mul_ps(cw, cq));
    score = _mm512_add_ps(score, _mm512_mul_ps(factor, dot));
  } else {
    __m512 corr_weight;
    if (fixed_cid >= 0) {
      score = _mm512_set1_ps(q.centroid_scores[size_t(fixed_cid)]);
      corr_weight = _mm512_set1_ps(q.correction_weights[size_t(fixed_cid)]);
    } else {
      const auto cid = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.centroid.data() + first)));
      score = _mm512_i32gather_ps(cid, q.centroid_scores.data(), sizeof(float));
      corr_weight = _mm512_i32gather_ps(cid, q.correction_weights.data(), sizeof(float));
    }
    score = _mm512_add_ps(score, _mm512_mul_ps(corr_weight, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.correction.data() + first)))));
    score = _mm512_add_ps(score, _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.factor.data() + first))), dot));
  }
  const size_t n = std::min(lookup_vector_docs, output_end - first);
  _mm512_mask_storeu_ps(out + first - output_first, n == lookup_vector_docs ? 0xffff : (1u << n) - 1, score);
}
// Adds sections [section_begin, section_end) of Chunks consecutive 64-document chunks of one block, starting at chunk
// `first_chunk`, to dots[chunk][vector]. Split calls add in the same order as one call over every section.
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw"),always_inline))
inline void lookup_sections_avx512(const FastScanLookupCache& lookup, const FastScanLookupQuery& q, const uint8_t* base,
    size_t first_chunk, size_t section_begin, size_t section_end, __m512 (&dots)[Chunks][4],
    size_t stride = lookup_block_docs) {
  const auto mask = _mm512_set1_epi8(lookup_table_entries-1), ones = _mm512_set1_epi8(1);
  const auto order0 = _mm512_setr_epi64(0,1,8,9,2,3,10,11);
  const auto order1 = _mm512_setr_epi64(4,5,12,13,6,7,14,15);
  base += first_chunk*lookup_chunk_docs;
  for (size_t section = section_begin, start = section ? lookup.section_ends[section-1] : 0; section < section_end;
       start = lookup.section_ends[section++]) {
    __m512i sum[Chunks][2];
    for(size_t chunk=0;chunk<Chunks;++chunk)for(auto& x:sum[chunk])x=_mm512_setzero_si512();
    const size_t end = lookup.section_ends[section];
    const uint8_t* pair = base + (start / lookup_pair_groups) * stride;
    const int8_t* tbl = q.tables.data() + start * lookup_table_entries;
    for (size_t g = start; g < end; g += lookup_pair_groups, pair += stride, tbl += 2 * lookup_table_entries) {
      const auto t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl)));
      const auto t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tbl + lookup_table_entries)));
#pragma GCC unroll 4
      for(size_t chunk=0;chunk<Chunks;++chunk){
        const auto packed = _mm512_loadu_si512(pair + chunk*lookup_chunk_docs);
        const auto v0 = _mm512_shuffle_epi8(t0,_mm512_and_si512(packed,mask));
        const auto v1 = _mm512_shuffle_epi8(t1,_mm512_and_si512(_mm512_srli_epi16(packed,lookup_code_bits),mask));
        sum[chunk][0] = _mm512_add_epi16(sum[chunk][0],_mm512_maddubs_epi16(ones,_mm512_unpacklo_epi8(v0,v1)));
        sum[chunk][1] = _mm512_add_epi16(sum[chunk][1],_mm512_maddubs_epi16(ones,_mm512_unpackhi_epi8(v0,v1)));
      }
    }
    const auto scale = _mm512_set1_ps(q.scales[section]);
    // Byte unpacking is lane-local: restore document order before widening the section sums.
#pragma GCC unroll 4
    for(size_t chunk=0;chunk<Chunks;++chunk){
      const auto a = _mm512_permutex2var_epi64(sum[chunk][0],order0,sum[chunk][1]);
      const auto z = _mm512_permutex2var_epi64(sum[chunk][0],order1,sum[chunk][1]);
      dots[chunk][0] = _mm512_add_ps(dots[chunk][0],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(a))),scale));
      dots[chunk][1] = _mm512_add_ps(dots[chunk][1],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a,1))),scale));
      dots[chunk][2] = _mm512_add_ps(dots[chunk][2],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(z))),scale));
      dots[chunk][3] = _mm512_add_ps(dots[chunk][3],_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(z,1))),scale));
    }
  }
}
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw"),always_inline))
inline void lookup_chunks_avx512(const FastScanLookupCache& lookup, const FastScanLookupQuery& q, const uint8_t* base,
    size_t first_chunk, __m512 (&dots)[Chunks][4], size_t stride = lookup_block_docs) {
  for(size_t chunk=0;chunk<Chunks;++chunk)for(auto& dot:dots[chunk])dot=_mm512_setzero_ps();
  lookup_sections_avx512<Chunks>(lookup,q,base,first_chunk,0,lookup.section_ends.size(),dots,stride);
}
template<size_t Chunks>
__attribute__((target("avx512f,avx512bw")))
inline void scan_lookup_chunks_avx512(const FastScanCache& c, const FastScanLookupQuery& q, size_t block,
    size_t first_chunk, size_t first, size_t count, float* out, int fixed_cid = -1) {
  const auto& lookup=*c.lookup;
  __m512 dots[Chunks][4];
  const uint8_t* base=lookup.codes.data()+block*lookup.pairs()*lookup_block_docs;
  // Whole blocks keep their compile-time stride in the inlined loop; only a short tail block passes its own.
  const size_t stride=lookup.stride(block);
  if (stride==lookup_block_docs) lookup_chunks_avx512<Chunks>(lookup,q,base,first_chunk,dots);
  else lookup_chunks_avx512<Chunks>(lookup,q,base,first_chunk,dots,stride);
  for(size_t chunk=0;chunk<Chunks;++chunk)for(size_t t=0;t<4;++t){
    const size_t doc=block*lookup_block_docs+(first_chunk+chunk)*lookup_chunk_docs+t*lookup_vector_docs;
    if(doc>=first && doc<first+count)lookup_epilogue(c,q,doc,dots[chunk][t],out,first,first+count,fixed_cid);
  }
}
// Scores only the 64-document chunks that overlap [first, first + count); first is aligned to lookup_vector_docs.
__attribute__((target("avx512f,avx512bw")))
inline void scan_fast_lookup_avx512_range_cid(const FastScanCache& c, const FastScanLookupQuery& q,
    size_t first, size_t count, float* out, int fixed_cid) {
  constexpr size_t chunks = lookup_block_docs / lookup_chunk_docs;
  for (size_t b = first / lookup_block_docs; b < (first + count + lookup_block_docs - 1) / lookup_block_docs; ++b) {
    const size_t block_first=b*lookup_block_docs;
    const size_t chunk_begin=std::max(first,block_first)%lookup_block_docs/lookup_chunk_docs;
    const size_t chunk_end=(std::min(first+count,block_first+lookup_block_docs)-block_first+lookup_chunk_docs-1)/lookup_chunk_docs;
    switch (chunk_end-chunk_begin) {
      case chunks: scan_lookup_chunks_avx512<chunks>(c,q,b,0,first,count,out,fixed_cid); break;
      case 3: scan_lookup_chunks_avx512<3>(c,q,b,chunk_begin,first,count,out,fixed_cid); break;
      case 2: scan_lookup_chunks_avx512<2>(c,q,b,chunk_begin,first,count,out,fixed_cid); break;
      default: scan_lookup_chunks_avx512<1>(c,q,b,chunk_begin,first,count,out,fixed_cid); break;
    }
  }
}
inline void scan_fast_lookup_avx512_range(const FastScanCache& c, const FastScanLookupQuery& q,
    size_t first, size_t count, float* out) {
  scan_fast_lookup_avx512_range_cid(c,q,first,count,out,-1);
}

__attribute__((target("avx512f,avx512bw")))
inline void scan_fast_lookup_avx512(const FastScanCache& c, const FastScanLookupQuery& q, float* out) {
  scan_fast_lookup_avx512_range(c,q,0,c.count,out);
}

} // namespace tq::tieredq_detail
