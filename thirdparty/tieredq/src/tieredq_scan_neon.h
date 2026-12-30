// AArch64 FP32 scoring over sixteen-row byte planes: grouped tables for stored planes, one table per coordinate for
// row-major payloads, which are transposed a block at a time.
#pragma once
#include "tieredq_fast_rows_lanes.h"
#include "tieredq_layout.h"
#include "tieredq_scan_groups.h"
#include <arm_neon.h>
#include <array>
#include <utility>

namespace tq::tieredq_detail {
constexpr size_t neon_block_docs = 16;
constexpr size_t neon_float_lanes = sizeof(float32x4_t)/sizeof(float);
constexpr size_t neon_score_vectors = neon_block_docs/neon_float_lanes;
constexpr int neon_byte_bits = 8;
using NeonBlockScores = std::array<float32x4_t,neon_score_vectors>;

// The codes of up to eight bits at one bit offset, for all sixteen documents of a block.
__attribute__((always_inline)) inline std::array<uint32x4_t,neon_score_vectors> neon_block_codes(const uint8_t* block,
    uint32_t bit_offset,uint32_t bits) {
  const size_t byte=bit_offset/8;
  const int shift=bit_offset%8;
  const auto low=vld1q_u8(block+byte*neon_block_docs);
  uint16x8_t codes[2]={vmovl_u8(vget_low_u8(low)),vmovl_u8(vget_high_u8(low))};
  if (shift+bits>8) {
    const auto high=vld1q_u8(block+(byte+1)*neon_block_docs);
    codes[0]=vorrq_u16(codes[0],vshlq_n_u16(vmovl_u8(vget_low_u8(high)),8));
    codes[1]=vorrq_u16(codes[1],vshlq_n_u16(vmovl_u8(vget_high_u8(high)),8));
  }
  for (auto& code:codes) code=vandq_u16(vshlq_u16(code,vdupq_n_s16(-shift)),vdupq_n_u16((1u<<bits)-1));
  return {vmovl_u16(vget_low_u16(codes[0])),vmovl_u16(vget_high_u16(codes[0])),
          vmovl_u16(vget_low_u16(codes[1])),vmovl_u16(vget_high_u16(codes[1]))};
}

__attribute__((always_inline)) inline float32x4_t neon_lookup(const float* table, uint32x4_t codes, uint32_t bits) {
  const uint8x16_t byte_offsets = {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  const auto indices=vaddq_u8(vreinterpretq_u8_u32(vmulq_n_u32(codes,0x04040404)),byte_offsets);
  uint8x16x4_t low;
  for (size_t i=0;i<4;++i) low.val[i]=vld1q_u8(reinterpret_cast<const uint8_t*>(table)+i*16);
  auto values=vqtbl4q_u8(low,indices);
  if (bits>short_table_bits) {
    uint8x16x4_t high;
    for (size_t i=0;i<4;++i) high.val[i]=vld1q_u8(reinterpret_cast<const uint8_t*>(table)+64+i*16);
    values=vorrq_u8(values,vqtbl4q_u8(high,vsubq_u8(indices,vdupq_n_u8(64))));
  }
  return vreinterpretq_f32_u8(values);
}

inline NeonBlockScores neon_half_plane(const uint8_t* block,size_t offset) {
  const auto low=vld1q_u8(block+offset*neon_block_docs);
  const auto high=vld1q_u8(block+(offset+1)*neon_block_docs);
  const auto first=vreinterpretq_f16_u16(vorrq_u16(vmovl_u8(vget_low_u8(low)),vshll_n_u8(vget_low_u8(high),neon_byte_bits)));
  const auto last=vreinterpretq_f16_u16(vorrq_u16(vmovl_u8(vget_high_u8(low)),vshll_n_u8(vget_high_u8(high),neon_byte_bits)));
  return {vcvt_f32_f16(vget_low_f16(first)),vcvt_f32_f16(vget_high_f16(first)),
          vcvt_f32_f16(vget_low_f16(last)),vcvt_f32_f16(vget_high_f16(last))};
}

// Value arguments keep accumulator storage from escaping the grouped scoring loop.
__attribute__((always_inline)) inline void neon_finish(const uint8_t* block,const TieredQQuery& q,const Layout& layout,
    uint32_t centroids,NeonBlockScores sums,float* scores) {
  const auto* ids=block+layout.centroid_offset()*neon_block_docs;
  if (vmaxvq_u8(vld1q_u8(ids))>=centroids) throw std::runtime_error("TieredQ: invalid centroid id");
  const auto factors=neon_half_plane(block,layout.factor_offset());
  const auto corrections=neon_half_plane(block,layout.correction_offset());
  for (size_t lane=0;lane<sums.size();++lane) {
    const auto* id=ids+lane*neon_float_lanes;
    const float centers[neon_float_lanes]={q.centroid_scores[id[0]],q.centroid_scores[id[1]],q.centroid_scores[id[2]],q.centroid_scores[id[3]]};
    const float weights[neon_float_lanes]={q.correction_weights[id[0]],q.correction_weights[id[1]],q.correction_weights[id[2]],q.correction_weights[id[3]]};
    const auto corrected=vaddq_f32(vld1q_f32(centers),vmulq_f32(vld1q_f32(weights),corrections[lane]));
    vst1q_f32(scores+lane*neon_float_lanes,vaddq_f32(corrected,vmulq_f32(factors[lane],sums[lane])));
  }
}


// ---- Multi-query tile: decode each group once, then run one table pass per query ----
constexpr size_t neon_batch_queries = 4;
template<size_t Q> using NeonBatchScores = std::array<NeonBlockScores,Q>;

struct NeonTables {
  uint8x16x4_t low;
  uint8x16x4_t high;
};

__attribute__((always_inline)) inline NeonTables neon_load_tables(const float* table,uint32_t bits) {
  NeonTables loaded;
  const auto* bytes=reinterpret_cast<const uint8_t*>(table);
  for (size_t i=0;i<4;++i) loaded.low.val[i]=vld1q_u8(bytes+i*16);
  if (bits>short_table_bits) {
    for (size_t i=0;i<4;++i) loaded.high.val[i]=vld1q_u8(bytes+64+i*16);
  } else {
    loaded.high=loaded.low;
  }
  return loaded;
}

struct NeonTableLow { uint8x16x4_t low; };

__attribute__((always_inline)) inline NeonTableLow neon_load_table_low(const float* table) {
  NeonTableLow loaded;
  const auto* bytes=reinterpret_cast<const uint8_t*>(table);
  for (size_t i=0;i<4;++i) loaded.low.val[i]=vld1q_u8(bytes+i*16);
  return loaded;
}

__attribute__((always_inline)) inline float32x4_t neon_lookup_low(const NeonTableLow& table,uint32x4_t codes) {
  const uint8x16_t byte_offsets={0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  const auto indices=vaddq_u8(vreinterpretq_u8_u32(vmulq_n_u32(codes,0x04040404)),byte_offsets);
  return vreinterpretq_f32_u8(vqtbl4q_u8(table.low,indices));
}

__attribute__((always_inline)) inline float32x4_t neon_lookup_loaded(const NeonTables& table,uint32x4_t codes,uint32_t bits) {
  const uint8x16_t byte_offsets={0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  const auto indices=vaddq_u8(vreinterpretq_u8_u32(vmulq_n_u32(codes,0x04040404)),byte_offsets);
  auto values=vqtbl4q_u8(table.low,indices);
  if (bits>short_table_bits)
    values=vorrq_u8(values,vqtbl4q_u8(table.high,vsubq_u8(indices,vdupq_n_u8(64))));
  return vreinterpretq_f32_u8(values);
}

__attribute__((always_inline)) inline float32x4_t neon_gather(const float* table,uint32x4_t ids) {
  std::array<uint32_t,4> indices; vst1q_u32(indices.data(),ids);
  const float gathered[4]={table[indices[0]],table[indices[1]],table[indices[2]],table[indices[3]]};
  return vld1q_f32(gathered);
}

template<bool Simple>
__attribute__((always_inline)) inline void neon_score_query_group(const TieredQScanGroup& group,const TieredQQuery& q,
    const uint32x4_t ids[neon_score_vectors],NeonBlockScores& sums) {
  if constexpr (Simple) {
    const auto table=neon_load_table_low(q.scan_tables.data()+group.table);
    for (size_t lane=0;lane<neon_score_vectors;++lane)
      sums[lane]=vaddq_f32(sums[lane],neon_lookup_low(table,ids[lane]));
  } else if (group.table==TieredQScanGroup::wide) {
    const float* table=q.lut.data()+q.offsets[group.first];
    for (size_t lane=0;lane<neon_score_vectors;++lane)
      sums[lane]=vaddq_f32(sums[lane],neon_gather(table,ids[lane]));
  } else {
    const auto table=neon_load_tables(q.scan_tables.data()+group.table,group.bits);
    for (size_t lane=0;lane<neon_score_vectors;++lane)
      sums[lane]=vaddq_f32(sums[lane],neon_lookup_loaded(table,ids[lane],group.bits));
  }
}

template<bool Simple,size_t Q,size_t... I>
__attribute__((always_inline)) inline void neon_score_query_group_impl(const TieredQScanGroup& group,const TieredQQuery* queries,
    const uint32x4_t ids[neon_score_vectors],NeonBatchScores<Q>& sums,std::index_sequence<I...>) {
  (neon_score_query_group<Simple>(group,queries[I],ids,sums[I]),...);
}

template<bool Simple,size_t Q>
__attribute__((always_inline)) inline void neon_score_group_batch(const uint8_t* block,const TieredQScanGroup& group,
    const TieredQQuery* queries,NeonBatchScores<Q>& sums) {
  const auto ids=neon_block_codes(block,group.bit_offset,group.bits);
  neon_score_query_group_impl<Simple,Q>(group,queries,ids.data(),sums,std::make_index_sequence<Q>{});
}

template<size_t Q,size_t... I>
__attribute__((always_inline)) inline void neon_finish_batch_impl(const uint8_t* block,const TieredQQuery* queries,const Layout& layout,
    uint32_t centroids,const NeonBatchScores<Q>& sums,float* scores,size_t score_stride,size_t begin,
    std::index_sequence<I...>) {
  (neon_finish(block,queries[I],layout,centroids,sums[I],scores+I*score_stride+begin),...);
}

inline bool neon_plan_simple(const std::vector<TieredQScanGroup>& groups) {
  for (const auto& group:groups)
    if (group.table==TieredQScanGroup::wide || group.bits>short_table_bits) return false;
  return true;
}

template<bool Simple,size_t Q>
__attribute__((always_inline)) inline size_t scan_neon_batch_impl(const uint8_t* payload,size_t count,size_t stride,
    const TieredQQuery* queries,const Layout& layout,uint32_t centroids,float* scores,size_t score_stride) {
  size_t begin=0;
  for (;count-begin>=neon_block_docs;begin+=neon_block_docs) {
    const auto* block=payload+begin*stride;
    NeonBatchScores<Q> sums;
    for (auto& block_sums:sums) for (auto& sum:block_sums) sum=vdupq_n_f32(0);
    for (const auto& group:queries[0].scan_groups)
      neon_score_group_batch<Simple,Q>(block,group,queries,sums);
    neon_finish_batch_impl<Q>(block,queries,layout,centroids,sums,scores,score_stride,begin,
        std::make_index_sequence<Q>{});
  }
  return begin;
}

template<size_t Q>
inline size_t scan_neon_batch(const uint8_t* payload,size_t count,size_t stride,
    const TieredQQuery* queries,const Layout& layout,uint32_t centroids,float* scores,size_t score_stride) {
  return scan_neon_batch_impl<false,Q>(payload,count,stride,queries,layout,centroids,scores,score_stride);
}

template<bool Simple>
inline size_t scan_neon_impl(const uint8_t* payload,size_t count,size_t stride,
    const TieredQQuery& q,const Layout& layout,uint32_t centroids,float* scores) {
  size_t begin=0;
  for (;count-begin>=neon_block_docs;begin+=neon_block_docs) {
    const auto* block=payload+begin*stride;
    NeonBlockScores sums={vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0),vdupq_n_f32(0)};
#pragma clang loop unroll_count(8)
    for (size_t gi=0;gi<q.scan_groups.size();++gi) {
      const auto& group=q.scan_groups[gi];
      const auto ids=neon_block_codes(block,group.bit_offset,group.bits);
      neon_score_query_group<Simple>(group,q,ids.data(),sums);
    }
    neon_finish(block,q,layout,centroids,sums,scores+begin);
  }
  return begin;
}

inline size_t scan_neon(const uint8_t* payload,size_t count,size_t stride,
    const TieredQQuery& q,const Layout& layout,uint32_t centroids,float* scores) {
  if (neon_plan_simple(q.scan_groups))
    return scan_neon_impl<true>(payload,count,stride,q,layout,centroids,scores);
  return scan_neon_impl<false>(payload,count,stride,q,layout,centroids,scores);
}

// Sixteen row-major documents -> byte planes.
inline void neon_transpose_block(const uint8_t* rows,size_t stride,uint8_t* block) {
  size_t byte=0;
  for (;byte+neon_block_docs<=stride;byte+=neon_block_docs) {
    uint8x16_t planes[neon_block_docs];
    fast_rows::transpose_bytes_16(rows+byte,stride,planes);
    for (size_t i=0;i<neon_block_docs;++i) vst1q_u8(block+(byte+i)*neon_block_docs,planes[i]);
  }
  for (;byte<stride;++byte) for (size_t doc=0;doc<neon_block_docs;++doc) block[byte*neon_block_docs+doc]=rows[doc*stride+byte];
}

// Row-major payloads, whole blocks only. Coordinates add in ascending order, so scores equal the scalar scorer's.
// Codes span at most two bytes.
inline size_t scan_neon_rows(const uint8_t* payload,size_t count,size_t stride,const std::vector<TieredQTier>& tiers,
    const TieredQQuery& q,const Layout& layout,uint32_t centroids,float* scores) {
  constexpr uint32_t widest_register_bits=short_table_bits+1;
  std::vector<uint8_t> block(stride*neon_block_docs);
  size_t begin=0;
  for (;count-begin>=neon_block_docs;begin+=neon_block_docs) {
    neon_transpose_block(payload+begin*stride,stride,block.data());
    NeonBlockScores sums;
    for (auto& sum:sums) sum=vdupq_n_f32(0);
    for (const auto& tier:tiers) for (uint32_t j=0;j<tier.dimensions;++j) {
      const auto ids=neon_block_codes(block.data(),tier.bit_offset+j*tier.bits,tier.bits);
      const float* table=q.lut.data()+q.offsets[tier.start+j];
      float padded[1u<<short_table_bits]={};  // register lookups read sixteen entries
      if (tier.bits<short_table_bits) { std::copy_n(table,size_t(1)<<tier.bits,padded); table=padded; }
      for (size_t lane=0;lane<neon_score_vectors;++lane)
        sums[lane]=vaddq_f32(sums[lane],tier.bits<=widest_register_bits ? neon_lookup(table,ids[lane],tier.bits)
                                                                       : neon_gather(table,ids[lane]));
    }
    neon_finish(block.data(),q,layout,centroids,sums,scores+begin);
  }
  return begin;
}
} // namespace tq::tieredq_detail
