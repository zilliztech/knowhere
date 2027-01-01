// Compact full-scan cache and query-specific byte tables for x86 models with at most four bits per coordinate.
// Pairs of lookup codes share a byte; groups of tables share a scale to bound quantization error.
// Additive 3-bit codes are scored as a 2-bit and a 1-bit part that share groups with the 2- and 1-bit tiers
// (tieredq_lookup_layout.h); groups are re-derived from the model's tiers and levels, so persisted lookup codes
// need no layout tag. Models without the split keep one run of groups per tier.
#pragma once
#include "tieredq_scan_int8.h"
#include "tieredq_query_projection_x86.h"
#include <array>
#include <cmath>
#include <limits>
#include "tieredq_parallel.h"
#include <optional>

namespace tq::tieredq_detail {
constexpr size_t lookup_vector_docs=16, lookup_chunk_docs=64;
constexpr size_t lookup_block_docs=256, lookup_table_entries=size_t(1)<<lookup_code_bits, lookup_scale_groups=32;
constexpr int lookup_quant_max=127;
static_assert(lookup_scale_groups%2==0 && lookup_scale_groups*lookup_quant_max<=INT16_MAX);
// One coordinate of a group: the row offset of its whole code, its rank and which part of the code it scores
// (whole_code_part, or an index into its width's split, whose bits start at part_shift of the split code).
// tier indexes tier_levels when per-tier conditional-expectation prefix codebooks are active (#86).
struct LookupSlot { uint32_t bit, rank, code_bits, part, part_shift, tier = whole_code_part; };
// count coordinates whose (part) codes are bits wide, packed from the low nibble bit up.
struct FastLookupGroup { uint32_t count, bits; std::array<LookupSlot,lookup_code_bits> slots; };
struct FastScanLookupCache {
  FastQueryProjection projection;
  std::vector<FastLookupGroup> groups;
  BlockArray<uint8_t> codes;
  std::vector<std::vector<float>> levels;
  std::vector<std::vector<float>> tier_levels; // optional per-tier prefix codebooks for narrow bit-splits
  AdditiveSplits splits; // per code width, present when that codebook is additive
  std::vector<uint32_t> section_ends; // exclusive last group of each section of groups sharing a table scale
  std::vector<float> code_probability; // per group and nibble code, for unit-Gaussian coordinates (pruning bounds)
  FastScanLookupCache without_codes() const {
    return {projection,groups,{},levels,tier_levels,splits,section_ends,code_probability};
  }
  // A view of one caller block (ListBlocks) may end on a shorter block: tail_block's pair rows are tail_docs
  // apart (a multiple of lookup_vector_docs, with read slack after it); every other block keeps lookup_block_docs.
  size_t tail_block = SIZE_MAX, tail_docs = lookup_block_docs;
  size_t stride(size_t block) const { return block==tail_block ? tail_docs : lookup_block_docs; }
  size_t pairs() const { return lookup_group_bytes(groups.size()); }
  size_t allocated_bytes() const {
    size_t bytes=sizeof(*this)+projection.allocated_bytes()+groups.capacity()*sizeof(FastLookupGroup)+codes.capacity();
    bytes+=section_ends.capacity()*sizeof(uint32_t)+code_probability.capacity()*sizeof(float);
    bytes+=levels.capacity()*sizeof(std::vector<float>)+tier_levels.capacity()*sizeof(std::vector<float>);
    for (const auto& book:levels) bytes+=book.capacity()*sizeof(float);
    for (const auto& book:tier_levels) bytes+=book.capacity()*sizeof(float);
    for (const auto& split:splits) if (split) for (const auto& book:split->part_levels) bytes+=book.capacity()*sizeof(float);
    return bytes;
  }
  // Levels of one coordinate's (part) codes: its per-tier prefix book, its codebook, or one additive part.
  const std::vector<float>& slot_levels(const LookupSlot& slot) const {
    if (slot.part==whole_code_part) {
      if (slot.tier<tier_levels.size() && !tier_levels[slot.tier].empty()) return tier_levels[slot.tier];
      return levels[slot.code_bits];
    }
    return splits[slot.code_bits]->part_levels[slot.part];
  }
};
// Without a split, each tier packs its own groups in tier order. With one (or pack_same_width for per-tier narrow
// splits), coordinates join per-width streams emitted in order of each width's first appearance.
inline std::vector<FastLookupGroup> fast_lookup_groups(const std::vector<TieredQTier>& tiers,const AdditiveSplits& splits,
                                                       bool pack_same_width=false) {
  const bool split=pack_same_width || std::any_of(splits.begin(),splits.end(),[](const auto& s) { return s.has_value(); });
  std::vector<std::vector<LookupSlot>> streams;
  std::vector<uint32_t> stream_bits;
  std::array<int,lookup_code_bits+1> stream_of; stream_of.fill(-1);
  auto stream=[&](uint32_t bits) -> std::vector<LookupSlot>& {
    if (!split || stream_of[bits]<0) { stream_of[bits]=int(streams.size()); streams.emplace_back(); stream_bits.push_back(bits); }
    return streams[size_t(stream_of[bits])];
  };
  for (size_t ti=0;ti<tiers.size();++ti) {
    const auto& tier=tiers[ti];
    if (!splits[tier.bits]) {
      auto& whole=stream(tier.bits);
      for (uint32_t j=0;j<tier.dimensions;++j)
        whole.push_back({tier.bit_offset+j*tier.bits,tier.start+j,tier.bits,whole_code_part,0,uint32_t(ti)});
      continue;
    }
    uint32_t shift=0;
    for (uint32_t part=0;part<splits[tier.bits]->part_bits.size();++part) {
      const uint32_t bits=splits[tier.bits]->part_bits[part];
      auto& parts=stream(bits);
      for (uint32_t j=0;j<tier.dimensions;++j)
        parts.push_back({tier.bit_offset+j*tier.bits,tier.start+j,tier.bits,part,shift,uint32_t(ti)});
      shift+=bits;
    }
  }
  std::vector<FastLookupGroup> groups;
  for (size_t s=0;s<streams.size();++s) {
    const auto& slots=streams[s];
    if (slots.empty()) continue;
    const uint32_t bits=stream_bits[s];
    const uint32_t per_group=lookup_coordinates_per_group(bits);
    for (size_t j=0;j<slots.size();j+=per_group) {
      FastLookupGroup group{uint32_t(std::min<size_t>(per_group,slots.size()-j)),bits,{}};
      std::copy_n(slots.begin()+j,group.count,group.slots.begin());
      groups.push_back(group);
    }
  }
  return groups;
}
// Packed nibble code of one group for a document row.
inline uint32_t lookup_group_code(const FastScanLookupCache& cache,const FastLookupGroup& group,const uint8_t* row) {
  const uint32_t mask=(1u<<group.bits)-1;
  uint32_t code=0;
  for (uint32_t j=0;j<group.count;++j) {
    const auto& slot=group.slots[j];
    uint32_t part=uint32_t(read_code(row,slot.bit,slot.code_bits));
    if (slot.part!=whole_code_part) part=uint32_t(cache.splits[slot.code_bits]->code[part])>>slot.part_shift;
    code|=(part&mask)<<(j*group.bits);
  }
  return code;
}
inline size_t fast_lookup_position(const FastScanLookupCache& cache,size_t doc,size_t group) {
  const size_t block=doc/lookup_block_docs;
  return block*cache.pairs()*lookup_block_docs+group/lookup_pair_groups*cache.stride(block)+doc%lookup_block_docs;
}
// Hoists split-table pointers out of the per-document packing loop for one nibble group.
struct FastGroupPacker {
  uint32_t count = 0, bits = 0, mask = 0;
  std::array<uint32_t, lookup_code_bits> bit{}, code_bits{}, part_shift{};
  std::array<const uint8_t*, lookup_code_bits> split_code{};
  FastGroupPacker() = default;
  FastGroupPacker(const FastScanLookupCache& cache, const FastLookupGroup& group)
      : count(group.count), bits(group.bits), mask((1u << group.bits) - 1) {
    for (uint32_t j = 0; j < count; ++j) {
      const auto& slot = group.slots[j];
      bit[j] = slot.bit;
      code_bits[j] = slot.code_bits;
      part_shift[j] = slot.part_shift;
      split_code[j] = slot.part == whole_code_part ? nullptr : cache.splits[slot.code_bits]->code.data();
    }
  }
  inline uint8_t pack(const uint8_t* row) const {
    uint32_t code = 0;
    for (uint32_t j = 0; j < count; ++j) {
      uint32_t part = uint32_t(read_code(row, bit[j], code_bits[j]));
      if (split_code[j]) part = uint32_t(split_code[j][part]) >> part_shift[j];
      code |= (part & mask) << (j * bits);
    }
    return uint8_t(code);
  }
};
// Packs rows[0..count) into lookup.codes starting at first_doc, parallelized across disjoint lookup_block_docs blocks
// with sequential pair-major writes inside each block.
inline void pack_lookup_row(FastScanLookupCache& lookup, const uint8_t* row, size_t doc) {
  for (size_t g = 0; g < lookup.groups.size(); ++g) {
    const uint8_t code = uint8_t(lookup_group_code(lookup, lookup.groups[g], row));
    const size_t pos = fast_lookup_position(lookup, doc, g);
    const size_t shift = (g % lookup_pair_groups) * lookup_code_bits;
    lookup.codes[pos] = uint8_t((lookup.codes[pos] & ~((lookup_table_entries - 1) << shift)) | (code << shift));
  }
}
inline std::vector<FastGroupPacker> lookup_packers(const FastScanLookupCache& lookup) {
  std::vector<FastGroupPacker> packers;
  packers.reserve(lookup.groups.size());
  for (const auto& group : lookup.groups) packers.emplace_back(lookup, group);
  return packers;
}
// Writes the pair bytes of n rows to the first n lanes of a block whose pair rows are block_stride apart.
inline void pack_lookup_block(const std::vector<FastGroupPacker>& packers, const uint8_t* rows, size_t stride, size_t n,
                              uint8_t* block, size_t block_stride) {
  for (size_t g = 0; g < packers.size(); g += lookup_pair_groups, block += block_stride) {
    const auto& p0 = packers[g];
    if (g + 1 < packers.size()) {
      const auto& p1 = packers[g + 1];
      for (size_t lane = 0; lane < n; ++lane) {
        const uint8_t* row = rows + lane * stride;
        block[lane] = uint8_t(p0.pack(row) | (p1.pack(row) << lookup_code_bits));
      }
    } else {
      for (size_t lane = 0; lane < n; ++lane) block[lane] = p0.pack(rows + lane * stride);
    }
  }
}
inline void pack_lookup_rows(FastScanLookupCache& lookup, const uint8_t* rows, size_t stride,
                             size_t first_doc, size_t count) {
  if (!count) return;
  const size_t pairs = lookup.pairs();
  const size_t rem_in_block = first_doc % lookup_block_docs;
  const size_t lead = rem_in_block ? std::min(count, lookup_block_docs - rem_in_block) : 0;
  for (size_t i = 0; i < lead; ++i) pack_lookup_row(lookup, rows + i * stride, first_doc + i);
  const size_t rest = count - lead;
  if (!rest) return;
  const auto packers = lookup_packers(lookup);
  const size_t start_doc = first_doc + lead;
  const size_t num_blocks = (rest + lookup_block_docs - 1) / lookup_block_docs;
  tieredq_detail::parallel_for(num_blocks, [&](size_t b) {
    const size_t i0 = lead + b * lookup_block_docs;
    const size_t n = std::min(lookup_block_docs, rest - b * lookup_block_docs);
    const size_t block_idx = (start_doc / lookup_block_docs) + b;
    const size_t block_stride = lookup.stride(block_idx);
    uint8_t* block_dst = lookup.codes.data() + block_idx * pairs * lookup_block_docs;
    pack_lookup_block(packers, rows + i0 * stride, stride, n, block_dst, block_stride);
  }, num_blocks > 1 ? 0 : 1);
}
struct FastScanLookupQuery {
  std::vector<int8_t> tables;
  std::vector<float> scales, centroid_scores, correction_weights;
};
inline bool fast_lookup_supported(const std::vector<TieredQTier>& tiers) {
  return std::all_of(tiers.begin(),tiers.end(),[](const auto& tier) { return tier.bits<=lookup_code_bits; });
}

inline std::vector<double> gaussian_code_masses(const std::vector<float>& book) {
  auto cdf=[](double x) { return 0.5*std::erfc(-x/std::sqrt(2.0)); };
  std::vector<double> masses(book.size());
  double below=0;
  for (size_t i=0;i<book.size();++i) {
    const double above=i+1<book.size() ? cdf(0.5*(double(book[i])+book[i+1])) : 1.0;
    masses[i]=above-below; below=above;
  }
  return masses;
}
// Group code probabilities as products of independent slot marginals; bits past a group's slots stay zero.
inline void lookup_code_probabilities(FastScanLookupCache& cache) {
  cache.code_probability.assign(cache.groups.size()*lookup_table_entries,0.0f);
  for (size_t g=0;g<cache.groups.size();++g) {
    const auto& group=cache.groups[g];
    std::vector<double> joint(1,1.0);
    for (uint32_t j=0;j<group.count;++j) {
      const auto& slot=group.slots[j];
      const auto& book=slot.part==whole_code_part ? cache.slot_levels(slot) : cache.levels[slot.code_bits];
      const auto masses=gaussian_code_masses(book);
      std::vector<double> marginal(size_t(1)<<group.bits,0.0);
      for (size_t code=0;code<masses.size();++code) {
        const uint32_t part=slot.part==whole_code_part ? uint32_t(code) : uint32_t(cache.splits[slot.code_bits]->code[code])>>slot.part_shift;
        marginal[part&((1u<<group.bits)-1)]+=masses[code];
      }
      std::vector<double> next(joint.size()*marginal.size());
      for (size_t value=0;value<marginal.size();++value) for (size_t low=0;low<joint.size();++low)
        next[(value<<(j*group.bits))|low]=joint[low]*marginal[value];
      joint=std::move(next);
    }
    for (size_t code=0;code<joint.size();++code) cache.code_probability[g*lookup_table_entries+code]=float(joint[code]);
  }
}
inline void uniform_lookup_sections(FastScanLookupCache& cache,size_t section_groups) {
  cache.section_ends.clear();
  for (size_t end=section_groups;end<cache.groups.size();end+=section_groups) cache.section_ends.push_back(uint32_t(end));
  if (!cache.groups.empty()) cache.section_ends.push_back(uint32_t(cache.groups.size()));
}
inline std::shared_ptr<FastScanCache> build_fast_lookup_cache(
    const std::vector<std::vector<float>>& levels, const std::vector<TieredQTier>& tiers,
    FastQueryProjection projection, size_t count, size_t stride, size_t code_bytes,
    size_t num_centroids, const uint8_t* rows, bool compact_meta = false,
    std::vector<std::vector<float>> tier_levels = {}) {
  auto cache=std::make_shared<FastScanCache>();
  auto lookup=std::make_shared<FastScanLookupCache>();
  cache->count=count; cache->dimensions=projection.weights;
  cache->blocks=(count+lookup_block_docs-1)/lookup_block_docs;
  lookup->projection=std::move(projection); lookup->levels=levels;
  const bool has_tier_levels=!tier_levels.empty();
  lookup->tier_levels=std::move(tier_levels);
  if (has_tier_levels) {
    // Per-tier codebooks: 3-bit codes split only when one codebook serves all of them.
    const auto three=std::find_if(tiers.begin(),tiers.end(),[](const auto& tier) { return tier.bits==split_code_bits; });
    if (three!=tiers.end()) lookup->levels[split_code_bits]=lookup->tier_levels[size_t(three-tiers.begin())];
    bool shared=three!=tiers.end();
    for (size_t t=0;t<tiers.size();++t)
      shared&=tiers[t].bits!=split_code_bits || lookup->tier_levels[t]==lookup->levels[split_code_bits];
    if (shared) lookup->splits=additive_splits(lookup->levels);
  } else lookup->splits=additive_splits(levels);
  lookup->groups=fast_lookup_groups(tiers,lookup->splits,has_tier_levels);
  uniform_lookup_sections(*lookup,lookup_scale_groups);
  lookup_code_probabilities(*lookup);
  lookup->codes.assign(cache->blocks*lookup->pairs()*lookup_block_docs,0);
  build_fast_scan_metadata(*cache,cache->blocks*lookup_block_docs,stride,code_bytes,num_centroids,rows,compact_meta);
  pack_lookup_rows(*lookup,rows,stride,0,count);
  cache->lookup=std::move(lookup);
  return cache;
}
// std::lround's half-away-from-zero rounding without the libm call (exact: x - trunc(x) is representable).
inline float round_half_away(float x) {
  const float whole=std::trunc(x);
  return std::fabs(x-whole)>=0.5f ? whole+std::copysign(1.0f,x) : whole;
}
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
// One register per group holds its 16 entries; each entry keeps the scalar sequence (0, then + weight * level per
// slot in order), the same scale and the same half-away rounding, so tables match the portable build bit for bit.
__attribute__((target("avx512f,avx512bw")))
inline void fast_lookup_tables_avx512(const FastScanLookupCache& cache,const float* weights,FastScanLookupQuery& query) {
  static_assert(lookup_table_entries==16);
  const auto codes=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
  const auto magnitude=_mm512_set1_epi32(INT32_MAX);
  alignas(64) float values[lookup_scale_groups*lookup_table_entries];
  for (size_t section=0,start=0;section<cache.section_ends.size();start=cache.section_ends[section++]) {
    const size_t count=cache.section_ends[section]-start;
    auto peak=_mm512_setzero_ps();
    for (size_t g=0;g<count;++g) {
      const auto& group=cache.groups[start+g];
      const auto mask=_mm512_set1_epi32(int((1u<<group.bits)-1));
      auto value=_mm512_setzero_ps();
      for (uint32_t j=0;j<group.count;++j) {
        const auto& levels=cache.slot_levels(group.slots[j]);
        const auto book=_mm512_maskz_loadu_ps(__mmask16((1u<<levels.size())-1),levels.data());
        const auto index=_mm512_and_si512(_mm512_srlv_epi32(codes,_mm512_set1_epi32(int(j*group.bits))),mask);
        value=_mm512_add_ps(value,_mm512_mul_ps(_mm512_set1_ps(weights[group.slots[j].rank]),_mm512_permutexvar_ps(index,book)));
      }
      // x - x is zero exactly for finite x.
      if (_mm512_cmp_ps_mask(_mm512_sub_ps(value,value),_mm512_setzero_ps(),_CMP_EQ_OQ)!=0xFFFF)
        throw std::runtime_error("TieredQ: nonfinite fast scan table");
      _mm512_store_ps(values+g*lookup_table_entries,value);
      peak=_mm512_max_ps(peak,_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(value),magnitude)));
    }
    const float largest=_mm512_reduce_max_ps(peak);
    const float scale=largest>0 ? std::max(largest/lookup_quant_max,std::numeric_limits<float>::min()) : 1;
    query.scales.push_back(scale);
    const auto divisor=_mm512_set1_ps(scale),half=_mm512_set1_ps(0.5f),one=_mm512_set1_ps(1.0f);
    const auto low=_mm512_set1_ps(-float(lookup_quant_max)),high=_mm512_set1_ps(float(lookup_quant_max));
    for (size_t g=0;g<count;++g) {
      const auto x=_mm512_div_ps(_mm512_load_ps(values+g*lookup_table_entries),divisor);
      const auto whole=_mm512_roundscale_ps(x,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
      const auto fraction=_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_sub_ps(x,whole)),magnitude));
      const auto away=_mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(one),
          _mm512_andnot_si512(magnitude,_mm512_castps_si512(x))));
      auto rounded=_mm512_mask_add_ps(whole,_mm512_cmp_ps_mask(fraction,half,_CMP_GE_OQ),whole,away);
      rounded=_mm512_min_ps(_mm512_max_ps(rounded,low),high);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(query.tables.data()+(start+g)*lookup_table_entries),
          _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(rounded)));
    }
  }
}
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
// AVX2 twin of fast_lookup_tables_avx512: two registers per group (entries 0-7, 8-15), the same scalar sequence per
// entry (0, then + weight * level per slot in order, no FMA), scale and half-away rounding, so tables match the
// portable build bit for bit.
__attribute__((target("avx2")))
inline void fast_lookup_tables_avx2(const FastScanLookupCache& cache,const float* weights,FastScanLookupQuery& query) {
  static_assert(lookup_table_entries==16);
  constexpr size_t lanes=8,halves=lookup_table_entries/lanes;
  const __m256i codes[halves]={_mm256_setr_epi32(0,1,2,3,4,5,6,7),_mm256_setr_epi32(8,9,10,11,12,13,14,15)};
  const auto magnitude=_mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
  alignas(32) float values[lookup_scale_groups*lookup_table_entries];
  for (size_t section=0,start=0;section<cache.section_ends.size();start=cache.section_ends[section++]) {
    const size_t count=cache.section_ends[section]-start;
    auto peak=_mm256_setzero_ps();
    for (size_t g=0;g<count;++g) {
      const auto& group=cache.groups[start+g];
      const auto mask=_mm256_set1_epi32(int((1u<<group.bits)-1));
      __m256 value[halves]={_mm256_setzero_ps(),_mm256_setzero_ps()};
      for (uint32_t j=0;j<group.count;++j) {
        // the book in two registers (levels 0-7, 8-15; lanes past its size read zero, as the AVX-512 masked load):
        // vpermps picks by the low 3 index bits, bit 3 selects the register, so no gathers
        const auto& levels=cache.slot_levels(group.slots[j]);
        const auto size=_mm256_set1_epi32(int(std::min(levels.size(),lookup_table_entries)));
        const __m256 book[halves]={
            _mm256_maskload_ps(levels.data(),_mm256_cmpgt_epi32(size,codes[0])),
            _mm256_maskload_ps(levels.data()+lanes,_mm256_cmpgt_epi32(size,codes[1]))};
        const auto weight=_mm256_set1_ps(weights[group.slots[j].rank]);
        const auto shift=_mm256_set1_epi32(int(j*group.bits));
        for (size_t h=0;h<halves;++h) {
          const auto index=_mm256_and_si256(_mm256_srlv_epi32(codes[h],shift),mask);
          const auto upper=_mm256_castsi256_ps(_mm256_cmpgt_epi32(index,_mm256_set1_epi32(int(lanes-1))));
          const auto level=_mm256_blendv_ps(_mm256_permutevar8x32_ps(book[0],index),_mm256_permutevar8x32_ps(book[1],index),upper);
          value[h]=_mm256_add_ps(value[h],_mm256_mul_ps(weight,level));
        }
      }
      for (size_t h=0;h<halves;++h) {
        // x - x is zero exactly for finite x.
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(value[h],value[h]),_mm256_setzero_ps(),_CMP_EQ_OQ))!=0xFF)
          throw std::runtime_error("TieredQ: nonfinite fast scan table");
        _mm256_store_ps(values+g*lookup_table_entries+h*lanes,value[h]);
        peak=_mm256_max_ps(peak,_mm256_and_ps(value[h],magnitude));
      }
    }
    alignas(32) float peaks[lanes];
    _mm256_store_ps(peaks,peak);
    const float largest=*std::max_element(peaks,peaks+lanes);
    const float scale=largest>0 ? std::max(largest/lookup_quant_max,std::numeric_limits<float>::min()) : 1;
    query.scales.push_back(scale);
    const auto divisor=_mm256_set1_ps(scale),half=_mm256_set1_ps(0.5f),one=_mm256_set1_ps(1.0f);
    const auto low=_mm256_set1_ps(-float(lookup_quant_max)),high=_mm256_set1_ps(float(lookup_quant_max));
    for (size_t g=0;g<count;++g) {
      __m256i whole_codes[halves];
      for (size_t h=0;h<halves;++h) {
        const auto x=_mm256_div_ps(_mm256_load_ps(values+g*lookup_table_entries+h*lanes),divisor);
        const auto whole=_mm256_round_ps(x,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
        const auto fraction=_mm256_and_ps(_mm256_sub_ps(x,whole),magnitude);
        const auto away=_mm256_or_ps(one,_mm256_andnot_ps(magnitude,x));
        auto rounded=_mm256_blendv_ps(whole,_mm256_add_ps(whole,away),_mm256_cmp_ps(fraction,half,_CMP_GE_OQ));
        rounded=_mm256_min_ps(_mm256_max_ps(rounded,low),high);
        whole_codes[h]=_mm256_cvttps_epi32(rounded);
      }
      // entries lie in [-lookup_quant_max, lookup_quant_max]: the saturating packs keep them exactly, in order
      const auto words_low=_mm_packs_epi32(_mm256_castsi256_si128(whole_codes[0]),_mm256_extracti128_si256(whole_codes[0],1));
      const auto words_high=_mm_packs_epi32(_mm256_castsi256_si128(whole_codes[1]),_mm256_extracti128_si256(whole_codes[1],1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(query.tables.data()+(start+g)*lookup_table_entries),
          _mm_packs_epi16(words_low,words_high));
    }
  }
}
#elif defined(__aarch64__)
// NEON twin: four registers per group. vrnda rounds half away from zero, as round_half_away.
inline void fast_lookup_tables_neon(const FastScanLookupCache& cache,const float* weights,FastScanLookupQuery& query) {
  constexpr size_t lanes=4,quarters=lookup_table_entries/lanes;
  static_assert(lookup_table_entries==16);
  constexpr uint32_t bytes_of_index=0x04040404u,byte_offsets=0x03020100u;
  const uint32x4_t codes[quarters]={{0,1,2,3},{4,5,6,7},{8,9,10,11},{12,13,14,15}};
  float values[lookup_scale_groups*lookup_table_entries];
  for (size_t section=0,start=0;section<cache.section_ends.size();start=cache.section_ends[section++]) {
    const size_t count=cache.section_ends[section]-start;
    float32x4_t peak=vdupq_n_f32(0);
    for (size_t g=0;g<count;++g) {
      const auto& group=cache.groups[start+g];
      const uint32x4_t mask=vdupq_n_u32((1u<<group.bits)-1);
      float32x4_t value[quarters];
      for (auto& entry:value) entry=vdupq_n_f32(0);
      for (uint32_t j=0;j<group.count;++j) {
        const auto& levels=cache.slot_levels(group.slots[j]);
        float padded[lookup_table_entries]={};
        std::copy_n(levels.data(),std::min(levels.size(),lookup_table_entries),padded);
        const uint8x16x4_t book=vld1q_u8_x4(reinterpret_cast<const uint8_t*>(padded));
        const float weight=weights[group.slots[j].rank];
        const int32x4_t shift=vdupq_n_s32(-int32_t(j*group.bits));  // vshl shifts right by negative counts
        for (size_t h=0;h<quarters;++h) {
          const uint32x4_t index=vandq_u32(vshlq_u32(codes[h],shift),mask);
          const uint32x4_t bytes=vaddq_u32(vmulq_n_u32(index,bytes_of_index),vdupq_n_u32(byte_offsets));
          const float32x4_t level=vreinterpretq_f32_u8(vqtbl4q_u8(book,vreinterpretq_u8_u32(bytes)));
          value[h]=vaddq_f32(value[h],vmulq_n_f32(level,weight));
        }
      }
      for (size_t h=0;h<quarters;++h) {
        // x - x is zero exactly for finite x.
        if (!vminvq_u32(vceqzq_f32(vsubq_f32(value[h],value[h])))) throw std::runtime_error("TieredQ: nonfinite fast scan table");
        vst1q_f32(values+g*lookup_table_entries+h*lanes,value[h]);
        peak=vmaxq_f32(peak,vabsq_f32(value[h]));
      }
    }
    const float largest=vmaxvq_f32(peak);
    const float scale=largest>0 ? std::max(largest/lookup_quant_max,std::numeric_limits<float>::min()) : 1;
    query.scales.push_back(scale);
    const float32x4_t divisor=vdupq_n_f32(scale),low=vdupq_n_f32(-float(lookup_quant_max)),high=vdupq_n_f32(float(lookup_quant_max));
    for (size_t g=0;g<count;++g) {
      int16x4_t words[quarters];
      for (size_t h=0;h<quarters;++h) {
        const float32x4_t rounded=vrndaq_f32(vdivq_f32(vld1q_f32(values+g*lookup_table_entries+h*lanes),divisor));
        words[h]=vmovn_s32(vcvtq_s32_f32(vminq_f32(vmaxq_f32(rounded,low),high)));
      }
      vst1q_s8(query.tables.data()+(start+g)*lookup_table_entries,
               vcombine_s8(vmovn_s16(vcombine_s16(words[0],words[1])),vmovn_s16(vcombine_s16(words[2],words[3]))));
    }
  }
}
#endif
inline void fast_lookup_tables_scalar(const FastScanLookupCache& cache,const float* output,FastScanLookupQuery& query) {
  std::array<float,lookup_scale_groups*lookup_table_entries> values;
  for (size_t section=0,start=0;section<cache.section_ends.size();start=cache.section_ends[section++]) {
    const size_t count=cache.section_ends[section]-start;
    float peak=0;
    for (size_t g=0;g<count;++g) {
      const auto& group=cache.groups[start+g];
      const uint32_t mask=(1u<<group.bits)-1;
      for (size_t code=0;code<lookup_table_entries;++code) {
        float value=0;
        for (uint32_t j=0;j<group.count;++j)
          value+=output[group.slots[j].rank]*cache.slot_levels(group.slots[j])[(code>>(j*group.bits))&mask];
        if (!std::isfinite(value)) throw std::runtime_error("TieredQ: nonfinite fast scan table");
        values[g*lookup_table_entries+code]=value;
        peak=std::max(peak,std::fabs(value));
      }
    }
    const float scale=peak>0 ? std::max(peak/lookup_quant_max,std::numeric_limits<float>::min()) : 1;
    query.scales.push_back(scale);
    for (size_t i=0;i<count*lookup_table_entries;++i)
      query.tables[start*lookup_table_entries+i]=int8_t(std::clamp(round_half_away(values[i]/scale),-float(lookup_quant_max),float(lookup_quant_max)));
  }
}
// Walks a query group over [first, first + count) one code block at a time, so the group shares each block's cache
// traffic instead of every query streaming the whole range; scan_range(row, begin, documents, out) scores one query.
template<class ScanRange>
inline void scan_lookup_query_group(size_t rows,size_t first,size_t count,float* scores,size_t stride,ScanRange scan_range) {
  for (size_t begin=first,end=first+count;begin<end;) {
    const size_t documents=std::min((begin/lookup_block_docs+1)*lookup_block_docs,end)-begin;
    for (size_t row=0;row<rows;++row) scan_range(row,begin,documents,scores+row*stride+(begin-first));
    begin+=documents;
  }
}
// Byte tables from one query's projection (project_fast_queries layout).
inline FastScanLookupQuery fast_lookup_query(const FastScanLookupCache& cache,const std::vector<float>& output) {
  const size_t m=cache.projection.weights,k=cache.projection.centroids;
  FastScanLookupQuery query;
  query.centroid_scores.assign(output.begin()+m,output.begin()+m+k);
  query.correction_weights.assign(output.begin()+m+k,output.begin()+m+2*k);
  query.tables.assign(cache.pairs()*lookup_pair_groups*lookup_table_entries,0);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx512=__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
  static const bool has_avx2=__builtin_cpu_supports("avx2");
  if (has_avx512) {
    fast_lookup_tables_avx512(cache,output.data(),query);
    return query;
  }
  if (has_avx2) {
    fast_lookup_tables_avx2(cache,output.data(),query);
    return query;
  }
#elif defined(__aarch64__)
  fast_lookup_tables_neon(cache,output.data(),query);
  return query;
#endif
  fast_lookup_tables_scalar(cache,output.data(),query);
  return query;
}
inline FastScanLookupQuery prepare_fast_lookup_query(const FastScanLookupCache& cache,const float* vector,FastQueryBasis source) {
  return fast_lookup_query(cache,project_fast_query(cache.projection,vector,source));
}
} // namespace tq::tieredq_detail
