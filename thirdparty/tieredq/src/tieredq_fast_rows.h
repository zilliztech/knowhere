// Exact codec rows of documents held in fast storage (#23): fast layouts keep codes only in their scan layout - nibble
// lookup groups (narrow and additive x86 models), packed code words (wide tiers) or int8 levels (NEON) - and each is
// inverted here, for IVF list recovery and for TieredQFastBlocks::unpack.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_fast_storage.h"
#include <array>
#include <numeric>

namespace tq::tieredq_detail {
namespace fast_rows {
constexpr int16_t no_code=-1,ambiguous_code=-2;
constexpr size_t int8_values=size_t(1)<<CHAR_BIT;

inline void write_metadata(const FastScanCache& cache,size_t doc,size_t code_bytes,uint8_t* row,int fixed_cid=-1) {
  const Layout layout{code_bytes};
  auto store=[&](size_t offset,uint16_t bits) { row[offset]=uint8_t(bits); row[offset+1]=uint8_t(bits>>CHAR_BIT); };
  const uint8_t cid=fixed_cid>=0 ? uint8_t(fixed_cid) : (cache.centroid.empty() ? uint8_t(0) : cache.centroid[doc]);
  row[layout.centroid_offset()]=cid;
  if (cache.compact_meta) {
    store(layout.factor_offset(),half_encode(std::clamp<double>(cache.factor_at(doc,int(cid)),-half_max,half_max)));
    store(layout.correction_offset(),half_encode(std::clamp<double>(cache.correction_at(doc,int(cid)),-half_max,half_max)));
  } else {
    store(layout.factor_offset(),cache.factor[doc]);
    store(layout.correction_offset(),cache.correction[doc]);
  }
}

inline void read_code_words(const FastScanCache& cache,size_t doc,size_t code_bytes,uint8_t* row) {
  const size_t words=cache.code_words(),stored=std::min(code_bytes,words*fast_code_word_bytes);
  for (size_t byte=0;byte<stored;++byte)
    row[byte]=std::bit_cast<uint8_t>(cache.levels[fast_code_word_position(words,doc,byte/fast_code_word_bytes)+byte%fast_code_word_bytes]);
}

// Nibble-lookup decoding flattened once per call: each group's slots as (rank, nibble shift, mask, part shift), then
// per rank the bit offset, width and the table mapping its gathered part codes to the stored code (the identity for
// whole codes, the inverse of the additive split otherwise).
struct LookupProgram {
  struct Slot { uint32_t rank, shift, mask, part_shift; };
  std::vector<Slot> slots;
  std::vector<uint32_t> group_end;  // exclusive end of each group's slots
  std::vector<uint32_t> bit, width;
  std::vector<const uint8_t*> code_of;
  std::array<std::vector<uint8_t>,widest_code_bits+1> split_inverse, identity;
  bool contiguous = false;  // ranks' codes fill the row from bit 0 in rank order
  // The same slots by rank (sources of rank r: [rank_end[r - 1], rank_end[r])): the pair byte, the field's shift in
  // it, its mask and the part shift, so a contiguous row decodes in one pass over the ranks.
  struct Source { uint32_t pair, shift, mask, part_shift; };
  std::vector<Source> sources;
  std::vector<uint32_t> rank_end;
};

inline void build_lookup_program(const FastScanLookupCache& lookup,size_t ranks,LookupProgram& program) {
  program.slots.clear(); program.group_end.clear();
  program.bit.assign(ranks,0); program.width.assign(ranks,0); program.code_of.assign(ranks,nullptr);
  for (size_t bits=0;bits<=widest_code_bits;++bits) {
    program.identity[bits].resize(size_t(1)<<bits);
    std::iota(program.identity[bits].begin(),program.identity[bits].end(),uint8_t(0));
    program.split_inverse[bits].clear();
    if (bits>=lookup.splits.size() || !lookup.splits[bits]) continue;
    const auto& code=lookup.splits[bits]->code;
    program.split_inverse[bits].resize(code.size());
    for (size_t whole=0;whole<code.size();++whole) program.split_inverse[bits][code[whole]]=uint8_t(whole);
  }
  for (const auto& group:lookup.groups) {
    for (uint32_t j=0;j<group.count;++j) {
      const auto& slot=group.slots[j];
      const bool whole=slot.part==whole_code_part;
      program.slots.push_back({slot.rank,j*group.bits,(1u<<group.bits)-1,whole ? 0 : slot.part_shift});
      program.bit[slot.rank]=slot.bit; program.width[slot.rank]=slot.code_bits;
      program.code_of[slot.rank]=whole ? program.identity[slot.code_bits].data() : program.split_inverse[slot.code_bits].data();
    }
    program.group_end.push_back(uint32_t(program.slots.size()));
  }
  program.contiguous=true;
  for (size_t rank=0,next=0;rank<ranks;next+=program.width[rank],++rank) {
    if (!program.code_of[rank]) bad("lookup layout leaves a coded rank unstored");
    program.contiguous&=program.bit[rank]==next;
  }
  std::vector<std::vector<LookupProgram::Source>> by_rank(ranks);
  for (size_t g=0,slot=0;g<program.group_end.size();++g)
    for (;slot<program.group_end[g];++slot) {
      const auto& s=program.slots[slot];
      by_rank[s.rank].push_back({uint32_t(g/lookup_pair_groups),uint32_t(g%lookup_pair_groups*lookup_code_bits)+s.shift,
                                 s.mask,s.part_shift});
    }
  program.sources.clear(); program.rank_end.clear();
  for (const auto& sources:by_rank) {
    program.sources.insert(program.sources.end(),sources.begin(),sources.end());
    program.rank_end.push_back(uint32_t(program.sources.size()));
  }
}

// Byte stores alias everything, so the tables are read through local restrict pointers; contiguous codes stream
// through a 64-bit accumulator instead of read-modify-writes of shared bytes.
// One document's pair bytes, the pair p at codes[p * stride].
inline void read_lookup_codes(const LookupProgram& program,const uint8_t* block,size_t stride,
                       std::vector<uint32_t>& packed,uint8_t* row) {
  // One pass over the ranks: each code assembled from its sources in a register. Contiguous rows stream through a
  // 64-bit accumulator; others OR each code in at its bit offset (row is zeroed by the caller).
  const LookupProgram::Source* __restrict sources=program.sources.data();
  const uint32_t* __restrict rank_end=program.rank_end.data();
  const uint32_t* __restrict bit=program.bit.data();
  const uint32_t* __restrict width=program.width.data();
  const uint8_t* const* __restrict code_of=program.code_of.data();
  const size_t ranks=program.rank_end.size();
  auto code=[&](size_t rank,size_t& source) {
    uint32_t part=0;
    for (const size_t end=rank_end[rank];source<end;++source) {
      const auto& s=sources[source];
      part|=(uint32_t(block[s.pair*stride])>>s.shift&s.mask)<<s.part_shift;
    }
    return code_of[rank][part];
  };
  if (!program.contiguous) {
    for (size_t rank=0,source=0;rank<ranks;++rank) write_code(row,bit[rank],width[rank],code(rank,source));
    return;
  }
  uint64_t pending=0; uint32_t filled=0;
  for (size_t rank=0,source=0;rank<ranks;++rank) {
    pending|=uint64_t(code(rank,source))<<filled;
    filled+=width[rank];
    for (;filled>=CHAR_BIT;filled-=CHAR_BIT,pending>>=CHAR_BIT) *row++=uint8_t(pending);
  }
  if (filled) *row=uint8_t(pending);
  (void)packed;
}

// Int8 level -> code per tier, as the cache builders quantized each tier's codebook.
inline std::vector<std::array<int16_t,int8_values>> level_inverse(const FastScanCache& cache,
    const std::vector<std::vector<float>>& books,const std::vector<TieredQTier>& tiers) {
  std::vector<std::array<int16_t,int8_values>> inverse(tiers.size());
  for (size_t ti=0;ti<tiers.size();++ti) {
    inverse[ti].fill(no_code);
    const auto& book=books.at(tiers[ti].bits);
    for (size_t code=0;code<book.size();++code) {
      const long level=std::clamp<long>(std::lround(book[code]/cache.level_scale[ti]),-cache.level_max,cache.level_max);
      auto& slot=inverse[ti][uint8_t(int8_t(level))];
      slot=slot==no_code ? int16_t(code) : ambiguous_code;
    }
  }
  return inverse;
}

inline void read_level_codes(const FastScanCache& cache,const std::vector<TieredQTier>& tiers,
                      const std::vector<std::array<int16_t,int8_values>>& inverse,size_t doc,uint8_t* row) {
  for (size_t rank=0;rank<cache.dimensions;++rank) {
    const size_t ti=cache.tier_of[rank];
    const auto& tier=tiers[ti];
    const int16_t code=inverse[ti][uint8_t(cache.levels[fast_level_position(cache.groups,doc,rank)])];
    // Distinct codebook entries that quantize to one level cannot be told apart.
    if (code<0) bad("fast levels do not identify the stored codes");
    write_code(row,tier.bit_offset+uint32_t(rank-tier.start)*tier.bits,tier.bits,unsigned(code));
  }
}
} // namespace fast_rows

// Decoding tables of one fast storage geometry (lookup groups or level ranges; independent of the stored documents),
// built once and reused for any number of reads from storage of that geometry.
class FastRowReader {
 public:
  FastRowReader(const FastScanCache& geometry,const std::vector<std::vector<float>>& levels,
                const std::vector<TieredQTier>& tiers,size_t ranks,size_t code_bytes,size_t stride)
      : tiers_(tiers),ranks_(ranks),code_bytes_(code_bytes),stride_(stride) {
    if (geometry.lookup) fast_rows::build_lookup_program(*geometry.lookup,ranks,program_);
    else if (!geometry.code_lookup()) inverse_=fast_rows::level_inverse(geometry,levels,tiers);
  }
  FastRowReader(const FastRowReader&)=delete;
  FastRowReader& operator=(const FastRowReader&)=delete;
  // Writes count rows (stride bytes each) of the documents docs[0..count) stored in cache.
  // Optional cids[i] supplies the centroid id when cache.centroid is omitted (implicit-centroid IVF).
  void read(const FastScanCache& cache,const uint32_t* docs,size_t count,uint8_t* rows,const uint8_t* cids=nullptr) const {
    using namespace fast_rows;
    std::fill_n(rows,count*stride_,uint8_t(0));
    if (cache.lookup) {
      // Documents' pair bytes lie a block stride (lookup_block_docs) apart, one cache line each. Gathering pair by
      // pair across all documents keeps many independent misses in flight (#26: one document at a time cost ~45 us
      // per 1536-dimension row); each row then decodes from its compact copy.
      const auto& lookup=*cache.lookup;
      const size_t pairs=lookup.pairs();
      thread_local std::vector<uint32_t> packed; thread_local std::vector<uint8_t> gathered;
      thread_local std::vector<const uint8_t*> first; thread_local std::vector<size_t> strides;
      packed.resize(ranks_); gathered.resize(count*pairs); first.resize(count); strides.resize(count);
      for (size_t i=0;i<count;++i) {
        const size_t block=docs[i]/lookup_block_docs;
        first[i]=lookup.codes.data()+block*pairs*lookup_block_docs+docs[i]%lookup_block_docs;
        strides[i]=lookup.stride(block);
      }
      // Pair-major copy: contiguous stores here, and each document decodes at stride count.
      constexpr size_t prefetch_pairs=16;
      for (size_t p=0;p<pairs;++p) {
        uint8_t* out=gathered.data()+p*count;
        for (size_t i=0;i<count;++i) {
          if (p+prefetch_pairs<pairs) __builtin_prefetch(first[i]+(p+prefetch_pairs)*strides[i]);
          out[i]=first[i][p*strides[i]];
        }
      }
      for (size_t i=0;i<count;++i) read_lookup_codes(program_,gathered.data()+i,count,packed,rows+i*stride_);
    } else if (cache.code_lookup()) {
      for (size_t i=0;i<count;++i) read_code_words(cache,docs[i],code_bytes_,rows+i*stride_);
    } else {
      for (size_t i=0;i<count;++i) read_level_codes(cache,tiers_,inverse_,docs[i],rows+i*stride_);
    }
    for (size_t i=0;i<count;++i) write_metadata(cache,docs[i],code_bytes_,rows+i*stride_,cids ? int(cids[i]) : -1);
  }

 private:
  std::vector<TieredQTier> tiers_;
  size_t ranks_,code_bytes_,stride_;
  fast_rows::LookupProgram program_;  // lookup geometries; its code_of points into its own tables
  std::vector<std::array<int16_t,fast_rows::int8_values>> inverse_;  // level geometries
};

// Writes count rows (bytes_per_vector() each) of the documents docs[0..count) stored in cache, a model's fast storage.
inline void read_fast_rows(const FastScanCache& cache,const std::vector<std::vector<float>>& levels,
                           const std::vector<TieredQTier>& tiers,size_t ranks,size_t code_bytes,size_t stride,
                           const uint32_t* docs,size_t count,uint8_t* rows,const uint8_t* cids=nullptr) {
  FastRowReader(cache,levels,tiers,ranks,code_bytes,stride).read(cache,docs,count,rows,cids);
}
} // namespace tq::tieredq_detail
