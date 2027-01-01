// Recover codec rows from nibble groups for IVF and block unpacking.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_fast_storage.h"
#include "tieredq_fast_rows_lanes.h"
#include <array>
#include <climits>
#include <numeric>

namespace tq::tieredq_detail {
namespace fast_rows {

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

// Nibble-lookup decoding flattened once per call: each group's slots as (rank, nibble shift, mask, part shift), then
// per rank the bit offset, width and the table mapping its gathered part codes to the stored code (the identity for
// whole codes, the inverse of the additive split otherwise).
struct LookupProgram {
  struct Slot { uint32_t rank, shift, mask, part_shift; };
  std::vector<Slot> slots;
  std::vector<uint32_t> group_end;  // exclusive end of each group's slots
  std::vector<uint32_t> bit, width;
  std::vector<const uint8_t*> code_of;
  std::array<std::vector<uint8_t>,lookup_code_bits+1> split_inverse, identity;  // padded to whole 16-byte shuffles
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
  for (size_t bits=0;bits<=lookup_code_bits;++bits) {
    constexpr size_t shuffle_entries=16;
    program.identity[bits].resize(std::max(shuffle_entries,size_t(1)<<bits));
    std::iota(program.identity[bits].begin(),program.identity[bits].end(),uint8_t(0));
    program.split_inverse[bits].clear();
    if (!lookup.splits[bits]) continue;
    const auto& code=lookup.splits[bits]->code;
    program.split_inverse[bits].assign(std::max(shuffle_entries,code.size()),uint8_t(0));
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

} // namespace fast_rows

// Decoding tables of one fast storage geometry (lookup groups; independent of the stored documents),
// built once and reused for any number of reads from storage of that geometry.
class FastRowReader {
 public:
  FastRowReader(const FastScanCache& geometry,size_t ranks,size_t code_bytes,size_t stride)
      : ranks_(ranks),code_bytes_(code_bytes),stride_(stride) {
    fast_rows::build_lookup_program(*geometry.lookup,ranks,program_);
  }
  FastRowReader(const FastRowReader&)=delete;
  FastRowReader& operator=(const FastRowReader&)=delete;
  // Writes count rows (stride bytes each) of the documents docs[0..count) stored in cache.
  // Optional cids[i] supplies the centroid id when cache.centroid is omitted (implicit-centroid IVF).
  void read(const FastScanCache& cache,const uint32_t* docs,size_t count,uint8_t* rows,const uint8_t* cids=nullptr) const {
    const auto& lookup=*cache.lookup;
    const size_t pairs=lookup.pairs();
    read_codes(pairs,count,[&](size_t i) {
      const size_t block=docs[i]/lookup_block_docs;
      return StoredCode{lookup.codes.data()+block*pairs*lookup_block_docs+docs[i]%lookup_block_docs,lookup.stride(block)};
    },rows);
    for (size_t i=0;i<count;++i)
      fast_rows::write_metadata(cache,docs[i],code_bytes_,rows+i*stride_,cids ? int(cids[i]) : -1);
  }
  // A document's pair bytes: pair p at first[p * stride].
  struct StoredCode { const uint8_t* first; size_t stride; };
  // Writes the codes of count rows (stride bytes each, the rest zeroed), row i stored at locate(i).
  template<class Locate> void read_codes(size_t pairs,size_t count,Locate locate,uint8_t* rows) const {
    using namespace fast_rows;
    std::fill_n(rows,count*stride_,uint8_t(0));
    // Documents' pair bytes lie a block stride (lookup_block_docs) apart, one cache line each. Gathering pair by
    // pair across all documents keeps many independent misses in flight (#26: one document at a time cost ~45 us
    // per 1536-dimension row); each row then decodes from its compact copy.
    thread_local std::vector<uint32_t> packed; thread_local std::vector<uint8_t> gathered;
    thread_local std::vector<const uint8_t*> first; thread_local std::vector<size_t> strides;
    const bool lanes=program_.contiguous && count>=min_lane_documents && lane_decoding_supported();
    const size_t slots=lanes ? (count+decode_lanes-1)/decode_lanes*decode_lanes : count;
    packed.resize(ranks_); gathered.resize(slots*pairs); first.resize(count); strides.resize(count);
    bool whole_blocks=true;
    for (size_t i=0;i<count;++i) {
      const StoredCode code=locate(i);
      first[i]=code.first; strides[i]=code.stride;
      whole_blocks&=code.stride==lookup_block_docs;
    }
    // Pair-major copy: contiguous stores here, and each document decodes at stride `slots`.
    constexpr size_t prefetch_pairs=16;
    const auto gather=[&](auto stride_of) {
      for (size_t p=0;p<pairs;++p) {
        uint8_t* out=gathered.data()+p*slots;
        for (size_t i=0;i<count;++i) {
          if (p+prefetch_pairs<pairs) __builtin_prefetch(first[i]+(p+prefetch_pairs)*stride_of(i));
          out[i]=first[i][p*stride_of(i)];
        }
      }
    };
    // Whole blocks keep a compile-time stride; only short tail blocks look theirs up.
    if (whole_blocks) gather([](size_t) { return lookup_block_docs; });
    else gather([&](size_t i) { return strides[i]; });
    if (lanes) {
      thread_local std::vector<uint8_t> columns;
      for (size_t i=0;i<count;i+=decode_lanes)
        read_lookup_code_lanes(program_,gathered.data()+i,slots,std::min(decode_lanes,count-i),columns,rows+i*stride_,stride_);
    } else {
      for (size_t i=0;i<count;++i) read_lookup_codes(program_,gathered.data()+i,slots,packed,rows+i*stride_);
    }
  }

 private:
  static constexpr size_t min_lane_documents=4;  // fewer documents decode faster one at a time
  size_t ranks_,code_bytes_,stride_;
  fast_rows::LookupProgram program_;  // lookup geometries; its code_of points into its own tables
};

// Writes count rows (bytes_per_vector() each) of the documents docs[0..count) stored in cache, a model's fast storage.
inline void read_fast_rows(const FastScanCache& cache,size_t ranks,size_t code_bytes,size_t stride,
                           const uint32_t* docs,size_t count,uint8_t* rows,const uint8_t* cids=nullptr) {
  FastRowReader(cache,ranks,code_bytes,stride).read(cache,docs,count,rows,cids);
}
} // namespace tq::tieredq_detail
