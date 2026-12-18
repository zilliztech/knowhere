// One document's fast fields written in place into a caller's block (#55): the counterpart of FastRowReader for
// TieredQFastBlocks::write_row. A block laid out for `capacity` documents fixes every field's position (the placement:
// metadata arrays of padded entries, the code offset, and a nibble-lookup block's short tail), so a slot is written with
// the same position helpers the cache builders use, and the stored bytes equal what pack() writes for that document.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_scan_int8.h"
#include "tieredq_scan_lookup_x86.h"
#include <bit>
#include <cstring>
#include <memory>

namespace tq::tieredq_detail {
// Field positions of a block laid out for one capacity (TieredQFastBlocks' block shape).
struct BlockPlacement {
  size_t padded = 0, code_offset = 0, tail_block = SIZE_MAX, tail_docs = 0;
};

// A slot's code bytes in any block are `chunks` runs of `chunk` bytes, run c at base + c * stride: one pair byte per
// 256-document lookup block row, 4 int8 levels per scan group, or one 4-byte code word per word row.
struct SlotChunks {
  size_t base = 0, stride = 0, chunk = 0, chunks = 0;
};

class FastTileWriter {
 public:
  // geometry_storage: the format's empty fast storage.
  FastTileWriter(std::shared_ptr<const FastScanCache> geometry_storage,const std::vector<std::vector<float>>& books,
                 const std::vector<TieredQTier>& tiers,size_t code_bytes,size_t centroids)
      : storage_(std::move(geometry_storage)),geometry_(*storage_),tiers_(tiers),code_bytes_(code_bytes),centroids_(centroids) {
    if (geometry_.lookup || geometry_.code_lookup()) return;
    // The quantization build_fast_scan_cache applies to each tier's codebook.
    levels_.resize(tiers.size());
    for (size_t ti=0;ti<tiers.size();++ti) {
      const auto& book=books.at(tiers[ti].bits);
      levels_[ti].resize(book.size());
      for (size_t code=0;code<book.size();++code)
        levels_[ti][code]=int8_t(std::clamp<long>(std::lround(book[code]/geometry_.level_scale[ti]),-geometry_.level_max,geometry_.level_max));
    }
  }
  FastTileWriter(const FastTileWriter&)=delete;
  FastTileWriter& operator=(const FastTileWriter&)=delete;

  // Slot rows: a document's fast fields in slot order (factor u16 | correction u16 | centroid u8 | code chunks), so
  // placing a stored document in a block is a copy instead of write()'s per-group re-encoding.
  static constexpr size_t slot_header_bytes=2*sizeof(uint16_t)+sizeof(uint8_t);
  size_t slot_row_bytes() const { const auto c=chunks_of({},0); return slot_header_bytes+c.chunks*c.chunk; }
  // row: one encode() row; probe: zeroed block_bytes of a one-document block of `placement` (written and re-zeroed).
  void encode_slot(const uint8_t* row,const BlockPlacement& placement,uint8_t* probe,uint8_t* out) const {
    write(probe,placement,0,row);
    std::memcpy(out,probe,sizeof(uint16_t));
    std::memcpy(out+sizeof(uint16_t),probe+placement.padded*sizeof(uint16_t),sizeof(uint16_t));
    out[2*sizeof(uint16_t)]=probe[placement.padded*2*sizeof(uint16_t)];
    const auto c=chunks_of(placement,0);
    uint8_t* codes=probe+placement.code_offset;
    for (size_t i=0;i<c.chunks;++i) {
      std::memcpy(out+slot_header_bytes+i*c.chunk,codes+c.base+i*c.stride,c.chunk);
      std::memset(codes+c.base+i*c.stride,0,c.chunk);
    }
    std::memset(probe,0,placement.padded*(2*sizeof(uint16_t)+sizeof(uint8_t)));
  }
  // Same bytes as write() of the row slot_row was encoded from.
  void write_slot(uint8_t* block,const BlockPlacement& placement,size_t slot,const uint8_t* slot_row) const {
    std::memcpy(block+slot*sizeof(uint16_t),slot_row,sizeof(uint16_t));
    std::memcpy(block+(placement.padded+slot)*sizeof(uint16_t),slot_row+sizeof(uint16_t),sizeof(uint16_t));
    block[placement.padded*2*sizeof(uint16_t)+slot]=slot_row[2*sizeof(uint16_t)];
    const auto c=chunks_of(placement,slot);
    uint8_t* codes=block+placement.code_offset+c.base;
    const uint8_t* source=slot_row+slot_header_bytes;
    if (c.chunk==1) { for (size_t i=0;i<c.chunks;++i) codes[i*c.stride]=source[i]; return; }
    for (size_t i=0;i<c.chunks;++i) std::memcpy(codes+i*c.stride,source+i*c.chunk,c.chunk);
  }
  SlotChunks chunks_of(const BlockPlacement& placement,size_t slot) const {
    if (geometry_.lookup) {
      const size_t pairs=geometry_.lookup->pairs(),block=slot/lookup_block_docs;
      return {block*pairs*lookup_block_docs+slot%lookup_block_docs,
              block==placement.tail_block ? placement.tail_docs : lookup_block_docs,1,pairs};
    }
    if (geometry_.code_lookup()) {
      const size_t words=geometry_.code_words();
      return {fast_code_word_position(words,slot,0),fast_scan_group_bytes,fast_code_word_bytes,words};
    }
    return {fast_level_position(geometry_.groups,slot,0),fast_scan_group_bytes,fast_scan_coordinates_per_group,geometry_.groups};
  }

  void write(uint8_t* block,const BlockPlacement& placement,size_t slot,const uint8_t* row) const {
    if (row[code_bytes_]>=centroids_) bad("invalid fast centroid id");
    const Layout layout{code_bytes_};
    store_half(block,slot,layout.half(row,layout.factor_offset()));
    store_half(block+placement.padded*sizeof(uint16_t),slot,layout.half(row,layout.correction_offset()));
    block[placement.padded*2*sizeof(uint16_t)+slot]=row[code_bytes_];
    uint8_t* codes=block+placement.code_offset;
    if (geometry_.lookup) write_lookup(codes,placement,slot,row);
    else if (geometry_.code_lookup()) write_code_words(codes,slot,row);
    else write_levels(codes,slot,row);
  }

 private:
  // Host-order binary16 bits, as pack() copies the cache's arrays and scans borrow them.
  static void store_half(uint8_t* values,size_t slot,uint16_t bits) { std::memcpy(values+slot*sizeof(uint16_t),&bits,sizeof(bits)); }

  // Pair rows lie lookup_block_docs apart, or tail_docs apart in the short tail block; each pair byte holds two groups'
  // nibbles, so the slot's other nibble belongs to a neighbouring group.
  void write_lookup(uint8_t* codes,const BlockPlacement& placement,size_t slot,const uint8_t* row) const {
    const auto& lookup=*geometry_.lookup;
    const size_t block=slot/lookup_block_docs,stride=block==placement.tail_block ? placement.tail_docs : lookup_block_docs;
    uint8_t* first=codes+block*lookup.pairs()*lookup_block_docs+slot%lookup_block_docs;
    for (size_t g=0;g<lookup.groups.size();++g) {
      const uint8_t code=uint8_t(lookup_group_code(lookup,lookup.groups[g],row));
      const size_t shift=g%lookup_pair_groups*lookup_code_bits;
      uint8_t& pair=first[g/lookup_pair_groups*stride];
      pair=uint8_t((pair&~((lookup_table_entries-1)<<shift))|(code<<shift));
    }
  }
  // store_code_row's bytes: the packed row with bits past code_bits cleared.
  void write_code_words(uint8_t* codes,size_t slot,const uint8_t* row) const {
    const size_t words=geometry_.code_words(),code_bits=geometry_.code_bits;
    for (size_t byte=0;byte<words*fast_code_word_bytes;++byte) {
      const size_t bit=byte*CHAR_BIT;
      const uint8_t value=bit<code_bits ? uint8_t(row[byte]&((1u<<std::min<size_t>(CHAR_BIT,code_bits-bit))-1)) : 0;
      codes[fast_code_word_position(words,slot,byte/fast_code_word_bytes)+byte%fast_code_word_bytes]=value;
    }
  }
  void write_levels(uint8_t* codes,size_t slot,const uint8_t* row) const {
    for (size_t rank=0;rank<geometry_.dimensions;++rank) {
      const size_t ti=geometry_.tier_of[rank];
      const auto& tier=tiers_[ti];
      const uint32_t code=read_code(row,tier.bit_offset+uint32_t(rank-tier.start)*tier.bits,tier.bits);
      codes[fast_level_position(geometry_.groups,slot,rank)]=std::bit_cast<uint8_t>(levels_[ti][code]);
    }
  }

  std::shared_ptr<const FastScanCache> storage_;
  const FastScanCache& geometry_;
  std::vector<TieredQTier> tiers_;
  size_t code_bytes_,centroids_;
  std::vector<std::vector<int8_t>> levels_;  // level geometries: int8 level of each tier's codes
};
} // namespace tq::tieredq_detail
