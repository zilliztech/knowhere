// Fast-only representation ownership, transactional append and versioned cache persistence.
#pragma once
#include "tieredq_parallel.h"
#include "tieredq_io.h"
#include "tieredq_scan_lookup_x86.h"

namespace tq::tieredq_detail {
constexpr uint32_t fast_payload_version = 8;
constexpr uint32_t fast_flag_implicit_centroid = 1;
constexpr uint32_t fast_flag_fine_tiers = 2;
constexpr uint32_t fast_flag_compact_meta = 4;
constexpr uint32_t fast_flag_external_fine = 8;
constexpr uint32_t fast_flag_custom_split = 16;
constexpr size_t fast_metadata_bytes=sizeof(uint16_t)*2+sizeof(uint8_t);
constexpr size_t fast_compact_metadata_bytes=sizeof(uint8_t)*2+sizeof(uint8_t);
inline size_t fast_storage_bytes(const FastScanCache& cache) {
  size_t bytes=sizeof(cache)+cache.factor.capacity()*sizeof(uint16_t)+cache.correction.capacity()*sizeof(uint16_t)+
      cache.factor_q.capacity()+cache.correction_q.capacity()+
      (cache.f_lo.capacity()+cache.f_step.capacity()+cache.c_lo.capacity()+cache.c_step.capacity())*sizeof(float)+
      cache.cal_seen.capacity()+cache.centroid.capacity()+cache.lookup->allocated_bytes();
  return bytes;
}
inline size_t fast_vector_bytes(const FastScanCache& cache) {
  const size_t base_meta=cache.compact_meta ? fast_compact_metadata_bytes : fast_metadata_bytes;
  const size_t meta_bytes=base_meta-(cache.centroid.empty() && cache.count ? sizeof(uint8_t) : 0);
  return cache.lookup->pairs()+meta_bytes;
}
inline std::shared_ptr<FastScanCache> copy_fast_storage(const FastScanCache& cache) {
  auto copy=std::make_shared<FastScanCache>(cache);
  copy->lookup=std::make_shared<FastScanLookupCache>(*cache.lookup);
  return copy;
}
// Exact capacity for total rows, so appends up to total never reallocate.
inline void reserve_fast_rows(FastScanCache& cache,size_t total) {
  const size_t block_docs=lookup_block_docs;
  const size_t blocks=(total+block_docs-1)/block_docs,padded=blocks*block_docs;
  if (cache.compact_meta) { cache.factor_q.reserve(padded); cache.correction_q.reserve(padded); }
  else { cache.factor.reserve(padded); cache.correction.reserve(padded); }
  cache.centroid.reserve(padded);
  cache.lookup->codes.reserve(product(product(blocks,cache.lookup->pairs()),block_docs));
}
inline void append_fast_rows(FastScanCache& cache,size_t stride,size_t code_bytes,size_t centroids,
    const uint8_t* rows,size_t count) {
  if (!count) return;
  const size_t total=cache.count+count,block_docs=lookup_block_docs;
  const size_t blocks=(total+block_docs-1)/block_docs,padded=blocks*block_docs;
  const Layout layout{code_bytes};
  int bad_centroid = 0, bad_payload = 0;
  std::mutex reduction_mutex;
  tieredq_detail::parallel_for_chunks(count, [&](size_t chunk_begin, size_t chunk_end, size_t) {
    auto local_bad_centroid = 0;
    auto local_bad_payload = 0;
    for (size_t i = chunk_begin; i < chunk_end; ++i) {
      const uint8_t* row = rows + i * stride;
      if (row[code_bytes] >= centroids) local_bad_centroid = 1;
      else if (!std::isfinite(layout.factor(row)) || !std::isfinite(layout.correction(row))) local_bad_payload = 1;
    }
    std::lock_guard<std::mutex> lock(reduction_mutex);
    bad_centroid |= local_bad_centroid;
    bad_payload |= local_bad_payload;
  }, count >= 256 ? 0 : 1);
  if (bad_centroid) bad("invalid fast centroid id");
  if (bad_payload) bad("nonfinite fp16 metadata");
  auto reserve=[](auto& values,size_t required) {
    if (required<=values.capacity()) return;
    constexpr size_t growth_divisor=2;
    const size_t headroom=values.capacity()/growth_divisor;
    const size_t grown=headroom>values.max_size()-values.capacity() ? required : values.capacity()+headroom;
    values.reserve(std::max(required,grown));
  };
  if (cache.compact_meta) {
    reserve(cache.factor_q,padded);reserve(cache.correction_q,padded);reserve(cache.centroid,padded);
  } else {
    reserve(cache.factor,padded);reserve(cache.correction,padded);reserve(cache.centroid,padded);
  }
  reserve(cache.lookup->codes,product(product(blocks,cache.lookup->pairs()),block_docs));
  if (cache.compact_meta) {
    cache.factor_q.resize(padded,0);cache.correction_q.resize(padded,0);cache.centroid.resize(padded,0);
  } else {
    cache.factor.resize(padded,0);cache.correction.resize(padded,0);cache.centroid.resize(padded,0);
  }
  cache.lookup->codes.resize(product(product(blocks,cache.lookup->pairs()),block_docs),0);
  const size_t base_doc = cache.count;
  if (cache.compact_meta) {
    calibrate_compact_metadata(cache, base_doc, count, stride, code_bytes, centroids, rows);
  } else {
    tieredq_detail::parallel_for(count, [&](size_t i) {
      const uint8_t* row = rows + i * stride;
      const size_t doc = base_doc + i;
      cache.factor[doc] = layout.half(row, layout.factor_offset());
      cache.correction[doc] = layout.half(row, layout.correction_offset());
      cache.centroid[doc] = row[code_bytes];
    }, count >= 1024 ? 0 : 1);
  }
  pack_lookup_rows(*cache.lookup, rows, stride, base_doc, count);
  cache.count=total;cache.blocks=blocks;
}
template<class C> void write_fast_bytes(Writer& writer,const C& bytes) {
  using T=typename C::value_type;
  static_assert(sizeof(T)==1);
  writer.u64(bytes.size());
  for (T value:bytes) writer.data.push_back(uint8_t(value));
}
template<class R,class C> void read_fast_bytes(R& reader,C& bytes,size_t expected) {
  static_assert(sizeof(typename C::value_type)==1);
  if (reader.u64()!=expected || expected>reader.remaining()) bad("invalid fast byte length");
  bytes.resize(expected);
  reader.bytes(bytes.data(),expected);
}
inline std::vector<uint8_t> serialize_fast_storage(const FastScanCache& cache,uint32_t flags,
                                                   const std::vector<std::pair<uint32_t,uint8_t>>& pieces={}) {
  Writer writer;
  writer.u32(fast_payload_version);
  writer.u32(flags);
  if (flags&fast_flag_custom_split) {
    writer.u32(uint32_t(pieces.size()));
    for (const auto& [dims,width]:pieces) {
      writer.u32(dims);
      writer.data.push_back(width);
    }
  }
  if (flags&fast_flag_compact_meta) {
    const uint32_t k=uint32_t(cache.f_lo.size());
    writer.u32(k);
    for (float v:cache.f_lo) writer.f32(v);
    for (float v:cache.f_step) writer.f32(v);
    for (float v:cache.c_lo) writer.f32(v);
    for (float v:cache.c_step) writer.f32(v);
    write_fast_bytes(writer,cache.factor_q);
    write_fast_bytes(writer,cache.correction_q);
  } else {
    writer.halves(cache.factor.owned());writer.halves(cache.correction.owned());
  }
  if (!(flags&fast_flag_implicit_centroid)) write_fast_bytes(writer,cache.centroid);
  write_fast_bytes(writer,cache.lookup->codes);
  return std::move(writer.data);
}
// Parses directly into the cache; R is an in-memory Reader or a file StreamReader.
template<class R> void read_fast_storage(R& reader,FastScanCache& cache,size_t count,size_t centroids,
                                         bool implicit_centroid=false,bool compact_meta=false) {
  const size_t block_docs=lookup_block_docs;
  cache.count=count;cache.blocks=(count+block_docs-1)/block_docs;
  cache.compact_meta=compact_meta;
  const size_t padded=product(cache.blocks,block_docs);
  if (compact_meta) {
    const uint32_t k=reader.u32();
    if (k!=centroids) bad("invalid compact calibration length");
    cache.f_lo.resize(k);cache.f_step.resize(k);cache.c_lo.resize(k);cache.c_step.resize(k);
    read_f32_array(reader,cache.f_lo.data(),k);
    read_f32_array(reader,cache.f_step.data(),k);
    read_f32_array(reader,cache.c_lo.data(),k);
    read_f32_array(reader,cache.c_step.data(),k);
    for (size_t c=0;c<k;++c) if (cache.f_step[c]<0.0f || cache.c_step[c]<0.0f) bad("negative compact calibration step");
    cache.factor={};cache.correction={};
    read_fast_bytes(reader,cache.factor_q,padded);
    read_fast_bytes(reader,cache.correction_q,padded);
  } else {
    auto halves=[&](BlockArray<uint16_t>& values) {
      if (reader.u64()!=padded || padded>reader.remaining()/sizeof(uint16_t)) bad("invalid fast metadata length");
      std::vector<uint8_t> bytes(product(padded,sizeof(uint16_t)));reader.bytes(bytes.data(),bytes.size());
      values.resize(padded);
      for (size_t i=0;i<padded;++i) values[i]=uint16_t(bytes[2*i]|uint16_t(bytes[2*i+1])<<8);
      constexpr uint16_t exponent_mask=0x7c00;
      if (std::any_of(values.begin(),values.end(),[](uint16_t v){return (v&exponent_mask)==exponent_mask;})) bad("nonfinite fast metadata");
    };
    halves(cache.factor);halves(cache.correction);
  }
  if (!implicit_centroid) {
    read_fast_bytes(reader,cache.centroid,padded);
    if (std::any_of(cache.centroid.begin(),cache.centroid.end(),[&](uint8_t id){return id>=centroids;})) bad("invalid fast centroid id");
  } else {
    cache.centroid={};
  }
  if (compact_meta) {
    // The next append calibrates centroids without rows from scratch, as if the index had never been saved.
    cache.cal_seen.assign(centroids,uint8_t(implicit_centroid && count));
    if (!implicit_centroid) for (size_t doc=0;doc<count;++doc) cache.cal_seen[cache.centroid[doc]]=1;
  }
  read_fast_bytes(reader,cache.lookup->codes,product(product(cache.blocks,cache.lookup->pairs()),block_docs));
}
} // namespace tq::tieredq_detail
