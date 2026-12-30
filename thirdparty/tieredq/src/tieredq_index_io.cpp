// Index persistence: self-contained fast storage (with optional FastFine tiers) or full bit-plane payloads.
#include "tieredq/tieredq.h"
#include "tieredq_heap.h"
#include "tieredq_index_read.h"
#include <optional>
#include <span>
namespace tq {
using tieredq_detail::Layout;
using tieredq_detail::bad;
using tieredq_detail::product;
using tieredq_detail::save_file;
std::vector<uint8_t> TieredQIndex::fast_payload() const {
  auto storage=fast_ ? fast_ : make_fast_storage(nullptr,0);
  const bool implicit=storage->centroid.empty() && storage->count;
  uint32_t flags=0;
  if (implicit) flags|=tieredq_detail::fast_flag_implicit_centroid;
  if (fine_tiers_) flags|=tieredq_detail::fast_flag_fine_tiers;
  if (storage->compact_meta) flags|=tieredq_detail::fast_flag_compact_meta;
  if (fine_tiers_ && fine_tiers_->refitted && !external_fine_) flags|=tieredq_detail::fast_flag_refitted_prefix;
  std::vector<std::pair<uint32_t,uint8_t>> pieces;
  if (fine_tiers_ && (external_fine_ || target_prefix_bits_)) {
    flags|=tieredq_detail::fast_flag_custom_split;
    if (external_fine_) flags|=tieredq_detail::fast_flag_external_fine;
    for (const auto& t:fine_tiers_->tiers) pieces.emplace_back(t.dimensions,uint8_t(t.prefix_bits));
  }
  auto payload=tieredq_detail::serialize_fast_storage(*storage,flags,pieces);
  if (!fine_tiers_ || external_fine_) return payload;
  tieredq_detail::Writer fine{std::move(payload)};
  tieredq_detail::write_fast_bytes(fine,std::span(fine_).first(product(size(),fine_bytes())));
  return std::move(fine.data);
}
std::vector<uint8_t> TieredQIndex::rows_payload() const {
  if (!manifold_buckets_.empty()) {
    tieredq_detail::Writer w;
    w.u32(uint32_t(manifold_buckets_.size()));
    for (uint32_t sz : manifold_sizes_) w.u32(sz);
    const auto& words = manifold_ids_.words();
    w.u64(words.size());
    for (uint64_t word : words) w.u64(word);
    for (const auto& b : manifold_buckets_) {
      if (fast_mode_) {
        const auto p = b.fast_payload();
        w.u64(p.size());
        w.data.insert(w.data.end(), p.begin(), p.end());
      } else {
        const size_t stride = b.codec_.bytes_per_vector();
        std::vector<uint8_t> rows(product(b.size(), stride));
        for (size_t i = 0; i < b.size(); ++i)
          for (size_t byte = 0; byte < stride; ++byte)
            rows[i * stride + byte] = b.payload_[(i / 16) * 16 * stride + byte * 16 + i % 16];
        w.u64(rows.size());
        w.data.insert(w.data.end(), rows.begin(), rows.end());
      }
    }
    return std::move(w.data);
  }
  if (fast_mode_) return fast_payload();
  const size_t stride=codec_.bytes_per_vector();
  std::vector<uint8_t> rows(product(size(),stride));
  for (size_t i=0;i<size();++i) for (size_t byte=0;byte<stride;++byte)
    rows[i*stride+byte]=payload_[(i/16)*16*stride+byte*16+i%16];
  return rows;
}
void TieredQIndex::write_container(const ContainerSink& sink) const {
  const uint32_t kind=fast_mode_ ? tieredq_detail::fast_index_file_kind : tieredq_detail::exact_index_file_kind;
  auto payload=rows_payload();
  if (rows_.ids.plain()) {
    sink(codec_.serialize(),payload,kind);
    return;
  }
  tieredq_detail::Writer writer;
  rows_.ids.write(writer);
  writer.data.insert(writer.data.end(),payload.begin(),payload.end());
  payload=std::vector<uint8_t>();
  sink(codec_.serialize(),writer.data,kind|tieredq_detail::live_rows_file_kind);
}
void TieredQIndex::save(const std::string& path) const {
  write_container([&](const std::vector<uint8_t>& model,const std::vector<uint8_t>& payload,uint32_t kind) {
    save_file(path,model,payload,size(),kind);
  });
}
std::vector<uint8_t> TieredQIndex::serialize() const {
  std::vector<uint8_t> bytes;
  write_container([&](const std::vector<uint8_t>& model,const std::vector<uint8_t>& payload,uint32_t kind) {
    bytes=tieredq_detail::container_bytes(model,payload,size(),kind);
  });
  return bytes;
}
// Parses the payload straight from the file into its final layout, so peak memory stays near
// the loaded index size. Payload corruption reports as a checksum failure, as with buffered loads.
TieredQIndex TieredQIndex::load(const std::string& path) { return read_container(tieredq_detail::open_file(path,0)); }
TieredQIndex TieredQIndex::deserialize(const std::vector<uint8_t>& bytes) {
  return read_container(tieredq_detail::open_bytes(bytes,0));
}
TieredQIndex TieredQIndex::read_container(tieredq_detail::OpenFile file) {
  auto loaded = [&] {
    const auto& header=file.header;
    const uint32_t kind=header.kind&~(tieredq_detail::live_rows_file_kind|tieredq_detail::untrained_live_rows_file_kind);
    if (kind!=tieredq_detail::exact_index_file_kind && kind!=tieredq_detail::fast_index_file_kind) bad("wrong index file kind");
    if (header.rows>UINT32_MAX) bad("index exceeds uint32 document ids");
    tieredq_detail::StreamReader reader(*file.in,size_t(header.payload_length));
    std::optional<tieredq_detail::LiveRows> live;
    auto parse=[&] {
      if (header.kind!=kind) live=tieredq_detail::LiveRows::read(reader,(header.kind&tieredq_detail::live_rows_file_kind)!=0);
      TieredQIndex index(TieredQ::deserialize(file.model),kind==tieredq_detail::fast_index_file_kind ? TieredQIndexMode::fast : TieredQIndexMode::full);
      file.model=std::vector<uint8_t>();
      if (!index.manifold_buckets_.empty()) {
        const uint32_t m_count = reader.u32();
        if (m_count != index.manifold_buckets_.size()) bad("multi-manifold index bucket count mismatch");
        index.manifold_sizes_.resize(m_count);
        uint64_t sum = 0;
        for (uint32_t m = 0; m < m_count; ++m) { index.manifold_sizes_[m] = reader.u32(); sum += index.manifold_sizes_[m]; }
        if (sum != header.rows) bad("multi-manifold index row count mismatch");
        const uint64_t wc = reader.u64();
        if (wc > reader.remaining() / sizeof(uint64_t)) bad("invalid multi-manifold id words");
        std::vector<uint64_t> words(static_cast<size_t>(wc));
        for (size_t i = 0; i < words.size(); ++i) words[i] = reader.u64();
        index.manifold_ids_ = tieredq_detail::EliasFanoLists::decode(index.manifold_sizes_, std::move(words));
        for (uint32_t m = 0; m < m_count; ++m) {
          const uint64_t len = reader.u64();
          if (len > reader.remaining()) bad("truncated multi-manifold bucket");
          tieredq_detail::BoundedReader br{reader, static_cast<size_t>(len)};
          auto& b = index.manifold_buckets_[m];
          if (index.fast_mode_) {
            b.read_fast_payload(br, index.manifold_sizes_[m]);
            if (br.remaining()) bad("trailing multi-manifold bucket bytes");
          } else {
            const size_t stride = b.codec_.bytes_per_vector();
            const size_t rows = size_t(index.manifold_sizes_[m]);
            if (len != product(rows, stride)) bad("multi-manifold exact payload mismatch");
            constexpr size_t exact_chunk_rows = 16384;
            std::vector<uint8_t> chunk(product(std::min(rows, exact_chunk_rows), stride));
            for (size_t done = 0; done < rows; ) {
              const size_t n = std::min(exact_chunk_rows, rows - done);
              br.bytes(chunk.data(), product(n, stride));
              b.add_encoded(chunk.data(), n);
              done += n;
            }
          }
        }
        if (reader.remaining()) bad("trailing multi-manifold index bytes");
        index.count_ = size_t(header.rows);
        return index;
      }
      if (index.fast_mode_) {
        index.read_fast_payload(reader,size_t(header.rows));
        return index;
      }
      const size_t stride=index.codec_.bytes_per_vector();
      if (product(size_t(header.rows),stride)!=reader.remaining()) bad("payload length mismatch");
      const Layout layout{index.codec_.code_bytes()};
      index.count_=size_t(header.rows);
      index.payload_.resize(product(index.size()/16+(index.size()%16!=0),product(16,stride)),0);
      std::vector<uint8_t> doc(stride);
      for (size_t i=0;i<index.size();++i) {
        reader.bytes(doc.data(),stride);
        layout.validate_payload(doc.data());
        if (doc[layout.centroid_offset()]>=index.codec_.config().num_centroids) bad("invalid centroid id");
        if (index.codec_.config().code_bits%8 && (doc[index.codec_.code_bytes()-1]>>(index.codec_.config().code_bits%8))) bad("nonzero code padding");
        for (size_t byte=0;byte<stride;++byte) index.payload_[(i/16)*16*stride+byte*16+i%16]=doc[byte];
      }
      return index;
    };
    try {
      auto index=parse();
      if (live && live->rows()!=index.size()) bad("row ids do not match the index");
      if (live) index.rows_.ids=std::move(*live);
      else index.rows_.ids.reset(index.size());
      index.rows_.revision=tieredq_detail::next_revision();
      index.set_live_documents();
      if (!reader.verify(header.payload_hash)) bad("checksum mismatch");
      return index;
    } catch (...) {
      if (!reader.verify(header.payload_hash)) bad("checksum mismatch");
      throw;
    }
  }();
  // Return temporary model/stream buffers freed during load to the OS so serving RSS stays near index storage.
  tieredq_detail::release_freed_heap();
  return loaded;
}
} // namespace tq
