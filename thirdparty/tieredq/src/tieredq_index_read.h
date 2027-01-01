// Fast-payload parsing shared by flat and IVF index loaders: validates the lookup configuration against
// the model, then reads straight into the final cache layout.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_fast_storage.h"
#include "tieredq_fast_fine.h"

namespace tq {
template<class Reader> void TieredQIndex::read_fast_payload(Reader& reader,size_t rows,bool allow_implicit_centroid) {
  using namespace tieredq_detail;
  if (!fast_mode_ || count_) bad("fast payload needs an empty fast index");
  if (reader.u32()!=fast_payload_version) bad("unsupported fast payload version");
  const uint32_t flags=reader.u32();
  constexpr uint32_t known=fast_flag_implicit_centroid|fast_flag_fine_tiers|fast_flag_compact_meta|
                           fast_flag_external_fine|fast_flag_custom_split|fast_flag_refitted_prefix;
  const bool has_fine=flags&fast_flag_fine_tiers;
  const bool implicit_centroid=flags&fast_flag_implicit_centroid;
  const bool compact_meta=flags&fast_flag_compact_meta;
  // External splits are always refitted, so they do not carry the refitted flag.
  const bool refitted=flags&fast_flag_refitted_prefix;
  if ((flags&~known) || (!has_fine && (flags&(fast_flag_external_fine|fast_flag_custom_split|fast_flag_refitted_prefix))) ||
      (refitted && (flags&fast_flag_external_fine)))
    bad("invalid fast payload flags");
  if (implicit_centroid && (!allow_implicit_centroid || has_fine)) bad("unexpected implicit-centroid fast payload");
  external_fine_=(flags&fast_flag_external_fine)!=0;  // the split's layout depends on it
  if (flags&fast_flag_custom_split) {
    const auto n=reader.u32();
    if (!n || n>codec_.coded_dimensions()) bad("invalid split piece count");
    std::vector<std::pair<uint32_t,uint8_t>> pieces(n);
    for (auto& [dims,width]:pieces) {
      dims=reader.u32();
      reader.bytes(&width,1);
    }
    configure_split_pieces(pieces);
    target_prefix_bits_=prefix_code_bits();
  } else if (has_fine!=bool(fine_tiers_)) {
    bad("fast payload fine-tier mismatch");
  }
  if (fine_tiers_ && fine_tiers_->refitted!=(refitted || external_fine_)) {
    auto split=std::make_shared<FastFine>(*fine_tiers_);
    split->refitted=refitted || external_fine_;
    fine_tiers_=std::move(split);
  }
  const TieredQ& codec=scan_codec();
  if (!fast_lookup_supported(codec.tiers_)) bad("invalid fast lookup configuration");
  auto storage=make_fast_storage(nullptr,0,false);
  read_fast_storage(reader,*storage,rows,codec.config().num_centroids,implicit_centroid,compact_meta);
  if (fine_tiers_ && !external_fine_) {
    // Room for the read slack up front, so appending it does not reallocate (a transient copy of every fine row).
    fine_.reserve(product(rows,fine_bytes())+fine_read_slack);
    read_fast_bytes(reader,fine_,product(rows,fine_bytes()));
    fine_tiers_->validate_fine_rows(fine_.data(),rows);
    fine_.resize(fine_.size()+fine_read_slack);
  }
  if (reader.remaining()) bad("trailing fast payload bytes");
  fast_=std::move(storage);count_=rows;
}
} // namespace tq
