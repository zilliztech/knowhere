// Fast-payload parsing shared by flat and IVF index loaders: validates the kind and level configuration against
// the model, then reads straight into the final cache layout.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_fast_storage.h"
#include "tieredq_fast_fine.h"

namespace tq {
template<class Reader> void TieredQIndex::read_fast_payload(Reader& reader,size_t rows,bool allow_implicit_centroid) {
  using namespace tieredq_detail;
  if (!fast_mode_ || count_) bad("fast payload needs an empty fast index");
  const uint32_t version=reader.u32();
  const bool compact_meta=version==fast_compact_meta_version;
  bool implicit_centroid=false;
  if (compact_meta) {
    const uint32_t flags=reader.u32();
    if (flags&~(fast_flag_implicit_centroid|fast_flag_fine_tiers)) bad("invalid fast payload flags");
    const bool has_fine=(flags&fast_flag_fine_tiers)!=0;
    if (has_fine!=bool(fine_tiers_)) bad("fast payload fine-tier mismatch");
    implicit_centroid=(flags&fast_flag_implicit_centroid)!=0;
    if (implicit_centroid && (!allow_implicit_centroid || fine_tiers_)) bad("unexpected implicit-centroid fast payload");
  } else {
    implicit_centroid=!fine_tiers_ && allow_implicit_centroid && version==fast_implicit_centroid_version;
    if (!implicit_centroid && version!=(fine_tiers_ ? fine_payload_version : fast_payload_version))
      bad("unsupported fast payload version");
  }
  const TieredQ& codec=scan_codec();
  const uint32_t kind=reader.u32(),level_max=reader.u32();
  const bool byte_codes=kind==fast_byte_code_kind;
  const bool code_lookup=byte_codes || kind==fast_packed_code_kind;
  if (kind!=fast_lookup_kind && kind!=fast_levels_kind && !code_lookup) bad("invalid fast payload kind");
  const bool lookup=kind==fast_lookup_kind;
  if ((lookup && (level_max || !fast_lookup_supported(codec.tiers_,codec.levels_))) ||
      (code_lookup && level_max!=fast_code_lookup_levels) ||
      (!lookup && !code_lookup && level_max!=x86_fast_level_max && level_max!=arm_fast_level_max)) bad("invalid fast level configuration");
  auto storage=make_fast_storage(nullptr,0,lookup,int(level_max),compact_meta);
  read_fast_storage(reader,*storage,rows,codec.config().num_centroids,byte_codes,implicit_centroid,compact_meta);
  if (fine_tiers_) {
    // Room for the read slack up front, so appending it does not reallocate (a transient copy of every fine row).
    fine_.reserve(product(rows,fine_tiers_->fine_bytes)+fine_read_slack);
    read_fast_bytes(reader,fine_,product(rows,fine_tiers_->fine_bytes));
    fine_tiers_->validate_fine_rows(fine_.data(),rows);
    fine_.resize(fine_.size()+fine_read_slack);
  }
  if (reader.remaining()) bad("trailing fast payload bytes");
  fast_=std::move(storage);count_=rows;
}
} // namespace tq
