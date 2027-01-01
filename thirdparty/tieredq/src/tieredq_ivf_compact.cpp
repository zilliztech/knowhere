// TieredQIVFIndex::compact() (#54): packs every list's live rows again, built and added alike. Stored codes, metadata
// and fine rows are copied as they are, so the scores of the remaining rows do not change.
#include "tieredq/tieredq.h"
#include "tieredq/tieredq_rows.h"
#include "tieredq_fast_storage.h"
#include "tieredq_heap.h"
#include <algorithm>
#include <numeric>
#include <optional>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace { constexpr size_t tier_copy_rows=4096; }

// The tier rows of documents[storage], storage after storage, given their rows before compaction.
void TieredQIVFIndex::copy_tier(const std::vector<std::vector<uint32_t>>& documents,
                                const std::vector<std::vector<uint32_t>>& rows,const TierSink& sink) const {
  const auto offsets=manifold_doc_offsets();
  std::vector<ExternalCandidate> pool;
  std::vector<uint32_t> stored;
  for (size_t m=0;m<rows.size();++m) for (size_t first=0;first<rows[m].size();first+=tier_copy_rows) {
    const size_t n=std::min(tier_copy_rows,rows[m].size()-first);
    pool.resize(n); stored.resize(n);
    for (size_t i=0;i<n;++i) {
      const uint32_t document=documents[m][first+i];
      pool[i]={0,document,0,0,uint16_t(m)};
      stored[i]=tier_order_==TieredQTierOrder::input ? rows[m][first+i] : offsets[m]+document;
    }
    sink(read_tier(pool.data(),stored.data(),n),n);
  }
}

void TieredQIVFIndex::compact(const std::string& tier_path) {
  if (!tier_path.empty()) require_external();
  if (exact_) bad("detach the exact rows before compact(): it renumbers the rows they are stored by");
  if (external_fine_ && size_ && !tier_) bad("attach the tier before compact(), which rewrites it");
  auto kept=live_.compacted();
  if (!kept.rows()) {
    build(nullptr,0);
    live_=std::move(kept);
    return;
  }
  // Live rows keep their order, so every list's rows ascend again.
  std::vector<uint32_t> new_row(size_);
  for (size_t row=0,next=0;row<size_;++row) new_row[row]=live_.alive(row) ? uint32_t(next++) : UINT32_MAX;
  const size_t storages=codec().manifolds();
  std::vector<std::vector<uint32_t>> documents(storages),rows(storages);
  std::vector<uint32_t> list_of(kept.rows()),list_begin(lists()),list_rows(lists());
  for (uint32_t list=0;list<lists();++list) {
    auto& sources=documents[storage_of(list)];
    auto& source_rows=rows[storage_of(list)];
    const auto take=[&](uint32_t row,size_t document) {
      if (new_row[row]==UINT32_MAX) return;
      sources.push_back(uint32_t(document));
      source_rows.push_back(row);
      list_of[new_row[row]]=list;
    };
    list_begin[list]=uint32_t(sources.size());
    ids_.for_each(list,[&](size_t position,uint32_t row) { take(row,list_begin_[list]+position); });
    added_.visit(list,[&](size_t first,size_t count) {
      for (size_t document=first;document<first+count;++document) take(added_.row_at(storage_of(list),document),document);
    });
    list_rows[list]=uint32_t(sources.size())-list_begin[list];
  }
  std::shared_ptr<const TieredQRowSource> tier;
  std::optional<TieredQRowFileWriter> writer;
  const TierFile read_as=tier_file_;
  if (external_fine_ && tier_path.empty()) {
    const size_t stride=tier_bytes_per_vector();
    std::vector<uint8_t> data;
    data.reserve(product(kept.rows(),stride));
    copy_tier(documents,rows,[&](const uint8_t* bytes,size_t n) { data.insert(data.end(),bytes,bytes+n*stride); });
    tier=std::make_shared<TieredQMemoryRows>(std::move(data),stride);
  } else if (external_fine_) {
    // tier_path may be the file the attached tier is read from, which stays open.
    writer.emplace(tier_path,tier_bytes_per_vector());
    copy_tier(documents,rows,[&](const uint8_t* bytes,size_t n) { writer->append(bytes,n); });
  }
  auto ids=tieredq_detail::EliasFanoLists::encode(list_of,lists());
  // The only storage of a single manifold ends aligned, filled up with its last row as build() does.
  if (storages==1) documents[0].resize(aligned_documents(documents[0].size()),documents[0].back());
  std::vector<TieredQIndex> packed;
  for (size_t m=0;m<storages;++m) packed.push_back(tier_docs(m).select(documents[m]));
  if (!coarse_lists_) for (auto& storage:packed)
    if (storage.fast_ && !storage.fine_tiers_) storage.fast_->centroid={};

  if (storages==1) documents_=std::move(packed[0]);
  else manifold_docs_=std::move(packed);
  ids_=std::move(ids); list_begin_=std::move(list_begin); list_rows_=std::move(list_rows);
  size_=kept.rows();
  added_={};
  detach_tiers();
  tier_=std::move(tier); tier_order_=TieredQTierOrder::stored;
  reset_live_rows();
  live_=std::move(kept);
  if (writer) {
    writer->finish(tier_fingerprint());
    attach_written_tier(tier_path,read_as);
  }
  if (router_) refresh_router();
  tieredq_detail::release_freed_heap();
}
} // namespace tq
