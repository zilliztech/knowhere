// Adding rows to a built TieredQIVFIndex (#54): they are encoded with the trained codec, go to their nearest list and
// are written into the list's extents (tieredq_added_rows.h). An external tier's bytes of added rows stay in RAM.
#include "tieredq/tieredq.h"
#include "tieredq/tieredq_rows.h"
#include "tieredq_fast_storage.h"
#include "tieredq_ivf_assign.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace {
constexpr size_t add_chunk_rows=16384,closeness_rows=256;
}

// Coarse lists of a batch. Ranking every centroid needs no setup, which the assigner of a build pays back only on
// batches that are large next to the lists.
std::vector<uint32_t> TieredQIVFIndex::nearest_lists(const float* rows,size_t count) const {
  std::vector<uint32_t> nearest(count);
  std::vector<float> lifted;
  if (count>=lists()) {
    const tieredq_detail::ListAssigner assigner(*coarse_,coarse_training(),seed_);
    for (size_t first=0;first<count;first+=add_chunk_rows) {
      const size_t n=std::min(add_chunk_rows,count-first);
      assigner.assign(coarse_rows(rows,first,n,lifted),n,nearest.data()+first);
    }
    return nearest;
  }
  std::vector<float> closeness(product(std::min(count,closeness_rows),lists()));
  for (size_t first=0;first<count;first+=closeness_rows) {
    const size_t n=std::min(closeness_rows,count-first);
    coarse_->closeness(coarse_rows(rows,first,n,lifted),n,closeness.data());
    for (size_t i=0;i<n;++i) {
      const float* of_row=closeness.data()+i*lists();
      nearest[first+i]=uint32_t(std::max_element(of_row,of_row+lists())-of_row);
    }
  }
  return nearest;
}

// Lists that equal codec centroids store no centroid per document; appending to one needs them.
void TieredQIVFIndex::restore_centroids(size_t storage) {
  TieredQIndex& documents=storage_documents(storage);
  if (!documents.fast_ || !documents.fast_->centroid.empty()) return;
  auto& centroid=documents.fast_->centroid;
  centroid.assign(product(documents.fast_->blocks,tieredq_detail::lookup_block_docs),0);
  for (size_t list=0;list<lists();++list) {
    if (storage_of(list)!=storage) continue;
    std::fill_n(centroid.begin()+list_begin_[list],list_rows_[list],
                uint8_t(list_local_cid_.empty() ? list : list_local_cid_[list]));
  }
}

void TieredQIVFIndex::add(const float* rows,size_t count,const uint64_t* ids,const std::string& tier_path) {
  if (!count) return;
  if (!rows) bad("null vector data");
  if (exact_) bad("detach the exact rows before adding: they hold only the built rows");
  if (ids) live_.check_new(ids,count);
  if (!size_) {
    // Everything was compacted away, or never added: the lists stay if they were trained, and used ids stay used.
    const RowLoader row_loader=[&](const uint32_t* wanted,size_t n,float* out) {
      const size_t d=codec().config().dimensions;
      for (size_t i=0;i<n;++i) std::copy_n(rows+size_t(wanted[i])*d,d,out+i*d);
    };
    auto numbered=live_;
    const bool fixed=std::exchange(fixed_lists_,fixed_lists_ || coarse_);
    build(row_loader,count,tier_path);
    fixed_lists_=fixed;
    numbered.append(ids,count);
    numbered.training=live_.training;
    live_=std::move(numbered);
    if (external_fine_ && !tier_) attach_tier(build_tier(row_loader));
    return;
  }
  const size_t d=codec().config().dimensions;
  if (count>=UINT32_MAX-size_) bad("index exceeds uint32 document ids");
  if (!std::all_of(rows,rows+product(count,d),[](float value) { return std::isfinite(value); })) bad("nonfinite vector data");
  const auto nearest=coarse_lists_ ? nearest_lists(rows,count) : std::vector<uint32_t>();
  if (added_.empty()) {
    std::vector<size_t> built;
    for (size_t m=0;m<codec().manifolds();++m) built.push_back(tier_docs(m).size());
    added_.start(size_,lists(),std::move(built));
    searchable_rows_=list_rows_;
  }
  for (size_t first=0;first<count;first+=add_chunk_rows)
    add_chunk(rows+first*d,std::min(add_chunk_rows,count-first),nearest.empty() ? nullptr : nearest.data()+first,
              ids ? ids+first : nullptr);
  if (live_.training.known()) {
    const auto sample=tieredq_detail::TrainingFit::sample(count);
    std::vector<float> measured(product(sample.size(),d));
    std::vector<uint32_t> lists_of(nearest.empty() ? 0 : sample.size());
    for (size_t i=0;i<sample.size();++i) {
      std::copy_n(rows+size_t(sample[i])*d,d,measured.data()+i*d);
      if (!nearest.empty()) lists_of[i]=nearest[sample[i]];
    }
    live_.training.add(count,mean_distance(measured.data(),sample.size(),lists_of.data()));
  }
  revision_=tieredq_detail::next_revision();
}

void TieredQIVFIndex::add_chunk(const float* rows,size_t count,const uint32_t* nearest,const uint64_t* ids) {
  const size_t d=codec().config().dimensions,storages=codec().manifolds();
  std::vector<uint32_t> list_of(count),storage_wide(count,0);
  std::vector<uint8_t> storage(count,0);
  if (nearest) std::copy_n(nearest,count,list_of.begin());
  if (storages>1) {
    if (!nearest) codec().assign_manifolds(rows,count,storage_wide.data());
    for (size_t i=0;i<count;++i) storage[i]=nearest ? list_manifold_[list_of[i]] : uint8_t(storage_wide[i]);
  }
  // Rows of each storage, encoded by its codec.
  std::vector<std::vector<uint32_t>> members(storages);
  std::vector<std::vector<uint8_t>> encoded(storages);
  for (size_t i=0;i<count;++i) members[storage[i]].push_back(uint32_t(i));
  std::vector<float> batch;
  for (size_t m=0;m<storages;++m) {
    if (members[m].empty()) continue;
    const TieredQ& model=storages>1 ? codec().manifold(m) : codec();
    const size_t stride=model.bytes_per_vector(),n=members[m].size();
    batch.resize(product(n,d));
    for (size_t i=0;i<n;++i) std::copy_n(rows+size_t(members[m][i])*d,d,batch.data()+i*d);
    encoded[m].resize(product(n,stride));
    model.encode(batch.data(),n,encoded[m].data());
    if (nearest) continue;
    const size_t first_list=storages>1 ? size_t(std::find(list_manifold_.begin(),list_manifold_.end(),uint8_t(m))-list_manifold_.begin()) : 0;
    for (size_t i=0;i<n;++i) list_of[members[m][i]]=uint32_t(first_list+encoded[m][i*stride+model.code_bytes()]);
  }
  const auto plan=added_.plan(list_of.data(),storage.data(),count);
  const bool full=tier_rows_==TieredQTierRows::prefix_and_suffix;
  const size_t tier_stride=external_fine_ ? tier_bytes_per_vector() : 0,tier_first=added_tier_.size();
  std::vector<uint8_t> tier(product(count,tier_stride));
  for (size_t m=0;m<storages;++m) {
    const size_t n=members[m].size();
    if (!n) continue;
    TieredQIndex& documents=storage_documents(m);
    std::vector<uint32_t> places(n);
    for (size_t i=0;i<n;++i) places[i]=plan.documents[members[m][i]];
    documents.own_fast_storage();
    restore_centroids(m);
    const auto fine=documents.store_encoded(encoded[m].data(),n,places.data(),plan.storage_documents[m]);
    if (!tier_stride) continue;
    const auto& source=full ? encoded[m] : fine;
    const size_t width=source.size()/n;
    for (size_t i=0;i<n;++i) std::copy_n(source.data()+i*width,width,tier.data()+size_t(members[m][i])*tier_stride);
  }
  added_tier_.resize(tier_first+tier.size());
  std::copy(tier.begin(),tier.end(),added_tier_.begin()+ptrdiff_t(tier_first));
  added_.commit(plan,list_of.data(),storage.data(),count);
  extend_row_documents(plan.documents,storage);
  live_.append(ids,count);
  size_+=count;
  lazy_locations_.store(nullptr);
  bool newly_occupied=false;
  for (uint32_t list:list_of) newly_occupied|=!searchable_rows_[list]++;
  if (newly_occupied && router_) refresh_router();
}
} // namespace tq
