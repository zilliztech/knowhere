// Caller ids, deletion, allow lists and compaction of the flat TieredQIndex (#54). Searches take the rows they may
// return as one bit per document, tested only on scores that would enter a query's top k.
#include "tieredq/tieredq.h"
#include "tieredq_heap.h"
#include "tieredq_io.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::DocumentBits;
using tieredq_detail::RowDocuments;

std::shared_ptr<const RowDocuments> TieredQIndex::row_documents() const {
  if (manifold_buckets_.empty()) return nullptr;
  auto documents=rows_.documents.load();
  if (documents) return documents;
  auto map=std::make_shared<RowDocuments>();
  map->document.resize(size()); map->storage.resize(size());
  for (size_t m=0;m<manifold_buckets_.size();++m)
    manifold_ids_.for_each(m,[&](size_t position,uint32_t row) {
      map->document[row]=uint32_t(position);
      map->storage[row]=uint8_t(m);
    });
  rows_.documents.store(map);
  return map;
}

DocumentBits TieredQIndex::document_bits(bool set) const {
  DocumentBits bits;
  const auto storage=[&](size_t documents) {
    bits.emplace_back(tieredq_detail::bit_words(documents),set ? ~uint64_t(0) : 0);
  };
  if (manifold_buckets_.empty()) storage(size());
  for (uint32_t documents:manifold_sizes_) storage(documents);
  return bits;
}

namespace {
template<class Change> void change_bit(DocumentBits& bits,const RowDocuments* places,size_t row,Change change) {
  if (places) change(bits[places->storage[row]],places->document[row]);
  else change(bits.front(),row);
}
}

double TieredQ::mean_code_distance(const float* rows,size_t count) const {
  const size_t d=config().dimensions;
  const auto sample=tieredq_detail::TrainingFit::sample(count);
  if (sample.empty()) return 0;
  std::vector<float> input(tieredq_detail::product(sample.size(),d)),decoded(input.size());
  for (size_t i=0;i<sample.size();++i) std::copy_n(rows+size_t(sample[i])*d,d,input.data()+i*d);
  decode(encode(input.data(),sample.size()).data(),sample.size(),decoded.data());
  double total=0;
  for (size_t i=0;i<sample.size();++i) {
    const float* row=input.data()+i*d;
    double norm2=0;
    for (size_t j=0;j<d;++j) norm2+=double(row[j])*row[j];
    const double scale=config().metric==TieredQMetric::cosine && norm2>0 ? 1/std::sqrt(norm2) : 1;
    for (size_t j=0;j<d;++j) {
      const double off=row[j]*scale-decoded[i*d+j];
      total+=off*off;
    }
  }
  return total/double(sample.size());
}

namespace tieredq_detail {
TieredQDrift drift_of(const LiveRows& rows,size_t pending,double imbalance) {
  const double stored=double(std::max<size_t>(1,rows.rows()));
  const TrainingFit& fit=rows.training;
  TieredQDrift drift;
  drift.pending_share=double(pending)/stored;
  drift.deleted_share=double(rows.rows()-rows.live())/stored;
  drift.imbalance=imbalance;
  drift.known=fit.known();
  if (!drift.known) return drift;
  drift.grown_share=double(fit.added)/double(fit.rows);
  drift.built_imbalance=fit.imbalance;
  if (fit.added && fit.distance>0) drift.distance_ratio=fit.added_distance/fit.distance;
  return drift;
}
}

TieredQDrift TieredQIndex::drift() const { return tieredq_detail::drift_of(rows_.ids,0,0); }

void TieredQIndex::set_live_documents() {
  if (!rows_.ids.any_dead()) return;
  rows_.live=document_bits(true);
  const auto places=row_documents();
  for (size_t row=0;row<size();++row)
    if (!rows_.ids.alive(row)) change_bit(rows_.live,places.get(),row,tieredq_detail::clear_bit);
}

size_t TieredQIndex::remove(const uint64_t* ids,size_t count) {
  if (count && !ids) bad("null ids");
  size_t removed=0;
  for (size_t i=0;i<count;++i) {
    const auto row=rows_.ids.remove(ids[i]);
    if (!row) continue;
    if (rows_.live.empty()) rows_.live=document_bits(true);
    change_bit(rows_.live,row_documents().get(),*row,tieredq_detail::clear_bit);
    ++removed;
  }
  if (removed) rows_.revision=tieredq_detail::next_revision();
  return removed;
}

TieredQFilter TieredQIndex::make_filter(const uint64_t* ids,size_t count) const {
  if (!count) throw std::invalid_argument("TieredQ: an allow list needs at least one id");
  if (!ids) bad("null ids");
  TieredQFilter filter;
  filter.revision_=rows_.revision;
  filter.documents_=document_bits(false);
  const auto places=row_documents();
  for (size_t i=0;i<count;++i) {
    const auto row=rows_.ids.find(ids[i]);
    if (!row) throw std::out_of_range("TieredQ: id "+std::to_string(ids[i])+" is not in the index");
    change_bit(filter.documents_,places.get(),*row,tieredq_detail::set_bit);
  }
  for (const auto& bits:filter.documents_) filter.rows_+=tieredq_detail::count_bits(bits.data(),0,bits.size()*64);
  return filter;
}

size_t TieredQIndex::result_width(size_t k,const TieredQFilter* filter) const {
  return std::min(k,filter ? filter->size() : live_size());
}

void TieredQIndex::search_batch(const float* queries,size_t rows,size_t k,float* scores,uint64_t* ids,
                                const TieredQSearch& options) const {
  if (options.filter && options.filter->revision_!=rows_.revision)
    throw std::invalid_argument("TieredQ: the filter was prepared for other index content");
  const size_t width=result_width(k,options.filter);
  if (!rows || !width) return;
  if (!queries || !scores || !ids) bad("null search buffer");
  const Allowed allowed=options.filter ? options.filter->documents_ : rows_.live;
  if (rows==1) {
    const auto hits=options.fast ? search_fast_allowed(queries,width,allowed)
                                 : search_allowed(queries,width,TieredQKernel::automatic,allowed);
    for (size_t i=0;i<hits.size();++i) { scores[i]=hits[i].score; ids[i]=rows_.ids.id(hits[i].id); }
    return;
  }
  std::vector<uint32_t> found(tieredq_detail::product(rows,width));
  if (options.fast) search_batch_fast_allowed(queries,rows,width,scores,found.data(),allowed);
  else search_batch_allowed(queries,rows,width,scores,found.data(),allowed);
  for (size_t i=0;i<found.size();++i) ids[i]=rows_.ids.id(found[i]);
}

void TieredQIndex::compact() {
  if (!rows_.ids.any_dead()) return;
  auto kept=rows_.ids.compacted();
  const auto places=row_documents();
  std::vector<std::vector<uint32_t>> documents(std::max<size_t>(1,manifold_buckets_.size()));
  std::vector<uint32_t> manifold_of;
  for (size_t row=0;row<size();++row) {
    if (!rows_.ids.alive(row)) continue;
    documents[places ? places->storage[row] : 0].push_back(places ? places->document[row] : uint32_t(row));
    if (places) manifold_of.push_back(places->storage[row]);
  }
  if (!places) {
    auto packed=select(documents[0]);
    payload_=std::move(packed.payload_); fast_=std::move(packed.fast_); fine_=std::move(packed.fine_);
  } else {
    std::vector<TieredQIndex> packed;
    for (size_t m=0;m<documents.size();++m) {
      packed.push_back(manifold_buckets_[m].select(documents[m]));
      manifold_sizes_[m]=uint32_t(documents[m].size());
    }
    manifold_buckets_=std::move(packed);
    manifold_ids_=tieredq_detail::EliasFanoLists::encode(manifold_of,documents.size());
  }
  count_=kept.rows();
  rows_=Rows{};
  rows_.ids=std::move(kept);
  rows_.revision=tieredq_detail::next_revision();
  tieredq_detail::release_freed_heap();
}
} // namespace tq
