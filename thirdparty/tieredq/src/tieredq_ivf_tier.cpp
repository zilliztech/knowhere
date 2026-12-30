// TieredQIVFIndex over an external tier: the IVF scans prefixes in RAM, candidates are rescored with fine rows read from
// a RAM or SSD TieredQRowSource, and optionally with their exact rows.
#include "tieredq_parallel.h"
#include "tieredq/tieredq_rows.h"
#include "tieredq_heap.h"
#include "tieredq_io.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iterator>
#include <limits>
#include <mutex>
#include <memory>
#include <numeric>
#include <tuple>
#include "tieredq_fast_fine.h"
#include "tieredq_scan_int8.h"

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::product;
namespace {
constexpr uint32_t padding_id=UINT32_MAX;
constexpr size_t tier_encode_chunk=16384;

// Propagate file and decoder failures on the calling thread.
template<class Work>
void parallel_queries(size_t rows,Work work) {
  std::exception_ptr failure;
  std::mutex mutex;
  tieredq_detail::parallel_for_dynamic(rows, 1, [&](size_t q) {
    try {
      work(q);
    } catch (...) {
      std::lock_guard lock(mutex);
      if (!failure) failure=std::current_exception();
    }
  }, rows>1 ? 0 : 1);
  if (failure) std::rethrow_exception(failure);
}

void pad(float* scores,uint32_t* ids,size_t found,size_t width) {
  std::fill(scores+found,scores+width,-std::numeric_limits<float>::infinity());
  std::fill(ids+found,ids+width,padding_id);
}

uint8_t* tier_buffer(size_t bytes) {
  thread_local std::vector<uint8_t> buffer;
  buffer.resize(bytes+tieredq_detail::fine_read_slack);
  std::fill(buffer.begin()+bytes,buffer.end(),0);
  return buffer.data();
}
}

std::shared_ptr<const TieredQIVFIndex::Locations> TieredQIVFIndex::ensure_locations() const {
  auto map=lazy_locations_.load();
  if (!map) {
    map=std::make_shared<Locations>(id_locations());
    lazy_locations_.store(map);
  }
  return map;
}

void TieredQIVFIndex::require_external() const {
  if (!external_fine_) bad("the index keeps its refine rows inline: it was not built for external ones");
}

void TieredQIVFIndex::detach_tiers() {
  tier_.reset(); exact_.reset(); finals_=0;
  tier_file_={};
  lazy_locations_.store(nullptr);
}

size_t TieredQIVFIndex::tier_bytes_per_vector() const {
  require_external();
  return external_tier_row_bytes(tier_rows_==TieredQTierRows::prefix_and_suffix);
}

void TieredQIVFIndex::encode_tier(const float* rows,size_t first,size_t count,uint8_t* out) const {
  if (first>size() || count>size()-first) bad("tier range out of bounds");
  if (!count) return;
  if (!rows || !out) bad("null tier buffer");
  const auto map=codec().manifolds()>1 ? ensure_locations() : nullptr;
  encode_external_tier_by_id(rows,first,count,tier_rows_==TieredQTierRows::prefix_and_suffix,
                                    out,tier_bytes_per_vector(),map.get());
}

std::vector<uint8_t> TieredQIVFIndex::reorder_tier_to_stored(const uint8_t* input,size_t count) const {
  if (count!=built_rows() || (count && !input)) bad("expected one tier row per input vector");
  const auto cached=lazy_locations_.load();
  const auto local=cached ? Locations{} : id_locations();
  const auto& map=cached ? *cached : local;
  const size_t stride=tier_bytes_per_vector();
  std::vector<uint8_t> data(product(count,stride));
  for (size_t i=0;i<count;++i)
    std::memcpy(data.data()+map[i].global_stored_doc*stride,input+i*stride,stride);
  return data;
}

void TieredQIVFIndex::attach_tier(std::shared_ptr<const TieredQRowSource> tier,TieredQTierOrder order) {
  if (order!=TieredQTierOrder::stored && order!=TieredQTierOrder::input) bad("invalid tier order");
  if (!tier) bad("null tier source");
  if (tier->row_bytes()!=tier_bytes_per_vector()) bad("refine row size does not match the index");
  if (tier->rows()!=built_rows()) bad("refine row count does not match the index");
  if (tier->fingerprint() && tier->fingerprint()!=tier_fingerprint(order))
    bad("the refine rows were written for another index, another build of it, or another row order");
  const auto* file=dynamic_cast<const TieredQFileRows*>(tier.get());
  tier_file_=file ? TierFile{std::filesystem::absolute(file->path()).string(),uint32_t(file->reads()),uint32_t(file->queue_depth())}
                  : TierFile{};
  tier_order_=order;
  tier_=std::move(tier);
}

uint64_t TieredQIVFIndex::tier_fingerprint(TieredQTierOrder order) const {
  require_external();
  uint64_t hash=tieredq_detail::checksum_seed;
  const auto mix=[&](const auto* values,size_t count) {
    hash=tieredq_detail::checksum_update(hash,reinterpret_cast<const uint8_t*>(values),count*sizeof(*values));
  };
  const auto model=codec().serialize();
  mix(model.data(),model.size());
  const uint32_t layout[]{uint32_t(tier_rows_),uint32_t(order)};
  mix(layout,std::size(layout));
  mix(list_rows_.data(),list_rows_.size());
  mix(ids_.words().data(),ids_.words().size());
  // Added rows stand behind the built ones in every storage, so they do not change the fingerprint.
  std::vector<size_t> built(codec().manifolds(),0);
  for (size_t list=0;list<lists();++list) built[storage_of(uint32_t(list))]+=list_rows_[list];
  for (size_t m=0;m<built.size();++m) {
    if (!built[m]) continue;
    const uint32_t split=tier_docs(m).prefix_code_bits();
    mix(&split,1);
    const auto& rows=*tier_docs(m).fast_;
    if (rows.compact_meta) { mix(rows.factor_q.data(),built[m]); mix(rows.correction_q.data(),built[m]); }
    else { mix(rows.factor.data(),built[m]); mix(rows.correction.data(),built[m]); }
  }
  return hash ? hash : 1;
}

void TieredQIVFIndex::attach_written_tier(const std::string& path,const TierFile& read_as) {
  attach_tier(std::make_shared<TieredQFileRows>(path,TieredQFileReads(read_as.reads),read_as.queue_depth));
}

void TieredQIVFIndex::attach_saved_tier(const std::string& index_path,const std::string& tier_path) {
  const TierFile saved=tier_file_;
  const auto attach=[&](const std::string& path) {
    attach_tier(std::make_shared<TieredQFileRows>(path,TieredQFileReads(saved.reads),std::max<size_t>(1,saved.queue_depth)),
                tier_order_);
  };
  if (!tier_path.empty()) { require_external(); attach(tier_path); return; }
  if (saved.path.empty()) return;
  const auto name=std::filesystem::path(saved.path).filename();
  std::string mismatch;
  const std::string beside=index_path.empty() ? std::string() : (std::filesystem::path(index_path).parent_path()/name).string();
  for (const auto& path:{beside,saved.path}) {
    std::error_code ignored;
    if (path.empty() || !std::filesystem::exists(path,ignored)) continue;
    try { attach(path); return; }
    catch (const std::exception& error) { mismatch=path+": "+error.what(); }
  }
  if (!mismatch.empty()) bad("cannot attach the saved refine rows "+mismatch);
}

const uint8_t* TieredQIVFIndex::read_tier(const ExternalCandidate* pool,const uint32_t* ids,size_t found) const {
  auto* data=tier_buffer(product(found,tier_bytes_per_vector()));
  if (added_.empty()) {
    if (found) tier_->read(ids,found,data);
    return data;
  }
  // Built rows are read together, then moved to their slots from the last one on, so none overwrites an unmoved one.
  const size_t stride=tier_bytes_per_vector();
  thread_local std::vector<uint32_t> built,slots;
  built.clear(); slots.clear();
  for (size_t i=0;i<found;++i) if (!added_.holds(pool[i].manifold,pool[i].local_doc)) {
    built.push_back(ids[i]);
    slots.push_back(uint32_t(i));
  }
  if (!built.empty()) tier_->read(built.data(),built.size(),data);
  for (size_t i=slots.size();i--;) std::memmove(data+slots[i]*stride,data+i*stride,stride);
  for (size_t i=0;i<found;++i) if (added_.holds(pool[i].manifold,pool[i].local_doc)) {
    const size_t row=added_.row_at(pool[i].manifold,pool[i].local_doc)-built_rows();
    std::memcpy(data+i*stride,added_tier_.data()+row*stride,stride);
  }
  return data;
}

void TieredQIVFIndex::rank(const float* query,const ExternalQueryWeights* weights,
    const ExternalCandidate* pool,size_t found,const uint32_t* input_ids,
    const uint8_t* data,size_t width,float* scores,uint32_t* ids) const {
  const size_t kept=std::min(width,found);
  pad(scores,ids,kept,width);
  if (!kept) return;
  thread_local std::vector<float> refined;
  thread_local std::vector<uint32_t> order;
  refined.resize(found);
  order.resize(found);
  external_rescore_query(query,weights,pool,found,data,tier_bytes_per_vector(),
                                tier_rows_==TieredQTierRows::prefix_and_suffix,refined.data());
  const size_t staged=exact_ ? std::min(std::max(width,finals_),found) : kept;
  std::iota(order.begin(),order.end(),0u);
  std::partial_sort(order.begin(),order.begin()+staged,order.end(),[&](uint32_t a,uint32_t b) {
    if (refined[a]!=refined[b]) return refined[a]>refined[b];
    if (input_ids) return input_ids[a]<input_ids[b];
    return std::tie(pool[a].list,pool[a].pos)<std::tie(pool[b].list,pool[b].pos);
  });
  thread_local std::vector<uint32_t> winners;
  winners.resize(staged);
  if (input_ids) {
    for (size_t i=0;i<staged;++i) winners[i]=input_ids[order[i]];
  } else {
    thread_local std::vector<ExternalCandidate> selected;
    selected.resize(staged);
    for (size_t i=0;i<staged;++i) selected[i]=pool[order[i]];
    candidate_input_ids(selected.data(),staged,winners.data());
  }
  if (exact_) {
    std::iota(order.begin(),order.begin()+staged,0u);
    rescore_exact(query,winners.data(),order.data(),staged,kept,scores,ids);
  } else {
    for (size_t i=0;i<kept;++i) {
      scores[i]=refined[order[i]];
      ids[i]=winners[i];
    }
  }
}

size_t TieredQIVFIndex::rescore_exact(const float* query,const uint32_t* candidates,const uint32_t* order,
                                            size_t staged,size_t kept,float* scores,uint32_t* ids) const {
  const size_t d=codec().config().dimensions;
  const TieredQMetric metric=codec().config().metric;
  thread_local std::vector<uint32_t> staged_ids;
  thread_local std::vector<float> rows,exact;
  staged_ids.resize(staged); rows.resize(staged*d); exact.resize(staged);
  for (size_t i=0;i<staged;++i) staged_ids[i]=candidates[order[i]];
  exact_->decode(staged_ids.data(),staged,rows.data());
  if (metric==TieredQMetric::l2) {
    for (size_t i=0;i<staged;++i) {
      const float* row=rows.data()+i*d;
      double distance=0;
      for (size_t j=0;j<d;++j) {
        const double gap=double(query[j])-row[j];
        distance+=gap*gap;
      }
      exact[i]=float(-distance);
    }
  } else if (metric==TieredQMetric::cosine) {
    double query_square=0;
    for (size_t j=0;j<d;++j) query_square+=double(query[j])*query[j];
    for (size_t i=0;i<staged;++i) {
      const float* row=rows.data()+i*d;
      double dot=0,row_norm=0;
      for (size_t j=0;j<d;++j) {
        dot+=double(query[j])*row[j];
        row_norm+=double(row[j])*row[j];
      }
      const double norms=std::sqrt(query_square*row_norm);
      exact[i]=float(norms>0 ? dot/norms : 0);
    }
  } else {
    for (size_t i=0;i<staged;++i) {
      const float* row=rows.data()+i*d;
      double dot=0;
      for (size_t j=0;j<d;++j) dot+=double(query[j])*row[j];
      exact[i]=float(dot);
    }
  }
  thread_local std::vector<uint32_t> slots;
  slots.resize(staged);
  std::iota(slots.begin(),slots.end(),uint32_t(0));
  std::partial_sort(slots.begin(),slots.begin()+kept,slots.end(),[&](uint32_t a,uint32_t b) {
    return exact[a]!=exact[b] ? exact[a]>exact[b] : staged_ids[a]<staged_ids[b];
  });
  for (size_t i=0;i<kept;++i) { scores[i]=exact[slots[i]]; ids[i]=staged_ids[slots[i]]; }
  return kept;
}

void TieredQIVFIndex::attach_exact(std::shared_ptr<const TieredQExactRows> exact,size_t finals) {
  require_external();
  if (!exact) { exact_.reset(); finals_=0; return; }
  if (exact->dimensions()!=codec().config().dimensions) bad("exact row width does not match the index");
  if (!added_.empty()) bad("exact rows cannot be attached after add()");
  if (exact->rows()!=size()) bad("exact row count does not match the index");
  if (!finals) bad("the exact stage needs at least one final candidate");
  exact_=std::move(exact); finals_=finals;
}

void TieredQIVFIndex::search_tier(const float* queries,size_t rows,size_t k,size_t nprobe,float* scores,uint32_t* ids,
    TieredQPruning pruning,TieredQRouting routing,size_t candidates,const RowFilter* filter) const {
  if (!tier_) bad(tier_file_.path.empty() ? "no refine rows attached" : "no refine rows attached; their saved file is missing: "+tier_file_.path);
  if (!candidates) candidates=tier_candidates(k);
  if (candidates<k) bad("rescoring needs at least k candidates");
  if (!rows || !k || !size()) return;
  if (!queries || !scores || !ids) bad("null search buffer");
  std::vector<std::vector<ExternalCandidate>> pools;
  std::vector<ExternalQueryWeights> weights;
  scan_external_candidates(queries,rows,candidates,nprobe,pruning,routing,pools,&weights,filter);
  const auto offsets=manifold_doc_offsets();
  const size_t width=std::min(k,size()),d=codec().config().dimensions;
  parallel_queries(rows,[&](size_t q) {
    const auto& pool=pools[q];
    thread_local std::vector<uint32_t> read_ids;
    read_ids.resize(pool.size());
    const bool input=tier_order_==TieredQTierOrder::input;
    if (input && !pool.empty()) candidate_input_ids(pool.data(),pool.size(),read_ids.data());
    else for (size_t i=0;i<pool.size();++i)
      read_ids[i]=offsets[pool[i].manifold]+pool[i].local_doc;
    const auto* data=read_tier(pool.data(),read_ids.data(),pool.size());
    rank(queries+q*d,&weights[q],pool.data(),pool.size(),input ? read_ids.data() : nullptr,
         data,width,scores+q*width,ids+q*width);
  });
}

void TieredQIVFIndex::candidates_batch(const float* queries,size_t rows,size_t candidates,size_t nprobe,
    float* scores,uint32_t* ids,TieredQPruning pruning,TieredQRouting routing) const {
  require_external();
  const size_t width=std::min(candidates,size());
  if (!rows || !width) return;
  if (!queries || !scores || !ids) bad("null candidate buffer");
  std::vector<std::vector<ExternalCandidate>> pools;
  scan_external_candidates(queries,rows,candidates,nprobe,pruning,routing,pools);
  for (size_t q=0;q<rows;++q) {
    const auto& pool=pools[q];
    if (!pool.empty()) candidate_input_ids(pool.data(),pool.size(),ids+q*width);
    for (size_t i=0;i<pool.size();++i) scores[q*width+i]=pool[i].score;
    pad(scores+q*width,ids+q*width,pool.size(),width);
  }
}

void TieredQIVFIndex::rescore_batch(const float* queries,size_t rows,const uint32_t* candidates,size_t depth,
                                          const uint8_t* tier_rows,size_t k,float* scores,uint32_t* ids) const {
  const size_t width=std::min(k,size()),stride=tier_bytes_per_vector();
  if (!rows || !width) return;
  if (!queries || !scores || !ids || (depth && (!candidates || !tier_rows))) bad("null rescore buffer");
  if (!depth) {
    pad(scores,ids,0,product(rows,width));
    return;
  }
  for (size_t i=0;i<product(rows,depth);++i)
    if (candidates[i]!=padding_id && candidates[i]>=size()) bad("row id out of range");
  product(product(rows,depth),stride);
  const auto map=ensure_locations();
  std::vector<TieredQQuery> gemm;
  if (codec().manifolds()==1) gemm=codec().query_weights_gemm(queries,rows);
  const size_t d=codec().config().dimensions;
  parallel_queries(rows,[&](size_t q) {
    const auto* row=candidates+q*depth;
    const size_t found=std::find(row,row+depth,padding_id)-row;
    thread_local std::vector<ExternalCandidate> pool;
    pool.resize(found);
    for (size_t i=0;i<found;++i) {
      const auto& loc=map->at(row[i]);
      pool[i]={0,loc.local_doc,0,0,loc.manifold};
    }
    const size_t bytes=product(found,stride);
    auto* data=tier_buffer(bytes);
    std::memcpy(data,tier_rows+q*depth*stride,bytes);
    ExternalQueryWeights weights;
    if (!gemm.empty()) weights.by_manifold.push_back(std::move(gemm[q]));
    rank(queries+q*d,gemm.empty() ? nullptr : &weights,pool.data(),found,row,data,width,scores+q*width,ids+q*width);
  });
}

void TieredQIVFIndex::write_tier(const std::string& path,const RowLoader& rows) const {
  require_external();
  if (!rows) bad("null row loader");
  write_external_tier(path,rows,tier_rows_==TieredQTierRows::prefix_and_suffix);
  tieredq_detail::release_freed_heap();
}

std::shared_ptr<const TieredQMemoryRows> TieredQIVFIndex::build_tier(const RowLoader& rows) const {
  if (!rows) bad("null row loader");
  const size_t stride=tier_bytes_per_vector(),d=codec().config().dimensions;
  std::vector<uint8_t> data(product(built_rows(),stride));
  const size_t chunk=std::min(built_rows(),tier_encode_chunk);
  std::vector<uint32_t> ids(chunk);
  std::vector<float> batch(product(chunk,d));
  for (size_t first=0;first<built_rows();first+=chunk) {
    const size_t n=std::min(chunk,built_rows()-first);
    std::iota(ids.begin(),ids.begin()+n,uint32_t(first));
    rows(ids.data(),n,batch.data());
    encode_tier(batch.data(),first,n,data.data()+first*stride);
  }
  return std::make_shared<TieredQMemoryRows>(reorder_tier_to_stored(data.data(),built_rows()),stride);
}
} // namespace tq
