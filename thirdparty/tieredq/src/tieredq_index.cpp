// Index ownership, append transactions and exhaustive exact/fast query execution.
#include "tieredq_parallel.h"
#include "tieredq/tieredq.h"
#include "tieredq_heap.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_search.h"
#include "tieredq_search_fast.h"
#include "tieredq_encode.h"
#include "tieredq_fast_fine.h"
#include "tieredq_fast_storage.h"
#include "tieredq_fast_scan.h"
#include "ivf_graph_state.h"
#include <limits>
#include <numeric>
#include <span>
namespace tq {
using tieredq_detail::Layout;
using tieredq_detail::bad;
using tieredq_detail::product;
using tieredq_detail::TopK;
using tieredq_detail::better_hit;
using tieredq_detail::selection_block;
using tieredq_detail::prepare_search_queries;
using tieredq_detail::save_file;
using tieredq_detail::load_file;
std::shared_ptr<tieredq_detail::FastScanCache> TieredQIndex::make_fast_storage(
    const uint8_t* rows,size_t count,bool compact_meta) const {
  // Compact 8+8 metadata shines at <= 2.25 bits/dim (6-15% RAM savings, zero recall loss); at >= 3 bits/dim
  // code error is tiny so FP16 metadata avoids ~0.5 pp outlier-stretch loss for < 0.7% RAM.
  const bool use_compact=compact_meta &&
      uint64_t(codec_.config().code_bits)*4<=uint64_t(codec_.config().dimensions)*9;
  const TieredQ& codec=scan_codec();
  if (!tieredq_detail::fast_lookup_supported(codec.tiers_)) bad("unsupported fast lookup tiers");
  auto projection=tieredq_detail::build_fast_query_projection(codec.model_dimensions(),
      tieredq_detail::FastQueryBasis::from(codec),codec.mean_);
  return tieredq_detail::build_fast_lookup_cache(codec.levels_,codec.tiers_,std::move(projection),
      count,codec.bytes_per_vector(),codec.code_bytes(),codec.config().num_centroids,rows,use_compact,
      fine_tiers_ ? fine_tiers_->prefix_books : std::vector<std::vector<float>>{});
}
bool TieredQIndex::native_fast_scan_available() {
  return tieredq_detail::native_fast_scan_available();
}
bool TieredQIndex::uses_scalar_fast_scan() const {
  return fast_ && tieredq_detail::fast_scan_backend(*fast_)==tieredq_detail::FastScanBackend::scalar;
}
size_t TieredQIndex::payload_bytes() const {
  if (!count_) return 0;
  if (fast_mode_) return count_*bytes_per_vector();
  return count_*codec_.bytes_per_vector();
}
size_t TieredQIndex::storage_bytes() const {
  size_t row_bytes=rows_.ids.allocated_bytes();
  for (const auto& bits:rows_.live) row_bytes+=bits.capacity()*sizeof(uint64_t);
  if (const auto map=rows_.documents.load()) row_bytes+=map->document.capacity()*sizeof(uint32_t)+map->storage.capacity();
  if (!manifold_buckets_.empty()) {
    size_t bytes = row_bytes + manifold_ids_.allocated_bytes() + manifold_sizes_.capacity() * sizeof(uint32_t);
    for (const auto& b : manifold_buckets_) bytes += b.storage_bytes();
    return bytes;
  }
  // A fine-tier scan's prefix view of the model is fast-cache state; it shares the model's large arrays.
  const size_t view=fine_tiers_ ? fine_tiers_->prefix.memory_bytes_beyond(codec_) : 0;
  return row_bytes+payload_.capacity()+fine_.capacity()+(fast_ ? tieredq_detail::fast_storage_bytes(*fast_) : 0)+view;
}
size_t TieredQIndex::bytes_per_vector() const {
  if (!manifold_buckets_.empty()) {
    size_t max_b = 0;
    for (const auto& b : manifold_buckets_) max_b = std::max(max_b, b.bytes_per_vector());
    return max_b;
  }
  if (!fast_mode_) return codec_.bytes_per_vector();
  const size_t fine=fine_tiers_ && !external_fine_ ? fine_bytes() : 0;
  if (fast_) return tieredq_detail::fast_vector_bytes(*fast_)+fine;
  return tieredq_detail::fast_vector_bytes(*make_fast_storage(nullptr,0))+fine;
}
const TieredQ& TieredQIndex::scan_codec() const { return fine_tiers_ ? fine_tiers_->prefix : codec_; }
// Rows encoded at a time when filling an empty fast index, which then holds one chunk of payload rows next to its
// storage instead of all of them.
constexpr size_t add_chunk_rows=16384;
constexpr uint32_t padding_id=UINT32_MAX;
namespace {
void pad_results(float* scores,uint32_t* ids,size_t count) {
  std::fill_n(scores,count,-std::numeric_limits<float>::infinity());
  std::fill_n(ids,count,padding_id);
}
std::span<const std::vector<uint64_t>> of_manifold(std::span<const std::vector<uint64_t>> allowed,size_t manifold) {
  return allowed.empty() ? allowed : allowed.subspan(manifold,1);
}
}
std::vector<TieredQHit> TieredQIndex::search(const float* query,size_t k,TieredQKernel kernel) const {
  return search_allowed(query,k,kernel,rows_.live);
}
std::vector<TieredQHit> TieredQIndex::search_fast(const float* query,size_t k) const {
  return search_fast_allowed(query,k,rows_.live);
}
void TieredQIndex::search_batch(const float* queries,size_t rows,size_t k,float* scores,uint32_t* ids) const {
  search_batch_allowed(queries,rows,k,scores,ids,rows_.live);
}
void TieredQIndex::search_batch_fast(const float* queries,size_t rows,size_t k,float* scores,uint32_t* ids) const {
  search_batch_fast_allowed(queries,rows,k,scores,ids,rows_.live);
}
void TieredQIndex::add(const float* rows,size_t count,const uint64_t* ids) {
  if (ids) rows_.ids.check_new(ids,count);
  const size_t before=size();
  const auto manifolds=add_rows(rows,count);
  if (size()==before) return;
  if (auto map=rows_.documents.load()) {
    rows_.documents.store(nullptr);
    auto next=manifold_sizes_;
    for (uint8_t m:manifolds) --next[m];
    std::vector<uint32_t> documents;
    for (uint8_t m:manifolds) documents.push_back(next[m]++);
    rows_.documents.store(tieredq_detail::extended(std::move(map),documents,manifolds));
  }
  rows_.ids.append(ids,count);
  if (!before) rows_.ids.training={.rows=count,.distance=codec_.mean_code_distance(rows,count)};
  else if (rows_.ids.training.known()) rows_.ids.training.add(count,codec_.mean_code_distance(rows,count));
  for (size_t m=0;m<rows_.live.size();++m)
    rows_.live[m].resize(tieredq_detail::bit_words(manifold_buckets_.empty() ? size() : manifold_sizes_[m]),~uint64_t(0));
  rows_.revision=tieredq_detail::next_revision();
}
// Returns every row's manifold when there are several.
std::vector<uint8_t> TieredQIndex::add_rows(const float* rows,size_t count) {
  if (count>UINT32_MAX-size()) bad("index exceeds uint32 document ids");
  if (!manifold_buckets_.empty()) {
    if (!count) return {};
    if (!rows) bad("null vector data");
    const size_t d=codec_.config().dimensions, active=manifold_buckets_.size();
    std::vector<uint8_t> manifolds;
    {
      std::vector<uint32_t> assign(count);
      codec_.assign_manifolds(rows,count,assign.data());
      std::vector<std::vector<uint32_t>> groups(active);
      for (size_t i=0;i<count;++i) groups[assign[i]].push_back(uint32_t(i));
      // Reconstruct flat list_of[global_id] = manifold_id and compact back into EliasFanoLists.
      std::vector<uint32_t> list_of(count_+count,0);
      for (size_t m=0;m<active;++m) {
        const uint32_t prev=manifold_sizes_[m];
        if (!prev) continue;
        std::vector<uint32_t> ms(prev,uint32_t(m)), ps(prev), gids(prev);
        std::iota(ps.begin(),ps.end(),0u);
        manifold_ids_.ids(ms.data(),ps.data(),prev,gids.data());
        for (uint32_t gid:gids) list_of[gid]=uint32_t(m);
      }
      for (size_t i=0;i<count;++i) list_of[count_+i]=assign[i];
      manifolds.assign(assign.begin(),assign.end());
      std::vector<uint32_t>().swap(assign);
      // Stream each manifold's gathered rows in bounded chunks and reserve final bucket capacity up front
      // so neither gathering nor geometric vector growth multiplies peak RAM.
      std::vector<float> buf;
      for (size_t m=0;m<active;++m) {
        const auto& g=groups[m];
        if (g.empty()) continue;
        auto& bucket=manifold_buckets_[m];
        const bool empty_fast=bucket.fast_mode_ && !bucket.size();
        const size_t chunk_cap=std::min(g.size(),add_chunk_rows);
        buf.resize(product(chunk_cap,d));
        for (size_t first=0;first<g.size();first+=add_chunk_rows) {
          const size_t n=std::min(add_chunk_rows,g.size()-first);
          for (size_t i=0;i<n;++i) std::copy_n(rows+size_t(g[first+i])*d,d,buf.data()+i*d);
          const auto encoded=bucket.codec_.encode(buf.data(),n);
          bucket.add_encoded(encoded.data(),n);
          if (empty_fast && !first && g.size()>add_chunk_rows) bucket.reserve_rows(g.size());
        }
        manifold_sizes_[m]+=uint32_t(g.size());
      }
      manifold_ids_=tieredq_detail::EliasFanoLists::encode(list_of,active);
    }
    count_+=count;
    if (count>=add_chunk_rows) tieredq_detail::release_freed_heap();
    return manifolds;
  }
  if (!fast_mode_ || size() || count<=add_chunk_rows) {
    const auto encoded=codec_.encode(rows,count);
    add_encoded(encoded.data(),count);
    return {};
  }
  const size_t d=codec_.config().dimensions;
  try {
    for (size_t first=0;first<count;first+=add_chunk_rows) {
      const size_t n=std::min(add_chunk_rows,count-first);
      const auto encoded=codec_.encode(rows+first*d,n);
      add_encoded(encoded.data(),n);
      if (!first) reserve_rows(count);
    }
  } catch (...) { fast_.reset(); std::vector<uint8_t>().swap(fine_); count_=0; throw; }
  return {};
}
void TieredQIndex::reserve_rows(size_t count) {
  tieredq_detail::reserve_fast_rows(*fast_,count);
  if (fine_tiers_ && !external_fine_) fine_.reserve(product(count,fine_bytes())+tieredq_detail::fine_read_slack);
}
void TieredQIndex::split_encoded(const uint8_t* rows,size_t count,uint8_t* prefix_rows,uint8_t* fine_rows) const {
  if (!fine_tiers_->refitted) { fine_tiers_->split(codec_,rows,count,prefix_rows,fine_rows); return; }
  const auto& encoder=codec_.encoder_->get([&] { return codec_.build_encoder(); });
  const tieredq_detail::FastFine::PrefixRefit refit{codec_.levels_,codec_.sigma_,encoder.centroid_projections,
                                                    encoder.projection_stride()};
  fine_tiers_->split(codec_,rows,count,prefix_rows,fine_rows,0,&refit);
}
void TieredQIndex::own_fast_storage() {
  if (fast_ && fast_.use_count()>1) fast_=tieredq_detail::copy_fast_storage(*fast_);
}
TieredQIndex TieredQIndex::select(const std::vector<uint32_t>& documents) const {
  TieredQIndex out(codec_,mode());
  out.external_fine_=external_fine_; out.target_prefix_bits_=target_prefix_bits_;
  out.max_prefix_width_=max_prefix_width_; out.fine_tiers_=fine_tiers_;
  if (documents.empty()) return out;
  if (!fast_mode_) {
    const size_t stride=codec_.bytes_per_vector();
    std::vector<uint8_t> rows(product(documents.size(),stride));
    for (size_t i=0;i<documents.size();++i) for (size_t byte=0;byte<stride;++byte)
      rows[i*stride+byte]=payload_[size_t(documents[i])/16*16*stride+byte*16+documents[i]%16];
    out.add_encoded(rows.data(),documents.size());
  }
  if (fast_) out.fast_=tieredq_detail::select_fast_rows(*fast_,documents);
  out.count_=documents.size();
  if (!fine_tiers_ || external_fine_) return out;
  const size_t bytes=fine_bytes();
  out.fine_.resize(product(documents.size(),bytes)+tieredq_detail::fine_read_slack);
  tieredq_detail::parallel_for(documents.size(),[&](size_t i) {
    std::copy_n(fine_.data()+size_t(documents[i])*bytes,bytes,out.fine_.data()+i*bytes);
  });
  return out;
}
std::vector<uint8_t> TieredQIndex::store_encoded(const uint8_t* rows,size_t count,const uint32_t* places,size_t documents) {
  if (!count) return {};
  std::vector<uint8_t> prefix_rows,fine_rows;
  if (fine_tiers_) {
    prefix_rows.resize(product(count,fine_tiers_->prefix.bytes_per_vector()));
    fine_rows.resize(product(count,fine_bytes()));
    split_encoded(rows,count,prefix_rows.data(),fine_rows.data());
    rows=prefix_rows.data();
  }
  const TieredQ& codec=scan_codec();
  own_fast_storage();
  if (!fast_) fast_=make_fast_storage(rows,1);  // its document is unused or overwritten below
  if (fine_tiers_ && !external_fine_) {
    const size_t bytes=product(documents,fine_bytes())+tieredq_detail::fine_read_slack;
    tieredq_detail::reserve_growing(fine_,bytes,tieredq_detail::list_growth_divisor);
    fine_.resize(std::max(fine_.size(),bytes));
  }
  tieredq_detail::write_fast_rows(*fast_,codec.bytes_per_vector(),codec.code_bytes(),codec.config().num_centroids,
                                  rows,count,places,documents);
  count_=std::max(count_,documents);
  if (external_fine_) return fine_rows;
  for (size_t i=0;fine_tiers_ && i<count;++i)
    std::copy_n(fine_rows.data()+i*fine_bytes(),fine_bytes(),fine_.data()+size_t(places[i])*fine_bytes());
  return {};
}
void TieredQIndex::add_encoded(const uint8_t* encoded,size_t count,const FineSink& sink) {
  if (count>UINT32_MAX-size()) bad("index exceeds uint32 document ids");
  if (fast_mode_) {
    if (!count) return;
    std::vector<uint8_t> prefix_rows;
    if (fine_tiers_) {
      prefix_rows.resize(product(count,fine_tiers_->prefix.bytes_per_vector()));
      std::vector<uint8_t> chunk;
      uint8_t* dst=nullptr;
      if (!external_fine_) {
        const size_t first=product(count_,fine_bytes());
        fine_.resize(first+product(count,fine_bytes())+tieredq_detail::fine_read_slack);
        dst=fine_.data()+first;
      } else if (sink) {
        chunk.resize(product(count,fine_bytes()));
        dst=chunk.data();
      }
      split_encoded(encoded,count,prefix_rows.data(),dst);
      if (sink) sink(dst,count);
      encoded=prefix_rows.data();
    }
    const TieredQ& codec=scan_codec();
    if (!fast_) fast_=make_fast_storage(encoded,count);
    else {
      auto storage=fast_.use_count()==1 ? fast_ : tieredq_detail::copy_fast_storage(*fast_);
      tieredq_detail::append_fast_rows(*storage,codec.bytes_per_vector(),
          codec.code_bytes(),codec.config().num_centroids,encoded,count);
      fast_=std::move(storage);
    }
    count_+=count;
    return;
  }
  const size_t stride=codec_.bytes_per_vector(), total=size()+count;
  payload_.resize(product(total/16+(total%16!=0),product(16,stride)),0);
  for (size_t i=0;i<count;++i) {
    const size_t id=size()+i, block=(id/16)*16*stride, lane=id%16;
    for (size_t byte=0;byte<stride;++byte) payload_[block+byte*16+lane]=encoded[i*stride+byte];
  }
  count_=total;
  if (count) {
    fast_.reset();
    fine_.clear();
    fine_tiers_.reset();
  }
}
namespace {
// Model-space queries: the input itself for inner-product models, otherwise the metric's lift.
struct ModelQueries {
  std::vector<float> lifted;
  const float* data;
  ModelQueries(const TieredQ& codec,const float* queries,size_t rows) : data(queries) {
    if (codec.config().metric==TieredQMetric::inner_product) return;
    lifted.resize(product(rows,codec.model_dimensions()));
    codec.lift_queries(queries,rows,lifted.data());
    data=lifted.data();
  }
};
} // namespace
void TieredQIndex::finish_scores(const float* query,float* scores,size_t count) const {
  codec_.map_scores(query,scores,count);
}
std::vector<TieredQHit> TieredQIndex::search_allowed(const float* vector,size_t k,TieredQKernel kernel,Allowed allowed) const {
  if (!k || !size()) return {};
  if (fast_mode_ && kernel!=TieredQKernel::automatic) bad("fast-only search does not support exact kernel overrides");
  if (!manifold_buckets_.empty()) {
    const size_t found=std::min(k,size());
    std::vector<TieredQHit> merged;
    merged.reserve(manifold_buckets_.size()*found);
    for (size_t m=0;m<manifold_buckets_.size();++m) {
      if (!manifold_buckets_[m].size()) continue;
      const auto hits=manifold_buckets_[m].search_allowed(vector,found,kernel,of_manifold(allowed,m));
      const uint32_t mid=uint32_t(m);
      for (const auto& h:hits) {
        uint32_t gid=0;
        manifold_ids_.ids(&mid,&h.id,1,&gid);
        merged.push_back({h.score,gid});
      }
    }
    keep_best(merged,found);
    return merged;
  }
  const ModelQueries query(codec_,vector,1);
  auto hits=fast_mode_ ? search_fast_model(query.data,k,allowed) : search_model(query.data,k,kernel,allowed);
  for (auto& hit:hits) finish_scores(vector,&hit.score,1);
  return hits;
}
std::vector<TieredQHit> TieredQIndex::search_model(const float* vector,size_t k,TieredQKernel kernel,Allowed allowed) const {
  auto q=codec_.model_query(vector); k=std::min(k,size());
  TopK top(k);
  const uint64_t* documents=allowed.empty() ? nullptr : allowed.front().data();
  std::array<float,selection_block> scores;
  const size_t stride=codec_.bytes_per_vector();
  for (size_t begin=0;begin<size();begin+=scores.size()) {
    const size_t n=std::min(scores.size(),size()-begin);
    codec_.score_planes(payload_.data()+begin*stride,n,q,scores.data(),kernel,false);
    top.add(scores.data(),n,begin,documents);
  }
  return top.finish();
}
void TieredQIndex::configure_split(const std::vector<uint32_t>& split_bits) {
  std::vector<std::pair<uint32_t,uint8_t>> pieces;
  for (size_t i=0;i<split_bits.size();++i)
    pieces.emplace_back(codec_.tiers_[i].dimensions,uint8_t(split_bits[i]));
  configure_split_pieces(pieces);
}

void TieredQIndex::configure_split_pieces(const std::vector<std::pair<uint32_t,uint8_t>>& pieces) {
  using tieredq_detail::FastFine;
  std::vector<FastFine::SplitPiece> plan;
  size_t parent=0;
  uint32_t consumed=0;
  bool ended=false;
  for (const auto& [dims,width]:pieces) {
    if (parent>=codec_.tiers_.size() || !dims || dims>codec_.tiers_[parent].dimensions-consumed)
      bad("invalid split dimensions");
    if ((width!=0 && width!=1 && width!=2 && width!=4) || width>codec_.tiers_[parent].bits || (ended && width))
      bad("invalid split width");
    ended=!width;
    plan.push_back({uint32_t(parent),dims,width});
    consumed+=dims;
    if (consumed==codec_.tiers_[parent].dimensions) {
      ++parent;
      consumed=0;
    }
  }
  if (parent!=codec_.tiers_.size()) bad("incomplete split layout");
  if (plan.empty() || !plan.front().prefix_bits) bad("empty prefix");
  size_t fine_bytes=0;
  auto tiers=FastFine::layout_pieces(codec_.tiers_,plan,fine_bytes);
  if (!fine_bytes) bad("empty fine suffix");
  const double prefix_residual=FastFine::compute_prefix_residual(tiers,codec_.levels_,codec_.sigma_);
  auto prefix_books=FastFine::build_prefix_books(tiers,codec_.levels_);
  auto prefix=codec_.prefix_view(FastFine::prefix_tiers(tiers));
  auto fine=std::make_shared<FastFine>(
        FastFine{std::move(prefix),std::move(tiers),fine_bytes,nullptr,std::move(prefix_books),prefix_residual,external_fine_});
  fine_tiers_=fine;
  const auto geometry=make_fast_storage(nullptr,0);
  const TieredQ& view=fine->prefix;
  fine->reader=std::make_shared<const tieredq_detail::FastRowReader>(*geometry,
        view.coded_dimensions(),view.code_bytes(),view.bytes_per_vector());
}

TieredQIndex TieredQIndex::make_external_fine(TieredQ codec,uint32_t target,uint32_t cap) {
  TieredQIndex result(std::move(codec),TieredQIndexMode::fast);
  result.external_fine_=true;
  result.split_at(target,cap);
  return result;
}

void TieredQIndex::split_at(uint32_t target,uint32_t cap) {
  const auto& model=codec_;
  const auto plan=tieredq_detail::FastFine::plan_split_pieces(model.tiers_,model.levels_,model.sigma_,
      model.config(),model.has_query_decoder(),target,cap);
  if (plan.empty()) bad("prefix_bits must leave a prefix and a suffix of the code");
  target_prefix_bits_=target;
  max_prefix_width_=cap;
  std::vector<std::pair<uint32_t,uint8_t>> pieces;
  for (const auto& sp:plan) pieces.emplace_back(sp.dimensions,uint8_t(sp.prefix_bits));
  configure_split_pieces(pieces);
}

TieredQIndex TieredQIndex::make_list_storage(TieredQ codec,uint32_t target,uint32_t cap) {
  TieredQIndex result(std::move(codec),TieredQIndexMode::fast);
  if (target && result.codec_.manifolds()==1) result.split_at(target,cap);
  result.refit_prefix();
  return result;
}

void TieredQIndex::refit_prefix() {
  using namespace tieredq_detail;
  if (!fine_tiers_ || fine_tiers_->refitted) return;
  auto refitted=std::make_shared<FastFine>(*fine_tiers_);
  refitted->refitted=true;
  if (!count_) {
    fine_tiers_=std::move(refitted);
    return;
  }
  TieredQIndex next(codec_,TieredQIndexMode::fast);
  TieredQAccess::release_encoder(next.codec_);  // the refit's encoder state then goes with next
  next.fine_tiers_=std::move(refitted);
  const size_t prefix_stride=fine_tiers_->prefix.bytes_per_vector();
  std::vector<uint32_t> documents;
  std::vector<uint8_t> prefix_rows,rows;
  for (size_t first=0;first<count_;first+=add_chunk_rows) {
    const size_t n=std::min(add_chunk_rows,count_-first);
    documents.resize(n);
    std::iota(documents.begin(),documents.end(),uint32_t(first));
    prefix_rows.resize(product(n,prefix_stride)+fine_read_slack);
    rows.resize(product(n,codec_.bytes_per_vector()));
    fine_tiers_->reader->read(*fast_,documents.data(),n,prefix_rows.data());
    fine_tiers_->join(codec_,prefix_rows.data(),fine_.data()+first*fine_bytes(),n,rows.data());
    next.add_encoded(rows.data(),n);
    if (!first) next.reserve_rows(count_);
  }
  fine_tiers_=std::move(next.fine_tiers_);
  fast_=std::move(next.fast_);
  fine_=std::move(next.fine_);
}

size_t TieredQIndex::fine_bytes() const { return fine_tiers_ ? fine_tiers_->fine_row_bytes() : 0; }
uint32_t TieredQIndex::prefix_code_bits() const { return scan_codec().config().code_bits; }

void TieredQIndex::extract_fine(const uint8_t* rows,size_t count,uint8_t* out,size_t stride) const {
  if (!fine_tiers_) bad("missing fine split");
  fine_tiers_->extract_fine(codec_,rows,count,out,stride);
}

void TieredQIndex::score_fine_external(const TieredQQuery& weights,const uint32_t* docs,const uint8_t* rows,
    size_t stride,size_t count,float* scores) const {
  using namespace tieredq_detail;
  const auto& prefix=fine_tiers_->prefix;
  const size_t bytes=prefix.bytes_per_vector();
  thread_local std::vector<uint8_t> decoded;
  decoded.resize(product(count,bytes)+fine_read_slack);
  for (size_t first=0;first<count;first+=fine_decode_docs)
    fine_tiers_->reader->read(*fast_,docs+first,std::min(fine_decode_docs,count-first),decoded.data()+first*bytes);
  const auto prefix_row=[&](size_t i) { return decoded.data()+i*bytes; };
  const auto fine_row=[&](size_t i) { return rows+i*stride; };
  fine_tiers_->for_each_dot(codec_.levels_,weights.weights.data(),count,prefix_row,fine_row,[&](size_t i,float dot) {
    const auto cid=prefix_row(i)[prefix.code_bytes()];
    const uint8_t* metadata=fine_tiers_->full_metadata(prefix_row(i),fine_row(i));
    scores[i]=weights.centroid_scores[cid]+weights.correction_weights[cid]*FastFine::full_correction(metadata)+
        FastFine::full_factor(metadata)*dot;
  });
}

TieredQIndex::TieredQIndex(TieredQ codec,TieredQIndexMode mode)
    : codec_(std::move(codec)),fast_mode_(mode==TieredQIndexMode::fast) {
  if (mode!=TieredQIndexMode::fast && mode!=TieredQIndexMode::full)
    throw std::invalid_argument("TieredQ: invalid index mode");
  if (codec_.manifolds()>1) {
    const size_t active=codec_.manifolds();
    manifold_buckets_.reserve(active);
    for (size_t m=0;m<active;++m) manifold_buckets_.emplace_back(codec_.manifold(m),mode);
    manifold_sizes_.assign(active,0);
    manifold_ids_=tieredq_detail::EliasFanoLists::encode({},active);
    return;
  }
  if (!fast_mode_) return;
  const auto split_bits=tieredq_detail::FastFine::plan_split_prefix(
      codec_.tiers_,codec_.levels_,codec_.sigma_,codec_.config(),codec_.has_query_decoder());
  if (!split_bits.empty()) {
    configure_split(split_bits);
    return;
  }
}
TieredQIndex::~TieredQIndex() = default;
void TieredQIndex::build_fast_scan() {
  if (!manifold_buckets_.empty()) {
    for (auto& b:manifold_buckets_) b.build_fast_scan();
    return;
  }
  if (fast_mode_) return;
  fast_.reset();
  fine_.clear();
  fine_tiers_.reset();
#if defined(TQ_NEON) || defined(TQ_X86)
  if (!count_ || !tieredq_detail::fast_scan_available()) return;
  const size_t stride=codec_.bytes_per_vector();
  std::vector<uint8_t> rows(product(count_,stride));
  codec_.unpack(payload_.data(),count_,rows.data());
  const auto split_bits=tieredq_detail::FastFine::plan_split_prefix(
      codec_.tiers_,codec_.levels_,codec_.sigma_,codec_.config(),codec_.has_query_decoder());
  if (!split_bits.empty()) {
    configure_split(split_bits);
    std::vector<uint8_t> prefix_rows(product(count_,fine_tiers_->prefix.bytes_per_vector()));
    fine_.resize(product(count_,fine_tiers_->fine_bytes)+tieredq_detail::fine_read_slack);
    fine_tiers_->split(codec_,rows.data(),count_,prefix_rows.data(),fine_.data());
    fast_=make_fast_storage(prefix_rows.data(),count_);
  } else {
    fast_=make_fast_storage(rows.data(),count_);
  }
#endif
}
namespace {
// The nibble-table range checkpoint on any backend with a pruned lookup scan; hits equal the unpruned scan.
template<class Finish>
void lookup_range_search(const tieredq_detail::FastScanCache& cache,const TieredQ& codec,
    const float* query,size_t k,const TieredQQuery* weights,Finish finish,const uint64_t* allowed) {
  tieredq_detail::with_fast_scan(cache,codec,query,1,[&](const auto& prepared,size_t,auto) {
    const auto bounds=tieredq_detail::prepare_lookup_range_bounds(cache,codec.tiers(),prepared[0].lookup);
    // Document tiles may run in parallel, each with its own top k, so every call carries its own threshold.
    auto scan=[&](const auto* queries,size_t,size_t first,size_t documents,float* scores,size_t,TopK* top) {
      tieredq_detail::scan_range_lookup(cache,queries->lookup,first,documents,scores,{bounds,top->threshold()});
    };
    tieredq_detail::search_fast_tiles(prepared,cache.count,k,1,scan,finish,allowed);
  },weights);
}
template<class Finish>
void fast_search(const tieredq_detail::FastScanCache& cache,const TieredQ& codec,
    const float* queries,size_t rows,size_t k,Finish finish,
    std::span<const std::vector<uint64_t>> allowed,const std::vector<TieredQQuery>* weights=nullptr) {
  const uint64_t* documents=allowed.empty() ? nullptr : allowed.front().data();
  if (rows==1 && tieredq_detail::lookup_range_scan_supported(cache,codec.tiers())) {
    lookup_range_search(cache,codec,queries,k,weights ? weights->data() : nullptr,finish,documents);
    return;
  }
  tieredq_detail::with_fast_scan(cache,codec,queries,rows,[&](const auto& prepared,size_t query_tile,auto scan) {
    tieredq_detail::search_fast_tiles(prepared,cache.count,k,query_tile,scan,finish,documents);
  },weights ? weights->data() : nullptr);
}
} // namespace
std::vector<TieredQHit> TieredQIndex::search_fast_allowed(const float* vector,size_t k,Allowed allowed) const {
  if (!k || !size()) return {};
  if (!manifold_buckets_.empty()) {
    const size_t found=std::min(k,size()),active=manifold_buckets_.size();
    bool shared_fine=true;
    size_t depth=found;
    for (size_t m=0;m<active;++m) {
      if (!manifold_buckets_[m].size()) continue;
      if (!manifold_buckets_[m].fine_tiers_ || !manifold_buckets_[m].fast_) { shared_fine=false; break; }
      depth=std::max(depth,manifold_buckets_[m].fine_tiers_->candidate_depth(found,size()));
    }
    if (shared_fine) {
      struct ManifoldCand { float score; uint32_t manifold, local_id; };
      std::vector<std::vector<TieredQQuery>> weights(active);
      std::vector<ManifoldCand> pool;
      pool.reserve(active*depth);
      for (size_t m=0;m<active;++m) {
        if (!manifold_buckets_[m].size()) continue;
        auto cands=manifold_buckets_[m].scan_fine_candidates(vector,depth,weights[m],of_manifold(allowed,m));
        for (const auto& h:cands) pool.push_back({h.score,uint32_t(m),h.id});
      }
      const size_t keep=std::min(depth,pool.size());
      std::partial_sort(pool.begin(),pool.begin()+keep,pool.end(),[](const ManifoldCand& a,const ManifoldCand& b) {
        return a.score!=b.score ? a.score>b.score : (a.manifold!=b.manifold ? a.manifold<b.manifold : a.local_id<b.local_id);
      });
      pool.resize(keep);
      std::vector<std::vector<TieredQHit>> survivors(active);
      for (const auto& c:pool) survivors[c.manifold].push_back({c.score,c.local_id});
      std::vector<ManifoldCand> rescored;
      rescored.reserve(keep);
      for (size_t m=0;m<active;++m) {
        if (survivors[m].empty()) continue;
        manifold_buckets_[m].rescore_fine_hits(vector,weights[m][0],survivors[m]);
        for (const auto& h:survivors[m]) rescored.push_back({h.score,uint32_t(m),h.id});
      }
      const size_t out_n=std::min(found,rescored.size());
      std::partial_sort(rescored.begin(),rescored.begin()+out_n,rescored.end(),
          [](const ManifoldCand& a,const ManifoldCand& b) {
            return a.score!=b.score ? a.score>b.score : (a.manifold!=b.manifold ? a.manifold<b.manifold : a.local_id<b.local_id);
          });
      std::vector<TieredQHit> merged;
      merged.reserve(out_n);
      for (size_t i=0;i<out_n;++i) {
        uint32_t gid=0;
        manifold_ids_.ids(&rescored[i].manifold,&rescored[i].local_id,1,&gid);
        merged.push_back({rescored[i].score,gid});
      }
      keep_best(merged,found);
      return merged;
    }
    std::vector<TieredQHit> merged;
    merged.reserve(active*found);
    for (size_t m=0;m<active;++m) {
      if (!manifold_buckets_[m].size()) continue;
      const auto hits=manifold_buckets_[m].search_fast_allowed(vector,found,of_manifold(allowed,m));
      const uint32_t mid=uint32_t(m);
      for (const auto& h:hits) {
        uint32_t gid=0;
        manifold_ids_.ids(&mid,&h.id,1,&gid);
        merged.push_back({h.score,gid});
      }
    }
    keep_best(merged,found);
    return merged;
  }
  const ModelQueries query(codec_,vector,1);
  auto hits=search_fast_model(query.data,k,allowed);
  for (auto& hit:hits) finish_scores(vector,&hit.score,1);
  return hits;
}
std::vector<TieredQHit> TieredQIndex::scan_fine_candidates(const float* query,size_t depth,
    std::vector<TieredQQuery>& weights,Allowed allowed) const {
  const ModelQueries model(codec_,query,1);
  weights=fine_query_weights(model.data,1);
  std::vector<TieredQHit> hits;
  fast_search(*fast_,scan_codec(),model.data,1,std::min(depth,size()),
      [&](size_t,std::vector<TieredQHit> found) { hits=std::move(found); },allowed,&weights);
  if (query) for (auto& h:hits) finish_scores(query,&h.score,1);
  return hits;
}
void TieredQIndex::rescore_fine_hits(const float* query,const TieredQQuery& weights,
    std::vector<TieredQHit>& hits) const {
  if (hits.empty()) return;
  const size_t stride=fine_tiers_->prefix.bytes_per_vector();
  std::vector<uint8_t> rows(product(hits.size(),stride)+tieredq_detail::fine_read_slack);
  const size_t pieces=tieredq_detail::in_parallel() ? 1 : std::max<size_t>(1,std::min(hits.size(),tieredq_detail::max_threads()));
  tieredq_detail::parallel_for_chunks(ptrdiff_t(pieces), [&](size_t chunk_begin, size_t chunk_end, size_t) {
    for (ptrdiff_t piece = ptrdiff_t(chunk_begin); piece < ptrdiff_t(chunk_end); ++piece) {
      const size_t begin=hits.size()*size_t(piece)/pieces,end=hits.size()*(size_t(piece)+1)/pieces;
      thread_local std::vector<uint32_t> docs; thread_local std::vector<const uint8_t*> row_of;
      docs.resize(end-begin); row_of.resize(end-begin);
      for (size_t i=begin;i<end;++i) { docs[i-begin]=hits[i].id; row_of[i-begin]=rows.data()+i*stride; }
      fine_tiers_->reader->read(*fast_,docs.data(),docs.size(),rows.data()+begin*stride);
      score_fine(weights,hits.data()+begin,end-begin,row_of.data());
    }
  }, pieces>1 ? 0 : 1);
  if (query) for (auto& h:hits) finish_scores(query,&h.score,1);
}
void TieredQIndex::scan_batch_fine_candidates(const float* queries,size_t rows,size_t depth,
    std::vector<TieredQQuery>& weights,std::vector<std::vector<TieredQHit>>& candidates,
    Allowed allowed) const {
  const ModelQueries model(codec_,queries,rows);
  if (rows>=8 && codec_.model_dimensions()>=256 && !codec_.has_query_decoder())
    weights=codec_.query_weights_gemm(queries,rows);
  else weights=fine_query_weights(model.data,rows);
  candidates.assign(rows,{});
  fast_search(*fast_,scan_codec(),model.data,rows,std::min(depth,size()),
      [&](size_t row,std::vector<TieredQHit> found) { candidates[row]=std::move(found); },allowed,&weights);
  const size_t d=codec_.config().dimensions;
  tieredq_detail::parallel_for(rows, [&](size_t r) {
    for (auto& h:candidates[r]) finish_scores(queries+r*d,&h.score,1);
  }, rows>1 ? 0 : 1);
}
std::vector<TieredQHit> TieredQIndex::search_fast_model(const float* vector,size_t k,Allowed allowed) const {
  if (!fast_) return fast_mode_ ? std::vector<TieredQHit>{} : search_model(vector,k,TieredQKernel::automatic,allowed);
  std::vector<TieredQHit> result;
  const size_t found=std::min(k,size());
  const size_t depth=fine_tiers_ && !external_fine_ ? fine_tiers_->candidate_depth(found,size()) : found;
  if (!fine_tiers_ || external_fine_) {
    fast_search(*fast_,codec_,vector,1,depth,[&](size_t,std::vector<TieredQHit> hits) { result=std::move(hits); },allowed);
    return result;
  }
  // The prefix view shares the model's projection, so the scan's query weights also rescore.
  const auto weights=fine_query_weights(vector,1);
  fast_search(*fast_,scan_codec(),vector,1,depth,
      [&](size_t,std::vector<TieredQHit> hits) { result=std::move(hits); },allowed,&weights);
  const size_t stride=fine_tiers_->prefix.bytes_per_vector();
  std::vector<uint8_t> rows(product(result.size(),stride)+tieredq_detail::fine_read_slack);
  // One query's candidates rarely share lookup blocks, so each costs a cache line per pair byte; slices on all
  // workers keep those misses in flight together and score where they were read.
  const size_t pieces=tieredq_detail::in_parallel() ? 1 : std::max<size_t>(1,std::min(result.size(),tieredq_detail::max_threads()));
  tieredq_detail::parallel_for_chunks(ptrdiff_t(pieces), [&](size_t chunk_begin, size_t chunk_end, size_t) {
    for (ptrdiff_t piece = ptrdiff_t(chunk_begin); piece < ptrdiff_t(chunk_end); ++piece) {
      const size_t begin=result.size()*size_t(piece)/pieces,end=result.size()*(size_t(piece)+1)/pieces;
      thread_local std::vector<uint32_t> docs; thread_local std::vector<const uint8_t*> row_of;
      docs.resize(end-begin); row_of.resize(end-begin);
      for (size_t i=begin;i<end;++i) { docs[i-begin]=result[i].id; row_of[i-begin]=rows.data()+i*stride; }
      fine_tiers_->reader->read(*fast_,docs.data(),docs.size(),rows.data()+begin*stride);
      score_fine(weights[0],result.data()+begin,end-begin,row_of.data());
    }
  }, pieces>1 ? 0 : 1);
  keep_best(result,found);
  return result;
}
void TieredQIndex::score_fine(const TieredQQuery& weights,TieredQHit* hits,size_t count,const uint8_t* const* rows) const {
  const TieredQ& prefix=fine_tiers_->prefix;
  const size_t stride=fine_bytes();
  const auto prefix_row=[&](size_t i) { return rows[i]; };
  const auto fine_row=[&](size_t i) { return fine_.data()+size_t(hits[i].id)*stride; };
  fine_tiers_->for_each_dot(codec_.levels_,weights.weights.data(),count,prefix_row,fine_row,[&](size_t i,float dot) {
    const uint8_t cid=rows[i][prefix.code_bytes()];
    const uint8_t* metadata=fine_tiers_->full_metadata(rows[i],fine_row(i));
    hits[i].score=weights.centroid_scores[cid]+weights.correction_weights[cid]*tieredq_detail::FastFine::full_correction(metadata)+
        tieredq_detail::FastFine::full_factor(metadata)*dot;
  });
}
std::vector<TieredQQuery> TieredQIndex::fine_query_weights(const float* queries,size_t rows) const {
  if (codec_.has_query_decoder() || scan_codec().coded_dimensions()!=codec_.coded_dimensions())
    return codec_.model_query_weights(queries,rows);
  // Lookup scans project with their own map (faster than model_query_weights for one row); its outputs
  // are the rank weights, then centroid scores and correction weights, which rescoring needs as well. Tiles of
  // queries project in parallel, as the scan's own preparation does.
  const auto& projection=fast_->lookup->projection;
  const auto basis=tieredq_detail::FastQueryBasis::from(scan_codec());
  const size_t m=projection.weights,centroids=projection.centroids;
  return tieredq_detail::prepare_search_tiles<TieredQQuery>(queries,rows,projection.dimensions,
      tieredq_detail::query_tile_height(rows,tieredq_detail::basis_query_tile),[&](const float* first,size_t count,TieredQQuery* out) {
        const auto outputs=tieredq_detail::project_fast_queries(projection,first,count,basis);
        for (size_t row=0;row<count;++row) {
          const auto& output=outputs[row];
          out[row].weights.assign(output.begin(),output.begin()+m);
          out[row].centroid_scores.assign(output.begin()+m,output.begin()+m+centroids);
          out[row].correction_weights.assign(output.begin()+m+centroids,output.begin()+m+2*centroids);
        }
      });
}
void TieredQIndex::keep_best(std::vector<TieredQHit>& hits,size_t k) {
  const size_t kept=std::min(k,hits.size());
  std::partial_sort(hits.begin(),hits.begin()+kept,hits.end(),[](const TieredQHit& a,const TieredQHit& b) {
    return a.score!=b.score ? a.score>b.score : a.id<b.id;
  });
  hits.resize(kept);
}
// The scan hands over candidates one query at a time. Rescoring then decodes each chunk's distinct candidates once,
// in document order: neighbours in a lookup block share the cache lines one document's pair bytes span, which random
// reads waste (#26). Queries then score their candidates in parallel.
void TieredQIndex::rescore_candidates(const TieredQQuery* weights,
    std::vector<std::vector<TieredQHit>>& candidates,size_t k) const {
  const size_t rows=candidates.size();
  const auto& reader=fine_tiers_->reader;
  const size_t stride=fine_tiers_->prefix.bytes_per_vector();
  std::vector<uint32_t> docs; std::vector<uint8_t> decoded;
  for (size_t first=0;first<rows;first+=tieredq_detail::fine_rescore_query_chunk) {
    const size_t last=std::min(rows,first+tieredq_detail::fine_rescore_query_chunk);
    docs.clear();
    for (size_t row=first;row<last;++row) for (const auto& hit:candidates[row]) docs.push_back(hit.id);
    std::sort(docs.begin(),docs.end()); docs.erase(std::unique(docs.begin(),docs.end()),docs.end());
    decoded.resize(product(docs.size(),stride)+tieredq_detail::fine_read_slack);
    const size_t pieces=(docs.size()+tieredq_detail::fine_decode_docs-1)/tieredq_detail::fine_decode_docs;
    tieredq_detail::parallel_for_dynamic(ptrdiff_t(pieces), 1, [&](ptrdiff_t piece) {
      const size_t begin=size_t(piece)*tieredq_detail::fine_decode_docs;
      const size_t n=std::min(tieredq_detail::fine_decode_docs,docs.size()-begin);
      reader->read(*fast_,docs.data()+begin,n,decoded.data()+begin*stride);
    });
    tieredq_detail::parallel_for_dynamic(last - first, 1, [&](size_t offset) {
      const size_t row = first + offset;
      auto& hits=candidates[size_t(row)];
      thread_local std::vector<const uint8_t*> row_of;
      row_of.resize(hits.size());
      for (size_t i=0;i<hits.size();++i)
        row_of[i]=decoded.data()+size_t(std::lower_bound(docs.begin(),docs.end(),hits[i].id)-docs.begin())*stride;
      score_fine(weights[size_t(row)],hits.data(),hits.size(),row_of.data());
      keep_best(hits,k);
    });
  }
}
void TieredQIndex::search_batch_fast_allowed(const float* queries,size_t rows,size_t k,
    float* scores,uint32_t* ids,Allowed allowed) const {
  if (!rows || !k || !size()) return;
  if (!queries || !scores || !ids) bad("null search buffer");
  if (!allowed.empty()) pad_results(scores,ids,product(rows,std::min(k,size())));
  if (!manifold_buckets_.empty()) {
    const size_t found=std::min(k,size()), active=manifold_buckets_.size();
    bool shared_fine=true;
    size_t depth=found;
    for (size_t m=0;m<active;++m) {
      if (!manifold_buckets_[m].size()) continue;
      if (!manifold_buckets_[m].fine_tiers_ || !manifold_buckets_[m].fast_) { shared_fine=false; break; }
      depth=std::max(depth,manifold_buckets_[m].fine_tiers_->candidate_depth(found,size()));
    }
    if (shared_fine) {
      std::vector<std::vector<TieredQQuery>> weights(active);
      std::vector<std::vector<std::vector<TieredQHit>>> b_cands(active);
      for (size_t m=0;m<active;++m) {
        if (!manifold_buckets_[m].size()) continue;
        manifold_buckets_[m].scan_batch_fine_candidates(queries,rows,depth,weights[m],b_cands[m],of_manifold(allowed,m));
      }
      // Shared global candidate pool across manifolds before Pass-2 rescoring cuts rescore work by Mx (#86).
      std::vector<std::vector<std::vector<TieredQHit>>> survivors(active,std::vector<std::vector<TieredQHit>>(rows));
      struct ManifoldCand { float score; uint32_t manifold, local_id; };
      tieredq_detail::parallel_for_chunks(rows, [&](size_t chunk_begin, size_t chunk_end, size_t) {
        for (size_t r = chunk_begin; r < chunk_end; ++r) {
          std::vector<ManifoldCand> pool;
          pool.reserve(active*depth);
          for (size_t m=0;m<active;++m) {
            if (b_cands[m].empty()) continue;
            for (const auto& h:b_cands[m][r]) pool.push_back({h.score,uint32_t(m),h.id});
          }
          const size_t keep=std::min(depth,pool.size());
          std::partial_sort(pool.begin(),pool.begin()+keep,pool.end(),[](const ManifoldCand& a,const ManifoldCand& b) {
            return a.score!=b.score ? a.score>b.score : (a.manifold!=b.manifold ? a.manifold<b.manifold : a.local_id<b.local_id);
          });
          for (size_t i=0;i<keep;++i) survivors[pool[i].manifold][r].push_back({pool[i].score,pool[i].local_id});
        }
      }, rows>1 ? 0 : 1);
      b_cands.clear();
      const size_t d=codec_.config().dimensions;
      for (size_t m=0;m<active;++m) {
        if (!manifold_buckets_[m].size()) continue;
        manifold_buckets_[m].rescore_candidates(weights[m].data(),survivors[m],depth);
        tieredq_detail::parallel_for(rows, [&](size_t r) {
          for (auto& h:survivors[m][r]) manifold_buckets_[m].finish_scores(queries+r*d,&h.score,1);
        }, rows>1 ? 0 : 1);
      }
      tieredq_detail::parallel_for_chunks(rows, [&](size_t chunk_begin, size_t chunk_end, size_t) {
        for (size_t r = chunk_begin; r < chunk_end; ++r) {
          std::vector<ManifoldCand> merged;
          merged.reserve(depth);
          for (size_t m=0;m<active;++m)
            for (const auto& h:survivors[m][r]) merged.push_back({h.score,uint32_t(m),h.id});
          const size_t out_n=std::min(found,merged.size());
          std::partial_sort(merged.begin(),merged.begin()+out_n,merged.end(),
              [](const ManifoldCand& a,const ManifoldCand& b) {
                return a.score!=b.score ? a.score>b.score : (a.manifold!=b.manifold ? a.manifold<b.manifold : a.local_id<b.local_id);
              });
          std::vector<TieredQHit> top;
          top.reserve(out_n);
          for (size_t i=0;i<out_n;++i) {
            uint32_t gid=0;
            manifold_ids_.ids(&merged[i].manifold,&merged[i].local_id,1,&gid);
            top.push_back({merged[i].score,gid});
          }
          keep_best(top,found);
          for (size_t i=0;i<top.size();++i) { scores[r*found+i]=top[i].score; ids[r*found+i]=top[i].id; }
        }
      }, rows>1 ? 0 : 1);
      return;
    }
    std::vector<std::vector<float>> b_scores(active);
    std::vector<std::vector<uint32_t>> b_ids(active);
    std::vector<size_t> b_k(active,0);
    for (size_t m=0;m<active;++m) {
      if (!manifold_buckets_[m].size()) continue;
      b_k[m]=std::min(found,manifold_buckets_[m].size());
      b_scores[m].resize(product(rows,b_k[m]));
      b_ids[m].resize(product(rows,b_k[m]));
      manifold_buckets_[m].search_batch_fast_allowed(queries,rows,b_k[m],b_scores[m].data(),b_ids[m].data(),of_manifold(allowed,m));
    }
    tieredq_detail::parallel_for_chunks(rows, [&](size_t chunk_begin, size_t chunk_end, size_t) {
      for (size_t r = chunk_begin; r < chunk_end; ++r) {
        std::vector<TieredQHit> merged;
        merged.reserve(active*found);
        for (size_t m=0;m<active;++m) {
          if (!b_k[m]) continue;
          const uint32_t mid=uint32_t(m);
          for (size_t i=0;i<b_k[m];++i) {
            if (b_ids[m][r*b_k[m]+i]==padding_id) break;
            uint32_t gid=0;
            manifold_ids_.ids(&mid,&b_ids[m][r*b_k[m]+i],1,&gid);
            merged.push_back({b_scores[m][r*b_k[m]+i],gid});
          }
        }
        keep_best(merged,found);
        for (size_t i=0;i<merged.size();++i) { scores[r*found+i]=merged[i].score; ids[r*found+i]=merged[i].id; }
      }
    }, rows>1 ? 0 : 1);
    return;
  }
  const ModelQueries model(codec_,queries,rows);
  if (fine_tiers_ && !external_fine_ && fast_ && rows>=8 && codec_.model_dimensions()>=256 && !codec_.has_query_decoder()) {
    const size_t found=std::min(k,size());
    const size_t depth=fine_tiers_->candidate_depth(found,size());
    std::vector<std::vector<TieredQHit>> candidates(rows);
    const auto weights=codec_.query_weights_gemm(queries,rows);
    fast_search(*fast_,scan_codec(),model.data,rows,depth,
        [&](size_t row,std::vector<TieredQHit> hits) { candidates[row]=std::move(hits); },allowed,&weights);
    rescore_candidates(weights.data(),candidates,found);
    const size_t d=codec_.config().dimensions;
    for (size_t row=0;row<rows;++row) {
      for (size_t hit=0;hit<candidates[row].size();++hit) {
        scores[row*found+hit]=candidates[row][hit].score;
        ids[row*found+hit]=candidates[row][hit].id;
      }
      finish_scores(queries+row*d,scores+row*found,candidates[row].size());
    }
    return;
  }
  search_batch_fast_model(model.data,rows,k,scores,ids,allowed);
  const size_t found=std::min(k,size()),d=codec_.config().dimensions;
  for (size_t row=0;row<rows;++row) finish_scores(queries+row*d,scores+row*found,found);
}
void TieredQIndex::search_batch_fast_model(const float* queries,size_t rows,size_t k,
    float* scores,uint32_t* ids,Allowed allowed) const {
  if (!fast_) { search_batch_model(queries,rows,k,scores,ids,allowed); return; }
  const size_t found=std::min(k,size());
  const size_t depth=fine_tiers_ && !external_fine_ ? fine_tiers_->candidate_depth(found,size()) : found;
  auto write=[&](size_t row,const std::vector<TieredQHit>& hits) {
    for (size_t hit=0;hit<hits.size();++hit) {
      scores[row*found+hit]=hits[hit].score;
      ids[row*found+hit]=hits[hit].id;
    }
  };
  if (fine_tiers_ && !external_fine_) {
    // One projection serves both the scan and rescoring, as in single searches, which keeps both searches' results
    // identical; projecting again for rescoring cost up to 3/4 of the fine-tier overhead at 4 bits/dim (#31).
    std::vector<std::vector<TieredQHit>> candidates(rows);
    const auto weights=fine_query_weights(queries,rows);
    fast_search(*fast_,scan_codec(),queries,rows,depth,
        [&](size_t row,std::vector<TieredQHit> hits) { candidates[row]=std::move(hits); },allowed,&weights);
    rescore_candidates(weights.data(),candidates,found);
    for (size_t row=0;row<rows;++row) write(row,candidates[row]);
    return;
  }
  fast_search(*fast_,scan_codec(),queries,rows,depth,[&](size_t row,std::vector<TieredQHit> hits) {
    for (size_t hit=0;hit<hits.size();++hit) {
      scores[row*found+hit]=hits[hit].score;
      ids[row*found+hit]=hits[hit].id;
    }
  },allowed);
}
void TieredQIndex::search_batch_allowed(const float* queries,size_t rows,size_t k,
    float* scores,uint32_t* ids,Allowed allowed) const {
  if (!rows || !k || !size()) return;
  if (!queries || !scores || !ids) bad("null search buffer");
  if (!allowed.empty()) pad_results(scores,ids,product(rows,std::min(k,size())));
  if (!manifold_buckets_.empty()) {
    if (fast_mode_) { search_batch_fast_allowed(queries,rows,k,scores,ids,allowed); return; }
    const size_t found=std::min(k,size()), active=manifold_buckets_.size();
    std::vector<std::vector<float>> b_scores(active);
    std::vector<std::vector<uint32_t>> b_ids(active);
    std::vector<size_t> b_k(active,0);
    for (size_t m=0;m<active;++m) {
      if (!manifold_buckets_[m].size()) continue;
      b_k[m]=std::min(found,manifold_buckets_[m].size());
      b_scores[m].resize(product(rows,b_k[m]));
      b_ids[m].resize(product(rows,b_k[m]));
      manifold_buckets_[m].search_batch_allowed(queries,rows,b_k[m],b_scores[m].data(),b_ids[m].data(),of_manifold(allowed,m));
    }
    tieredq_detail::parallel_for_chunks(rows, [&](size_t chunk_begin, size_t chunk_end, size_t) {
      for (size_t r = chunk_begin; r < chunk_end; ++r) {
        std::vector<TieredQHit> merged;
        merged.reserve(active*found);
        for (size_t m=0;m<active;++m) {
          if (!b_k[m]) continue;
          const uint32_t mid=uint32_t(m);
          for (size_t i=0;i<b_k[m];++i) {
            if (b_ids[m][r*b_k[m]+i]==padding_id) break;
            uint32_t gid=0;
            manifold_ids_.ids(&mid,&b_ids[m][r*b_k[m]+i],1,&gid);
            merged.push_back({b_scores[m][r*b_k[m]+i],gid});
          }
        }
        keep_best(merged,found);
        for (size_t i=0;i<merged.size();++i) { scores[r*found+i]=merged[i].score; ids[r*found+i]=merged[i].id; }
      }
    }, rows>1 ? 0 : 1);
    return;
  }
  const ModelQueries model(codec_,queries,rows);
  if (fast_mode_) search_batch_fast_model(model.data,rows,k,scores,ids,allowed);
  else search_batch_model(model.data,rows,k,scores,ids,allowed);
  const size_t found=std::min(k,size()),d=codec_.config().dimensions;
  for (size_t row=0;row<rows;++row) finish_scores(queries+row*d,scores+row*found,found);
}
void TieredQIndex::search_batch_model(const float* queries,size_t rows,size_t k,
    float* scores,uint32_t* ids,Allowed allowed) const {
  const size_t dimensions=codec_.model_dimensions(),stride=codec_.bytes_per_vector();
  const size_t found=std::min(k,size());
  const size_t available=std::max<size_t>(1,tieredq_detail::max_threads());
  const size_t chunk=std::min<size_t>(4,rows),query_chunks=(rows+chunk-1)/chunk;
  size_t segments=1;
  if (rows>1 && query_chunks<2*available)
    segments=std::min<size_t>(16,(2*available+query_chunks-1)/query_chunks);
  const size_t total_blocks=(size()+selection_block-1)/selection_block;
  size_t segment_blocks=(total_blocks+segments-1)/segments;
  segments=(total_blocks+segment_blocks-1)/segment_blocks;
  const size_t tasks=query_chunks*segments,workers=std::min(tasks,available);
  auto prepared=prepare_search_queries(queries,rows,dimensions,
      [&](const float* vector) { return codec_.model_query(vector); });
  std::vector<float> partial_scores(tasks*chunk*found);
  std::vector<uint32_t> partial_ids(tasks*chunk*found),partial_counts(tasks*chunk);
  const uint64_t* documents=allowed.empty() ? nullptr : allowed.front().data();
  std::exception_ptr failure; std::mutex failure_mutex;
  tieredq_detail::parallel_for_dynamic(tasks, 1, [&](size_t task) {
    try {
      const size_t first=(task/segments)*chunk,count=std::min(chunk,rows-first);
      const size_t begin=std::min((task%segments)*segment_blocks*selection_block,size());
      const size_t end=std::min(begin+segment_blocks*selection_block,size());
      std::vector<TopK> heaps; heaps.reserve(count);
      for (size_t i=0;i<count;++i) heaps.emplace_back(found);
      std::vector<float> block_scores(count*selection_block);
      for (size_t doc=begin;doc<end;doc+=selection_block) {
        const size_t n=std::min(selection_block,end-doc);
        codec_.score_planes_batch(payload_.data()+doc*stride,n,prepared.data()+first,count,
                                  block_scores.data(),n,TieredQKernel::automatic,false);
        for (size_t i=0;i<count;++i) heaps[i].add(block_scores.data()+i*n,n,doc,documents);
      }
      for (size_t i=0;i<count;++i) {
        const auto hits=heaps[i].finish();
        const size_t offset=(task*chunk+i)*found;
        for (size_t hit=0;hit<hits.size();++hit) {
          partial_scores[offset+hit]=hits[hit].score;
          partial_ids[offset+hit]=hits[hit].id;
        }
        partial_counts[task*chunk+i]=uint32_t(hits.size());
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(failure_mutex);
      if (!failure) failure=std::current_exception();
    }
  }, tasks>1 ? workers : 1);
  if (failure) std::rethrow_exception(failure);
  tieredq_detail::parallel_for_chunks(rows, [&](size_t chunk_begin, size_t chunk_end, size_t) {
    for (size_t row = chunk_begin; row < chunk_end; ++row) {
      const size_t chunk_index=row/chunk,local=row%chunk;
      std::vector<TieredQHit> hits; hits.reserve(segments*found);
      for (size_t segment=0;segment<segments;++segment) {
        const size_t task=chunk_index*segments+segment,offset=(task*chunk+local)*found;
        for (size_t hit=0;hit<partial_counts[task*chunk+local];++hit)
          hits.push_back({partial_scores[offset+hit],partial_ids[offset+hit]});
      }
      std::sort(hits.begin(),hits.end(),better_hit);
      for (size_t hit=0;hit<std::min(found,hits.size());++hit) {
        scores[row*found+hit]=hits[hit].score;
        ids[row*found+hit]=hits[hit].id;
      }
    }
  }, rows>1 ? std::min(rows,available) : 1);
}
} // namespace tq
