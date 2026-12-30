// IVF list grouping at build, distance-ranked probing, and persistence. Lists come from the codec's centroids or
// from a separately trained coarse quantizer (any list count). Every list is a contiguous, aligned range of one fast
// representation, so list scans reuse the flat kernels.
#include "tieredq_parallel.h"
#include "tieredq/tieredq.h"
#include "tieredq/tieredq_rows.h"
#include "tieredq_fast_scan.h"
#include "tieredq_index_read.h"
#include "tieredq_ivf_probe.h"
#include "tieredq_ivf_assign.h"
#include "tieredq_train_emeans.h"
#include "tieredq_ivf_coarse.h"
#include "tieredq_ivf_router.h"
#include "tieredq_heap.h"
#include "tieredq_fast_fine.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <chrono>
#include <optional>
#include <numeric>
namespace tq {
namespace {
using tieredq_detail::bad;
using tieredq_detail::product;
using tieredq_detail::TopK;
using tieredq_detail::selection_block;
using tieredq_detail::fast_list_alignment;
using tieredq_detail::CoarseQuantizer;
using tieredq_detail::CoarseRouter;
using tieredq_detail::lists_to_probe;
// An external tier's payload is the external version and the tier layout before the version 6 or 7 payload.
constexpr uint32_t packed_payload_version=6,multi_manifold_payload_version=7,external_tier_payload_version=8;
// This version and the LiveRows come before any of those; the untrained one lacks their training fit and is only read.
constexpr uint32_t live_rows_payload_version=10,untrained_live_rows_payload_version=9;
constexpr uint32_t oldest_nested_version=2,newest_nested_version=4;
constexpr uint32_t narrowest_fine_tier_bits=8,widest_scan_bits=8;

// TieredQNestedIVFIndex payloads (removed in #54) open with their version and tier layout.
void reject_nested_payload(uint32_t version,uint32_t layout) {
  if (version<oldest_nested_version || version>newest_nested_version || layout>uint32_t(TieredQTierRows::suffix)) return;
  bad("nested index version "+std::to_string(version)+" is no longer supported; rebuild the index and its tier");
}
constexpr uint32_t padding_id=UINT32_MAX;
// Scored documents per scan call at most; calls start on aligned list heads or chunk multiples, and chunk multiples are
// whole lookup blocks.
constexpr size_t ivf_scan_chunk=1024;
static_assert(ivf_scan_chunk%fast_list_alignment==0 && ivf_scan_chunk%selection_block==0);
// Coarse training sample: at least the codec's sample size (and the training's rows per list).
constexpr size_t coarse_minimum_sample=32768;
constexpr uint64_t coarse_sample_salt=0x9e3779b97f4a7c15ULL;
// TieredQCoarseTraining::automatic (e-means) and ::lloyd recipes: exact below fast_lists lists, restricted from there.
constexpr TieredQCoarseTraining exact_emeans_training{20,0,16,256,2.5};
constexpr uint32_t fast_bound_dimensions=224;
constexpr TieredQCoarseTraining fast_emeans_training{4,256,16,256,2.0,4};
constexpr TieredQCoarseTraining fast_lloyd_training{4,256,16,40};
// automatic_lists(): the codec's centroids serve as lists up to this many; rows per list fall from small_rows_per_list
// at small_scale_rows to large_rows_per_list at large_scale_rows, log-linearly in the row count.
constexpr size_t codec_list_limit=256;
// automatic_scan_bits(): codes of up to nibble_bits_per_dimension scan at most nibble_scan_bits per coordinate.
constexpr uint32_t nibble_bits_per_dimension=2,nibble_scan_bits=4;
constexpr double small_scale_rows=1e6,large_scale_rows=8840823,small_rows_per_list=560,large_rows_per_list=135;
// Rows lifted into model space at a time while assigning coarse lists.
constexpr size_t coarse_assign_chunk=65536;
// Documents encoded (coarse lists) or copied into the fast storage at a time during build.
constexpr size_t ivf_build_chunk=8192;

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}

size_t aligned(size_t documents) { return (documents+fast_list_alignment-1)/fast_list_alignment*fast_list_alignment; }
size_t aligned_down(size_t document) { return document/fast_list_alignment*fast_list_alignment; }
} // namespace

TieredQIVFIndex::TieredQIVFIndex(TieredQ codec,uint32_t lists,uint64_t seed,uint32_t prefix_bits)
    : target_prefix_bits_(prefix_bits),documents_(TieredQIndex::make_list_storage(std::move(codec),prefix_bits)),
      coarse_lists_(lists),seed_(seed),
      input_space_coarse_(lists && documents_.codec().config().metric==TieredQMetric::l2) {
  if (lists>=TieredQRouterConfig::automatic_lists) router_config_=std::make_shared<const TieredQRouterConfig>();
  size_t init_lists=lists;
  if (!init_lists) {
    if (documents_.codec().manifolds()>1) {
      for (size_t m=0;m<documents_.codec().manifolds();++m) init_lists+=documents_.codec().manifold(m).config().num_centroids;
    } else {
      init_lists=documents_.codec().config().num_centroids;
    }
  }
  list_begin_.assign(init_lists,0);
  list_rows_.assign(init_lists,0);
  ids_=tieredq_detail::EliasFanoLists::encode({},list_rows_.size());
}

size_t TieredQIVFIndex::aligned_documents(size_t documents) { return aligned(documents); }

// Model-space rows [first, first + count): the input itself for inner-product models, otherwise the metric's lift.
const float* TieredQIVFIndex::model_rows(const float* rows,size_t first,size_t count,std::vector<float>& buffer) const {
  const TieredQ& model=codec();
  const float* input=rows+first*model.config().dimensions;
  if (model.config().metric==TieredQMetric::inner_product) return input;
  buffer.resize(product(count,model.model_dimensions()));
  model.lift(input,count,false,buffer.data());
  return buffer.data();
}

const float* TieredQIVFIndex::coarse_rows(const float* rows,size_t first,size_t count,std::vector<float>& buffer) const {
  return input_space_coarse_ ? rows+first*codec().config().dimensions : model_rows(rows,first,count,buffer);
}

uint32_t TieredQIVFIndex::automatic_lists(size_t rows) {
  const double scale=std::clamp(std::log(double(rows)/small_scale_rows)/std::log(large_scale_rows/small_scale_rows),0.0,1.0);
  const double rows_per_list=small_rows_per_list*std::pow(large_rows_per_list/small_rows_per_list,scale);
  const auto target=size_t(double(rows)/rows_per_list);
  if (target<=codec_list_limit) return 0;
  const size_t below=std::bit_floor(target),above=below*2;
  const size_t nearest=target-below<=above-target ? below : above;
  return uint32_t(std::min<size_t>(nearest,size_t(1)<<31));
}

uint32_t TieredQIVFIndex::automatic_scan_bits(const TieredQConfig& config) {
  if (config.max_scan_bits) return config.max_scan_bits;
  const bool nibble=config.target_mode==TieredQIndexMode::fast && !config.fine_tiers &&
                    config.code_bits<=nibble_bits_per_dimension*uint64_t(config.dimensions);
  return nibble ? nibble_scan_bits : 0;
}

// The recipe's fast training with the final assignment's bound switched on from bounded_lists lists.
static TieredQCoarseTraining bounded(TieredQCoarseTraining training,size_t lists) {
  if (lists>=TieredQCoarseTraining::bounded_lists) training.assignment_bound_dimensions=fast_bound_dimensions;
  return training;
}

TieredQCoarseTraining TieredQCoarseTraining::automatic(size_t lists) {
  return lists>=fast_lists ? bounded(fast_emeans_training,lists) : exact_emeans_training;
}

TieredQCoarseTraining TieredQCoarseTraining::lloyd(size_t lists) {
  return lists>=fast_lists ? bounded(fast_lloyd_training,lists) : TieredQCoarseTraining{};
}

TieredQCoarseTraining TieredQIVFIndex::coarse_training() const {
  return coarse_training_.value_or(TieredQCoarseTraining::automatic(coarse_lists_));
}

void TieredQIVFIndex::train_lists(const float* sample,size_t rows) {
  if (!coarse_lists_) bad("train_lists needs an index with coarse lists");
  if (!sample && rows) bad("null vector data");
  std::vector<float> lifted;
  coarse_=std::make_shared<const CoarseQuantizer>(tieredq_detail::train_coarse(
      coarse_rows(sample,0,rows,lifted),rows,coarse_dimensions(),coarse_lists_,seed_,coarse_training()));
  fixed_lists_=true;
  router_.reset();  // routes the previous lists; rebuilt by the next build()
}

void TieredQIVFIndex::set_lists(const float* centroids) {
  if (!coarse_lists_) bad("set_lists needs an index with coarse lists");
  if (!centroids) bad("null centroids");
  const size_t values=product(coarse_lists_,coarse_dimensions());
  if (!std::all_of(centroids,centroids+values,[](float value) { return std::isfinite(value); })) bad("nonfinite centroids");
  coarse_=std::make_shared<const CoarseQuantizer>(CoarseQuantizer::from(std::vector<float>(centroids,centroids+values),
                                                                        coarse_lists_,coarse_dimensions()));
  fixed_lists_=true;
  router_.reset();  // routes the previous lists; rebuilt by the next build()
}

void TieredQCoarseTraining::validate() const {
  if (!iterations) bad("coarse training needs at least one iteration");
  if (emeans_epochs<0) bad("coarse e-means training needs a non-negative epoch budget");
  if (emeans_probes && !assignment_supers) bad("e-means probes need restricted assignment (assignment_supers > 0)");
  if (assignment_supers && !assignment_probes) bad("restricted assignment needs at least one probe");
  if (assignment_bound_dimensions && !assignment_supers) bad("an assignment bound needs restricted assignment (assignment_supers > 0)");
  if (!sample_rows_per_list) bad("coarse training needs at least one sample row per list");
}

void TieredQIVFIndex::set_coarse_training(TieredQCoarseTraining training) {
  if (!coarse_lists_) bad("set_coarse_training needs an index with coarse lists");
  training.validate();
  coarse_training_=training;
}

void TieredQIVFIndex::build_router(TieredQRouterConfig config) {
  if (!coarse_lists_) bad("build_router needs an index with coarse lists");
  config.validate();
  router_config_=std::make_shared<const TieredQRouterConfig>(config);
  refresh_router();
}

void TieredQIVFIndex::remove_router() {
  router_config_.reset();
  router_.reset();
}

// The router covers the built lists, so an unbuilt index (or one whose lists changed) gets it at the next build().
void TieredQIVFIndex::refresh_router() {
  router_.reset();
  if (!router_config_ || !coarse_ || !size_) return;
  router_=std::make_shared<const CoarseRouter>(CoarseRouter::build(*coarse_,searchable_rows(),*router_config_));
}

size_t TieredQIVFIndex::router_bytes() const { return router_ ? router_->allocated_bytes() : 0; }

// Coarse lists: k-means on a seeded sample (unless train_lists fixed them), then every row's nearest list.
std::vector<uint32_t> TieredQIVFIndex::coarse_lists(const RowLoader& rows,size_t count) {
  const TieredQ& model=codec();
  const size_t d=model.config().dimensions;
  std::vector<float> lifted;
  auto started=std::chrono::steady_clock::now();
  const TieredQCoarseTraining training=coarse_training();
  if (!fixed_lists_) {
    const size_t sample_rows=std::min(count,std::max(coarse_minimum_sample,product(training.sample_rows_per_list,coarse_lists_)));
    // Its own seed stream: k-means draws its initial centroids from a TrainingRng(seed_) too, and sharing the engine
    // outputs that chose the sample cost 0.003-0.006 recall@10 at 64K lists on 8.84M rows (#52). Sorted ids read the
    // rows in order.
    tieredq_detail::TrainingRng rng(seed_^coarse_sample_salt);
    const auto picked=rng.choice(count,sample_rows);
    std::vector<uint32_t> ids(picked.begin(),picked.end());
    std::sort(ids.begin(),ids.end());
    // Sample positions map to row ids; rows are read (and lifted) a chunk at a time, so e-means never holds the sample.
    std::vector<uint32_t> chunk_ids;
    std::vector<float> chunk;
    const tieredq_detail::TrainingRowSource source=[&](const uint32_t* positions,size_t n,float* out) {
      chunk_ids.resize(n);
      for (size_t i=0;i<n;++i) chunk_ids[i]=ids[positions[i]];
      chunk.resize(product(n,d));
      rows(chunk_ids.data(),n,chunk.data());
      std::copy_n(coarse_rows(chunk.data(),0,n,lifted),product(n,coarse_dimensions()),out);
    };
    coarse_=std::make_shared<const CoarseQuantizer>(tieredq_detail::train_coarse_rows(source,sample_rows,coarse_dimensions(),
                                                                                     coarse_lists_,seed_,training));
  }
  build_stats_.train_s=seconds_since(started);
  started=std::chrono::steady_clock::now();
  // One assigner for every chunk: it holds the FP32 centroids, or the restricted assigner's super grouping.
  const tieredq_detail::ListAssigner assigner(*coarse_,training,seed_);
  std::vector<uint32_t> lists(count),ids(std::min(coarse_assign_chunk,count));
  std::vector<float> chunk(product(ids.size(),d));
  for (size_t first=0;first<count;first+=coarse_assign_chunk) {
    const size_t n=std::min(coarse_assign_chunk,count-first);
    std::iota(ids.begin(),ids.begin()+n,uint32_t(first));
    rows(ids.data(),n,chunk.data());
    assigner.assign(coarse_rows(chunk.data(),0,n,lifted),n,lists.data()+first);
  }
  build_stats_.assign_s=seconds_since(started);
  return lists;
}

void TieredQIVFIndex::build(const float* rows,size_t count) {
  if (count && !rows) bad("null vector data");
  const size_t d=codec().config().dimensions;
  build([rows,d](const uint32_t* ids,size_t n,float* out) {
    tieredq_detail::parallel_for(n, [&](size_t i) {
      std::copy_n(rows+size_t(ids[i])*d,d,out+i*d);
    }, n>=256 ? 0 : 1);
  },count);
}

TieredQIVFIndex TieredQIVFIndex::with_external_tier(TieredQ model,uint32_t lists,uint64_t seed,uint32_t prefix_bits,
                                                    TieredQTierRows tier_rows,uint32_t max_scan_bits) {
  const auto& config=model.config();
  if (config.fine_tiers && config.max_tier_bits<narrowest_fine_tier_bits) bad("max tier bits must be in [8, 12]");
  if (max_scan_bits>widest_scan_bits) bad("max_scan_bits must be at most 8");
  if (tier_rows!=TieredQTierRows::suffix && tier_rows!=TieredQTierRows::prefix_and_suffix) bad("invalid tier layout");
  const uint32_t prefix=prefix_bits ? prefix_bits : config.dimensions;
  if (prefix>=config.code_bits) bad("prefix_bits must be less than the code bits");
  TieredQIVFIndex index(std::move(model),lists,seed);
  index.external_fine_=true;
  index.tier_rows_=tier_rows;
  index.target_prefix_bits_=prefix;
  index.max_prefix_width_=max_scan_bits;
  if (index.codec().manifolds()==1)
    index.documents_=TieredQIndex::make_external_fine(index.codec(),prefix,max_scan_bits);
  return index;
}

const TieredQIndex& TieredQIVFIndex::tier_docs(size_t m) const {
  return codec().manifolds()==1 ? documents_ : manifold_docs_.at(m);
}

std::vector<uint32_t> TieredQIVFIndex::manifold_doc_offsets() const {
  std::vector<uint32_t> offsets(codec().manifolds());
  if (offsets.size()>1) {
    for (size_t l=0;l<list_manifold_.size();++l) offsets[list_manifold_[l]]+=list_rows_[l];
    std::exclusive_scan(offsets.begin(),offsets.end(),offsets.begin(),uint32_t(0));
  }
  return offsets;
}

size_t TieredQIVFIndex::external_tier_row_bytes(bool full) const {
  size_t width=0;
  for (size_t m=0;m<codec().manifolds();++m) {
    const auto& sub=codec().manifold(m);
    if (full) width=std::max(width,sub.bytes_per_vector());
    else if (codec().manifolds()==1 || (!manifold_docs_.empty() && (!external_fine_ || tier_docs(m).is_external_fine())))
      width=std::max(width,tier_docs(m).fine_bytes());
    else {
      auto docs=TieredQIndex::make_external_fine(sub,target_prefix_bits_,max_prefix_width_);
      width=std::max(width,docs.fine_bytes());
    }
  }
  if (!width) bad("empty tier row");
  return width;
}

uint32_t TieredQIVFIndex::prefix_bits() const {
  if (codec().manifolds()==1) return documents_.prefix_code_bits();
  if (manifold_docs_.empty() && !external_fine_) return 0;
  if (manifold_docs_.empty())
    return TieredQIndex::make_external_fine(codec().manifold(0),target_prefix_bits_,max_prefix_width_).prefix_code_bits();
  if (!size_) return manifold_docs_.front().prefix_code_bits();
  uint64_t bits=0;
  for (size_t l=0;l<lists();++l)
    bits+=uint64_t(searchable_rows()[l])*manifold_docs_[list_manifold_[l]].prefix_code_bits();
  return uint32_t((bits+size_/2)/size_);
}

uint32_t TieredQIVFIndex::max_refinement_bits() const {
  uint32_t width=0;
  for (size_t m=0;m<codec().manifolds();++m)
    for (const auto& t:codec().manifold(m).tiers()) width=std::max<uint32_t>(width,t.bits);
  return width;
}

// Rows of documents of which some were added: the built ones are still decoded together, so their lookups overlap.
template<class Document>
void TieredQIVFIndex::mixed_rows(std::vector<uint32_t>& lists,std::vector<uint32_t>& positions,Document document,
                                 uint32_t* rows) const {
  std::vector<uint32_t> slots;
  for (size_t i=0;i<lists.size();++i) {
    const auto [storage,stored]=document(i);
    if (added_.holds(storage,stored)) { rows[i]=added_.row_at(storage,stored); continue; }
    lists[slots.size()]=lists[i]; positions[slots.size()]=positions[i];
    slots.push_back(uint32_t(i));
  }
  std::vector<uint32_t> built(slots.size());
  ids_.ids(lists.data(),positions.data(),slots.size(),built.data());
  for (size_t i=0;i<slots.size();++i) rows[slots[i]]=built[i];
}

void TieredQIVFIndex::candidate_input_ids(const ExternalCandidate* pool,size_t n,uint32_t* ids) const {
  std::vector<uint32_t> ls(n),pos(n);
  for (size_t i=0;i<n;++i) {
    ls[i]=pool[i].list;
    pos[i]=pool[i].pos;
  }
  if (added_.empty()) {
    if (n) ids_.ids(ls.data(),pos.data(),n,ids);
    return;
  }
  mixed_rows(ls,pos,[&](size_t i) { return std::pair<size_t,size_t>{pool[i].manifold,pool[i].local_doc}; },ids);
}

std::vector<TieredQIVFIndex::StoredLocation> TieredQIVFIndex::id_locations() const {
  const auto offsets=manifold_doc_offsets();
  std::vector<StoredLocation> result(size_);
  std::vector<uint32_t> positions,ids,ls;
  for (uint32_t l=0;l<lists();++l) {
    const auto n=list_rows_[l];
    if (!n) continue;
    const uint16_t m=offsets.size()==1 ? 0 : list_manifold_[l];
    ls.assign(n,l);
    positions.resize(n);
    ids.resize(n);
    std::iota(positions.begin(),positions.end(),0u);
    ids_.ids(ls.data(),positions.data(),n,ids.data());
    for (uint32_t i=0;i<n;++i) {
      const auto doc=list_begin_[l]+i;
      result[ids[i]]={doc,offsets[m]+doc,m};
    }
  }
  for (uint32_t l=0;l<lists();++l) added_.visit(l,[&](size_t first,size_t count) {
    for (size_t doc=first;doc<first+count;++doc) {
      const uint32_t row=added_.row_at(storage_of(l),doc);
      result[row]={uint32_t(doc),row,uint16_t(storage_of(l))};  // no attached tier stores it
    }
  });
  return result;
}

void TieredQIVFIndex::encode_external_tier_by_id(const float* rows,size_t first,size_t count,bool full,
    uint8_t* out,size_t stride,const std::vector<StoredLocation>* locations) const {
  const size_t d=codec().config().dimensions;
  if (codec().manifolds()>1 && !locations) bad("missing manifold locations");
  if (stride<external_tier_row_bytes(full)) bad("short tier stride");
  std::fill_n(out,product(count,stride),uint8_t(0));
  for (size_t m=0;m<codec().manifolds();++m) {
    const auto& sub=codec().manifold(m);
    const size_t width=sub.bytes_per_vector();
    std::vector<size_t> positions;
    std::vector<float> batch;
    for (size_t i=0;i<count;++i) {
      if (locations && locations->at(first+i).manifold!=m) continue;
      positions.push_back(i);
      batch.insert(batch.end(),rows+i*d,rows+(i+1)*d);
    }
    const size_t n=positions.size();
    if (!n) continue;
    std::vector<uint8_t> encoded(product(n,width));
    sub.encode(batch.data(),n,encoded.data());
    std::vector<uint8_t> suffix;
    if (!full) {
      suffix.resize(product(n,stride));
      tier_docs(m).extract_fine(encoded.data(),n,suffix.data(),stride);
    }
    for (size_t i=0;i<n;++i)
      std::copy_n(full ? encoded.data()+i*width : suffix.data()+i*stride,full ? width : stride,out+positions[i]*stride);
  }
}

void TieredQIVFIndex::write_external_tier(const std::string& path,const RowLoader& rows,bool full) const {
  const size_t stride=external_tier_row_bytes(full),d=codec().config().dimensions;
  TieredQRowFileWriter writer(path,stride);
  const auto offsets=manifold_doc_offsets();
  for (uint32_t l=0;l<lists();++l) {
    const size_t m=offsets.size()==1 ? 0 : list_manifold_[l];
    const auto& sub=codec().manifold(m);
    const size_t width=sub.bytes_per_vector();
    for (size_t start=0;start<list_rows_[l];start+=ivf_build_chunk) {
      const size_t n=std::min<size_t>(ivf_build_chunk,list_rows_[l]-start);
      std::vector<uint32_t> ls(n,l),pos(n),ids(n);
      std::iota(pos.begin(),pos.end(),uint32_t(start));
      ids_.ids(ls.data(),pos.data(),n,ids.data());
      std::vector<float> input(product(n,d));
      rows(ids.data(),n,input.data());
      std::vector<uint8_t> encoded(product(n,width)),data(product(n,stride));
      sub.encode(input.data(),n,encoded.data());
      if (full) {
        for (size_t i=0;i<n;++i) std::copy_n(encoded.data()+i*width,width,data.data()+i*stride);
      } else tier_docs(m).extract_fine(encoded.data(),n,data.data(),stride);
      writer.write_at(size_t(offsets[m])+list_begin_[l]+start,data.data(),n);
    }
  }
  writer.finish(tier_fingerprint());
}

void TieredQIVFIndex::external_rescore_query(const float* query,const ExternalQueryWeights* weights,
    const ExternalCandidate* pool,size_t count,const uint8_t* data,size_t stride,bool full,float* scores) const {
  if (!count) return;
  thread_local std::vector<size_t> positions;
  thread_local std::vector<uint32_t> docs;
  thread_local std::vector<uint8_t> packed;
  thread_local std::vector<float> local;
  const size_t models=codec().manifolds();
  const bool single_fine=models==1 && !full;
  for (size_t m=0;m<models;++m) {
    positions.clear();
    docs.clear();
    if (single_fine) {
      docs.resize(count);
      for (size_t i=0;i<count;++i) docs[i]=pool[i].local_doc;
    } else {
      for (size_t i=0;i<count;++i) if (pool[i].manifold==m) {
        positions.push_back(i);
        docs.push_back(pool[i].local_doc);
      }
    }
    const size_t n=docs.size();
    if (!n) continue;
    const auto& sub=codec().manifold(m);
    const size_t width=full ? sub.bytes_per_vector() : tier_docs(m).fine_bytes();
    if (stride<width) bad("short tier stride");
    const uint8_t* input=data;
    if (!single_fine || stride!=width) {
      packed.resize(product(n,width)+tieredq_detail::fine_read_slack);
      for (size_t i=0;i<n;++i) {
        const size_t row=single_fine ? i : positions[i];
        std::copy_n(data+row*stride,width,packed.data()+i*width);
      }
      input=packed.data();
    }
    local.resize(n);
    if (full) sub.score(input,n,sub.query(query),local.data());
    else {
      TieredQQuery prepared;
      const auto* q=weights && m<weights->by_manifold.size() ? &weights->by_manifold[m] : nullptr;
      if (!q || (!single_fine && q->weights.empty())) {
        prepared=sub.query_weights(query);
        q=&prepared;
      }
      tier_docs(m).score_fine_external(*q,docs.data(),input,width,n,local.data());
    }
    sub.map_scores(query,local.data(),n);
    if (single_fine) std::copy_n(local.data(),n,scores);
    else for (size_t i=0;i<n;++i) scores[positions[i]]=local[i];
  }
}

void TieredQIVFIndex::scan_external_candidates(const float* queries,size_t rows,size_t depth,size_t probes,
    TieredQPruning pruning,TieredQRouting routing,std::vector<std::vector<ExternalCandidate>>& out,
    std::vector<ExternalQueryWeights>* weights,const RowFilter* filter) const {
  out.assign(rows,{});
  if (weights) weights->assign(rows,{});
  if (!size_ || !rows || !depth) return;
  if (!queries) bad("null queries");
  std::vector<TieredQQuery> single;
  if (weights && codec().manifolds()==1) single=codec().query_weights_gemm(queries,rows);
  search_rows(queries,single.empty() ? nullptr : single.data(),rows,depth,probes,
      nullptr,nullptr,pruning,routing,0,&out,weights,filter);
  for (size_t r=0;r<single.size();++r)
    (*weights)[r].by_manifold.push_back(std::move(single[r]));
}

void TieredQIVFIndex::build(const RowLoader& rows,size_t count,const std::string& tier_path) {
  if (!tier_path.empty()) require_external();
  const TierFile read_as=tier_file_;
  detach_tiers();
  const bool full=tier_rows_==TieredQTierRows::prefix_and_suffix;
  const size_t stride=tier_path.empty() ? 0 : tier_bytes_per_vector();
  std::optional<TieredQRowFileWriter> writer;
  if (stride) writer.emplace(tier_path,stride);
  if (codec().manifolds()>1) build_multi_manifold(rows,count,writer ? &*writer : nullptr,full,stride);
  else encode_lists(rows,count,writer ? &*writer : nullptr,full,stride);
  reset_live_rows();
  if (count) {
    auto sample=tieredq_detail::TrainingFit::sample(count);
    std::vector<float> measured(product(sample.size(),codec().config().dimensions));
    rows(sample.data(),sample.size(),measured.data());
    const auto nearest=coarse_lists_ ? nearest_lists(measured.data(),sample.size()) : std::vector<uint32_t>();
    live_.training={.rows=count,.distance=mean_distance(measured.data(),sample.size(),nearest.data()),
                    .imbalance=tieredq_detail::list_imbalance(list_rows_)};
  }
  if (writer) {
    writer->finish(tier_fingerprint());
    attach_written_tier(tier_path,read_as);
  }
  // After encode_lists has freed its buffers: trimming inside it left them resident (#43: 37 MiB on VIBE arxiv at
  // 2,048 lists).
  tieredq_detail::release_freed_heap();
}

void TieredQIVFIndex::encode_lists(const RowLoader& rows,size_t count,TieredQRowFileWriter* writer,bool full_rows,size_t) {
  if (count>=padding_id) bad("index exceeds uint32 document ids");
  if (count && !rows) bad("null row loader");
  const TieredQ& model=codec();
  const size_t stride=model.bytes_per_vector(),centroid_byte=model.code_bytes(),lists=list_rows_.size();
  const size_t d=model.config().dimensions;
  std::vector<uint32_t> chunk_ids;
  std::vector<float> chunk_rows;
  // Codec-centroid lists come from the codes; coarse lists are known first, so rows are encoded in list order below.
  std::vector<uint8_t> encoded;
  build_stats_={};
  std::vector<uint32_t> list_of=coarse_lists_ && count ? coarse_lists(rows,count) : std::vector<uint32_t>(count);
  const auto encoding=std::chrono::steady_clock::now();
  if (!coarse_lists_ && count) {
    encoded.resize(product(count,stride));
    for (size_t first=0;first<count;first+=ivf_build_chunk) {
      const size_t n=std::min(ivf_build_chunk,count-first);
      chunk_ids.resize(n); std::iota(chunk_ids.begin(),chunk_ids.end(),uint32_t(first));
      chunk_rows.resize(product(n,d)); rows(chunk_ids.data(),n,chunk_rows.data());
      model.encode(chunk_rows.data(),n,encoded.data()+first*stride);
    }
    for (size_t row=0;row<count;++row) list_of[row]=encoded[row*stride+centroid_byte];
  }
  std::vector<uint32_t> list_rows(lists,0),list_begin(lists,0);
  for (size_t row=0;row<count;++row) ++list_rows[list_of[row]];
  for (size_t list=1;list<lists;++list) list_begin[list]=list_begin[list-1]+list_rows[list-1];
  const size_t stored=aligned(count);
  if (stored>=padding_id) bad("index exceeds uint32 document ids");
  // source[doc]: the row stored at doc. Lists are packed; the tail up to an aligned end repeats the last row (valid
  // codes for every kernel, never selected: scans stop at list_rows). Rows fill each list in input order, so every
  // list's ids ascend.
  std::vector<uint32_t> source(stored),filled(lists,0);
  for (size_t row=0;row<count;++row) {
    const size_t list=list_of[row];
    source[list_begin[list]+filled[list]++]=uint32_t(row);
  }
  std::fill(source.begin()+count,source.end(),count ? source[count-1] : 0);
  // Documents go to the fast storage a chunk at a time, so a build holds one chunk of codes besides it.
  TieredQIndex documents=external_fine_ ? TieredQIndex::make_external_fine(model,target_prefix_bits_,max_prefix_width_) :
      TieredQIndex::make_list_storage(model,target_prefix_bits_,max_prefix_width_);
  std::vector<uint8_t> chunk_codes;
  for (size_t first=0;first<stored;first+=ivf_build_chunk) {
    const size_t n=std::min(ivf_build_chunk,stored-first);
    if (coarse_lists_) {
      chunk_rows.resize(product(n,d));
      rows(source.data()+first,n,chunk_rows.data());
      chunk_codes.resize(product(n,stride));
      model.encode(chunk_rows.data(),n,chunk_codes.data());
    } else {
      chunk_codes.resize(product(n,stride));
      for (size_t i=0;i<n;++i) std::copy_n(encoded.data()+size_t(source[first+i])*stride,stride,chunk_codes.data()+i*stride);
    }
    const size_t live=std::min(n,count-first);
    if (writer && full_rows) writer->append(chunk_codes.data(),live);
    if (writer && !full_rows) {
      documents.add_encoded(chunk_codes.data(),n,[&](const uint8_t* data,size_t) { writer->append(data,live); });
    } else documents.add_encoded(chunk_codes.data(),n);
    if (!first) documents.reserve_rows(stored);
  }
  // Lists equal codec centroids when coarse_lists_ == 0, so the per-document centroid byte is redundant (-1 B/row).
  if (!coarse_lists_ && !documents.fine_tiers_ && documents.fast_ && documents.fast_->count)
    documents.fast_->centroid={};
  documents_=std::move(documents);
  ids_=tieredq_detail::EliasFanoLists::encode(list_of,lists);
  list_begin_=std::move(list_begin);list_rows_=std::move(list_rows);size_=count;
  added_={};
  build_stats_.encode_s=seconds_since(encoding);
  const auto routing=std::chrono::steady_clock::now();
  refresh_router();
  build_stats_.router_s=seconds_since(routing);
}

std::vector<uint32_t> TieredQIVFIndex::list_assignment() const {
  std::vector<uint32_t> lists(size_);
  for (uint32_t list=0;list<list_rows_.size();++list) {
    ids_.for_each(list,[&](size_t,uint32_t id) { lists[id]=list; });
    added_.visit(list,[&](size_t first,size_t count) {
      for (size_t doc=first;doc<first+count;++doc) lists[added_.row_at(storage_of(list),doc)]=list;
    });
  }
  return lists;
}

// The last list starting at or before document holds it (empty lists share their successor's start). The search is
// branch-free: hits land in arbitrary lists, so a branching search mispredicts at every level.
TieredQIVFIndex::Place TieredQIVFIndex::place_of(size_t document) const {
  const size_t last=list_begin_.size()-1;
  size_t list=0;
  for (size_t step=std::bit_floor(last);step;step/=2) {
    const size_t probe=std::min(list+step,last);
    list=list_begin_[probe]<=document ? probe : list;
  }
  return {uint32_t(list),uint32_t(document-list_begin_[list])};
}

bool TieredQIVFIndex::live(size_t document) const {
  const Place place=place_of(document);
  return document<stored_documents() && place.position<list_rows_[place.list];
}

// Hits are live documents; their rows are decoded together so that the lookups overlap in memory.
std::vector<uint32_t> TieredQIVFIndex::hit_rows(const std::vector<TieredQHit>& hits) const {
  std::vector<uint32_t> lists(hits.size()),positions(hits.size()),rows(hits.size());
  for (size_t hit=0;hit<hits.size();++hit) {
    const Place place=place_of(hits[hit].id);
    lists[hit]=place.list;positions[hit]=place.position;
  }
  if (added_.empty()) {
    ids_.ids(lists.data(),positions.data(),hits.size(),rows.data());
    return rows;
  }
  mixed_rows(lists,positions,[&](size_t hit) { return std::pair<size_t,size_t>{0,hits[hit].id}; },rows.data());
  return rows;
}

size_t TieredQIVFIndex::stored_documents() const {
  return list_begin_.empty() ? 0 : aligned(list_begin_.back()+list_rows_.back());
}

// The codec counts too (its encoder state once built), as the router counts its members' codec: about 5 MB at
// d = 768, which USS growth includes (#43).
size_t TieredQIVFIndex::storage_bytes() const {
  const auto locations=lazy_locations_.load();
  const auto documents=row_documents_.load();
  size_t live_bytes=0;
  for (const auto& bits:live_documents_) live_bytes+=bits.capacity()*sizeof(uint64_t);
  const size_t location_bytes=(locations ? locations->capacity()*sizeof(StoredLocation) : 0)+
      (documents ? documents->document.capacity()*sizeof(uint32_t)+documents->storage.capacity() : 0)+live_.allocated_bytes()+
      live_bytes+added_.allocated_bytes()+searchable_rows_.capacity()*sizeof(uint32_t)+added_tier_.capacity();
  if (codec().manifolds()>1) {
    size_t bytes=location_bytes+codec().memory_bytes()+(list_begin_.capacity()+list_rows_.capacity())*sizeof(uint32_t)+
        list_manifold_.capacity()+list_local_cid_.capacity()+
        ids_.allocated_bytes()+(coarse_ ? coarse_->allocated_bytes() : 0)+router_bytes();
    for (const auto& docs:manifold_docs_) bytes+=docs.storage_bytes();
    return bytes;
  }
  return location_bytes+documents_.storage_bytes()+codec().memory_bytes()+(list_begin_.capacity()+list_rows_.capacity())*sizeof(uint32_t)+
      ids_.allocated_bytes()+(coarse_ ? coarse_->allocated_bytes() : 0)+router_bytes();
}

std::vector<TieredQHit> TieredQIVFIndex::search(const float* query,size_t k,size_t nprobe,TieredQPruning pruning,
                                                TieredQRouting routing,size_t candidates) const {
  return search_hits(query,nullptr,k,nprobe,pruning,routing,candidates);
}

std::vector<TieredQHit> TieredQIVFIndex::search(const float* query,const TieredQQuery& weights,size_t k,size_t nprobe,
                                                TieredQPruning pruning,TieredQRouting routing,size_t candidates) const {
  return search_hits(query,&weights,k,nprobe,pruning,routing,candidates);
}

std::vector<TieredQHit> TieredQIVFIndex::search_hits(const float* query,const TieredQQuery* weights,size_t k,size_t nprobe,
                                                     TieredQPruning pruning,TieredQRouting routing,size_t candidates) const {
  const size_t found=std::min(k,size_);
  std::vector<float> scores(found);
  std::vector<uint32_t> ids(found);
  search_rows(query,weights,1,k,nprobe,scores.data(),ids.data(),pruning,routing,candidates);
  std::vector<TieredQHit> hits;
  for (size_t hit=0;hit<found && ids[hit]!=padding_id;++hit) hits.push_back({scores[hit],ids[hit]});
  return hits;
}

std::vector<uint32_t> TieredQIVFIndex::probe_lists(const float* query,size_t nprobe,TieredQRouting routing) const {
  if (codec().manifolds()>1) return probe_lists_multi_manifold(query,nprobe,routing,nullptr);
  if (!query) bad("null query");
  if (routing.mode==TieredQRouting::Mode::router && !router_) bad("router search needs build_router() on a built index");
  const size_t probes=std::clamp<size_t>(nprobe,1,lists());
  std::vector<float> lifted;
  const float* coarse_query=query;
  if (!input_space_coarse_ && codec().config().metric!=TieredQMetric::inner_product) {
    lifted.resize(codec().model_dimensions());
    codec().lift_queries(query,1,lifted.data());
    coarse_query=lifted.data();
  }
  if (router_ && routing.mode!=TieredQRouting::Mode::exact) return router_->probe_order(*coarse_,coarse_query,probes,routing.super_probes);
  if (!coarse_) {
    const auto weights=codec().model_query_weights(coarse_query);
    std::vector<float> closeness(lists());
    for (size_t list=0;list<lists();++list) closeness[list]=weights.centroid_scores[list]-codec().centroid_half_norms_[list];
    return lists_to_probe(closeness.data(),searchable_rows(),{probes});
  }
  std::vector<float> closeness(lists());
  coarse_->closeness(coarse_query,1,closeness.data());
  return lists_to_probe(closeness.data(),searchable_rows(),{probes});
}

void TieredQIVFIndex::search_batch(const float* queries,size_t rows,size_t k,size_t nprobe,
    float* scores,uint32_t* ids,TieredQPruning pruning,TieredQRouting routing,size_t candidates) const {
  search_rows(queries,nullptr,rows,k,nprobe,scores,ids,pruning,routing,candidates);
}

void TieredQIVFIndex::search_batch(const float* queries,const TieredQQuery* weights,size_t rows,size_t k,size_t nprobe,
    float* scores,uint32_t* ids,TieredQPruning pruning,TieredQRouting routing,size_t candidates) const {
  if (rows && !weights) bad("null query weights");
  search_rows(queries,weights,rows,k,nprobe,scores,ids,pruning,routing,candidates);
}

void TieredQIVFIndex::search_rows(const float* queries,const TieredQQuery* weights,size_t rows,size_t k,size_t nprobe,
    float* scores,uint32_t* ids,TieredQPruning pruning,TieredQRouting routing,size_t shortlist,
    std::vector<std::vector<ExternalCandidate>>* pass,std::vector<ExternalQueryWeights>* pass_weights,
    const RowFilter* filter) const {
  const RowFilter live{&live_documents_,nullptr};
  if (!filter && !live_documents_.empty()) filter=&live;
  // The tier's scan prepares its own weights: rescoring needs one set per manifold.
  if (external_fine_ && !pass) {
    search_tier(queries,rows,k,nprobe,scores,ids,pruning,routing,shortlist,filter);
    return;
  }
  if (shortlist && shortlist<k) bad("rescoring needs at least k candidates");
  if (codec().manifolds()>1) {
    search_rows_multi_manifold(queries,rows,k,nprobe,scores,ids,pruning,routing,shortlist,pass,pass_weights,filter);
    return;
  }
  if (!(pruning.confidence>=0) || !std::isfinite(pruning.confidence)) bad("invalid pruning");
  if (routing.mode==TieredQRouting::Mode::router && !router_) bad("router search needs build_router() on a built index");
  if (!rows || !k || !size_) return;
  if (!queries || (!pass && (!scores || !ids))) bad("null search buffer");
  const TieredQ& model=codec();
  for (size_t row=0;weights && row<rows;++row)
    if (weights[row].weights.size()!=model.coded_dimensions() || weights[row].centroid_scores.size()!=model.config().num_centroids ||
        weights[row].correction_weights.size()!=model.config().num_centroids)
      bad("query weight shape mismatch");
  const size_t found=std::min(k,size_),probes=std::clamp<size_t>(nprobe,1,lists()),d=model.config().dimensions;
  std::vector<float> lifted;
  const float* model_queries=queries;
  if (model.config().metric!=TieredQMetric::inner_product) {
    lifted.resize(product(rows,model.model_dimensions()));
    model.lift_queries(queries,rows,lifted.data());
    model_queries=lifted.data();
  }
  // The router serves every query when built (unless exact ranking is asked for); otherwise every centroid is ranked
  // for all queries at once through the GEMM. Codec lists use the prepared centroid scores.
  const auto& probed_rows=filter && filter->list_rows ? *filter->list_rows : searchable_rows();
  const auto target=probe_target(probes,filter);
  const uint64_t* allowed=filter ? filter->documents->front().data() : nullptr;
  const bool routed=router_ && routing.mode!=TieredQRouting::Mode::exact && !(filter && filter->list_rows);
  const float* coarse_queries=input_space_coarse_ ? queries : model_queries;
  std::vector<float> coarse_closeness;
  if (coarse_ && !routed) {
    coarse_closeness.resize(product(rows,lists()));
    coarse_->closeness(coarse_queries,rows,coarse_closeness.data());
  }
  const auto& cache=*documents_.fast_;
  // Fine-tier models scan their prefix view, which shares the model's projection, so one set of query weights serves
  // the list scans and the rescoring of their candidates.
  const TieredQ& scan_model=documents_.scan_codec();
  const bool fine=bool(documents_.fine_tiers_);
  std::vector<TieredQQuery> fine_weights;
  if (fine && !weights) fine_weights=documents_.fine_query_weights(model_queries,rows);
  const TieredQQuery* query_weights=fine && !weights ? fine_weights.data() : weights;
  const size_t depth=!fine || pass ? found :
      shortlist ? std::min(shortlist,size_) : documents_.fine_tiers_->candidate_depth(found,size_);
  std::vector<std::vector<TieredQHit>> candidates(fine ? rows : 0);
  // Hits in stored documents -> the row's ids and scores in the metric's units; unfilled slots are marked.
  auto emit=[&](size_t row,const std::vector<TieredQHit>& hits) {
    const auto rows_of_hits=hit_rows(hits);
    for (size_t hit=0;hit<found;++hit) {
      const bool filled=hit<hits.size();
      scores[row*found+hit]=filled ? hits[hit].score : -std::numeric_limits<float>::infinity();
      ids[row*found+hit]=filled ? rows_of_hits[hit] : padding_id;
    }
    documents_.finish_scores(queries+row*d,scores+row*found,hits.size());
  };
  const bool lookup_range=tieredq_detail::lookup_range_scan_supported(cache,scan_model.tiers(),pruning.prefix_tiers,
      pruning.confidence);
  tieredq_detail::with_fast_scan(cache,scan_model,model_queries,rows,[&](const auto& prepared,size_t,auto scan) {
    const size_t workers=std::max<size_t>(1,std::min(rows,tieredq_detail::max_threads()));
    std::exception_ptr failure; std::mutex failure_mutex;
    tieredq_detail::parallel_for_dynamic(rows, 1, [&](size_t row) {
      try {
        std::vector<uint32_t> probed;
        if (routed) probed=router_->probe_order(*coarse_,coarse_queries+row*coarse_dimensions(),probes,routing.super_probes);
        else {
          std::vector<float> codec_closeness;
          const float* closeness=coarse_ ? coarse_closeness.data()+row*lists() : nullptr;
          if (!coarse_) {
            const auto& centroid=tieredq_detail::prepared_centroid_scores(prepared[row]);
            codec_closeness.resize(lists());
            for (size_t list=0;list<lists();++list) codec_closeness[list]=centroid[list]-model.centroid_half_norms_[list];
            closeness=codec_closeness.data();
          }
          probed=lists_to_probe(closeness,probed_rows,target);
        }
        TopK top(depth);
        std::vector<float> chunk(ivf_scan_chunk);
        // Lists in probe order, nearest first, so the running top-k threshold tightens early for pruned scans.
        auto scan_lists=[&](auto score) {
          for (const uint32_t list:probed) {
            const int fixed_cid=coarse_ ? -1 : int(list);
            const auto scan_documents=[&](size_t first,size_t count) {
              const size_t end=first+count;
              // Kernels take aligned starts: a packed list's first chunk also scores the previous list's tail, which
              // top-k skips. Chunks end on absolute chunk boundaries, so block kernels never rescan a block across calls.
              for (size_t doc=aligned_down(first);doc<end;) {
                const size_t documents=std::min(end,(doc/ivf_scan_chunk+1)*ivf_scan_chunk)-doc;
                score(doc,documents,chunk.data(),top.threshold(),fixed_cid);
                for (size_t block=first>doc ? first-doc : 0;block<documents;block+=selection_block)
                  top.add(chunk.data()+block,std::min(selection_block,documents-block),doc+block,allowed);
                doc+=documents;
              }
            };
            if (list_rows_[list]) scan_documents(list_begin_[list],list_rows_[list]);
            added_.visit(list,scan_documents);
          }
        };
        bool scanned=false;
        // The same checkpoint on nibble byte tables: rejected chunks score -inf, the rest equal the unpruned scan.
        if constexpr (requires { prepared[row].lookup.tables; }) if (lookup_range) {
          const auto& query=prepared[row].lookup;
          const auto bounds=tieredq_detail::prepare_lookup_range_bounds(cache,scan_model.tiers(),query,pruning.prefix_tiers,
              pruning.confidence);
          scan_lists([&](size_t first,size_t documents,float* out,float threshold,int fixed_cid) {
            tieredq_detail::scan_range_lookup(cache,query,first,documents,out,{bounds,threshold},fixed_cid);
          });
          scanned=true;
        }
        if (!scanned) scan_lists([&](size_t first,size_t documents,float* out,float,int fixed_cid) {
          scan(&prepared[row],1,first,documents,out,documents,fixed_cid);
        });
        if (pass) {
          auto& result=(*pass)[row];
          for (const auto& h:top.finish()) {
            const auto loc=added_.holds(0,h.id) ? Place{0,h.id} : place_of(h.id);
            result.push_back({h.score,h.id,loc.list,loc.position,0});
          }
          for (auto& c:result) documents_.finish_scores(queries+row*d,&c.score,1);
        } else if (fine) candidates[row]=top.finish();
        else emit(row,top.finish());
      } catch (...) {
        std::lock_guard lock(failure_mutex);
        if (!failure) failure=std::current_exception();
      }
    }, workers);
    if (failure) std::rethrow_exception(failure);
  },query_weights);
  if (pass || !fine) return;
  documents_.rescore_candidates(query_weights,candidates,found);
  for (size_t row=0;row<rows;++row) emit(row,candidates[row]);
}

// Payload: version, list count, coarse flag (+ seed, trained flag and centroids), size, per-list offset and rows,
// Elias-Fano id words, optional router, fast payload (with the fine rows of fine-tier models). An unbuilt coarse index has no centroids
// yet.
void TieredQIVFIndex::write_lists(tieredq_detail::Writer& writer) const {
  writer.u32(packed_payload_version);
  writer.u32(uint32_t(lists()));writer.u32(coarse_lists_ ? 1 : 0);
  if (coarse_lists_) {
    writer.u64(seed_);writer.u32(coarse_ ? 1 : 0);
    writer.u32(input_space_coarse_ ? 1 : 0);
    if (coarse_) for (float value:coarse_->centroids()) writer.f32(value);
  }
  writer.u64(built_rows());
  for (size_t list=0;list<lists();++list) { writer.u32(list_begin_[list]);writer.u32(list_rows_[list]); }
  writer.u64(ids_.words().size());
  for (uint64_t word:ids_.words()) writer.u64(word);
  writer.u32(router_config_ ? 1 : 0);
  if (!router_config_) return;
  CoarseRouter::write_config(writer,*router_config_);
  writer.u32(router_ ? 1 : 0);
  if (!router_) return;
  const auto router=router_->serialize();
  writer.u64(router.size());
  writer.data.insert(writer.data.end(),router.begin(),router.end());
}

void TieredQIVFIndex::write_payload(tieredq_detail::Writer& writer) const {
  if (!live_.plain() || !added_.empty() || !tier_file_.path.empty()) {
    writer.u32(live_rows_payload_version);
    live_.write(writer);
    writer.u32(target_prefix_bits_);  // an index without rows has no storage to read the split from
    writer.u32(max_prefix_width_);
    writer.u32(!added_.empty());
    if (!added_.empty()) {
      added_.write(writer);
      writer.u64(added_tier_.size());
      writer.data.insert(writer.data.end(),added_tier_.begin(),added_tier_.end());
    }
    writer.u64(tier_file_.path.size());
    writer.data.insert(writer.data.end(),tier_file_.path.begin(),tier_file_.path.end());
    writer.u32(tier_file_.reads);
    writer.u32(tier_file_.queue_depth);
    writer.u32(uint32_t(tier_order_));
  }
  if (external_fine_) {
    writer.u32(external_tier_payload_version);
    writer.u32(uint32_t(tier_rows_));
  }
  if (codec().manifolds()>1) {
    write_multi_manifold(writer);
    return;
  }
  write_lists(writer);
  const auto fast=documents_.fast_payload();
  writer.data.insert(writer.data.end(),fast.begin(),fast.end());
}

std::vector<uint8_t> TieredQIVFIndex::serialize() const {
  tieredq_detail::Writer writer;
  const auto model=codec().serialize();
  writer.u64(model.size());
  writer.data.insert(writer.data.end(),model.begin(),model.end());
  write_payload(writer);
  return std::move(writer.data);
}

template<class Reader>
TieredQIVFIndex TieredQIVFIndex::read_payload(TieredQ model,Reader& reader) {
  uint32_t version=reader.u32();
  std::optional<tieredq_detail::LiveRows> live;
  tieredq_detail::AddedRows added;
  std::vector<uint8_t> added_tier;
  uint32_t prefix_bits=0,prefix_width=0,tier_order=uint32_t(TieredQTierOrder::stored);
  TierFile tier_file;
  if (version==live_rows_payload_version || version==untrained_live_rows_payload_version) {
    live=tieredq_detail::LiveRows::read(reader,version==live_rows_payload_version);
    prefix_bits=reader.u32();
    prefix_width=reader.u32();
    const uint32_t grown=reader.u32();
    if (grown>1) bad("invalid added rows flag");
    if (grown) {
      added=tieredq_detail::AddedRows::read(reader);
      const uint64_t bytes=reader.u64();
      if (bytes>reader.remaining()) bad("truncated added tier rows");
      added_tier.resize(size_t(bytes));
      reader.bytes(added_tier.data(),added_tier.size());
    }
    const uint64_t length=reader.u64();
    if (length>reader.remaining()) bad("truncated tier path");
    tier_file.path.resize(size_t(length));
    reader.bytes(tier_file.path.data(),tier_file.path.size());
    tier_file.reads=reader.u32();
    tier_file.queue_depth=reader.u32();
    tier_order=reader.u32();
    if (tier_file.reads>uint32_t(TieredQFileReads::direct) || tier_order>uint32_t(TieredQTierOrder::input)) bad("invalid tier file settings");
    version=reader.u32();
  }
  const bool external=version==external_tier_payload_version;
  const uint32_t layout=external ? reader.u32() : uint32_t(TieredQTierRows::suffix);
  if (layout>uint32_t(TieredQTierRows::suffix)) bad("invalid tier layout");
  if (external) version=reader.u32();
  auto index=version==multi_manifold_payload_version ? read_multi_manifold(std::move(model),reader,std::move(added))
                                                     : read_lists(std::move(model),reader,version,std::move(added));
  if (index.external_fine_ && !external) bad("missing IVF tier layout");
  index.external_fine_=external;
  index.tier_rows_=TieredQTierRows(layout);
  index.reset_live_rows();
  if (added_tier.size()!=(external ? product(index.added_.count(),index.tier_bytes_per_vector()) : 0)) bad("invalid added tier rows");
  index.added_tier_=std::move(added_tier);
  index.tier_file_=std::move(tier_file);
  index.tier_order_=TieredQTierOrder(tier_order);
  if (!live) return index;
  if (!index.size_) {
    index.target_prefix_bits_=prefix_bits;
    index.max_prefix_width_=prefix_width;
    if (index.codec().manifolds()==1)
      index.documents_=external ? TieredQIndex::make_external_fine(index.codec(),prefix_bits,prefix_width)
                                : TieredQIndex::make_list_storage(index.codec(),prefix_bits,prefix_width);
  }
  if (live->rows()!=index.size_) bad("row ids do not match the index");
  index.live_=std::move(*live);
  index.set_live_documents();
  return index;
}

void TieredQIVFIndex::adopt_added_rows(tieredq_detail::AddedRows added) {
  std::vector<uint8_t> storages(lists());
  std::vector<size_t> built(codec().manifolds(),0);
  for (size_t list=0;list<lists();++list) {
    storages[list]=uint8_t(storage_of(list));
    built[storages[list]]+=list_rows_[list];
  }
  if (built.size()==1) built[0]=aligned(built[0]);
  added.validate(size_,built,storages);
  searchable_rows_=list_rows_;
  for (size_t list=0;list<lists();++list) searchable_rows_[list]+=added.list_rows()[list];
  size_+=added.count();
  added_=std::move(added);
}

// Reads the list section into an index built from the payload's model and validates it.
template<class Reader>
TieredQIVFIndex TieredQIVFIndex::read_lists(TieredQ model,Reader& reader,uint32_t version,
                                            tieredq_detail::AddedRows added) {
  if (version!=packed_payload_version) bad("unsupported IVF payload version");
  const uint32_t lists=reader.u32(),coarse=reader.u32();
  if (coarse>1 || (!coarse && lists!=model.config().num_centroids) || !lists) bad("invalid IVF list count");
  const uint64_t seed=coarse ? reader.u64() : 0;
  const uint32_t trained=coarse ? reader.u32() : 0;
  if (trained>1) bad("invalid IVF coarse flag");
  const uint32_t input_space=coarse ? reader.u32() : 0;
  if (input_space!=uint32_t(coarse && model.config().metric==TieredQMetric::l2)) bad("invalid IVF coarse space");
  TieredQIVFIndex index(std::move(model),coarse ? lists : 0,seed);
  index.router_config_.reset();  // loaded indexes keep the router (and config) they were saved with, or none
  if (trained) {
    const size_t dimensions=index.coarse_dimensions();
    std::vector<float> centroids(product(lists,dimensions));
    tieredq_detail::read_f32_array(reader,centroids.data(),centroids.size());
    index.coarse_=std::make_shared<const CoarseQuantizer>(CoarseQuantizer::from(centroids,lists,dimensions));
    index.fixed_lists_=true;
  }
  index.size_=size_t(reader.u64());
  size_t begin=0;
  for (size_t list=0;list<lists;++list) {
    index.list_begin_[list]=reader.u32();index.list_rows_[list]=reader.u32();
    if (index.list_begin_[list]!=begin) bad("invalid IVF list offsets");
    begin+=index.list_rows_[list];
  }
  if (begin!=index.size_) bad("invalid IVF list sizes");
  size_t stored=aligned(begin);
  const uint64_t words=reader.u64();
  if (words>reader.remaining()/sizeof(uint64_t)) bad("truncated IVF ids");
  std::vector<uint64_t> stream(words);
  for (auto& word:stream) word=reader.u64();
  index.ids_=tieredq_detail::EliasFanoLists::decode(index.list_rows_,std::move(stream));
  if (!added.empty()) {
    index.adopt_added_rows(std::move(added));
    stored=index.added_.documents(0);
  }
  const uint32_t configured=reader.u32();
  if (configured>1 || (configured && !coarse)) bad("invalid IVF router section");
  if (configured) index.read_router(reader);
  index.documents_.read_fast_payload(reader,stored,!coarse);
  index.documents_.refit_prefix();  // files from before #54 share the full code's metadata
  index.external_fine_=index.documents_.is_external_fine();
  index.target_prefix_bits_=index.documents_.target_prefix_bits_;
  return index;
}

template<class Reader>
void TieredQIVFIndex::read_router(Reader& reader) {
  router_config_=std::make_shared<const TieredQRouterConfig>(CoarseRouter::read_config(reader));
  const uint32_t built=reader.u32();
  if (built>1 || (built && (!coarse_ || !size_))) bad("invalid IVF router flag");
  if (!built) return;
  const uint64_t length=reader.u64();
  if (length>reader.remaining()) bad("truncated IVF router");
  std::vector<uint8_t> bytes(length);
  reader.bytes(bytes.data(),bytes.size());
  router_=std::make_shared<const CoarseRouter>(CoarseRouter::deserialize(*coarse_,searchable_rows(),*router_config_,bytes));
}

TieredQIVFIndex TieredQIVFIndex::deserialize(const std::vector<uint8_t>& bytes,const std::string& tier_path) {
  tieredq_detail::Reader reader{bytes};
  const uint64_t model_length=reader.u64();
  reject_nested_payload(uint32_t(model_length),uint32_t(model_length>>32));
  if (model_length>reader.remaining()) bad("truncated IVF model");
  std::vector<uint8_t> model(model_length);
  reader.bytes(model.data(),model.size());
  auto index=read_payload(TieredQ::deserialize(model),reader);
  index.attach_saved_tier({},tier_path);
  return index;
}

void TieredQIVFIndex::save(const std::string& path) const {
  tieredq_detail::Writer writer;
  write_payload(writer);
  tieredq_detail::save_file(path,codec().serialize(),writer.data,container_rows(),
                            tieredq_detail::ivf_index_file_kind);
}

TieredQIVFIndex TieredQIVFIndex::load(const std::string& path,const std::string& tier_path) {
  if (std::ifstream file(path,std::ios::binary); file) {
    std::vector<uint8_t> head(2*sizeof(uint32_t));
    if (file.read(reinterpret_cast<char*>(head.data()),std::streamsize(head.size()))) {
      tieredq_detail::Reader reader{head};
      const uint32_t version=reader.u32();
      reject_nested_payload(version,reader.u32());
    }
  }
  auto loaded=read_container(tieredq_detail::open_file(path,tieredq_detail::ivf_index_file_kind));
  loaded.attach_saved_tier(path,tier_path);
  tieredq_detail::release_freed_heap();
  return loaded;
}

std::vector<uint8_t> TieredQIVFIndex::save_bytes() const {
  tieredq_detail::Writer writer;
  write_payload(writer);
  return tieredq_detail::container_bytes(codec().serialize(),writer.data,container_rows(),tieredq_detail::ivf_index_file_kind);
}

TieredQIVFIndex TieredQIVFIndex::load_bytes(const std::vector<uint8_t>& bytes,const std::string& tier_path) {
  if (!tieredq_detail::has_container_magic(bytes)) return deserialize(bytes,tier_path);
  auto loaded=read_container(tieredq_detail::open_bytes(bytes,tieredq_detail::ivf_index_file_kind));
  loaded.attach_saved_tier({},tier_path);
  return loaded;
}

size_t TieredQIVFIndex::container_rows() const { return codec().manifolds()>1 ? size_ : stored_documents(); }

TieredQIVFIndex TieredQIVFIndex::read_container(tieredq_detail::OpenFile file) {
  tieredq_detail::StreamReader reader(*file.in,size_t(file.header.payload_length));
  auto parse=[&] {
    auto model=TieredQ::deserialize(file.model);
    file.model=std::vector<uint8_t>();
    auto index=read_payload(std::move(model),reader);
    if (index.container_rows()!=file.header.rows) bad("IVF row count mismatch");
    return index;
  };
  try {
    auto index=parse();
    if (!reader.verify(file.header.payload_hash)) bad("checksum mismatch");
    return index;
  } catch (...) {
    if (!reader.verify(file.header.payload_hash)) bad("checksum mismatch");
    throw;
  }
}
} // namespace tq
