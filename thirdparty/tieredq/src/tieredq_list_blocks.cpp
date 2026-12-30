// TieredQListBlocks: rows laid out in caller blocks and scanned in place. Rows are written and read straight at their
// block addresses; only the scan points a FastScanCache at the block, because the fast kernels read one.
#include "tieredq/tieredq_list_blocks.h"
#include "tieredq_decode.h"
#include "tieredq_encode.h"
#include "tieredq_fast_fine.h"
#include "tieredq_list_prefix.h"
#include "tieredq_fast_rows.h"
#include "tieredq_fast_scan.h"
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <utility>

namespace tq {
using namespace tieredq_detail;
namespace {
static_assert(TieredQListBlocks::capacity_granularity==lookup_vector_docs);
static_assert(TieredQListBlocks::fine_read_slack==tieredq_detail::fine_read_slack);

// Kernels load whole chunks, which may run past a short last run.
constexpr size_t block_read_slack=lookup_chunk_docs;
constexpr size_t metadata_bytes=2*sizeof(uint16_t)+sizeof(uint8_t);

struct BlockLayout {
  size_t capacity,pairs,whole_runs,tail_slots,codes_offset;
  BlockLayout(size_t capacity,size_t pairs)
      : capacity(capacity),pairs(pairs),whole_runs(capacity/lookup_block_docs),tail_slots(capacity%lookup_block_docs),
        codes_offset((capacity*metadata_bytes+TieredQListBlocks::alignment-1)/TieredQListBlocks::alignment*
                     TieredQListBlocks::alignment) {
    if (capacity%TieredQListBlocks::capacity_granularity) bad("block capacity must be a multiple of 16");
  }
  size_t bytes() const { return capacity ? codes_offset+capacity*pairs+block_read_slack : 0; }
  size_t correction_offset() const { return capacity*sizeof(uint16_t); }
  size_t centroid_offset() const { return 2*capacity*sizeof(uint16_t); }
  size_t run_offset(size_t run) const { return codes_offset+run*lookup_block_docs*pairs; }
  size_t run_stride(size_t run) const { return run==whole_runs ? tail_slots : lookup_block_docs; }
  // A slot's first pair byte; the others follow run_stride() apart.
  size_t code_offset(size_t slot) const { return run_offset(slot/lookup_block_docs)+slot%lookup_block_docs; }
};

void write_metadata(const BlockLayout& layout,size_t code_bytes,const uint8_t* row,uint8_t* block,size_t slot) {
  const Layout fields{code_bytes};
  std::memcpy(block+slot*sizeof(uint16_t),row+fields.factor_offset(),sizeof(uint16_t));
  std::memcpy(block+layout.correction_offset()+slot*sizeof(uint16_t),row+fields.correction_offset(),sizeof(uint16_t));
  block[layout.centroid_offset()+slot]=row[fields.centroid_offset()];
}
void read_metadata(const BlockLayout& layout,size_t code_bytes,const uint8_t* block,size_t slot,uint8_t* row) {
  const Layout fields{code_bytes};
  std::memcpy(row+fields.factor_offset(),block+slot*sizeof(uint16_t),sizeof(uint16_t));
  std::memcpy(row+fields.correction_offset(),block+layout.correction_offset()+slot*sizeof(uint16_t),sizeof(uint16_t));
  row[fields.centroid_offset()]=block[layout.centroid_offset()+slot];
}

// Points view, a copy of the scan layout, at a caller's block.
void borrow(FastScanCache& view,const uint8_t* block,size_t capacity) {
  auto& lookup=*view.lookup;
  const BlockLayout layout(capacity,lookup.pairs());
  view.count=capacity;
  view.blocks=layout.whole_runs+(layout.tail_slots!=0);
  view.factor.borrow(reinterpret_cast<const uint16_t*>(block),capacity);
  view.correction.borrow(reinterpret_cast<const uint16_t*>(block+layout.correction_offset()),capacity);
  view.centroid.borrow(block+layout.centroid_offset(),capacity);
  lookup.codes.borrow(block+layout.codes_offset,capacity*layout.pairs);
  lookup.tail_block=layout.tail_slots ? layout.whole_runs : SIZE_MAX;
  lookup.tail_docs=layout.tail_slots;
}

// The kernel picked for this CPU and its query tables, whose type depends on that kernel.
struct Kernel {
  virtual ~Kernel()=default;
  virtual void prepare(const FastScanCache& view,const TieredQ& codec,const TieredQQuery& weights)=0;
  virtual void scan(size_t rows,float* scores) const=0;
};
template<class Prepared,class Scan>
struct TypedKernel final : Kernel {
  TypedKernel(Prepared prepared,Scan scan) : prepared_(std::move(prepared)),scan_(std::move(scan)) {}
  void prepare(const FastScanCache& view,const TieredQ&,const TieredQQuery& weights) override {
    prepared_[0].lookup=fast_lookup_query(*view.lookup,fast_query_output(view,weights));
  }
  void scan(size_t rows,float* scores) const override { scan_(prepared_.data(),1,0,rows,scores,rows); }
 private:
  Prepared prepared_;
  Scan scan_;
};
std::unique_ptr<Kernel> make_kernel(const FastScanCache& view,const TieredQ& codec,const TieredQQuery& weights) {
  std::unique_ptr<Kernel> kernel;
  with_fast_scan(view,codec,nullptr,1,[&](auto&& prepared,size_t,auto scan) {
    using Prepared=std::decay_t<decltype(prepared)>;
    kernel=std::make_unique<TypedKernel<Prepared,decltype(scan)>>(std::move(prepared),std::move(scan));
  },&weights);
  return kernel;
}
} // namespace

TieredQListBlocks::TieredQListBlocks(const TieredQ& codec,uint32_t prefix_bits) : codec_(codec) {
  if (codec_.manifolds()>1) bad("list blocks take a codec of one manifold");
  ListPrefix plan;
  if (prefix_bits && codec_.config_.metric==TieredQMetric::l2) {
    plan.pieces=FastFine::plan_split_pieces(codec_.tiers_,codec_.levels_,codec_.sigma_,codec_.config_,
                                            codec_.has_query_decoder(),prefix_bits);
    if (std::none_of(plan.pieces.begin(),plan.pieces.end(),[](const auto& piece) { return piece.prefix_bits>0; }))
      bad("prefix_bits must leave a prefix and a suffix of the code");
  } else if (prefix_bits) {
    if (prefix_bits<codec_.config_.code_bits)
      plan=plan_list_prefix(codec_.tiers_,tier_variances(codec_.tiers_,codec_.sigma_),codec_.levels_,codec_.config_,prefix_bits);
    if (plan.books.empty()) bad("prefix_bits must leave a prefix and a suffix of the code");
  } else {
    const auto widths=FastFine::plan_split_prefix(codec_.tiers_,codec_.levels_,codec_.sigma_,codec_.config_,
                                                  codec_.has_query_decoder());
    for (size_t i=0;i<widths.size();++i) plan.pieces.push_back({uint32_t(i),codec_.tiers_[i].dimensions,widths[i]});
  }
  if (!plan.pieces.empty()) {
    size_t fine_bytes=0;
    auto tiers=FastFine::layout_pieces(codec_.tiers_,plan.pieces,fine_bytes);
    if (!fine_bytes) bad("prefix_bits must leave a prefix and a suffix of the code");
    const double residual=FastFine::compute_prefix_residual(tiers,codec_.levels_,codec_.sigma_);
    if (plan.books.empty()) plan.books=FastFine::build_prefix_books(tiers,codec_.levels_);
    auto prefix=codec_.prefix_view(FastFine::prefix_tiers(tiers));
    fine_=std::make_shared<const FastFine>(
        FastFine{std::move(prefix),std::move(tiers),fine_bytes,nullptr,plan.books,residual,/*refitted=*/true});
  }
  const TieredQ& scan=scan_codec();
  if (!fast_lookup_supported(scan.tiers_)) bad("unsupported fast lookup tiers");
  auto projection=build_fast_query_projection(scan.model_dimensions(),FastQueryBasis::from(scan),scan.mean_);
  geometry_=build_fast_lookup_cache(scan.levels_,scan.tiers_,std::move(projection),0,scan.bytes_per_vector(),
                                    scan.code_bytes(),scan.config_.num_centroids,nullptr,false,std::move(plan.books));
  reader_=std::make_shared<const FastRowReader>(*geometry_,scan.coded_dimensions(),scan.code_bytes(),scan.bytes_per_vector());
}

const TieredQ& TieredQListBlocks::scan_codec() const { return fine_ ? fine_->prefix : codec_; }
size_t TieredQListBlocks::block_bytes(size_t capacity) const { return BlockLayout(capacity,geometry_->lookup->pairs()).bytes(); }
size_t TieredQListBlocks::fine_bytes() const { return fine_ ? fine_->fine_row_bytes() : 0; }
size_t TieredQListBlocks::scan_row_bytes() const { return scan_codec().bytes_per_vector(); }
uint32_t TieredQListBlocks::scan_bits() const { return scan_codec().config_.code_bits; }
size_t TieredQListBlocks::candidate_depth(size_t k,size_t rows) const { return fine_ ? fine_->candidate_depth(k,rows) : k; }

void TieredQListBlocks::write_row(uint8_t* block,uint8_t* fine,size_t capacity,size_t slot,const uint8_t* row) const {
  if (!fine_) return write_scan_row(block,capacity,slot,row);
  thread_local std::vector<uint8_t> scan_row;
  scan_row.resize(scan_row_bytes());
  split_rows(row,1,scan_row.data(),fine+slot*fine_bytes());
  write_scan_row(block,capacity,slot,scan_row.data());
}
void TieredQListBlocks::read_rows(const uint8_t* block,const uint8_t* fine,size_t capacity,const uint32_t* slots,
                                  size_t count,uint8_t* rows) const {
  if (!fine_) return read_scan_rows(block,capacity,slots,count,rows);
  const size_t stride=fine_bytes();
  std::vector<uint8_t> scan_rows(product(count,scan_row_bytes())),fine_rows(product(count,stride));
  read_scan_rows(block,capacity,slots,count,scan_rows.data());
  for (size_t i=0;i<count;++i) std::memcpy(fine_rows.data()+i*stride,fine+size_t(slots[i])*stride,stride);
  fine_->join(codec_,scan_rows.data(),fine_rows.data(),count,rows);
}

void TieredQListBlocks::split_rows(const uint8_t* rows,size_t count,uint8_t* scan_rows,uint8_t* fine_rows) const {
  if (!fine_) { std::copy_n(rows,product(count,codec_.bytes_per_vector()),scan_rows); return; }
  const auto& encoder=codec_.encoder_->get([&] { return codec_.build_encoder(); });
  const FastFine::PrefixRefit refit{codec_.levels_,codec_.sigma_,encoder.centroid_projections,encoder.projection_stride()};
  fine_->split(codec_,rows,count,scan_rows,fine_rows,0,&refit);
}
void TieredQListBlocks::write_scan_rows(uint8_t* block,size_t capacity,const uint8_t* scan_rows,size_t count) const {
  if (count>capacity) bad("more rows than the block's capacity");
  const auto& lookup=*geometry_->lookup;
  const BlockLayout layout(capacity,lookup.pairs());
  std::fill_n(block,layout.bytes(),uint8_t(0));
  const size_t stride=scan_row_bytes(),code_bytes=scan_codec().code_bytes();
  for (size_t slot=0;slot<count;++slot) write_metadata(layout,code_bytes,scan_rows+slot*stride,block,slot);
  const auto packers=lookup_packers(lookup);
  for (size_t run=0,first=0;first<count;++run,first+=lookup_block_docs)
    pack_lookup_block(packers,scan_rows+first*stride,stride,std::min(lookup_block_docs,count-first),
                      block+layout.run_offset(run),layout.run_stride(run));
}
void TieredQListBlocks::write_scan_row(uint8_t* block,size_t capacity,size_t slot,const uint8_t* scan_row) const {
  if (slot>=capacity) bad("slot past the block's capacity");
  const auto& lookup=*geometry_->lookup;
  const BlockLayout layout(capacity,lookup.pairs());
  write_metadata(layout,scan_codec().code_bytes(),scan_row,block,slot);
  uint8_t* pair=block+layout.code_offset(slot);
  const size_t step=layout.run_stride(slot/lookup_block_docs),groups=lookup.groups.size();
  for (size_t g=0;g<groups;g+=lookup_pair_groups,pair+=step) {
    const uint32_t low=lookup_group_code(lookup,lookup.groups[g],scan_row);
    const uint32_t high=g+1<groups ? lookup_group_code(lookup,lookup.groups[g+1],scan_row) : 0;
    *pair=uint8_t(low|high<<lookup_code_bits);
  }
}
void TieredQListBlocks::read_scan_rows(const uint8_t* block,size_t capacity,const uint32_t* slots,size_t count,
                                       uint8_t* scan_rows) const {
  if (!count) return;
  const BlockLayout layout(capacity,geometry_->lookup->pairs());
  reader_->read_codes(layout.pairs,count,[&](size_t i) {
    return FastRowReader::StoredCode{block+layout.code_offset(slots[i]),layout.run_stride(slots[i]/lookup_block_docs)};
  },scan_rows);
  const size_t stride=scan_row_bytes(),code_bytes=scan_codec().code_bytes();
  for (size_t i=0;i<count;++i) read_metadata(layout,code_bytes,block,slots[i],scan_rows+i*stride);
}
void TieredQListBlocks::decode_scan_rows(const uint8_t* scan_rows,size_t count,float* rows) const {
  if (!fine_) return codec_.decode(scan_rows,count,rows);
  codec_.decode_rows({scan_rows,scan_row_bytes(),scan_codec().code_bytes(),0,nullptr,count,rows,nullptr,
                      &fine_->prefix.tiers_,&fine_->prefix_books},TieredQReconstruction::codes);
}

struct TieredQListBlocks::Scanner::State {
  const TieredQListBlocks* blocks;
  std::shared_ptr<FastScanCache> view;  // stays at one address: the kernel refers to it
  std::unique_ptr<Kernel> kernel;       // made by the first query
  TieredQQuery weights;
  std::pair<double,double> score_map{1.0,0.0};
  const uint8_t* block=nullptr;         // last scored
  size_t capacity=0;
  std::vector<uint8_t> scan_rows;
  std::vector<const uint8_t*> fine_rows;
  std::vector<float> scratch;
  void map_scores(float* scores,size_t count) const {
    const auto [scale,offset]=score_map;
    if (scale==1 && offset==0) return;
    for (size_t i=0;i<count;++i) scores[i]=float(scale*scores[i]+offset);
  }
};
TieredQListBlocks::Scanner::Scanner(const TieredQListBlocks& blocks) : state_(std::make_unique<State>()) {
  state_->blocks=&blocks;
  state_->view=copy_fast_storage(*blocks.geometry_);
}
TieredQListBlocks::Scanner::~Scanner()=default;
TieredQListBlocks::Scanner::Scanner(Scanner&&) noexcept=default;
TieredQListBlocks::Scanner& TieredQListBlocks::Scanner::operator=(Scanner&&) noexcept=default;

void TieredQListBlocks::Scanner::set_query(const float* query) {
  auto& s=*state_;
  const TieredQ& codec=s.blocks->codec_;
  // The prefix shares the codec's projection, so these weights serve the scan and the rescoring.
  s.weights=codec.query_weights(query);
  s.score_map=codec.score_map(query);
  if (s.kernel) s.kernel->prepare(*s.view,s.blocks->scan_codec(),s.weights);
  else s.kernel=make_kernel(*s.view,s.blocks->scan_codec(),s.weights);
}
void TieredQListBlocks::Scanner::score(const uint8_t* block,size_t capacity,size_t live,float* scores) {
  auto& s=*state_;
  if (!s.kernel) bad("scan without a query");
  if (live>capacity) bad("more live rows than the block's capacity");
  s.block=block; s.capacity=capacity;
  if (!live) return;
  borrow(*s.view,block,capacity);
  s.kernel->scan(live,scores);
  s.map_scores(scores,live);
}
void TieredQListBlocks::Scanner::rescore(const uint8_t* fine,const uint32_t* slots,size_t count,float* scores) {
  if (!count) return;
  auto& s=*state_;
  const size_t stride=s.blocks->fine_bytes();
  s.scan_rows.resize(product(count,s.blocks->scan_row_bytes())+tieredq_detail::fine_read_slack);
  s.blocks->read_scan_rows(s.block,s.capacity,slots,count,s.scan_rows.data());
  s.fine_rows.resize(count); s.scratch.resize(count);
  for (size_t i=0;i<count;++i) s.fine_rows[i]=fine+size_t(slots[i])*stride;
  rescore_rows(s.scan_rows.data(),s.fine_rows.data(),count,s.scratch.data());
  for (size_t i=0;i<count;++i) scores[slots[i]]=s.scratch[i];
}
void TieredQListBlocks::Scanner::rescore_rows(const uint8_t* scan_rows,const uint8_t* const* fine_rows,size_t count,
                                             float* scores) {
  auto& s=*state_;
  const auto& fine=s.blocks->fine_;
  if (!s.kernel) bad("rescoring without a query");
  if (!fine) bad("rescoring needs split codes");
  const size_t stride=s.blocks->scan_row_bytes(),centroid_offset=Layout{fine->prefix.code_bytes()}.centroid_offset();
  const auto scan_row=[&](size_t i) { return scan_rows+i*stride; };
  const auto fine_row=[&](size_t i) { return fine_rows[i]; };
  fine->for_each_dot(s.blocks->codec_.levels_,s.weights.weights.data(),count,scan_row,fine_row,[&](size_t i,float dot) {
    const uint8_t centroid=scan_row(i)[centroid_offset];
    const uint8_t* metadata=fine->full_metadata(scan_row(i),fine_row(i));
    scores[i]=s.weights.centroid_scores[centroid]+s.weights.correction_weights[centroid]*FastFine::full_correction(metadata)+
        FastFine::full_factor(metadata)*dot;
  });
  s.map_scores(scores,count);
}
} // namespace tq
