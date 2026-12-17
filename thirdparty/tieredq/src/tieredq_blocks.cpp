// TieredQFastBlocks: fast storage serialized into caller blocks and scanned in place through borrowed views.
// Block layout for count documents, padded to the format's block granularity (16 documents; nibble lookups keep
// 256-document blocks and end on a tail block rounded to 16 documents):
//   factor u16[padded] | correction u16[padded] | centroid u8[padded] | 64-byte aligned codes | read slack
// A partly filled block keeps the layout of its capacity: scans borrow that geometry and score the first `live` slots,
// and write_row places a slot by the same shape.
#include "tieredq/tieredq_blocks.h"
#include "tieredq_fast_scan.h"
#include "tieredq_fast_rows.h"
#include "tieredq_fast_fine.h"
#include "tieredq_fast_tile.h"
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::FastScanCache;
namespace {
constexpr uint32_t lookup_format_flag = 2, levels_format_flag = 1, format_level_shift = 8, format_flags = 0xff;
// Vector loads of the last pair row may run up to one 64-document chunk past a short tail.
constexpr size_t read_slack = tieredq_detail::lookup_chunk_docs;

size_t round_up(size_t value, size_t multiple) { return (value + multiple - 1) / multiple * multiple; }

// Nibble lookups: the flag alone (their tables carry no level range); levels and code words: range << 8 | flag.
uint32_t format_of(const FastScanCache& cache) {
  return cache.lookup ? lookup_format_flag : uint32_t(cache.level_max) << format_level_shift | levels_format_flag;
}

struct Shape {
  size_t blocks = 0, padded = 0, tail_block = SIZE_MAX, tail_docs = 0, code_offset = 0, code_bytes = 0, total = 0;
};

Shape shape_of(const FastScanCache& geometry, size_t count) {
  using namespace tieredq_detail;
  Shape s;
  if (geometry.lookup) {
    const size_t full = count / lookup_block_docs, rest = count % lookup_block_docs;
    s.blocks = full + (rest ? 1 : 0);
    s.tail_docs = round_up(rest, lookup_vector_docs);
    if (rest) s.tail_block = full;
    s.padded = full * lookup_block_docs + s.tail_docs;
    s.code_bytes = s.padded * geometry.lookup->pairs();
  } else {
    s.blocks = (count + fast_scan_block_docs - 1) / fast_scan_block_docs;
    s.padded = s.blocks * fast_scan_block_docs;
    s.code_bytes = s.blocks * geometry.level_block_bytes();
  }
  s.code_offset = round_up(s.padded * (2 * sizeof(uint16_t) + sizeof(uint8_t)), TieredQFastBlocks::alignment);
  s.total = s.code_offset + s.code_bytes + read_slack;
  return s;
}

// Points view (a copy of the format's geometry) at count documents of block.
void borrow(FastScanCache& view, const uint8_t* block, size_t count) {
  const Shape s = shape_of(view, count);
  view.count = count; view.blocks = s.blocks;
  const auto* halves = reinterpret_cast<const uint16_t*>(block);
  view.factor.borrow(halves, s.padded);
  view.correction.borrow(halves + s.padded, s.padded);
  view.centroid.borrow(block + s.padded * 2 * sizeof(uint16_t), s.padded);
  if (view.lookup) {
    view.lookup->codes.borrow(block + s.code_offset, s.code_bytes);
    view.lookup->tail_block = s.tail_block; view.lookup->tail_docs = s.tail_docs;
  } else {
    view.levels.borrow(reinterpret_cast<const int8_t*>(block + s.code_offset), s.code_bytes);
  }
}
}  // namespace

namespace { size_t chunk_alignment(const FastScanCache& geometry); }

struct TieredQFastBlocks::Scanner::Impl {
  virtual ~Impl() = default;
  virtual void score(const uint8_t* block, size_t count, float* scores) = 0;
  virtual void score(const uint8_t* block, size_t capacity, size_t live, float* scores) = 0;
  virtual void score_range(const uint8_t* block, size_t capacity, size_t first, size_t count, float* scores) = 0;
  // New query tables over the same scan view (model_query in model space, or the caller's weights).
  virtual void prepare(const TieredQ& codec, const float* model_query, const TieredQQuery* weights) = 0;
  const FastScanCache* origin = nullptr;  // the TieredQFastBlocks geometry the view copies
};

namespace {
template<class Prepared, class Scan>
struct TypedScanner final : TieredQFastBlocks::Scanner::Impl {
  TypedScanner(std::unique_ptr<FastScanCache> view, Prepared prepared, Scan scan)
      : view_(std::move(view)), prepared_(std::move(prepared)), scan_(std::move(scan)) {}
  // Preparation reads only the view's geometry (projection, groups, level ranges), never the borrowed block, and the
  // backend is fixed per geometry, so it yields this scanner's Prepared type again.
  void prepare(const TieredQ& codec, const float* model_query, const TieredQQuery* weights) override {
    tieredq_detail::with_fast_scan(*view_, codec, model_query, 1, [&](auto&& prepared, size_t, auto) {
      if constexpr (std::is_same_v<std::decay_t<decltype(prepared)>, Prepared>) prepared_ = std::move(prepared);
      else bad("fast block scanner backend changed");
    }, weights);
  }
  void score(const uint8_t* block, size_t count, float* scores) override { scan(block, count, count, scores); }
  void score(const uint8_t* block, size_t capacity, size_t live, float* scores) override {
    if (live > capacity) bad("block live count exceeds its capacity");
    scan(block, capacity, live, scores);
  }
  void score_range(const uint8_t* block, size_t capacity, size_t first, size_t count, float* scores) override {
    if (first + count > capacity) bad("block range exceeds its capacity");
    if (!count) return;
    if (!block || !scores) bad("null block buffer");
    borrow(*view_, block, capacity);
    // Kernels read whole vectors of documents from an aligned start (levels: a 16-document block, lookups: a 64-document
    // chunk), so the scan starts there and the lead-in scores are dropped; padding lanes land in scratch.
    const size_t align = chunk_alignment(*view_);
    const size_t begin = first / align * align, lead = first - begin;
    scratch_.resize(lead + count + 2 * align);
    scan_(prepared_.data(), 1, begin, lead + count, scratch_.data(), scratch_.size());
    std::copy_n(scratch_.data() + lead, count, scores);
  }
  // Scores documents [0, scored) of a block laid out for count documents.
  void scan(const uint8_t* block, size_t count, size_t scored, float* scores) {
    if (!scored) return;
    if (!block || !scores) bad("null block buffer");
    borrow(*view_, block, count);
    // Kernels score whole vectors of documents; padding lanes land in scratch.
    scratch_.resize(view_->blocks * (view_->lookup ? tieredq_detail::lookup_block_docs : tieredq_detail::fast_scan_block_docs));
    scan_(prepared_.data(), 1, 0, scored, scratch_.data(), scratch_.size());
    std::copy_n(scratch_.data(), scored, scores);
  }
  std::unique_ptr<FastScanCache> view_;  // heap address stays fixed: scan_ refers to it
  Prepared prepared_;
  Scan scan_;
  std::vector<float> scratch_;
};
}  // namespace

TieredQFastBlocks::Scanner::Scanner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TieredQFastBlocks::Scanner::~Scanner() = default;
TieredQFastBlocks::Scanner::Scanner(Scanner&&) noexcept = default;
TieredQFastBlocks::Scanner& TieredQFastBlocks::Scanner::operator=(Scanner&&) noexcept = default;
void TieredQFastBlocks::Scanner::score(const uint8_t* block, size_t count, float* scores) { impl_->score(block, count, scores); }
void TieredQFastBlocks::Scanner::score(const uint8_t* block, size_t capacity, size_t live, float* scores) {
  impl_->score(block, capacity, live, scores);
}
void TieredQFastBlocks::Scanner::score_range(const uint8_t* block, size_t capacity, size_t first, size_t count, float* scores) {
  impl_->score_range(block, capacity, first, count, scores);
}

std::shared_ptr<const tieredq_detail::FastRowReader> TieredQFastBlocks::make_reader(const TieredQ& codec, const FastScanCache& geometry) {
  return std::make_shared<const tieredq_detail::FastRowReader>(geometry, codec.levels_, codec.tiers_, codec.coded_dimensions(),
                                                               codec.code_bytes(), codec.bytes_per_vector());
}

std::shared_ptr<const tieredq_detail::FastTileWriter> TieredQFastBlocks::make_writer(
    const TieredQ& codec, const std::shared_ptr<const FastScanCache>& geometry) {
  return std::make_shared<const tieredq_detail::FastTileWriter>(geometry, codec.levels_, codec.tiers_, codec.code_bytes(),
      codec.config().num_centroids);
}

std::shared_ptr<const tieredq_detail::FastFine> TieredQFastBlocks::make_fine(const TieredQ& model) {
  if (!model.fast_prefix_bits()) return nullptr;
  size_t fine_bytes = 0;
  auto tiers = tieredq_detail::FastFine::layout(model.tiers_, model.fast_prefix_bits(), fine_bytes);
  auto prefix = model.prefix_view(tieredq_detail::FastFine::prefix_tiers(tiers));
  return std::make_shared<const tieredq_detail::FastFine>(
      tieredq_detail::FastFine{std::move(prefix), std::move(tiers), fine_bytes, nullptr});
}

TieredQFastBlocks::TieredQFastBlocks(const TieredQ& codec)
    : model_(codec), fine_(make_fine(model_)), codec_(fine_ ? fine_->prefix : model_) {
  if (codec_.manifolds() > 1) bad("TieredQFastBlocks expects a single-manifold codec; pass codec.manifold(m) per manifold");
  const TieredQIndex index(codec_, TieredQIndexMode::full);
  empty_ = index.make_fast_storage(nullptr, 0, false);
  format_ = format_of(*empty_);
  reader_ = make_reader(codec_, *empty_);
  writer_ = make_writer(codec_, empty_);
}

TieredQFastBlocks::TieredQFastBlocks(const TieredQ& codec, uint32_t format)
    : model_(codec), fine_(make_fine(model_)), codec_(fine_ ? fine_->prefix : model_), format_(format) {
  if (codec_.manifolds() > 1) bad("TieredQFastBlocks expects a single-manifold codec; pass codec.manifold(m) per manifold");
  using namespace tieredq_detail;
  const bool lookup = (format & format_flags) == lookup_format_flag;
  const int level_max = int(format >> format_level_shift);
  if (!lookup && (format & format_flags) != levels_format_flag) bad("unknown fast block format");
  if (lookup ? !(fast_lookup_supported(codec_.tiers_, codec_.levels_) && level_max == 0) :
      level_max == fast_code_lookup_levels ? !fast_code_lookup_supported(codec_.tiers_) :
      level_max != x86_fast_level_max && level_max != arm_fast_level_max)
    bad("fast block format does not fit this model");
  const TieredQIndex index(codec_, TieredQIndexMode::full);
  empty_ = index.make_fast_storage(nullptr, 0, lookup, lookup ? x86_fast_level_max : level_max, false);
  if (!empty_->lookup && !empty_->code_lookup())
    for (const auto& codes : fast_rows::level_inverse(*empty_, codec_.levels_, codec_.tiers_))
      for (int16_t code : codes) if (code == fast_rows::ambiguous_code) bad("fast block levels cannot identify this model's codes");
  reader_ = make_reader(codec_, *empty_);
  writer_ = make_writer(codec_, empty_);
}

size_t TieredQFastBlocks::block_bytes(size_t count) const { return shape_of(*empty_, count).total; }

namespace {
// Lookup chunks: 64 documents for AVX-512 kernels, 32 for AVX2 (tieredq_scan_int8_avx2.h); levels: 16-document blocks.
size_t chunk_alignment(const FastScanCache& geometry) {
  if (!geometry.lookup) return tieredq_detail::fast_scan_block_docs;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
  return wide ? tieredq_detail::lookup_chunk_docs : tieredq_detail::lookup_chunk_docs / 2;
#else
  return tieredq_detail::lookup_chunk_docs;
#endif
}
}  // namespace

size_t TieredQFastBlocks::range_alignment() const { return chunk_alignment(*empty_); }

size_t TieredQFastBlocks::fine_bytes() const { return fine_ ? fine_->fine_bytes : 0; }

size_t TieredQFastBlocks::fine_candidates(size_t k) {
  return tieredq_detail::fine_candidate_depth(k, std::numeric_limits<size_t>::max());
}

void TieredQFastBlocks::split(const uint8_t* model_rows, size_t count, uint8_t* rows, uint8_t* fine_rows) const {
  if (!fine_) {
    std::memcpy(rows, model_rows, count * model_.bytes_per_vector());
    return;
  }
  fine_->split(model_, model_rows, count, rows, fine_rows);
}

void TieredQFastBlocks::join(const uint8_t* rows, const uint8_t* fine_rows, size_t count, uint8_t* model_rows) const {
  const size_t model_stride = model_.bytes_per_vector(), model_code = model_.code_bytes();
  if (!fine_) {
    std::memcpy(model_rows, rows, count * model_stride);
    return;
  }
  using tieredq_detail::read_wide_code;
  const size_t stride = codec_.bytes_per_vector(), code = codec_.code_bytes();
  const auto& source = model_.tiers();
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* row = rows + i * stride;
    const uint8_t* fine = fine_rows + i * fine_->fine_bytes;
    uint8_t* out = model_rows + i * model_stride;
    std::memset(out, 0, model_code);
    for (size_t ti = 0; ti < fine_->tiers.size(); ++ti) {
      const auto& t = fine_->tiers[ti];
      const uint32_t prefix_bits = t.bits - t.fine_bits;
      for (uint32_t j = 0; j < t.dimensions && t.bits; ++j) {
        const uint32_t prefix = read_wide_code(row, t.prefix_offset + j * prefix_bits, prefix_bits);
        const uint32_t low = t.fine_bits ? read_wide_code(fine, t.fine_offset + j * t.fine_bits, t.fine_bits) : 0;
        tieredq_detail::write_code(out, source[ti].bit_offset + j * t.bits, t.bits, prefix << t.fine_bits | low);
      }
    }
    std::memcpy(out + model_code, row + code, model_stride - model_code);
  }
}

// TieredQIndex::score_fine on caller-held rows: the prefix view shares the model's projection, so the scan's weights
// also score the full-width codes.
void TieredQFastBlocks::score_fine(const TieredQQuery& weights, const uint8_t* const* rows, const uint8_t* const* fine_rows,
                                   size_t count, float* scores) const {
  if (!fine_) bad("score_fine needs a fine-tier model");
  check_weights(weights);
  const tieredq_detail::Layout layout{codec_.code_bytes()};
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* row = rows[i];
    const uint8_t centroid = row[codec_.code_bytes()];
    const float dot = fine_->dot(model_.levels_, row, fine_rows[i], weights.weights.data());
    scores[i] = weights.centroid_scores[centroid] + weights.correction_weights[centroid] * layout.correction(row) +
                layout.factor(row) * dot;
  }
}

void TieredQFastBlocks::write_row(uint8_t* block, size_t capacity, size_t slot, const uint8_t* row) const {
  if (!block || !row) bad("null block buffer");
  if (slot >= capacity) bad("block slot out of range");
  const Shape s = shape_of(*empty_, capacity);
  writer_->write(block, {s.padded, s.code_offset, s.tail_block, s.tail_docs}, slot, row);
}

size_t TieredQFastBlocks::slot_row_bytes() const { return writer_->slot_row_bytes(); }

void TieredQFastBlocks::encode_slot_rows(const uint8_t* rows, size_t count, uint8_t* slot_rows) const {
  if (!count) return;
  if (!rows || !slot_rows) bad("null slot row buffer");
  const Shape s = shape_of(*empty_, 1);
  std::vector<uint8_t> raw(s.total + alignment, 0);
  auto* probe = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw.data()) + alignment - 1) & ~uintptr_t(alignment - 1));
  const size_t stride = codec_.bytes_per_vector(), out = slot_row_bytes();
  for (size_t i = 0; i < count; ++i)
    writer_->encode_slot(rows + i * stride, {s.padded, s.code_offset, s.tail_block, s.tail_docs}, probe, slot_rows + i * out);
}

void TieredQFastBlocks::write_slot_row(uint8_t* block, size_t capacity, size_t slot, const uint8_t* slot_row) const {
  if (!block || !slot_row) bad("null block buffer");
  if (slot >= capacity) bad("block slot out of range");
  const Shape s = shape_of(*empty_, capacity);
  writer_->write_slot(block, {s.padded, s.code_offset, s.tail_block, s.tail_docs}, slot, slot_row);
}

void TieredQFastBlocks::pack(const uint8_t* rows, size_t count, uint8_t* block) const {
  using namespace tieredq_detail;
  if (!block) bad("null block buffer");
  const Shape s = shape_of(*empty_, count);
  std::memset(block, 0, s.total);
  if (!count) return;
  if (!rows) bad("null row buffer");
  const TieredQIndex index(codec_, TieredQIndexMode::full);
  const auto cache = index.make_fast_storage(rows, count, empty_->lookup != nullptr,
                                             empty_->lookup ? tieredq_detail::x86_fast_level_max : empty_->level_max, false);
  std::memcpy(block, cache->factor.data(), s.padded * sizeof(uint16_t));
  std::memcpy(block + s.padded * sizeof(uint16_t), cache->correction.data(), s.padded * sizeof(uint16_t));
  std::memcpy(block + s.padded * 2 * sizeof(uint16_t), cache->centroid.data(), s.padded);
  uint8_t* codes = block + s.code_offset;
  if (!cache->lookup) { std::memcpy(codes, cache->levels.data(), s.code_bytes); return; }
  // Whole 256-document blocks copy as they are; the tail keeps tail_docs of each pair row.
  const size_t pairs = cache->lookup->pairs(), whole = s.tail_block == SIZE_MAX ? s.blocks : s.tail_block;
  const uint8_t* source = cache->lookup->codes.data();
  std::memcpy(codes, source, whole * pairs * lookup_block_docs);
  if (s.tail_block == SIZE_MAX) return;
  const uint8_t* tail = source + whole * pairs * lookup_block_docs;
  uint8_t* out = codes + whole * pairs * lookup_block_docs;
  for (size_t pair = 0; pair < pairs; ++pair) std::memcpy(out + pair * s.tail_docs, tail + pair * lookup_block_docs, s.tail_docs);
}

void TieredQFastBlocks::unpack(const uint8_t* block, size_t count, uint8_t* rows) const {
  std::vector<uint32_t> docs(count); std::iota(docs.begin(), docs.end(), 0u);
  this->rows(block, count, docs.data(), count, rows);
}

void TieredQFastBlocks::rows(const uint8_t* block, size_t count, const uint32_t* documents, size_t n, uint8_t* rows) const {
  if (!n) return;
  if (!block || !documents || !rows) bad("null block buffer");
  for (size_t i = 0; i < n; ++i) if (documents[i] >= count) bad("block document out of range");
  // A per-thread copy of the geometry borrows the block's arrays; held geometry keeps its address from being reused.
  thread_local std::shared_ptr<FastScanCache> view;
  thread_local std::shared_ptr<const FastScanCache> view_of;
  if (view_of != empty_) { view = tieredq_detail::copy_fast_storage(*empty_); view_of = empty_; }
  borrow(*view, block, count);
  reader_->read(*view, documents, n, rows);
}

TieredQFastBlocks::Scanner TieredQFastBlocks::make_scanner(const float* model_query, const TieredQQuery* weights) const {
  auto view = std::unique_ptr<FastScanCache>(new FastScanCache(*tieredq_detail::copy_fast_storage(*empty_)));
  std::unique_ptr<Scanner::Impl> impl;
  FastScanCache& geometry = *view;
  tieredq_detail::with_fast_scan(geometry, codec_, model_query, 1, [&](auto&& prepared, size_t, auto scan) {
    using Typed = TypedScanner<std::decay_t<decltype(prepared)>, decltype(scan)>;
    impl = std::make_unique<Typed>(std::move(view), std::move(prepared), std::move(scan));
  }, weights);
  impl->origin = empty_.get();
  return Scanner(std::move(impl));
}

void TieredQFastBlocks::check_weights(const TieredQQuery& weights) const {
  if (weights.weights.size() != codec_.coded_dimensions() || weights.centroid_scores.size() != codec_.config().num_centroids)
    bad("fast block query weights shape mismatch");
}

const float* TieredQFastBlocks::model_query(const float* query, std::vector<float>& lifted) const {
  if (!query) bad("null query");
  if (codec_.config().metric == TieredQMetric::inner_product) return query;
  lifted.resize(codec_.model_dimensions());
  codec_.lift_queries(query, 1, lifted.data());
  return lifted.data();
}

TieredQFastBlocks::Scanner TieredQFastBlocks::scanner(const TieredQQuery& weights) const {
  check_weights(weights);
  return make_scanner(nullptr, &weights);
}

TieredQFastBlocks::Scanner TieredQFastBlocks::scanner(const float* query) const {
  std::vector<float> lifted;
  return make_scanner(model_query(query, lifted), nullptr);
}

void TieredQFastBlocks::reset(Scanner& scanner, const float* query) const {
  if (!scanner.impl_ || scanner.impl_->origin != empty_.get()) bad("scanner belongs to other fast blocks");
  std::vector<float> lifted;
  scanner.impl_->prepare(codec_, model_query(query, lifted), nullptr);
}

void TieredQFastBlocks::reset(Scanner& scanner, const TieredQQuery& weights) const {
  if (!scanner.impl_ || scanner.impl_->origin != empty_.get()) bad("scanner belongs to other fast blocks");
  check_weights(weights);
  scanner.impl_->prepare(codec_, nullptr, &weights);
}
}  // namespace tq
