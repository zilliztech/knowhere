// Id table, deletions and their saved form (tieredq_live_rows.h).
#include "tieredq/detail/tieredq_live_rows.h"
#include "tieredq_io.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace tq::tieredq_detail {
namespace {
constexpr uint32_t empty_slot = UINT32_MAX;
constexpr size_t word_bits = 64, smallest_table = 16;

// splitmix64's finalizer: sequential and structured ids spread over the table.
uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
}  // namespace

size_t count_bits(const uint64_t* bits, size_t first, size_t count) {
  size_t ones = 0;
  while (count) {
    const size_t offset = first % word_bits, taken = std::min(count, word_bits - offset);
    const uint64_t field = bits[first / word_bits] >> offset;
    ones += size_t(std::popcount(taken == word_bits ? field : field & ((uint64_t(1) << taken) - 1)));
    first += taken;
    count -= taken;
  }
  return ones;
}

std::shared_ptr<const RowDocuments> extended(std::shared_ptr<const RowDocuments> map,
                                             const std::vector<uint32_t>& documents, const std::vector<uint8_t>& storages) {
  auto grown = std::make_shared<RowDocuments>();
  if (map.use_count() == 1) *grown = std::move(const_cast<RowDocuments&>(*map));
  else *grown = *map;
  grown->document.insert(grown->document.end(), documents.begin(), documents.end());
  grown->storage.insert(grown->storage.end(), storages.begin(), storages.end());
  return grown;
}

uint64_t next_revision() {
  static std::atomic<uint64_t> revisions{0};
  return ++revisions;
}

void TrainingFit::add(size_t count, double mean_distance) {
  if (!known() || !count) return;
  added += count;
  added_distance += (mean_distance - added_distance) * double(count) / double(added);
}

std::vector<uint32_t> TrainingFit::sample(size_t count) {
  std::vector<uint32_t> rows(std::min(count, sample_rows));
  for (size_t i = 0; i < rows.size(); ++i) rows[i] = uint32_t(i * count / rows.size());
  return rows;
}

double list_imbalance(const std::vector<uint32_t>& list_rows) {
  double rows = 0, squares = 0;
  for (const double count : list_rows) {
    rows += count;
    squares += count * count;
  }
  return rows > 0 ? squares * double(list_rows.size()) / (rows * rows) : 0;
}

void LiveRows::reset(size_t rows) {
  *this = {};
  rows_ = rows;
  next_id_ = rows;
}

// The slot holding id, or the empty one where it belongs.
size_t LiveRows::slot_of(uint64_t id) const {
  const size_t mask = table_.size() - 1;
  size_t slot = mix(id) & mask;
  while (table_[slot] != empty_slot && ids_[table_[slot]] != id) slot = (slot + 1) & mask;
  return slot;
}

std::optional<uint32_t> LiveRows::find(uint64_t id) const {
  uint32_t row = empty_slot;
  if (!explicit_) {
    if (id < rows_) row = uint32_t(id);
  } else if (!table_.empty()) {
    row = table_[slot_of(id)];
  }
  if (row == empty_slot || !alive(row)) return std::nullopt;
  return row;
}

std::optional<uint32_t> LiveRows::remove(uint64_t id) {
  const auto row = find(id);
  if (!row) return row;
  dead_.resize(bit_words(rows_), 0);
  dead_[*row / word_bits] |= uint64_t(1) << (*row % word_bits);
  ++dead_count_;
  return row;
}

void LiveRows::check_new(const uint64_t* ids, size_t count) const {
  if (count && !ids) bad("null ids");
  for (size_t i = 0; i < count; ++i)
    if (find(ids[i])) throw std::invalid_argument("TieredQ: id " + std::to_string(ids[i]) + " is already in the index");
  std::vector<uint64_t> sorted(ids, ids + count);
  std::sort(sorted.begin(), sorted.end());
  const auto repeated = std::adjacent_find(sorted.begin(), sorted.end());
  if (repeated != sorted.end()) throw std::invalid_argument("TieredQ: id " + std::to_string(*repeated) + " is repeated");
}

void LiveRows::place(uint32_t row) { table_[slot_of(ids_[row])] = row; }

void LiveRows::rehash() {
  table_.assign(std::bit_ceil(std::max(smallest_table, 2 * ids_.size())), empty_slot);
  for (size_t row = 0; row < ids_.size(); ++row) place(uint32_t(row));
}

void LiveRows::make_explicit() {
  if (explicit_) return;
  explicit_ = true;
  ids_.resize(rows_);
  for (size_t row = 0; row < rows_; ++row) ids_[row] = row;
  rehash();
}

void LiveRows::append(const uint64_t* ids, size_t count) {
  if (!count) return;
  if (!ids && count > std::numeric_limits<uint64_t>::max() - next_id_) bad("no ids left to assign");
  if (ids || next_id_ != rows_) make_explicit();
  if (explicit_) {
    ids_.reserve(rows_ + count);
    for (size_t i = 0; i < count; ++i) ids_.push_back(ids ? ids[i] : next_id_ + i);
    if (2 * ids_.size() > table_.size()) rehash();
    else for (size_t row = rows_; row < ids_.size(); ++row) place(uint32_t(row));
  }
  for (size_t i = 0; ids && i < count; ++i)
    next_id_ = std::max(next_id_, ids[i] == std::numeric_limits<uint64_t>::max() ? ids[i] : ids[i] + 1);
  if (!ids) next_id_ += count;
  rows_ += count;
  if (!dead_.empty()) dead_.resize(bit_words(rows_), 0);
}

LiveRows LiveRows::compacted() const {
  if (!explicit_ && !dead_count_) return *this;
  LiveRows out;
  out.explicit_ = true;
  out.ids_.reserve(live());
  for (size_t row = 0; row < rows_; ++row)
    if (alive(row)) out.ids_.push_back(id(row));
  out.rows_ = out.ids_.size();
  out.next_id_ = next_id_;
  out.training = training;
  out.rehash();
  return out;
}

size_t LiveRows::allocated_bytes() const {
  return (ids_.capacity() + dead_.capacity()) * sizeof(uint64_t) + table_.capacity() * sizeof(uint32_t);
}

void LiveRows::write(Writer& writer) const {
  writer.u64(rows_);
  writer.u64(next_id_);
  writer.u32(explicit_);
  for (uint64_t id : ids_) writer.u64(id);
  writer.u32(dead_count_ != 0);
  if (dead_count_) for (uint64_t word : dead_) writer.u64(word);
  writer.u64(training.rows);
  writer.u64(training.added);
  for (double value : {training.distance, training.added_distance, training.imbalance}) writer.u64(std::bit_cast<uint64_t>(value));
}

template<class Reader> LiveRows LiveRows::read(Reader& reader, bool with_training) {
  LiveRows out;
  const auto words = [&](std::vector<uint64_t>& values, uint64_t count) {
    if (count > reader.remaining() / sizeof(uint64_t)) bad("truncated row ids");
    values.resize(count);
    for (auto& value : values) value = reader.u64();
  };
  out.rows_ = reader.u64();
  if (out.rows_ >= empty_slot) bad("invalid row count");
  out.next_id_ = reader.u64();
  const uint32_t given = reader.u32();
  if (given > 1 || (!given && out.next_id_ != out.rows_)) bad("invalid row ids");
  if (given) words(out.ids_, out.rows_);
  const uint32_t deleted = reader.u32();
  if (deleted > 1) bad("invalid deleted rows");
  if (deleted) {
    words(out.dead_, bit_words(out.rows_));
    out.dead_count_ = count_bits(out.dead_.data(), 0, out.dead_.size() * word_bits);
    if (out.dead_count_ != count_bits(out.dead_.data(), 0, out.rows_)) bad("invalid deleted rows");
  }
  if (with_training) {
    out.training.rows = reader.u64();
    out.training.added = reader.u64();
    for (double* value : {&out.training.distance, &out.training.added_distance, &out.training.imbalance}) {
      *value = std::bit_cast<double>(reader.u64());
      if (!std::isfinite(*value) || *value < 0) bad("invalid training fit");
    }
  }
  if (!given) return out;
  out.explicit_ = true;
  // A deleted row may share its id with the live row that replaced it, so live rows are placed last.
  out.table_.assign(std::bit_ceil(std::max(smallest_table, 2 * out.ids_.size())), empty_slot);
  for (const bool live : {false, true})
    for (size_t row = 0; row < out.rows_; ++row) {
      if (out.alive(row) != live) continue;
      if (live && out.find(out.ids_[row])) bad("repeated row id");
      out.place(uint32_t(row));
    }
  return out;
}
template LiveRows LiveRows::read(Reader&, bool);
template LiveRows LiveRows::read(StreamReader&, bool);
}  // namespace tq::tieredq_detail
