// Extent allocation and the saved form of added rows (tieredq_added_rows.h).
#include "tieredq/detail/tieredq_added_rows.h"
#include "tieredq_io.h"
#include <algorithm>
#include <unordered_map>

namespace tq::tieredq_detail {
namespace {
// A list's extents double its added capacity between these sizes: few unused documents while it holds few added
// rows, long scans once it holds many.
constexpr uint32_t smallest_extent = 8, largest_extent = 256;
constexpr uint32_t unused_document = UINT32_MAX;
}  // namespace

void AddedRows::start(size_t built_rows, size_t lists, std::vector<size_t> built_documents) {
  *this = {};
  built_rows_ = built_rows;
  built_documents_ = std::move(built_documents);
  list_rows_.assign(lists, 0);
  extents_.resize(lists);
  rows_of_.resize(built_documents_.size());
}

AddedRows::Plan AddedRows::plan(const uint32_t* lists, const uint8_t* storages, size_t count) const {
  struct Tail { uint32_t rows = 0, capacity = 0; Extent last{0, 0}; };
  std::unordered_map<uint32_t, Tail> tails;
  Plan plan;
  plan.documents.resize(count);
  for (size_t storage = 0; storage < rows_of_.size(); ++storage) plan.storage_documents.push_back(documents(storage));
  for (size_t i = 0; i < count; ++i) {
    const auto [entry, fresh] = tails.try_emplace(lists[i]);
    Tail& tail = entry->second;
    if (fresh) {
      tail.rows = list_rows_[lists[i]];
      for (const Extent& extent : extents_[lists[i]]) { tail.capacity += extent.capacity; tail.last = extent; }
    }
    if (tail.rows == tail.capacity) {
      size_t& end = plan.storage_documents[storages[i]];
      tail.last = {uint32_t(end), std::clamp(tail.capacity, smallest_extent, largest_extent)};
      end += tail.last.capacity;
      if (end >= unused_document) bad("index exceeds uint32 document ids");
      tail.capacity += tail.last.capacity;
      plan.extents.emplace_back(lists[i], tail.last);
    }
    plan.documents[i] = tail.last.begin + tail.last.capacity - (tail.capacity - tail.rows);
    ++tail.rows;
  }
  return plan;
}

void AddedRows::commit(const Plan& plan, const uint32_t* lists, const uint8_t* storages, size_t count) {
  for (size_t storage = 0; storage < rows_of_.size(); ++storage)
    rows_of_[storage].resize(plan.storage_documents[storage] - built_documents_[storage], unused_document);
  for (const auto& [list, extent] : plan.extents) extents_[list].push_back(extent);
  for (size_t i = 0; i < count; ++i) {
    ++list_rows_[lists[i]];
    rows_of_[storages[i]][plan.documents[i] - built_documents_[storages[i]]] = uint32_t(built_rows_ + count_ + i);
  }
  count_ += count;
}

size_t AddedRows::allocated_bytes() const {
  size_t bytes = list_rows_.capacity() * sizeof(uint32_t) + extents_.capacity() * sizeof(extents_[0]);
  for (const auto& extents : extents_) bytes += extents.capacity() * sizeof(Extent);
  for (const auto& rows : rows_of_) bytes += rows.capacity() * sizeof(uint32_t);
  return bytes;
}

void AddedRows::write(Writer& writer) const {
  writer.u64(built_rows_);
  writer.u64(count_);
  writer.u32(uint32_t(rows_of_.size()));
  for (size_t storage = 0; storage < rows_of_.size(); ++storage) {
    writer.u64(built_documents_[storage]);
    writer.u64(rows_of_[storage].size());
    for (uint32_t row : rows_of_[storage]) writer.u32(row);
  }
  writer.u32(uint32_t(list_rows_.size()));
  for (size_t list = 0; list < list_rows_.size(); ++list) {
    writer.u32(list_rows_[list]);
    writer.u32(uint32_t(extents_[list].size()));
    for (const Extent& extent : extents_[list]) { writer.u32(extent.begin); writer.u32(extent.capacity); }
  }
}

template<class Reader> AddedRows AddedRows::read(Reader& reader) {
  AddedRows out;
  const auto counted = [&](uint64_t count, size_t bytes) {
    if (count > reader.remaining() / bytes) bad("truncated added rows");
    return size_t(count);
  };
  out.built_rows_ = reader.u64();
  out.count_ = reader.u64();
  const size_t storages = counted(reader.u32(), 2 * sizeof(uint64_t));
  out.rows_of_.resize(storages);
  for (auto& rows : out.rows_of_) {
    out.built_documents_.push_back(reader.u64());
    rows.resize(counted(reader.u64(), sizeof(uint32_t)));
    for (uint32_t& row : rows) row = reader.u32();
  }
  const size_t lists = counted(reader.u32(), 2 * sizeof(uint32_t));
  out.list_rows_.resize(lists);
  out.extents_.resize(lists);
  for (size_t list = 0; list < lists; ++list) {
    out.list_rows_[list] = reader.u32();
    out.extents_[list].resize(counted(reader.u32(), sizeof(Extent)));
    for (Extent& extent : out.extents_[list]) { extent.begin = reader.u32(); extent.capacity = reader.u32(); }
  }
  return out;
}

void AddedRows::validate(size_t built_rows, const std::vector<size_t>& built_documents,
                         const std::vector<uint8_t>& storage_of_list) const {
  if (built_rows_ != built_rows || built_documents_ != built_documents || list_rows_.size() != storage_of_list.size())
    bad("added rows do not match the index");
  size_t slots = 0, rows = 0;
  for (const auto& storage : rows_of_) slots += storage.size();
  if (count_ > slots) bad("invalid added row count");
  std::vector<bool> seen(count_, false);
  for (size_t list = 0; list < list_rows_.size(); ++list) {
    const size_t storage = storage_of_list[list];
    uint64_t capacity = 0, before_last = 0;
    for (const Extent& extent : extents_[list]) {
      if (!extent.capacity || extent.begin < built_documents_[storage] ||
          uint64_t(extent.begin) + extent.capacity > documents(storage)) bad("invalid added extent");
      before_last = capacity;
      capacity += extent.capacity;
    }
    if (list_rows_[list] > capacity || (capacity && list_rows_[list] <= before_last)) bad("invalid added list size");
    visit(list, [&](size_t first, size_t count) {
      for (size_t document = first; document < first + count; ++document) {
        const size_t row = size_t(row_at(storage, document)) - built_rows_;
        if (row >= count_ || seen[row]) bad("invalid added row");
        seen[row] = true;
        ++rows;
      }
    });
  }
  if (rows != count_) bad("missing added rows");
}
template AddedRows AddedRows::read(Reader&);
template AddedRows AddedRows::read(StreamReader&);
}  // namespace tq::tieredq_detail
