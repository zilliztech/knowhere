// Where rows added to a built IVF index live (#54): every list grows by extents of documents behind the built ones in
// its storage (one per manifold), so scans read a list's built rows and then its extents.
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace tq::tieredq_detail {
struct Writer;

class AddedRows {
 public:
  struct Extent { uint32_t begin, capacity; };
  // Documents for a batch, and the extents and storage sizes they need.
  struct Plan {
    std::vector<uint32_t> documents;
    std::vector<std::pair<uint32_t, Extent>> extents;  // of a list
    std::vector<size_t> storage_documents;
  };
  bool empty() const { return !count_; }
  size_t count() const { return count_; }
  // Documents of a storage, its unused slots included.
  size_t documents(size_t storage) const { return built_documents_[storage] + rows_of_[storage].size(); }
  bool holds(size_t storage, size_t document) const { return count_ && document >= built_documents_[storage]; }
  uint32_t row_at(size_t storage, size_t document) const {
    return rows_of_[storage][document - built_documents_[storage]];
  }
  // Rows are numbered from built_rows on.
  void start(size_t built_rows, size_t lists, std::vector<size_t> built_documents);
  Plan plan(const uint32_t* lists, const uint8_t* storages, size_t count) const;
  void commit(const Plan& plan, const uint32_t* lists, const uint8_t* storages, size_t count);
  // visit(first document, documents) of every used part of list.
  template<class Visit> void visit(size_t list, Visit visit) const {
    if (!count_) return;
    uint32_t left = list_rows_[list];
    for (const Extent& extent : extents_[list]) {
      const uint32_t used = left < extent.capacity ? left : extent.capacity;
      if (used) visit(extent.begin, used);
      left -= used;
    }
  }
  const std::vector<uint32_t>& list_rows() const { return list_rows_; }
  size_t allocated_bytes() const;
  void write(Writer& writer) const;
  // storage_of_list: every list's storage. Throws on rows that are missing, repeated or outside their storage.
  template<class Reader> static AddedRows read(Reader& reader);
  void validate(size_t built_rows, const std::vector<size_t>& built_documents,
                const std::vector<uint8_t>& storage_of_list) const;

 private:
  size_t built_rows_ = 0, count_ = 0;
  std::vector<size_t> built_documents_;
  std::vector<uint32_t> list_rows_;               // added rows per list
  std::vector<std::vector<Extent>> extents_;      // per list; all but the last are full
  std::vector<std::vector<uint32_t>> rows_of_;    // row of each document past the built ones, per storage
};
}  // namespace tq::tieredq_detail
