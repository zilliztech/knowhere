// All metrics and modes refine Lloyd-Max prefixes when at least one byte of fine bits is allocated.
#pragma once
#include "tieredq_lookup_layout.h"
#include "tieredq_train_allocation.h"
#include "tieredq_train_codebook.h"
#include <mutex>
#include <optional>
#include <vector>

namespace tq::tieredq_detail {

// books[b] for prefix_bits < b <= widest_fine_code_bits refines the prefix book by b - prefix_bits bits.
struct FineBooks {
  unsigned prefix_bits;
  std::vector<std::vector<float>> books;
};
// Fine books depend only on (prefix_bits, prefix), not on the training data; cache computed books across train() calls.
inline FineBooks fine_codebooks(const std::vector<float>& prefix,unsigned prefix_bits) {
  struct CacheEntry { unsigned prefix_bits; std::vector<float> prefix; FineBooks result; };
  static std::mutex cache_mutex;
  static std::vector<CacheEntry> cache;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    for (const auto& entry:cache)
      if (entry.prefix_bits==prefix_bits && entry.prefix==prefix) return entry.result;
  }
  FineBooks out{prefix_bits,std::vector<std::vector<float>>(widest_fine_code_bits+1)};
  for (unsigned b=prefix_bits+1;b<=widest_fine_code_bits;++b) out.books[b]=refined_prefix_codebook(prefix,b-prefix_bits);
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    for (const auto& entry:cache)
      if (entry.prefix_bits==prefix_bits && entry.prefix==prefix) return entry.result;
    cache.push_back({prefix_bits,prefix,out});
  }
  return out;
}

// The allocation model `narrow` with ranks below wide_dims allowed up to fine_cap bits through the fine books.
inline AllocationModel with_fine_books(AllocationModel narrow,const FineBooks& books,uint32_t fine_cap,uint32_t wide_dims) {
  DistortionTable error{};
  for (unsigned b=books.prefix_bits+1;b<=fine_cap;++b) error[b]=distortion(books.books[b]);
  for (size_t rank=0;rank<narrow.cap.size() && rank<wide_dims;++rank) {
    narrow.cap[rank]=fine_cap;
    for (unsigned b=books.prefix_bits+1;b<=fine_cap;++b) narrow.error[rank][b]=error[b];
  }
  return narrow;
}

inline std::optional<Allocation> lloyd_max_fine_allocation(const AllocationModel& narrow,const FineBooks& books,
    uint32_t fine_cap,uint32_t wide_dims,uint32_t code_bits) {
  auto bits=greedy_allocation(with_fine_books(narrow,books,fine_cap,wide_dims),code_bits,false);
  uint32_t fine_bits=0;
  for (unsigned b:bits) if (b>books.prefix_bits) fine_bits+=b-books.prefix_bits;
  if (fine_bits<CHAR_BIT) return std::nullopt;
  return bits;
}

} // namespace tq::tieredq_detail
