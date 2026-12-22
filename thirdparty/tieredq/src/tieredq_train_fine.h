// Fine tiers (#26, #31, #80): codes of up to widest_fine_code_bits whose top prefix_bits are an ordinary code of the
// scan's prefix book. The fast scan reads only those prefixes and rescores its candidates exactly, so it keeps the
// prefix width's speed. Fast IP/cosine targets refine the additive prefix book that the nibble scan needs; full
// IP/cosine targets (exact fast scores) and L2 targets refine the 8-bit Lloyd-Max book that the exact scan reads.
// Training keeps the fine allocation whenever it codes ranks wider than the prefix (with at least one byte of fine
// bits for Lloyd-Max prefixes so 4-5 bit/dim L2 models do not pay byte/word padding for a couple of fine bits).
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

// A fine-tier allocation, or none when it codes no rank wider than the prefix (or fewer than min_fine_bits total).
inline std::optional<Allocation> fine_or_none(Allocation bits,unsigned prefix_bits,uint32_t min_fine_bits=1) {
  uint32_t fine_bits=0;
  for (unsigned b:bits) if (b>prefix_bits) fine_bits+=b-prefix_bits;
  if (fine_bits<min_fine_bits) return std::nullopt;
  return bits;
}

// Fast targets: the additive model's allocation, whose prefixes keep the nibble lookup layout.
inline std::optional<Allocation> additive_fine_allocation(const AllocationModel& narrow,const FineBooks& books,
    uint32_t fine_cap,uint32_t wide_dims,uint32_t code_bits) {
  return fine_or_none(additive_wide_allocation(with_fine_books(narrow,books,fine_cap,wide_dims),code_bits,books.prefix_bits),
                      books.prefix_bits);
}

// Full IP/cosine and L2 targets: dense Lloyd-Max codes, whose prefixes scan through the exact packed-code layout.
inline std::optional<Allocation> lloyd_max_fine_allocation(const AllocationModel& narrow,const FineBooks& books,
    uint32_t fine_cap,uint32_t wide_dims,uint32_t code_bits) {
  return fine_or_none(greedy_allocation(with_fine_books(narrow,books,fine_cap,wide_dims),code_bits,false),
                      books.prefix_bits,CHAR_BIT);
}

} // namespace tq::tieredq_detail
