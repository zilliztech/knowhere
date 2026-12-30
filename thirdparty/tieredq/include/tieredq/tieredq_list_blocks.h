// TieredQ rows in list memory the caller owns (heap, a read-only mapping or a disk page), scanned in place by the fast
// kernels. For databases with their own inverted lists: the caller keeps ids, deletes, filters, top-k and list growth.
//
// - A block laid out for `capacity` rows is filled slot by slot and scanned over its first `live` slots.
// - Codes too wide for the scan kernels, or any code given prefix_bits, are split. The block then holds a prefix of each
//   code (its scan row), with metadata fitted to that prefix, and the remaining fine_bytes() are a fine row the caller
//   keeps beside the block or anywhere else, e.g. on disk. Rescoring reads both and scores the whole code.
// - Block layout (version layout_version, little-endian, the same on every CPU):
//     factor u16[capacity] | correction u16[capacity] | centroid u8[capacity] | padding to `alignment` | codes | slack
//   Codes come in runs of 256 slots, the last one shortened to the slots left; within a run, byte p of every slot's
//   code is contiguous, and each byte holds two 4-bit lookup codes.
// - Scores follow TieredQ::map_scores: larger is better, negative squared distances for L2.
// - Const calls may run concurrently on different slots; a Scanner belongs to one thread at a time.
#pragma once
#include "tieredq/tieredq.h"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace tq {
class TieredQListBlocks {
 public:
  static constexpr uint32_t layout_version = 2;
  static constexpr size_t alignment = 64;             // of block starts, for speed; any even address works
  static constexpr size_t capacity_granularity = 16;  // capacities are multiples of this
  static constexpr size_t fine_read_slack = 8;        // readable bytes needed past the last fine row

  // A codec of one manifold (pass TieredQ::manifold(m) of others). prefix_bits: about how many leading bits of each code
  // to scan, fewer than the code has; 0 splits only codes wider than the kernels, at an automatic width. Train the codec
  // with the same TieredQConfig::prefix_bits for the best scan scores.
  explicit TieredQListBlocks(const TieredQ& codec, uint32_t prefix_bits = 0);

  const TieredQ& codec() const { return codec_; }
  static constexpr size_t round_capacity(size_t rows) {
    return (rows + capacity_granularity - 1) / capacity_granularity * capacity_granularity;
  }
  size_t block_bytes(size_t capacity) const;  // 0 for no capacity
  size_t fine_bytes() const;                  // per row; 0 if codes do not split
  size_t scan_row_bytes() const;              // codec().bytes_per_vector() if codes do not split
  uint32_t scan_bits() const;                 // code bits per row the scan reads
  // Rows to rescore for the top k of `rows` scanned ones; k if codes do not split.
  size_t candidate_depth(size_t k, size_t rows) const;

  // Whole rows, as TieredQ::encode() writes them. Writing replaces what the slot held; new blocks start zeroed.
  // fine is the fine row of slot 0 (null if codes do not split). Splitting builds the codec's encoder state once.
  void write_row(uint8_t* block, uint8_t* fine, size_t capacity, size_t slot, const uint8_t* row) const;
  void read_rows(const uint8_t* block, const uint8_t* fine, size_t capacity, const uint32_t* slots, size_t count,
                 uint8_t* rows) const;

  // The two parts of a row on their own.
  void split_rows(const uint8_t* rows, size_t count, uint8_t* scan_rows, uint8_t* fine_rows) const;
  // Writes slots [0, count) of a block and zeroes the rest of it.
  void write_scan_rows(uint8_t* block, size_t capacity, const uint8_t* scan_rows, size_t count) const;
  void write_scan_row(uint8_t* block, size_t capacity, size_t slot, const uint8_t* scan_row) const;
  void read_scan_rows(const uint8_t* block, size_t capacity, const uint32_t* slots, size_t count,
                      uint8_t* scan_rows) const;
  // Approximate input vectors (count x config().dimensions floats) from scan rows alone, as TieredQ::decode().
  void decode_scan_rows(const uint8_t* scan_rows, size_t count, float* rows) const;

  // One query's tables, reusable across queries and blocks of the TieredQListBlocks that made it, which must outlive it.
  class Scanner {
   public:
    explicit Scanner(const TieredQListBlocks& blocks);
    ~Scanner();
    Scanner(Scanner&&) noexcept;
    Scanner& operator=(Scanner&&) noexcept;
    void set_query(const float* query);  // codec().config().dimensions floats
    // Scores slots [0, live): final scores, or prefix scores if codes split.
    void score(const uint8_t* block, size_t capacity, size_t live, float* scores);
    // Whole-code scores of slots[0..count) of the block last passed to score(), written to scores[slot].
    void rescore(const uint8_t* fine, const uint32_t* slots, size_t count, float* scores);
    // The same for rows given apart from any block: count scan rows and a pointer to each one's fine row. The last scan
    // row and every fine row need fine_read_slack readable bytes past their end.
    void rescore_rows(const uint8_t* scan_rows, const uint8_t* const* fine_rows, size_t count, float* scores);
   private:
    struct State;
    std::unique_ptr<State> state_;
  };

 private:
  const TieredQ& scan_codec() const;
  TieredQ codec_;
  std::shared_ptr<const tieredq_detail::FastFine> fine_;          // null if codes do not split
  std::shared_ptr<const tieredq_detail::FastScanCache> geometry_;  // the scan layout, without rows
  std::shared_ptr<const tieredq_detail::FastRowReader> reader_;
};
} // namespace tq
