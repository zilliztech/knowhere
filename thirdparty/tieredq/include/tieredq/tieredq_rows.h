// Fixed-size rows in RAM or on SSD with optional O_DIRECT and io_uring, falling back to pread.
// SQ8 loaders and decoders reconstruct float vectors for builds and exact rescoring.
#pragma once
#include "tieredq/tieredq.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tq {
// Fixed-size rows addressed by id. read() is called concurrently from search workers.
class TieredQRowSource {
 public:
  virtual ~TieredQRowSource() = default;
  virtual size_t row_bytes() const = 0;
  virtual size_t rows() const = 0;
  // Copies rows ids[0..count) to out (count * row_bytes()).
  virtual void read(const uint32_t* ids, size_t count, uint8_t* out) const = 0;
  // TieredQIVFIndex::tier_fingerprint() of the index the rows were written for; 0: unknown.
  virtual uint64_t fingerprint() const { return 0; }
};

class TieredQMemoryRows final : public TieredQRowSource {
 public:
  TieredQMemoryRows(std::vector<uint8_t> data, size_t row_bytes);
  size_t row_bytes() const override { return row_bytes_; }
  size_t rows() const override { return rows_; }
  void read(const uint32_t* ids, size_t count, uint8_t* out) const override;
 private:
  std::vector<uint8_t> data_;
  size_t row_bytes_, rows_;
};

// How TieredQFileRows reads: through the OS page cache, or with direct I/O that bypasses it, so every candidate is a
// device read of the aligned pages covering its row (one, or two when a row crosses a page boundary).
enum class TieredQFileReads { cached, direct };

// A row file: a header, then rows from a page-aligned offset, so the tier can sit on SSD. Each candidate is one
// positioned read. With queue_depth > 1 a read() keeps up to that many in flight on a per-thread io_uring, which
// SSDs need for throughput (one read at a time waits about 100 us each); builds without liburing read one at a time.
class TieredQFileRows final : public TieredQRowSource {
 public:
  explicit TieredQFileRows(const std::string& path, TieredQFileReads reads = TieredQFileReads::cached,
                           size_t queue_depth = 1);
  ~TieredQFileRows() override;
  TieredQFileRows(const TieredQFileRows&) = delete;
  TieredQFileRows& operator=(const TieredQFileRows&) = delete;
  size_t row_bytes() const override { return row_bytes_; }
  size_t rows() const override { return rows_; }
  void read(const uint32_t* ids, size_t count, uint8_t* out) const override;
  uint64_t fingerprint() const override { return fingerprint_; }
  const std::string& path() const { return path_; }
  TieredQFileReads reads() const { return reads_; }
  size_t queue_depth() const { return queue_depth_; }
  // Whether this build issues concurrent reads (io_uring); otherwise any queue depth reads one row at a time.
  static bool concurrent_reads_available();
  static constexpr uint32_t format = 1;
  // Data offset and direct-read granularity; covers the logical block size of common devices.
  static constexpr size_t data_alignment = 4096;
 private:
  int fd_ = -1;
  TieredQFileReads reads_;
  size_t queue_depth_;
  std::string path_;
  size_t row_bytes_ = 0, rows_ = 0, file_bytes_ = 0;
  uint64_t fingerprint_ = 0;
};

// Writes a TieredQFileRows file in id order, appended in chunks. It is written as path.partial; finish() syncs it to disk
// and moves it to path, so an existing file there stays usable until then.
class TieredQRowFileWriter {
 public:
  TieredQRowFileWriter(const std::string& path, size_t row_bytes);
  ~TieredQRowFileWriter();
  TieredQRowFileWriter(const TieredQRowFileWriter&) = delete;
  TieredQRowFileWriter& operator=(const TieredQRowFileWriter&) = delete;
  void append(const uint8_t* rows, size_t count);
  // Workers may write disjoint ranges concurrently. Join them before append() or finish().
  // The highest written end determines the row count.
  void write_at(size_t row_offset, const uint8_t* rows, size_t count);
  // fingerprint: of the index the rows belong to (0: none), which attach_tier() checks.
  void finish(uint64_t fingerprint = 0);
 private:
  std::string path_, partial_;
  int fd_ = -1;
  size_t row_bytes_;
  std::atomic<size_t> rows_{0};
};

// Exact input vectors (dimensions() floats, as given to build) for an optional final rescoring stage, decoded by id.
// decode() is called concurrently from search workers.
class TieredQExactRows {
 public:
  virtual ~TieredQExactRows() = default;
  virtual size_t dimensions() const = 0;
  virtual size_t rows() const = 0;
  // Writes rows ids[0..count) to out (count x dimensions()).
  virtual void decode(const uint32_t* ids, size_t count, float* out) const = 0;
};

// Per-dimension int8 scalar quantization (an SQ8 store): row i is codes[i][j] * scales[j] + offsets[j], its int8
// codes read from a row source of dimensions bytes per row (in RAM or a TieredQFileRows file on SSD).
class TieredQSQ8Rows final : public TieredQExactRows {
 public:
  TieredQSQ8Rows(std::shared_ptr<const TieredQRowSource> codes, std::vector<float> scales, std::vector<float> offsets);
  size_t dimensions() const override { return scales_.size(); }
  size_t rows() const override { return codes_->rows(); }
  void decode(const uint32_t* ids, size_t count, float* out) const override;
 private:
  std::shared_ptr<const TieredQRowSource> codes_;
  std::vector<float> scales_, offsets_;
};

// Rows of an SQ8 store in memory (e.g. a memory-mapped file of rows x scales.size() int8 codes, row-major), decoded as
// TieredQSQ8Rows decodes them, for builds and tier writes that need no float copy of the base. codes must outlive the
// loader; ids must be below rows.
TieredQIVFIndex::RowLoader sq8_row_loader(const int8_t* codes, size_t rows, std::vector<float> scales,
                                          std::vector<float> offsets);

} // namespace tq
