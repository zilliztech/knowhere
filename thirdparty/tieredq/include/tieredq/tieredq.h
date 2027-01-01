// Runtime-sized TieredQ codec (TieredQ) and flat index (TieredQIndex). Include <tieredq/tieredq.h> and link
// TieredQ::TieredQ (C++20 standard library + threads; zero external BLAS/LAPACK/OpenMP dependencies). Symbols in
// tq::tieredq_detail and headers under detail/ are private.
//
// Contract shared by the public headers:
// - Ownership: pointer inputs (rows, queries, payloads) are borrowed for the call only; outputs go to caller-owned
//   buffers sized as documented, or come back as owned values. Inputs and outputs must not overlap. A TieredQQuery
//   belongs to the model that prepared it and must stay unchanged while it is used for scoring.
// - Thread safety: const calls on a codec or index may run concurrently, each with its own query, scratch and output
//   buffers; caches built lazily on first use (encoder state, the query_weights_gemm basis) are built once under
//   synchronization. Mutations (add, build_fast_scan, assignment, set_query_decoder / clear_query_decoder, destruction)
//   need external synchronization against all other calls on the same object.
// - Parallelism: training, encode, decode and batch searches use TieredQ's C++20 thread pool (configured via
//   tq::set_num_threads(), TIEREDQ_NUM_THREADS, or OMP_NUM_THREADS). Do not change process-wide BLAS or kernel settings
//   during calls.
// - Encoded rows (encode, score, decode): code_bytes() packed code bytes, then metadata_bytes: the centroid id (one
//   byte), the scale and the centroid correction (little-endian binary16 each). bytes_per_vector() is their sum.
// - Persistence: save/load files carry checksums and are fully validated (format, shapes, trailing bytes) before load
//   returns. TieredQ and TieredQIVFIndex
//   serialize/deserialize bytes are validated the same way but carry no checksum; an engine embedding them
//   checks integrity in its own container.
// - Seeding: a seed reproduces training for one toolchain and BLAS backend. Library distributions and BLAS differ across
//   platforms, so persist trained models instead of retraining to share them.
#pragma once
#include <array>
#include <atomic>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <utility>
#include "tieredq/detail/tieredq_scan_plan.h"
#include "tieredq/detail/tieredq_elias_fano.h"
#include "tieredq/detail/tieredq_added_rows.h"
#include "tieredq/detail/tieredq_live_rows.h"
#include "tieredq/detail/tieredq_shared_array.h"

namespace tq {
namespace tieredq_detail {
template<class T>
class AtomicSharedPtr {
  using Ptr = std::shared_ptr<const T>;
 public:
  AtomicSharedPtr() = default;
  AtomicSharedPtr(const AtomicSharedPtr& other) { store(other.load()); }
  AtomicSharedPtr& operator=(const AtomicSharedPtr& other) {
    store(other.load());
    return *this;
  }
  AtomicSharedPtr(AtomicSharedPtr&& other) noexcept { store(other.load()); }
  AtomicSharedPtr& operator=(AtomicSharedPtr&& other) noexcept {
    store(other.load());
    return *this;
  }

#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
  Ptr load() const { return value_.load(); }
  void store(Ptr value) { value_.store(std::move(value)); }
 private:
  std::atomic<Ptr> value_{};
#else
  Ptr load() const {
    std::lock_guard lock(mutex_);
    return value_;
  }
  void store(Ptr value) {
    std::lock_guard lock(mutex_);
    value_ = std::move(value);
  }
 private:
  mutable std::mutex mutex_;
  Ptr value_;
#endif
};

struct FastFine; class FastRowReader; class StageProfile; struct FastScanCache; struct FastQueryBasis; struct PackedQueryDecoder; struct DecodeRows; struct DecodeScratch; struct EncoderData; class LazyEncoder;
                           struct TrainingRows;
                           struct CoarseQuantizer; struct CoarseRouter; struct Writer; struct Reader; struct OpenFile; struct TieredQAccess; }
enum class TieredQIndexMode { fast, full };
enum class TieredQKernel { automatic, scalar, avx2, avx512, neon };
// Similarity an index serves; scores are always larger-is-better. Cosine normalizes rows and queries. L2 lifts rows
// and queries into one more dimension (whitened for the query distribution, as calibrated on the training sample),
// where inner products rank by distance; index scores are estimates of -|q - x|^2.
enum class TieredQMetric { inner_product, cosine, l2 };
// What decode() reconstructs. codes: the vector the code bits and scale describe; the stored centroid correction is left
// to the scorer. score_equivalent: adds that correction along the row's centroid c, c * (e / |c|^2), so an exact inner
// product with the row reproduces the score of its code.
enum class TieredQReconstruction { codes, score_equivalent };
struct TieredQConfig {
  uint32_t dimensions = 512;
  uint32_t code_bits = 512;
  uint32_t num_centroids = 256;
  bool rotate_tiers = true;
  // Training-only cap on the bits per coordinate the fast scan reads (the full tier width unless fine tiers are on);
  // Automatic (0) selects an 8-bit scan cap.
  uint32_t max_scan_bits = 0;
  // Fine tiers refine a 6..8-bit Lloyd-Max prefix up to max_tier_bits. The fast scan
  // reads only each code's top max_scan_bits (its prefix) before rescoring its candidates exactly, at the same stored
  // bytes. Models get them whenever the allocation codes ranks wider than the prefix. The flat TieredQIndex,
  // and TieredQIVFIndex serve fine-tier models; other indexes reject them, so train their models with
  // fine_tiers off.
  bool fine_tiers = true;
  uint32_t max_tier_bits = 12;
  // Training-only: fits a single-manifold model to TieredQListBlocks with this prefix_bits. Tiers and codebooks follow
  // the scanned prefix, which then scores closer to a model of its size; whole codes keep their size. No effect for L2. 0: no prefix.
  uint32_t prefix_bits = 0;
  // Training-only: only the top-N PCA ranks may exceed 6 bits (UINT32_MAX disables the restriction).
  uint32_t wide_dims = UINT32_MAX;
  // Training-only: the index mode whose storage layout bit allocation optimises for. Fast models with all tiers
  // <= 4 bits use nibble lookup: 3-bit tiers take an additive codebook whose codes split into 2- and 1-bit
  // nibble parts, and code_bits bounds padded nibble storage (or the padded size of 2/4-bit tiers at code_bits, if
  // larger), so the realised config().code_bits may differ.
  // Full mode packs codes densely and keeps the Lloyd-Max 3-bit codebook. Either model serves in either mode.
  TieredQIndexMode target_mode = TieredQIndexMode::fast;
  TieredQMetric metric = TieredQMetric::inner_product;
  // Training-only: allocate bits on PCA variance^allocation_power. 0 picks the metric's default in either mode:
  // for inner product and cosine, whose queries follow the data, 1.5 from 1 bit per dimension up (#9), falling to 1
  // at 0.5 bits per dimension and below (#22); 0.5 for inner product on rows that vary in norm, which assumes their
  // queries do not follow the data, as in asymmetric retrieval (#76; queries that do follow such rows want 1.5); 1 (MSE)
  // for L2, whose lift whitens queries.
  double allocation_power = 0;
  // Encode-only fast build (not persisted; loaded models encode with 1): the per-row scale search scores every
  // scale_search_stride-th rank of each tier instead of all ranks, then codes all ranks at the chosen scale. 4 built
  // 1.7x faster than 1 at 4 bits per dimension on landmark-nomic-760k for -0.36 pt recall@10 (-0.15 pt on DBpedia-100k)
  // (#69).
  uint32_t scale_search_stride = 1;
  // Multi-manifold VQ: 0 (automatic) activates M in {2, 4, 8} when both the RAM amortization budget
  // (<= 2.5 B/v extra model RAM) and spectral rate-distortion gain (>= 12% MSE reduction) justify it;
  // 1 forces single-manifold; 2..16 forces M local manifolds (K_local = min(64, 256/M), zero extra bytes/vec).
  uint32_t manifolds = 0;
  // Dataset size hint for automatic manifold selection (0: uses the training sample row count).
  uint64_t expected_rows = 0;
  static TieredQConfig target_bytes(uint32_t dimensions, uint32_t bytes);
  static TieredQConfig target_code_bits(uint32_t dimensions, uint32_t bits);
  static TieredQConfig target_bytes_per_vector(uint32_t dimensions, uint32_t bytes) {
    return target_bytes(dimensions, bytes);
  }
  void validate() const;
};
struct TieredQTier {
  uint32_t start, dimensions, bits, scale_group, bit_offset; // persisted scale_group is reserved and must be zero
};
// One FP32 scan lookup over count whole coordinates starting at rank first (tieredq_scan_groups.h).
struct TieredQScanGroup {
  static constexpr uint32_t wide = UINT32_MAX;  // table value of a coordinate scored from its shared codebook
  uint32_t bit_offset, bits, first, count, table;
};
struct TieredQQuery {
  // Float LUT entries already include sigma. One table per coded coordinate.
  std::vector<float> lut, centroid_scores;
  // q.c / |c|^2 per centroid: scaling a row's centroid correction by its centroid's weight removes exactly the
  // error component along c, leaving (q - weight * c).(r - r_hat).
  std::vector<float> correction_weights;
  std::vector<size_t> offsets;
  // Generated coordinate weights let index scans reuse shared wide codebooks.
  // The public row scorer continues to consume lut directly.
  std::vector<float> weights;
  // FP32 grouped scan plan and its float tables; queries without them use the per-coordinate kernels.
  std::vector<TieredQScanGroup> scan_groups;
  std::vector<float> scan_tables;
  // Multi-manifold codec queries (empty for single-manifold models).
  std::shared_ptr<std::vector<TieredQQuery>> manifold_queries;
  std::vector<std::pair<double, double>> manifold_score_maps;
};
struct TieredQHit { float score; uint32_t id; };
// Right-hand GEMM operand in K-major panels of PANEL columns (zero padded).
struct TieredQPanels {
  static constexpr size_t PANEL = 48;
  size_t depth = 0, columns = 0;
  std::vector<float> data;
  size_t padded_columns() const { return (columns + PANEL - 1) / PANEL * PANEL; }
};
class TieredQRowFileWriter;
class TieredQIndex;
class TieredQListBlocks;
class TieredQ {
 public:
  static TieredQ train(TieredQConfig config, const float* sample, size_t rows, uint64_t seed = 0);
  // Trains on the rows sample_ids[0..sample_rows) of data (count rows) in that order without copying them: the same
  // model as train() on those rows gathered into one array.
  static TieredQ train_sampled(TieredQConfig config, const float* data, size_t count, const uint32_t* sample_ids,
                               size_t sample_rows, uint64_t seed = 0);
  const TieredQConfig& config() const { return config_; }
  const std::vector<TieredQTier>& tiers() const { return tiers_; }
  // Width of the fast-scan prefix of fine-tier models (#26): tiers wider than it refine a prefix code of this width.
  // 0 for models without fine tiers.
  uint32_t fast_prefix_bits() const { return fast_prefix_bits_; }
  size_t coded_dimensions() const { return manifolds_.empty() ? sigma_.size() : manifolds_.front().sigma_.size(); }
  size_t code_bytes() const { return manifolds_.empty() ? (size_t(config_.code_bits) + 7) / 8 : manifold_code_bytes_; }
  size_t manifolds() const { return manifolds_.empty() ? 1 : manifolds_.size(); }
  const TieredQ& manifold(size_t m) const { return manifolds_.empty() ? *this : manifolds_.at(m); }
  uint32_t local_centroids_stride() const { return manifolds_.empty() ? config_.num_centroids : local_centroids_stride_; }
  uint32_t nearest_manifold(const float* row) const;
  void assign_manifolds(const float* rows, size_t count, uint32_t* out) const;
  uint32_t manifold_of_centroid(uint8_t global_cid) const {
    return manifolds_.empty() ? 0u : uint32_t(global_cid / local_centroids_stride_);
  }
  uint8_t local_centroid(uint8_t global_cid) const {
    return manifolds_.empty() ? global_cid : uint8_t(global_cid % local_centroids_stride_);
  }
  size_t metadata_bytes_per_vector() const;
  size_t bytes_per_vector() const { return code_bytes() + metadata_bytes_per_vector(); }
  size_t model_bytes() const;
  // Resident model memory: serving state, plus encoder state once encode() has built it.
  size_t memory_bytes() const;
  uint32_t model_id() const;
  // Reconstructs count encoded rows into count * config().dimensions floats: approximate input vectors (normalized for
  // cosine). TieredQ's native C++20 thread pool processes row blocks with bounded scratch per thread; a row decodes to the same
  // values in any batch. With score_equivalent rows, up to float rounding and without a learned query decoder:
  //   inner product: score = <q, row>;  cosine: score = <q / |q|, row>;
  //   L2: score mapped to negative squared distance (map_scores) = 2 * (<q, row> + offset) - |q|^2.
  // offsets (optional, count floats) receives that per-row L2 term, the code's estimate of -|x|^2 / 2; 0 otherwise.
  void decode(const uint8_t* payload, size_t count, float* rows,
              TieredQReconstruction mode = TieredQReconstruction::codes, float* offsets = nullptr) const;
  // Plane buffers contain ceil(count/16) complete blocks of 16 lanes.
  // Automatic packed scoring selects NEON on AArch64; explicit NEON row scoring uses scalar.
  void pack(const uint8_t* rows, size_t count, uint8_t* planes) const;
  void unpack(const uint8_t* planes, size_t count, uint8_t* rows) const;
  // Scores always consume the correction embedded in each row.
  void score_planes(const uint8_t* planes, size_t count, const TieredQQuery& query,
                    float* scores, TieredQKernel kernel = TieredQKernel::automatic,
                    bool validate_query = true) const;
  // Batched score_planes: one pass over the plane block serves up to four queries.
  // Query i writes scores[i * score_stride + doc]; score_stride must be at least count.
  void score_planes_batch(const uint8_t* planes, size_t count, const TieredQQuery* queries,
                          size_t query_count, float* scores, size_t score_stride,
                          TieredQKernel kernel = TieredQKernel::automatic,
                          bool validate_query = true) const;
  // Rows are contiguous finite float32 vectors of config().dimensions. Codec-level scores estimate inner products
  // in model space: the metric's normalized or lifted vectors (model_dimensions() wide); TieredQIndex maps L2 scores
  // to negative squared distances.
  std::vector<uint8_t> encode(const float* rows, size_t count) const;
  // Writes count * bytes_per_vector() bytes; uses the native thread pool for row blocks.
  // Optional output receives the stored, rounded centroid correction for each row.
  // Metadata uses round-to-nearest-even binary16 and rejects overflow/nonfinite values.
  void encode(const float* rows, size_t count, uint8_t* out, float* corrections = nullptr) const;
  // Mean squared distance between rows (normalized for cosine) and their codes, over a sample of a large batch.
  double mean_code_distance(const float* rows, size_t count) const;
  TieredQQuery query(const float* vector) const;
  // Projection and centroid terms without LUTs or scan groups, for weight-based fast scans.
  // Use query() to prepare input for score() and score_planes().
  TieredQQuery query_weights(const float* vector) const;
  // Batched query_weights over contiguous rows; results equal per-row calls exactly.
  std::vector<TieredQQuery> query_weights(const float* vectors, size_t rows) const;
  // query_weights of a query block through two BLAS sgemms (projection and centroid scores, FMA): equal to
  // query_weights up to float rounding, several times faster on wide models (e.g. 257 -> ~60 us per query at 1536
  // dimensions). Builds a cached fp32 basis (model_dimensions() x coded ranks, counted in memory_bytes() once built) on
  // first use; projection uses the native thread pool. Models with a learned
  // query decoder fall back to query_weights.
  std::vector<TieredQQuery> query_weights_gemm(const float* vectors, size_t rows) const;
  void score(const uint8_t* payload, size_t count, const TieredQQuery& query,
             float* scores, TieredQKernel kernel = TieredQKernel::automatic) const;
  // Model space: the metric's transform of input vectors. Engines that prepare many queries can lift them once
  // and call the model_* variants, which take model_dimensions() floats per vector.
  size_t model_dimensions() const;
  void lift_queries(const float* queries, size_t count, float* out) const;
  // Maps count model-space scores returned by score() for one input-space query (config().dimensions floats)
  // in place to the metric's scores, exactly as TieredQIndex search does:
  // unchanged for inner product and cosine, negative squared distances for L2.
  void map_scores(const float* query, float* scores, size_t count) const;
  TieredQQuery model_query(const float* vector) const;
  TieredQQuery model_query_weights(const float* vector) const;
  std::vector<TieredQQuery> model_query_weights(const float* vectors, size_t rows) const;
  // Optional ranking-trained query projection. Stored codes are untouched and this is not serialized.
  // Query preparation scores them as <q, C'[id] + B' (scale * p + offset)> + <q, U'[id]> * corr.
  // B' is kept in binary16. Preparation costs the same as the PCA projection when each U'[id] is a multiple of C'[id].
  // It pays off at low bit budgets (about 14–37 B/vector). Past about 70 B the shortlist is already ordered.
  // A model that scans a fine-tier prefix rejects it: the projection has to match the code the index scans.
  // Setting or clearing it is a mutation despite const: no query preparation may run concurrently.
  struct QueryDecoder {
    std::vector<float> basis;      // model_dimensions() x coded_dimensions(), row-major
    std::vector<float> centroids;  // num_centroids x model_dimensions()
    std::vector<float> corr_dirs;  // num_centroids x model_dimensions()
    std::vector<float> scale, offset;  // coded_dimensions()
    // Optional explicit 2-D matrix axes (when non-zero, validated against expected row/col dimensions).
    size_t basis_rows = 0, basis_cols = 0;
    size_t centroids_rows = 0, centroids_cols = 0;
    size_t corr_dirs_rows = 0, corr_dirs_cols = 0;
  };
  void set_query_decoder(QueryDecoder decoder) const;
  void clear_query_decoder() const { query_decoder_.reset(); }
  bool has_query_decoder() const { return bool(query_decoder_); }
  // Weights, centroid scores and correction weights of one model-space query, in fast-projection order.
  std::vector<float> learned_query_output(const float* vector) const {
    const auto q = model_query_weights(vector);
    std::vector<float> out(q.weights);
    out.insert(out.end(), q.centroid_scores.begin(), q.centroid_scores.end());
    out.insert(out.end(), q.correction_weights.begin(), q.correction_weights.end());
    return out;
  }
  // Format 3 stores the PCA basis as IEEE binary16.
  // Format 4 adds the metric and its lift; inner-product models keep writing format 3.
  // Format 5 stores a multi-manifold codec (M coarse centroids + M sub-codecs).
  static constexpr uint32_t multi_manifold_model_format = 5;
  static constexpr uint32_t metric_model_format = 4;
  static constexpr uint32_t model_format = 3;
  static constexpr size_t metadata_bytes = 5;
  static bool kernel_available(TieredQKernel kernel);
  void save(const std::string& path) const;
  static TieredQ load(const std::string& path);
  // Owned model bytes for embedding in an engine's storage container: no checksum, unlike save().
  std::vector<uint8_t> serialize() const;
  static TieredQ deserialize(const std::vector<uint8_t>& data);
 private:
  friend class TieredQIndex;
  friend class TieredQIVFIndex;
  friend class TieredQListBlocks;
  friend struct tieredq_detail::FastQueryBasis;
  friend struct tieredq_detail::TieredQAccess;
  TieredQ() = default;
  static TieredQ train_multi_manifold(TieredQConfig config, const float* sample, size_t rows, uint64_t seed);
  std::vector<uint8_t> serialize_multi_manifold() const;
  static TieredQ deserialize_multi_manifold(tieredq_detail::Reader& r, TieredQConfig cfg);
  void encode_multi_manifold(const float* rows, size_t count, uint8_t* out, float* corrections) const;
  void decode_multi_manifold(const uint8_t* payload, size_t count, float* rows, TieredQReconstruction mode,
                             float* offsets) const;
  void decode_rows(const tieredq_detail::DecodeRows& in, TieredQReconstruction mode) const;
  void decode_block(const tieredq_detail::DecodeRows& in, size_t first, size_t count, TieredQReconstruction mode,
                    tieredq_detail::DecodeScratch& scratch) const;
  // Code levels scaled to projected-residual coordinates (coded_dimensions() floats).
  void unpack_projected(const tieredq_detail::DecodeRows& in, const uint8_t* code, double factor, float* projected) const;
  TieredQQuery query_multi_manifold(const float* vector) const;
  void score_multi_manifold(const uint8_t* payload, size_t count, const TieredQQuery& query,
                            float* scores, TieredQKernel kernel) const;
  // The fast-scan view of a fine-tier model: the same model serving prefix tiers (none wider than its prefix width,
  // code_bits = their bits) without fine tiers; it shares the model's large arrays, and derived state is rebuilt as
  // on load.
  TieredQ prefix_view(std::vector<TieredQTier> tiers) const;
  static TieredQ train_model(TieredQConfig config, const tieredq_detail::TrainingRows& sample, size_t rows, uint64_t seed);
  TieredQConfig config_;
  std::vector<TieredQTier> tiers_;
  uint32_t fast_prefix_bits_ = 0;
  // The large arrays are shared by copies of the model (e.g. a fine-tier prefix view).
  tieredq_detail::SharedArray<float> centroids_;
  std::vector<float> mean_, sigma_;
  // Binary16 rank panels in memory, row-major on disk.
  tieredq_detail::SharedArray<uint16_t> basis_half_;
  // memory_bytes() less the arrays this model shares with `owner` (counted there).
  size_t memory_bytes_beyond(const TieredQ& owner) const;
  // Basis entry at row-major index input * m + rank, in either encoding.
  float basis_value(size_t index) const;
  std::vector<std::vector<float>> levels_;
  // L2 lift: input scale and the lower Cholesky factor of the lifted query second moment (row-major; the base map).
  float lift_scale_ = 1;
  tieredq_detail::SharedArray<float> lift_base_map_;
  // Derived (not serialized): inverse transpose of the base map, which whitens lifted queries (upper-triangular).
  tieredq_detail::SharedArray<float> lift_query_map_;
  // Derived serving state (not serialized): float half norms supply query correction weights.
  std::vector<float> centroid_half_norms_;
  // Derived scan geometry (not serialized): window and shift per grouped FP32 lookup, built from tiers_.
  std::vector<tieredq_detail::ScanGroupPlan> scan_plan_;
  // Encoder-only state (fused panels, FP64 centroid projections), built on first encode().
  std::shared_ptr<tieredq_detail::LazyEncoder> encoder_;
  // Optional query projection. Not serialized. A copy shares the pointer until set_query_decoder replaces it.
  mutable std::shared_ptr<const tieredq_detail::PackedQueryDecoder> query_decoder_;
  mutable tieredq_detail::AtomicSharedPtr<std::vector<float>> gemm_basis_;  // query_weights_gemm cache (input-major d x m)
  const std::vector<float>& gemm_basis() const;
  // Building blocks for query_weights_gemm.
  std::vector<float> fuse_query_columns(std::vector<float> columns, size_t width) const;
  const float* query_lift_inputs(const float* vectors, size_t rows, std::vector<float>& inputs) const;
  static void gemm_rows(const float* a, size_t rows, size_t inner, const float* b, size_t width, float* out);
  void prepare_serving();
  tieredq_detail::EncoderData build_encoder() const;
  void encode_block(const float* rows, size_t count, uint8_t* out, float* corrections, tieredq_detail::StageProfile* profile = nullptr) const;
  void encode_rows(const float* rows, size_t count, uint8_t* out, float* corrections) const;
  // Up to eight validated rows; shares basis traffic and vectorizes centroid dots across rows.
  void project_query_tile(const float* vectors, size_t rows, TieredQQuery* out) const;
  // Rank weights only; correction[row] is the score offset every centroid score of the row adds to its dot.
  void project_query_ranks(const float* vectors, size_t rows, TieredQQuery* out, float* correction) const;
  void set_centroid_terms(size_t id, float dot, float correction, TieredQQuery& query) const;
  void validate_model() const;
  // Writes count model-space vectors of model_dimensions() floats.
  void lift(const float* vectors, size_t count, bool queries, float* out) const;
  void prepare_lift();
  // Maps a model-space score of a query to the metric's score (identity except for L2).
  std::pair<double,double> score_map(const float* query) const;
  // Multi-manifold state (empty for standard single-manifold codecs).
  std::vector<TieredQ> manifolds_;
  std::vector<float> manifold_centroids_;
  std::vector<float> manifold_half_norms_;
  uint32_t local_centroids_stride_ = 0;
  size_t manifold_code_bytes_ = 0;
};

// Whether an index still fits its rows: compact() brings pending_share and deleted_share to 0, and only build() on the
// vectors retrains the model that the other values describe.
struct TieredQDrift {
  double pending_share = 0;    // stored rows added since the build or the last compact() that searches scan apart
  double deleted_share = 0;    // stored rows that are deleted
  double grown_share = 0;      // rows added since the build, also compacted ones, over the rows it trained on
  double distance_ratio = 1;   // mean squared distance to the trained model, added rows over built ones; 1: they fit as well
  double imbalance = 0;        // expected scan of a list over that of equal lists, now and when built (0: no lists)
  double built_imbalance = 0;
  bool known = false;          // false for files from before these were kept: grown_share, distance_ratio, built_imbalance
};
namespace tieredq_detail { struct ProbeTarget; TieredQDrift drift_of(const LiveRows& rows, size_t pending, double imbalance); }
// An allow list prepared by an index's make_filter(), reusable across searches until the index changes.
class TieredQFilter {
 public:
  size_t size() const { return rows_; }  // distinct allowed rows
 private:
  friend class TieredQIndex;
  friend class TieredQIVFIndex;
  friend class IVFGraphIndex;
  tieredq_detail::DocumentBits documents_;
  std::vector<uint32_t> list_rows_;  // allowed rows per list (IVF), or among the built rows (IVFGraph)
  size_t rows_ = 0;
  uint64_t revision_ = 0;
};
struct TieredQSearch {
  const TieredQFilter* filter = nullptr;
  bool fast = false;  // as search_fast()
};
class TieredQIndex {
 public:
  // Fast mode owns only its approximate search representation; the mode is persisted.
  explicit TieredQIndex(TieredQ codec, TieredQIndexMode mode = TieredQIndexMode::fast);
  ~TieredQIndex();
  TieredQIndex(const TieredQIndex&) = default;
  TieredQIndex& operator=(const TieredQIndex&) = default;
  TieredQIndex(TieredQIndex&& other) noexcept
      : codec_(std::move(other.codec_)), fast_mode_(other.fast_mode_), payload_(std::move(other.payload_)),
        external_fine_(other.external_fine_), target_prefix_bits_(other.target_prefix_bits_),
        max_prefix_width_(other.max_prefix_width_), fast_(std::move(other.fast_)), fine_tiers_(std::move(other.fine_tiers_)), fine_(std::move(other.fine_)),
        count_(std::exchange(other.count_,0)), manifold_buckets_(std::move(other.manifold_buckets_)),
        manifold_ids_(std::move(other.manifold_ids_)), manifold_sizes_(std::move(other.manifold_sizes_)), rows_(std::move(other.rows_)) {}
  TieredQIndex& operator=(TieredQIndex&& other) noexcept {
    if (this!=&other) {
      codec_=std::move(other.codec_); fast_mode_=other.fast_mode_; payload_=std::move(other.payload_);
      external_fine_=other.external_fine_;
      target_prefix_bits_=other.target_prefix_bits_;
      max_prefix_width_=other.max_prefix_width_;
      fast_=std::move(other.fast_); fine_tiers_=std::move(other.fine_tiers_); fine_=std::move(other.fine_);
      count_=std::exchange(other.count_,0); manifold_buckets_=std::move(other.manifold_buckets_);
      manifold_ids_=std::move(other.manifold_ids_); manifold_sizes_=std::move(other.manifold_sizes_);
      rows_=std::move(other.rows_);
    }
    return *this;
  }
  const TieredQ& codec() const { return codec_; }
  size_t size() const { return count_; }
  TieredQIndexMode mode() const { return fast_mode_ ? TieredQIndexMode::fast : TieredQIndexMode::full; }
  // Actual fast-data dispatch; false when no fast representation is present.
  bool uses_scalar_fast_scan() const;
  static bool native_fast_scan_available();
  size_t payload_bytes() const;
  // Allocated vector data and fast-cache state, including its derived query projection/codebooks and a fine-tier
  // model's prefix view (beyond the arrays it shares with codec()). Excludes codec memory, allocator bookkeeping,
  // query state and top-k scratch.
  size_t storage_bytes() const;
  size_t bytes_per_vector() const;
  // ids null: the ids after the largest one ever used (row numbers, unless others were given). Throws
  // std::invalid_argument, adding nothing, for ids that are in the index or repeated.
  void add(const float* rows, size_t count, const uint64_t* ids = nullptr);
  // Searches that write uint64 ids return caller ids; the others count stored rows, deleted ones included. Deleted
  // rows are never returned: batches of the latter pad with id UINT32_MAX and score -inf, single searches end early.
  TieredQDrift drift() const;
  size_t live_size() const { return rows_.ids.live(); }
  bool contains(uint64_t id) const { return rows_.ids.find(id).has_value(); }
  // Deletes the rows with these ids and returns how many there were; unknown ids are skipped.
  size_t remove(const uint64_t* ids, size_t count);
  bool remove(uint64_t id) { return remove(&id, 1) != 0; }
  // Frees the storage of deleted rows. Remaining rows keep their ids and scores; row numbers change.
  void compact();
  // Restricts searches to these ids. Throws std::out_of_range for an id that is not in the index and
  // std::invalid_argument for an empty list.
  TieredQFilter make_filter(const uint64_t* ids, size_t count) const;
  // Results per query: min(k, live or allowed rows).
  size_t result_width(size_t k, const TieredQFilter* filter = nullptr) const;
  // Writes rows x result_width() scores and caller ids, best first. One query is searched as search() does.
  void search_batch(const float* queries, size_t rows, size_t k, float* scores, uint64_t* ids,
                    const TieredQSearch& options = {}) const;
  std::vector<TieredQHit> search(const float* query, size_t k,
                                TieredQKernel kernel = TieredQKernel::automatic) const;
  // Optional auxiliary cache for exact-mode indexes; fast-only indexes need no rebuild.
  // Wide tiers use a nibble prefix scan followed by exact candidate rescoring.
  // Successful nonempty appends invalidate only an exact-mode auxiliary cache.
  // No supported native kernel leaves exact-mode indexes without this optional cache.
  void build_fast_scan();
  bool has_fast_scan() const { return fast_!=nullptr; }
  // Full scan using fast data, or exact fallback when an exact-mode cache is absent.
  std::vector<TieredQHit> search_fast(const float* query, size_t k) const;
  // Batched search over rows x dimensions queries. Results are rows x min(k, size()) in
  // row-major order; the caller owns both output arrays. Uses TieredQ's native thread pool.
  void search_batch(const float* queries, size_t rows, size_t k,
                    float* scores, uint32_t* ids) const;
  // Same contract as search_batch, using fast data. A portable scorer handles saved
  // representations unsupported by local native kernels; absent exact-mode caches fall back.
  void search_batch_fast(const float* queries, size_t rows, size_t k,
                         float* scores, uint32_t* ids) const;
  // The bytes that save() writes, checksum included.
  std::vector<uint8_t> serialize() const;
  static TieredQIndex deserialize(const std::vector<uint8_t>& bytes);
  void save(const std::string& path) const;
  static TieredQIndex load(const std::string& path);
 private:
  using ContainerSink=std::function<void(const std::vector<uint8_t>& model,const std::vector<uint8_t>& payload,uint32_t kind)>;
  void write_container(const ContainerSink& sink) const;
  static TieredQIndex read_container(tieredq_detail::OpenFile file);
  std::vector<uint8_t> rows_payload() const;
  // Model-space searches; the public searches lift queries once and map the scores they return.
  // allowed: the documents a search may return, one entry per manifold; empty for all.
  using Allowed = std::span<const std::vector<uint64_t>>;
  std::vector<uint8_t> add_rows(const float* rows, size_t count);
  std::vector<TieredQHit> search_allowed(const float* query, size_t k, TieredQKernel kernel, Allowed allowed) const;
  std::vector<TieredQHit> search_fast_allowed(const float* query, size_t k, Allowed allowed) const;
  void search_batch_allowed(const float* queries, size_t rows, size_t k, float* scores, uint32_t* ids, Allowed allowed) const;
  void search_batch_fast_allowed(const float* queries, size_t rows, size_t k, float* scores, uint32_t* ids,
                                 Allowed allowed) const;
  std::vector<TieredQHit> search_model(const float* query, size_t k, TieredQKernel kernel, Allowed allowed) const;
  std::vector<TieredQHit> search_fast_model(const float* query, size_t k, Allowed allowed) const;
  void search_batch_model(const float* queries, size_t rows, size_t k, float* scores, uint32_t* ids, Allowed allowed) const;
  void search_batch_fast_model(const float* queries, size_t rows, size_t k, float* scores, uint32_t* ids,
                               Allowed allowed) const;
  void finish_scores(const float* query, float* scores, size_t count) const;
  // Appends rows already encoded by codec() (bytes_per_vector() each).
  static TieredQIndex make_external_fine(TieredQ, uint32_t, uint32_t = 0);
  // Fast storage of IVF lists: a split code's prefix rows get metadata fitted to the prefix (#54, +4 B/row), so
  // the scan ranks its candidates better than with the full code's pair.
  // target_prefix_bits 0: the automatic split.
  static TieredQIndex make_list_storage(TieredQ codec, uint32_t target_prefix_bits = 0, uint32_t max_prefix_width = 0);
  void split_at(uint32_t target_prefix_bits, uint32_t max_prefix_width);
  // Moves a split index to such metadata, recomputed from the stored codes; briefly holds both storages.
  void refit_prefix();
  void configure_split_pieces(const std::vector<std::pair<uint32_t,uint8_t>>& pieces);
  void configure_split(const std::vector<uint32_t>& widths);
  using FineSink = std::function<void(const uint8_t*, size_t)>;
  void add_encoded(const uint8_t* rows, size_t count, const FineSink& sink = {});
  // Writes encoded rows at given documents of a storage of `documents` documents, growing it as needed. Returns the
  // fine rows of an external split, which are not stored here.
  std::vector<uint8_t> store_encoded(const uint8_t* rows, size_t count, const uint32_t* places, size_t documents);
  // A copy holding only the given documents, in that order.
  TieredQIndex select(const std::vector<uint32_t>& documents) const;
  void own_fast_storage();  // copies fast data that other indexes share
  void split_encoded(const uint8_t* rows, size_t count, uint8_t* prefix_rows, uint8_t* fine_rows) const;
  size_t fine_bytes() const;
  uint32_t prefix_code_bits() const;
  bool is_external_fine() const { return external_fine_; }
  void extract_fine(const uint8_t*, size_t, uint8_t*, size_t = 0) const;
  void score_fine_external(const TieredQQuery&, const uint32_t*, const uint8_t*, size_t, size_t, float*) const;
  // Fills an empty fast-mode index from a serialized fast payload (tieredq_index_read.h).
  template<class Reader> void read_fast_payload(Reader& reader, size_t rows, bool allow_implicit_centroid = false);
  friend class TieredQIVFIndex;
  std::shared_ptr<tieredq_detail::FastScanCache> make_fast_storage(
      const uint8_t* rows, size_t count, bool compact_meta = true) const;
  TieredQ codec_;
  bool fast_mode_ = false;
  // Exact-mode planes across 16 documents; empty for fast-only indexes.
  std::vector<uint8_t> payload_;
  bool external_fine_ = false;
  uint32_t target_prefix_bits_ = 0;
  uint32_t max_prefix_width_ = 0;
  std::shared_ptr<tieredq_detail::FastScanCache> fast_;
  // Fine-tier fast models (#26): the prefix view the scan uses, and every document's fine bits.
  std::shared_ptr<const tieredq_detail::FastFine> fine_tiers_;
  std::vector<uint8_t> fine_;
  size_t count_ = 0;
  // Multi-manifold flat index buckets (empty when codec_.manifolds() == 1).
  std::vector<TieredQIndex> manifold_buckets_;
  tieredq_detail::EliasFanoLists manifold_ids_;
  std::vector<uint32_t> manifold_sizes_;
  // Ids and deletions of rows given to add(); unused in an index that only stores another one's documents.
  struct Rows {
    tieredq_detail::LiveRows ids;
    tieredq_detail::DocumentBits live;  // empty while no row is deleted
    uint64_t revision = 0;
    mutable tieredq_detail::AtomicSharedPtr<tieredq_detail::RowDocuments> documents;  // several manifolds only
  };
  Rows rows_;
  std::shared_ptr<const tieredq_detail::RowDocuments> row_documents() const;  // null: documents are rows
  tieredq_detail::DocumentBits document_bits(bool set) const;
  void set_live_documents();
  const TieredQ& scan_codec() const;
  // Exact scores of scanned candidates; rows[i] is hits[i]'s prefix row (fine_read_slack readable bytes past each).
  void score_fine(const TieredQQuery& weights, TieredQHit* hits, size_t count, const uint8_t* const* rows) const;
  static void keep_best(std::vector<TieredQHit>& hits, size_t k);
  // Pass-1 candidate scan and Pass-2 exact rescore helpers shared by single-manifold and cross-manifold fine search.
  std::vector<TieredQHit> scan_fine_candidates(const float* query, size_t depth, std::vector<TieredQQuery>& weights,
                                               Allowed allowed) const;
  void rescore_fine_hits(const float* query, const TieredQQuery& weights, std::vector<TieredQHit>& hits) const;
  void scan_batch_fine_candidates(const float* queries, size_t rows, size_t depth, std::vector<TieredQQuery>& weights,
                                  std::vector<std::vector<TieredQHit>>& candidates, Allowed allowed) const;
  // Rescores every query's scanned candidates exactly and keeps each one's best k: decodes the distinct candidates of
  // a chunk of queries once, in document order (hits.id are fast-storage documents).
  void rescore_candidates(const TieredQQuery* weights, std::vector<std::vector<TieredQHit>>& candidates,
                          size_t k) const;
  // Room for count documents ahead of an empty index's appends.
  void reserve_rows(size_t count);
  // Fast payload bytes (storage, then fine rows) as save() and TieredQIVFIndex persist them.
  std::vector<uint8_t> fast_payload() const;
  // Query weights for fine-tier scans and rescoring, from the scan's own projection where it has one.
  std::vector<TieredQQuery> fine_query_weights(const float* queries, size_t rows) const;
};
// Fast-mode inverted-file index. With lists == 0 each of the codec's k-means centroids (at most 256) forms one list
// at no extra storage; otherwise build trains a separate k-means coarse quantizer with that many lists (seeded sample
// of at least 32,768 or 64 rows per list, or the sample given to train_lists) and stores its centroids. Coarse lists
// live in model space for inner product and cosine, and in input space for L2 (plain L2 k-means: the L2 lift's model
// space is dominated by row norms). Lists are
// stored contiguously in one fast representation, so every list scan uses the flat index's kernels; each list starts
// on a 32-document boundary (padded with copies of its last row, which are never returned). Search ranks lists by
// distance to the query in the coarse quantizer's space and scans the nearest nprobe nonempty lists. Ids are input
// row order. Build replaces the content.
// Range-checkpoint pruning of nibble scans on AVX-512, AVX2 and NEON. Other scans ignore it.
// After a prefix a document skips the rest when its score bound cannot
// reach the running top k. With confidence 0 (default) the bound covers every suffix code, so hits equal the unpruned
// scan. A positive confidence bounds the suffix at that many standard deviations of its score for unit-Gaussian
// coordinates: approximate and faster. On OpenAI 100k at 4 bits/dim, confidence 8 kept recall at every nprobe.
// prefix_tiers automatic_prefix (default) sizes the prefix per scan: nibble scans leave a fixed share of their work to
// the suffix (larger with a positive confidence). Other values prune after
// that many tiers when the model has more; prefix_tiers 3 prunes more for a small recall loss.
struct TieredQPruning {
  static constexpr uint32_t automatic_prefix = 0;
  double confidence = 0;
  uint32_t prefix_tiers = automatic_prefix;
};
// Coarse list training and assignment of TieredQIVFIndex builds (#48); build-time only, not persisted. iterations
// counts the Lloyd iterations of list training. assignment_supers > 0 assigns rows (in every training iteration and in
// the build) to their nearest list among the members of their assignment_probes nearest supers, a k-means of the
// lists' centroids into assignment_supers groups: on Qwen 1024-D (500K rows, 32K lists) 256 supers and 16 probes gave
// 99.0% exact labels at +0.1% objective, 8.5x faster than exact assignment. Rows whose nearest list lies in a probed
// super get the exact label up to floating-point near-ties (both score the same rounded centroids; exact assignment
// sums in FP32 BLAS, restricted scoring in the binary16 panel kernel). 0 assigns exactly, via BLAS sgemm. Lists that
// build() trains itself use a seeded sample of max(32,768, sample_rows_per_list x lists) rows (train_lists() takes
// its own sample). These member defaults are exact Lloyd; automatic() (e-means, #45) is what an index uses unless
// set_coarse_training() overrides it, and lloyd() is the Lloyd recipe it replaced.
struct TieredQCoarseTraining {
  uint32_t iterations = 20;
  uint32_t assignment_supers = 0;
  uint32_t assignment_probes = 16;
  uint32_t sample_rows_per_list = 64;
  // > 0: e-means (mini-batch EMA k-means, #45) for this many passes over the sample instead of Lloyd iterations, with
  // the same exact or restricted assignment per batch. E-means streams its batches from the build's rows, so its
  // sample costs no RAM (sample_rows_per_list x lists may cover every row).
  double emeans_epochs = 0;
  // E-means' restricted batch assignment probes this many supers (0: assignment_probes); the final assignment of
  // every row keeps assignment_probes.
  uint32_t emeans_probes = 0;
  // > 0 (restricted assignment only): rows score their first probed super in full and the other probes' members first
  // by an exact lower bound on this many principal directions of the centroids, rescoring only members it cannot rule
  // out. Labels stay those of unbounded restricted assignment up to floating-point near-ties. On Qwen/MS MARCO
  // 8.84M x 1024 (64K lists, 256 x 16) 224 rescored 1.3% of the other probes' candidates: final assignment 38 vs 53 s,
  // build 160 vs 175 s on 2 seeds, recall@10 identical at every nprobe (#45); with the bound evaluated 16 candidates
  // per AVX-512 compare and parallel slot grouping, 29 s and build 152 s (#58). It pays only when a row's candidates
  // (assignment_probes x lists / assignment_supers) far outnumber the bound's dimensions: on MS MARCO 1M x 1024 it
  // slowed assignment at 8K lists (4.6 -> 7.6 s, ~512 candidates) and 32K (8.8 -> 11.9 s, ~2K). 0 scores every
  // member in full.
  uint32_t assignment_bound_dimensions = 0;
  // Restricted assignment from this many lists on (both recipes below).
  static constexpr uint32_t fast_lists = 8192;
  // The final assignment bounds on 224 dimensions from this many lists on (both recipes).
  static constexpr uint32_t bounded_lists = 65536;
  // E-means. From fast_lists lists on: 2 epochs over 256 rows per list (every row of 8.84M at 64K lists), batch rows
  // probing 4 of 256 supers, the final assignment 16. On Qwen/MS MARCO 8.84M x 1024 (64K lists, the #52 shipping
  // build) against lloyd(): build 179 vs 203 s, peak build RSS 15.4 vs 20.9 GB, recall@10 +0.003-0.009 at equal p50
  // latency (nprobe 96-1024), same serving RAM. From bounded_lists the final assignment bounds on 224 dimensions. Below:
  // exact e-means, 2.5 epochs over 256 rows per list (1M, 2,048 lists: training 5.9 vs 12.5 s, recall@10 at equal
  // rows scanned equal or higher).
  static TieredQCoarseTraining automatic(size_t lists);
  // Lloyd. From fast_lists lists on: 4 iterations on 40 rows per list (Faiss's budget) with 256 x 16 restricted
  // assignment (#52: within 0.002 recall@10 of exact Lloyd at 8K-32K lists on Qwen 1M, 25-43x faster); exact below.
  static TieredQCoarseTraining lloyd(size_t lists);
  void validate() const;
};
// Wall seconds of the last build() per phase: list training (0 for given lists), list assignment (0 for codec lists),
// encoding and storing the documents (codec lists: the encoding that finds their lists too), and the router.
struct TieredQBuildStats {
  double train_s = 0, assign_s = 0, encode_s = 0, router_s = 0;
};
// Two-level compressed coarse router (#47) for searches over many coarse lists, where ranking every
// centroid exactly is memory-bound (about 9 ms per query at 64K x 1024). The nonempty lists' centroids are grouped
// into supers (k-means, about one per lists_per_super centroids), stored as codes of a small L2 TieredQ IVF index
// (bits_per_dimension, 4-bit scan cap): a search ranks the supers exactly, scores the codes of the probed supers'
// member centroids, then re-ranks the best rerank of them exactly on the same rounded centroids the exact ranking uses
// and keeps the compressed order beyond them. The number of probed supers grows with nprobe: enough supers to hold
// expansion member centroids per wanted list, at least min_super_probes.
struct TieredQRouterConfig {
  uint32_t lists_per_super = 128;
  double bits_per_dimension = 2;
  uint32_t rerank = 64;           // tuned on Qwen 8.84M x 1024 at 64K lists: 256 cost 0.1-0.3 ms, not recall, above 0.945
  double expansion = 64;          // tuned on Qwen 8.84M x 1024 at 64K-128K lists (#47): more costs time, not recall
  uint32_t min_super_probes = 32;
  uint64_t seed = 0;
  // Indexes with at least this many coarse lists build the router with this config unless remove_router() opts out.
  // On Qwen 1M x 1024 (#52) the router matched exact ranking's recall from 8K lists on and was faster (8K: 0.25 ms of
  // 1.4-3 ms per query; 32K: 2.8 vs 6.1 ms at recall 0.957); at 4K, where every super is probed, it was 0.1 ms slower.
  static constexpr uint32_t automatic_lists = 8192;
  void validate() const;
};
// Per-search choice of coarse ranking. automatic uses the router whenever one is built, for single queries and batches
// alike: on Qwen 8.84M x 1024 at 64K lists, 32-thread batches through the router reached 1.4x the QPS of the exact GEMM
// ranking at equal nprobe (#51). router forces the router; exact ranks every centroid through the GEMM. super_probes > 0
// overrides the router's probed supers.
struct TieredQRouting {
  enum class Mode { automatic, router, exact };
  Mode mode = Mode::automatic;
  uint32_t super_probes = 0;
};
class TieredQRowSource;
class TieredQMemoryRows;
class TieredQExactRows;
// Order of an external tier's rows: the lists' stored order, or the input rows' ids.
enum class TieredQTierOrder { stored, input };
// An external tier's row: the whole code, or only the bits past the prefix in RAM.
enum class TieredQTierRows { prefix_and_suffix, suffix };
struct TieredQIVFSearch {
  size_t candidates = 0;  // as in TieredQIVFIndex::search
  const TieredQFilter* filter = nullptr;
  TieredQPruning pruning = {};
  TieredQRouting routing = {};
};
class TieredQIVFIndex {
 public:
  // lists 0: one list per codec centroid. Coarse indexes train their lists as TieredQCoarseTraining::automatic(lists)
  // says, and from TieredQRouterConfig::automatic_lists lists on build the router at its defaults; explicit
  // set_coarse_training(), build_router() and remove_router() override either.
  // prefix_bits > 0 scans about that many leading bits of each code and rescores candidates with the whole code, where
  // the default splits only codes wider than the scan kernels, at an automatic width.
  explicit TieredQIVFIndex(TieredQ codec, uint32_t lists = 0, uint64_t seed = 0, uint32_t prefix_bits = 0);
  // Keeps only the lists and a prefix of each code (0: 1 bit per dimension) in RAM. The rest is a tier of fixed-size
  // rows, written by build(rows, count, tier_path), write_tier() or build_tier() and attached from RAM or SSD with
  // attach_tier(), that searches rescore their candidates with. max_scan_bits caps the prefix's code width (0:
  // automatic).
  static TieredQIVFIndex with_external_tier(TieredQ codec, uint32_t lists = 0, uint64_t seed = 0,
                                            uint32_t prefix_bits = 0,
                                            TieredQTierRows tier_rows = TieredQTierRows::suffix,
                                            uint32_t max_scan_bits = 0);
  // List count for rows vectors: the power of two nearest rows / r, or 0 (codec lists) where that is at most the
  // codec's 256 centroids. r falls log-linearly from 560 rows per list at 1M rows to 135 at 8.84M (held outside),
  // which gives the best measured counts: 2K lists on Qwen 1M x 1024 (10-15% lower p50 than 4K from recall@10 0.95 to
  // 0.975, two seeds; 4K beat 8K-32K) and on VIBE arxiv 1.34M x 768 (26-32% more QPS/GB than 4K at k = 100, 14-20% more
  // QPS at k = 10), and 64K at 8.84M (#52). Codec lists below about 143K rows.
  static uint32_t automatic_lists(size_t rows);
  // Scan cap for an IVF codec trained with config (its max_scan_bits when set): 4 at up to 2 bits per dimension for
  // fast targets without fine tiers, where every tier then scans on the nibble kernels (1.7x RaBitQ's IVF QPS at equal
  // recall and memory on OpenAI 100k, about 0.006 recall at full probe); 0 (the codec's automatic cap) otherwise, as
  // the 4-bit cap loses recall at 4 bits per dimension.
  static uint32_t automatic_scan_bits(const TieredQConfig& config);
  const TieredQ& codec() const { return documents_.codec(); }
  // Coarse indexes only: trains the lists on sample (rows x config().dimensions, at least one row per list) instead
  // of on a sample of build()'s rows, so a partition learned on earlier data serves later builds unchanged. Loaded
  // indexes with trained lists keep them the same way.
  void train_lists(const float* sample, size_t rows);
  // Coarse indexes only: fixes the lists to given centroids (lists() x coarse_dimensions() floats, row-major) instead
  // of training them, e.g. a partition trained elsewhere; build() then only assigns. Centroids are in the coarse
  // space: input vectors for L2 and inner product, normalized vectors for cosine.
  void set_lists(const float* centroids);
  // Coarse indexes only: list training for later train_lists() and build() calls, overriding the automatic one.
  void set_coarse_training(TieredQCoarseTraining training);
  // The training later builds use: the one set, else automatic(lists()) (coarse indexes only).
  TieredQCoarseTraining coarse_training() const;
  // Floats per coarse centroid in the routing space.
  size_t coarse_dimensions() const { return input_space_coarse_ ? codec().config().dimensions : codec().model_dimensions(); }
  void build(const float* rows, size_t count);
  // Fills out (count x config().dimensions floats, row-major) with the input rows ids[0..count), for builds whose rows
  // are not held as one float array (e.g. decoded from a compact store). Called from the building thread only.
  using RowLoader = std::function<void(const uint32_t* ids, size_t count, float* out)>;
  // The same build pulling rows through a loader, a bounded chunk at a time; equals build() on the loaded rows.
  // tier_path (external tiers) also writes the tier to that file and attaches it, read as the tier file attached before.
  // Building detaches any other tier and the exact rows.
  void build(const RowLoader& rows, size_t count, const std::string& tier_path = {});
  // Coarse indexes only: builds the two-level router over the current lists (now when built, otherwise at the next
  // build) and rebuilds it after every later build(), set_lists() or train_lists() and build. Loaded indexes keep theirs.
  void build_router(TieredQRouterConfig config = {});
  // Drops the router and its config, so searches rank every centroid exactly and later builds add none.
  void remove_router();
  bool has_router() const { return bool(router_); }
  // Router codes, its super index and the row-major centroid copy for the exact re-rank; included in storage_bytes().
  size_t router_bytes() const;
  const TieredQBuildStats& build_stats() const { return build_stats_; }
  size_t size() const { return size_; }
  size_t lists() const { return list_rows_.size(); }
  size_t list_size(size_t list) const { return list_rows_.at(list); }
  // The list of every input row (row order), e.g. to share the partition with another index.
  std::vector<uint32_t> list_assignment() const;
  // Fast representation (including list padding), list offsets and the Elias-Fano id lists.
  size_t storage_bytes() const;
  // candidates: rows a split code's prefix scan passes to rescoring, at least k (0: automatic, from k, the rows and
  // the prefix's residual). Unsplit codes score once and ignore it. An
  // external tier must be attached; its automatic shortlist is tier_candidates(k).
  std::vector<TieredQHit> search(const float* query, size_t k, size_t nprobe, TieredQPruning pruning = {},
                                 TieredQRouting routing = {}, size_t candidates = 0) const;
  // Results are rows x min(k, size()) in row-major order; slots past the probed rows hold id UINT32_MAX and
  // score -inf. Queries are split across TieredQ's native thread pool; a single query scans on the calling thread.
  void search_batch(const float* queries, size_t rows, size_t k, size_t nprobe, float* scores, uint32_t* ids,
                    TieredQPruning pruning = {}, TieredQRouting routing = {}, size_t candidates = 0) const;
  // The same searches with the queries' codec().query_weights() prepared by the caller, which can reuse
  // them for rescoring without projecting each query again.
  std::vector<TieredQHit> search(const float* query, const TieredQQuery& weights, size_t k, size_t nprobe,
                                 TieredQPruning pruning = {}, TieredQRouting routing = {}, size_t candidates = 0) const;
  void search_batch(const float* queries, const TieredQQuery* weights, size_t rows, size_t k, size_t nprobe,
                    float* scores, uint32_t* ids, TieredQPruning pruning = {}, TieredQRouting routing = {},
                    size_t candidates = 0) const;
  // Rows have caller ids: their input row numbers, or the ones set_ids() gives a freshly built index (throws
  // std::invalid_argument for repeated ids). Searches that write uint64 ids return them; everything else, including
  // the searches that write uint32 ids, counts input rows. Deleted rows stay stored, but no search returns them.
  void set_ids(const uint64_t* ids, size_t count);
  // Encodes count rows with the trained codec and adds them to their nearest lists; an empty index is built from them.
  // ids null: the ids after the largest one ever used. Throws std::invalid_argument, adding nothing, for ids that are
  // in the index or repeated. An external tier's bytes of added rows stay in RAM; rows an empty index is built from go
  // to tier_path when given.
  void add(const float* rows, size_t count, const uint64_t* ids = nullptr, const std::string& tier_path = {});
  // Drops deleted rows and packs added ones into their lists: the RAM and speed of a fresh build with this codec and
  // these lists. Remaining rows keep their ids and scores; row numbers change. Holds a second copy of the codes while
  // it runs. An attached external tier moves into RAM, or with a tier_path to that file, which is then attached. A saved index still needs
  // its old tier file: compact to a new one, save the index, then delete the old file.
  void compact(const std::string& tier_path = {});
  // Rows of the last build() or compact(), which row sources of an external tier hold; size() counts added rows as well.
  size_t built_rows() const { return size_ - added_.count(); }
  TieredQDrift drift() const;
  size_t live_size() const { return live_.live(); }
  bool contains(uint64_t id) const;
  // Deletes the rows with these ids and returns how many there were; unknown ids are skipped.
  size_t remove(const uint64_t* ids, size_t count);
  bool remove(uint64_t id) { return remove(&id, 1) != 0; }
  // Restricts searches to these ids. Throws std::out_of_range for an id that is not in the index and
  // std::invalid_argument for an empty list.
  TieredQFilter make_filter(const uint64_t* ids, size_t count) const;
  // Results per query: min(k, live or allowed rows).
  size_t result_width(size_t k, const TieredQFilter* filter = nullptr) const;
  // Writes rows x result_width() scores and caller ids, best first. With a filter, a query probes more than nprobe lists
  // until they hold enough allowed rows for about the recall of an unfiltered search. Every slot is filled.
  void search_batch(const float* queries, size_t rows, size_t k, size_t nprobe, float* scores, uint64_t* ids,
                    const TieredQIVFSearch& options = {}) const;
  bool has_external_tier() const { return external_fine_; }
  TieredQTierRows tier_rows() const { return tier_rows_; }
  // Code bits the scan reads, and the widest code of one coordinate, prefix plus suffix.
  uint32_t prefix_bits() const;
  uint32_t max_refinement_bits() const;
  static constexpr size_t default_tier_candidates = 40;
  static size_t tier_candidates(size_t k) { return std::max(default_tier_candidates, 2 * k); }
  size_t tier_bytes_per_vector() const;
  // Tier rows of the input rows with ids [first, first + count) (rows: count x dimensions, as given to build), in id
  // order, for a row source.
  void encode_tier(const float* rows, size_t first, size_t count, uint8_t* out) const;
  // Both consume input ids and emit stored order.
  void write_tier(const std::string& path, const RowLoader& rows) const;
  std::shared_ptr<const TieredQMemoryRows> build_tier(const RowLoader& rows) const;
  std::vector<uint8_t> reorder_tier_to_stored(const uint8_t* input_order_rows, size_t count) const;
  void attach_tier(std::shared_ptr<const TieredQRowSource> tier, TieredQTierOrder order = TieredQTierOrder::stored);
  bool has_tier() const { return tier_ != nullptr; }
  // Identifies the tier rows that belong to the built rows, in the given order: a hash of the codec, the lists and every
  // row's stored metadata. Tier files carry it, and attaching one written for other content or in another order throws.
  uint64_t tier_fingerprint(TieredQTierOrder order = TieredQTierOrder::stored) const;
  // The file of the attached tier, or the one load() looked for and did not find; empty for tiers in RAM.
  const std::string& tier_path() const { return tier_file_.path; }
  // Optional final stage over an external tier: its best max(k, finals) candidates are rescored with their exact rows
  // (one per indexed vector, in id order), e.g. an SQ8 store left on SSD. Null detaches it.
  void attach_exact(std::shared_ptr<const TieredQExactRows> exact, size_t finals);
  bool has_exact() const { return exact_ != nullptr; }
  size_t finals() const { return finals_; }
  // The two steps of a search over a tier the caller stores: the scan's candidates (rows x min(candidates, size())
  // input ids, padded with UINT32_MAX), then their rescoring from one tier row per slot.
  void candidates_batch(const float* queries, size_t rows, size_t candidates, size_t nprobe, float* scores,
                        uint32_t* ids, TieredQPruning pruning = {}, TieredQRouting routing = {}) const;
  void rescore_batch(const float* queries, size_t rows, const uint32_t* candidates, size_t depth,
                     const uint8_t* tier_rows, size_t k, float* scores, uint32_t* ids) const;
  // The nprobe lists a search of query would scan, nearest first (empty lists skipped), ranked as routing says.
  std::vector<uint32_t> probe_lists(const float* query, size_t nprobe, TieredQRouting routing = {}) const;
  // Stored document of every input row id (id order), to address document_rows().
  std::vector<uint32_t> id_documents() const;
  // codec().encode() rows (bytes_per_vector() each) of stored documents, recovered exactly from the list storage, so
  // an index keeps no row-major copy of its codes.
  void document_rows(const uint32_t* documents, size_t count, uint8_t* rows) const;
  // Self-contained bytes (model, lists and fast payload) for an engine's own storage container.
  std::vector<uint8_t> serialize() const;
  // tier_path as for load(), which also looks next to its file.
  static TieredQIVFIndex deserialize(const std::vector<uint8_t>& bytes, const std::string& tier_path = {});
  void save(const std::string& path) const;
  // An external tier attached from a file is attached again: from tier_path, or else from a file of its name next to
  // path or where it was. Without such a file the index loads without its tier; one that does not match throws.
  static TieredQIVFIndex load(const std::string& path, const std::string& tier_path = {});
  // The bytes save() writes, checksum included. load_bytes() also reads serialize() bytes.
  std::vector<uint8_t> save_bytes() const;
  static TieredQIVFIndex load_bytes(const std::vector<uint8_t>& bytes, const std::string& tier_path = {});
 private:
  bool external_fine_ = false;
  uint32_t target_prefix_bits_ = 0;
  uint32_t max_prefix_width_ = 0;
  struct ExternalCandidate {
    float score;
    uint32_t local_doc, list, pos;
    uint16_t manifold;
  };
  struct ExternalQueryWeights {
    // One entry for a single model. For multiple models, only those touched in Pass 1 have weights.
    std::vector<TieredQQuery> by_manifold;
  };
  struct StoredLocation {
    uint32_t local_doc, global_stored_doc;
    uint16_t manifold;
  };
  using Locations = std::vector<StoredLocation>;
  // Documents a scan may return, one bit each by manifold; list_rows (allow lists only) counts them per list, so that
  // lists without any are not probed.
  using DocumentBits = tieredq_detail::DocumentBits;
  using RowDocuments = tieredq_detail::RowDocuments;
  struct RowFilter {
    const DocumentBits* documents = nullptr;
    const std::vector<uint32_t>* list_rows = nullptr;
  };
  // Mean squared distance of rows to their lists' centroids, or without a coarse quantizer to their codes.
  double mean_distance(const float* rows, size_t count, const uint32_t* nearest) const;
  void reset_live_rows();
  std::shared_ptr<const RowDocuments> row_documents() const;
  void extend_row_documents(const std::vector<uint32_t>& documents, const std::vector<uint8_t>& storages);
  DocumentBits document_bits(bool set) const;
  // A list's storage: its manifold's documents, or the only ones.
  size_t storage_of(size_t list) const { return list_manifold_.empty() ? 0 : list_manifold_[list]; }
  TieredQIndex& storage_documents(size_t storage) { return manifold_docs_.empty() ? documents_ : manifold_docs_[storage]; }
  // Rows per list, added ones included.
  const std::vector<uint32_t>& searchable_rows() const { return added_.empty() ? list_rows_ : searchable_rows_; }
  std::vector<uint32_t> nearest_lists(const float* rows, size_t count) const;
  void restore_centroids(size_t storage);
  void add_chunk(const float* rows, size_t count, const uint32_t* nearest, const uint64_t* ids);
  using TierSink = std::function<void(const uint8_t*, size_t)>;
  void copy_tier(const std::vector<std::vector<uint32_t>>& documents, const std::vector<std::vector<uint32_t>>& rows,
                 const TierSink& sink) const;
  static size_t aligned_documents(size_t documents);
  // Takes the added rows of a payload once its list section is read.
  void adopt_added_rows(tieredq_detail::AddedRows added);
  void set_live_documents();
  void require_external() const;
  void detach_tiers();
  void search_tier(const float* queries, size_t rows, size_t k, size_t nprobe, float* scores, uint32_t* ids,
                   TieredQPruning pruning, TieredQRouting routing, size_t candidates, const RowFilter* filter) const;
  // The attached tier's rows of the candidates, in a per-thread buffer valid until the next call.
  const uint8_t* read_tier(const ExternalCandidate* pool, const uint32_t* candidates, size_t found) const;
  std::shared_ptr<const Locations> ensure_locations() const;
  void rank(const float* query, const ExternalQueryWeights* weights, const ExternalCandidate* pool, size_t found,
            const uint32_t* input_ids, const uint8_t* data, size_t width, float* scores, uint32_t* ids) const;
  size_t rescore_exact(const float* query, const uint32_t* candidates, const uint32_t* order, size_t staged,
                       size_t kept, float* scores, uint32_t* ids) const;
  void scan_external_candidates(const float*, size_t, size_t, size_t, TieredQPruning, TieredQRouting,
      std::vector<std::vector<ExternalCandidate>>&, std::vector<ExternalQueryWeights>* weights = nullptr,
      const RowFilter* filter = nullptr) const;
  std::vector<uint32_t> manifold_doc_offsets() const;
  size_t external_tier_row_bytes(bool full_rows) const;
  void external_rescore_query(const float*, const ExternalQueryWeights* weights, const ExternalCandidate*, size_t,
      const uint8_t*, size_t, bool, float*) const;
  template<class Document> void mixed_rows(std::vector<uint32_t>& lists, std::vector<uint32_t>& positions,
                                           Document document, uint32_t* rows) const;
  void candidate_input_ids(const ExternalCandidate*, size_t, uint32_t*) const;
  void write_external_tier(const std::string&, const RowLoader&, bool) const;
  std::vector<StoredLocation> id_locations() const;
  void encode_external_tier_by_id(const float*, size_t, size_t, bool, uint8_t*, size_t,
      const std::vector<StoredLocation>*) const;
  const TieredQIndex& tier_docs(size_t m) const;
  void build_multi_manifold(const RowLoader& rows, size_t count, TieredQRowFileWriter* writer = nullptr,
                    bool full_rows = false, size_t tier_stride = 0);
  void search_rows_multi_manifold(const float* queries, size_t rows, size_t k, size_t nprobe,
                                  float* scores, uint32_t* ids, TieredQPruning pruning, TieredQRouting routing, size_t shortlist,
                   std::vector<std::vector<ExternalCandidate>>* pass = nullptr,
                   std::vector<ExternalQueryWeights>* pass_weights = nullptr,
                   const RowFilter* filter = nullptr) const;
  std::vector<uint32_t> probe_lists_multi_manifold(const float* query, size_t nprobe, TieredQRouting routing,
                                                   const RowFilter* filter) const;
  tieredq_detail::ProbeTarget probe_target(size_t probes, const RowFilter* filter) const;
  void write_multi_manifold(tieredq_detail::Writer& writer) const;
  template<class Reader> static TieredQIVFIndex read_multi_manifold(TieredQ model, Reader& reader,
                                                                     tieredq_detail::AddedRows added);
  std::vector<TieredQHit> search_hits(const float* query, const TieredQQuery* weights, size_t k, size_t nprobe,
                                      TieredQPruning pruning, TieredQRouting routing, size_t candidates) const;
  void search_rows(const float* queries, const TieredQQuery* weights, size_t rows, size_t k, size_t nprobe,
                   float* scores, uint32_t* ids, TieredQPruning pruning, TieredQRouting routing, size_t shortlist,
                   std::vector<std::vector<ExternalCandidate>>* pass = nullptr,
                   std::vector<ExternalQueryWeights>* pass_weights = nullptr,
                   const RowFilter* filter = nullptr) const;
  void refresh_router();
  const float* model_rows(const float* rows, size_t first, size_t count, std::vector<float>& buffer) const;
  std::vector<uint32_t> coarse_lists(const RowLoader& rows, size_t count);
  // build()'s work; build() returns freed heap once this has destroyed its buffers.
  void encode_lists(const RowLoader& rows, size_t count, TieredQRowFileWriter* writer = nullptr,
                    bool full_rows = false, size_t tier_stride = 0);
  void write_lists(tieredq_detail::Writer& writer) const;
  void write_payload(tieredq_detail::Writer& writer) const;
  template<class Reader> static TieredQIVFIndex read_lists(TieredQ model, Reader& reader, uint32_t version,
                                                            tieredq_detail::AddedRows added);
  template<class Reader> static TieredQIVFIndex read_payload(TieredQ model, Reader& reader);
  // Version 2 payloads store every padded document's id raw; build() wrote them ascending per list.
  template<class Reader> void read_router(Reader& reader);
  struct Place { uint32_t list, position; };
  Place place_of(size_t document) const;
  bool live(size_t document) const;  // not list padding
  // Input rows of hits on stored documents.
  std::vector<uint32_t> hit_rows(const std::vector<TieredQHit>& hits) const;
  size_t stored_documents() const;
  TieredQIndex documents_;
  std::vector<uint32_t> list_begin_, list_rows_; // first document and live rows per list (packed, or padded on load)
  tieredq_detail::EliasFanoLists ids_;           // input rows of every list, ascending
  size_t size_ = 0;
  uint32_t coarse_lists_ = 0;                    // 0: lists are the codec's centroids
  uint64_t seed_ = 0;
  bool fixed_lists_ = false;                     // train_lists() trained coarse_; build() only assigns
  std::optional<TieredQCoarseTraining> coarse_training_;  // unset: automatic(lists)
  TieredQBuildStats build_stats_;
  // Coarse centroids live in input space (new L2 indexes: plain L2 k-means, assignment and ranking on the input
  // vectors) instead of the codec's model space (inner product and cosine).
  bool input_space_coarse_ = false;
  // Rows [first, first + count) in the coarse quantizer's space.
  const float* coarse_rows(const float* rows, size_t first, size_t count, std::vector<float>& buffer) const;
  std::shared_ptr<const tieredq_detail::CoarseQuantizer> coarse_;
  std::shared_ptr<const TieredQRouterConfig> router_config_;  // set by build_router()
  std::shared_ptr<const tieredq_detail::CoarseRouter> router_;
  // Multi-manifold IVF storage (empty when codec().manifolds() == 1): each global list l belongs to one manifold
  // list_manifold_[l], and its rows live contiguously at list_begin_[l] inside manifold_docs_[list_manifold_[l]].
  std::vector<uint8_t> list_manifold_;
  std::vector<uint8_t> list_local_cid_;
  std::vector<TieredQIndex> manifold_docs_;
  // External tier (external_fine_) and the optional exact rows.
  TieredQTierRows tier_rows_ = TieredQTierRows::suffix;
  TieredQTierOrder tier_order_ = TieredQTierOrder::stored;
  std::shared_ptr<const TieredQRowSource> tier_;
  struct TierFile {
    std::string path;  // absolute
    uint32_t reads = 0, queue_depth = 1;  // TieredQFileReads
  };
  TierFile tier_file_;
  // Attaches a file this index just wrote, read as given.
  void attach_written_tier(const std::string& path, const TierFile& read_as);
  size_t container_rows() const;
  static TieredQIVFIndex read_container(tieredq_detail::OpenFile file);
  void attach_saved_tier(const std::string& index_path, const std::string& tier_path);
  std::shared_ptr<const TieredQExactRows> exact_;
  size_t finals_ = 0;
  tieredq_detail::LiveRows live_;
  tieredq_detail::AddedRows added_;
  std::vector<uint32_t> searchable_rows_;  // once rows were added
  std::vector<uint8_t> added_tier_;        // external tier rows of added rows, in row order
  DocumentBits live_documents_;            // a bit per stored document; empty while none is deleted
  uint64_t revision_ = 0;
  mutable tieredq_detail::AtomicSharedPtr<RowDocuments> row_documents_;  // built by remove() and make_filter()
  mutable tieredq_detail::AtomicSharedPtr<Locations> lazy_locations_;  // rescore_batch and multi-manifold encode_tier
};
// Sets the maximum worker thread count used by TieredQ's C++20 thread pool (0 restores the default from
// TIEREDQ_NUM_THREADS, OMP_NUM_THREADS, or std::thread::hardware_concurrency()).
void set_num_threads(size_t threads);
size_t get_num_threads();

} // namespace tq
