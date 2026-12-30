// IVFGraphIndex internals: the arrays build() writes and search() reads (see ivf_graph.h for the model).
//
// Layout: coarse lists are renumbered into slots and each slot's fine cells into positions pos = slot * m + i along
// nearest-neighbour chains of their centroids, so cells selected together are read contiguously. Records (one per
// row) are grouped by position: record_offsets[pos] .. record_offsets[pos + 1]. Every per-row array is in record
// order; ids maps a record to its input row.
// Bit-plane 4-bit codes over pca_dims (>= 128): `hi` holds the 2-bit MSBs of dims 0..127 (32 B, byte j = dims j,
// 32 + j, 64 + j, 96 + j in bit pairs 0-1 .. 6-7); `suffix` holds the 2-bit LSBs of dims 0..127 in the same layout,
// then dims 128.. as 4-bit blocks of 64 (byte j of a block: dim j in the low nibble, dim 32 + j in the high one).
// A code is 4 * msb + lsb.
#pragma once
#include "tieredq/ivf_graph.h"
#include "tieredq_centroid_dots.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace tq {
namespace tieredq_detail {
// Internal accessor for IVFGraphIndex's TieredQ final stage (no public TieredQ ABI change).
struct TieredQAccess {
  static const std::vector<std::vector<float>>& levels(const TieredQ& c) { return c.levels_; }
  static std::pair<double, double> score_map(const TieredQ& c, const float* query) { return c.score_map(query); }
  static void warm_gemm_basis(const TieredQ& c) { (void)c.gemm_basis(); }
  // query_weights() without its centroid terms, which fill_centroids() adds for the centroids a rerank meets. lifted
  // receives the model queries (rows x model dimensions) those dots need.
  static bool defers_centroids(const TieredQ& c) {
    return !c.query_decoder_ && c.config_.metric == TieredQMetric::cosine && single_query_dots_supported();
  }
  static void project_ranks(const TieredQ& c, const float* queries, size_t rows, std::vector<float>& lifted,
                            std::vector<float>& correction, std::vector<TieredQQuery>& out) {
    lifted.resize(rows * c.model_dimensions());
    correction.resize(rows);
    out.resize(rows);
    c.lift_queries(queries, rows, lifted.data());
    c.project_query_ranks(lifted.data(), rows, out.data(), correction.data());
  }
  static void fill_centroids(const TieredQ& c, const float* lifted, float correction, const uint8_t* ids, size_t count,
                             TieredQQuery& out) {
    for_listed_centroid_dots(lifted, c.centroids_.data(), c.model_dimensions(), ids, count,
                             [&](size_t id, float dot) { c.set_centroid_terms(id, dot, correction, out); });
  }
  static void compact(TieredQ& c) {
    c.tiers_.shrink_to_fit();
    c.mean_.shrink_to_fit();
    c.sigma_.shrink_to_fit();
    c.levels_.shrink_to_fit();
    for (auto& l : c.levels_) l.shrink_to_fit();
    c.centroid_half_norms_.shrink_to_fit();
    c.scan_plan_.shrink_to_fit();
  }
  static void release_encoder(TieredQ& c);
};
}  // namespace tieredq_detail

namespace ivf_graph {
constexpr size_t plane_dims = 128;   // dims of the MSB pass
constexpr size_t plane_bytes = 32;   // 2 bits x 128 dims
constexpr size_t block_dims = 64;    // 4-bit block width of the suffix tail
constexpr uint32_t no_row = UINT32_MAX;
class EnginePool;  // ivf_graph_engine.h

// Flat serving plan for single-row TieredQ scoring: tiers + contiguous L1-resident codebooks (padded for AVX2 loads).
struct TqTierPlan {
  uint32_t bit_offset = 0;
  uint32_t rank_start = 0;
  uint32_t dimensions = 0;
  uint32_t bits = 0;
  uint32_t table_offset = 0;
};
struct TqPlan {
  size_t code_bytes = 0;
  size_t row_bytes = 0;
  uint8_t cid_offset = 0;
  bool compact_meta = false;
  std::vector<TqTierPlan> tiers;
  std::vector<float> levels;
  // Per-centroid 8+8 compact metadata calibration: yf = f_lo[c] + f_step[c]*fq, factor = yf*yf; corr = c_lo[c] + c_step[c]*cq.
  std::vector<float> f_lo, f_step, c_lo, c_step;
};

// Per-column affine calibration for interleaved uint16_t term pairs: value = lo[col] + step[col] * float(code).
struct TermAffine {
  float lo[2] = {0.0f, 0.0f};
  float step[2] = {0.0f, 0.0f};
};

// Cache-line aligned storage for code rows, so a 32 B plane row never straddles two lines.
template <class T> struct LineAllocator {
  using value_type = T;
  static constexpr std::align_val_t alignment{64};
  LineAllocator() = default;
  template <class U> LineAllocator(const LineAllocator<U>&) {}
  T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), alignment)); }
  void deallocate(T* p, size_t) { ::operator delete(p, alignment); }
  bool operator==(const LineAllocator&) const { return true; }
};
template <class T> using LineVector = std::vector<T, LineAllocator<T>>;

inline size_t suffix_bytes(size_t pca_dims) { return plane_bytes + (pca_dims - plane_dims) / 2; }
inline size_t suffix_blocks(size_t pca_dims) { return (pca_dims - plane_dims) / block_dims; }
}  // namespace ivf_graph

struct IVFGraphIndex::State {
  IVFGraphConfig config;
  size_t rows = 0, lists = 0, fine_per_coarse = 0, pca_dims = 0, coarse_dims = 0;
  // Routing model: z = basis x - basis_offset (basis: pca_dims x dimensions, row-major; basis_offset = basis mean).
  std::vector<float> mean, basis, basis_offset;
  std::vector<float> coarse, coarse_norm;  // coarse centroids (first coarse_dims), lists x coarse_dims by slot
  // Per-dim quantization grids: value = lo + step * code.
  std::vector<float> fine_lo, fine_step, sketch_lo, sketch_step;
  // Fine cells by position: codes, |c|^2 and the MSB-pass |c_hi|^2 (+inf for empty cells).
  ivf_graph::LineVector<uint8_t> fine_hi, fine_suffix;
  std::vector<float> fine_bias, fine_hi_bias;
  std::vector<uint32_t> record_offsets;  // positions + 1
  // Sketches by record: codes; 16-bit affine MSB-pass [bias, outside norm] and full [bias, outside norm] terms.
  ivf_graph::LineVector<uint8_t> sketch_hi, sketch_suffix;
  std::vector<uint16_t> sketch_hi_terms, sketch_full_terms;
  ivf_graph::TermAffine sketch_hi_affine, sketch_full_affine;
  std::vector<uint32_t> record_cell, ids;
  // Final store by record.
  ivf_graph::LineVector<uint8_t> sq8;
  std::vector<float> sq8_lo, sq8_step, sq8_norm2;
  ivf_graph::LineVector<uint16_t> fp16;
  std::optional<TieredQ> tq_codec;
  ivf_graph::LineVector<uint8_t> tq_codes;
  ivf_graph::TqPlan tq_plan;
  std::vector<ivf_graph::TqPlan> tq_plans;  // per-manifold serving plans when tq_codec->manifolds() > 1
  // High-dim graph navigation store (when dimensions > pca_dims and graph_k > 0): contiguous 4-bit PCA-space
  // nibble codes (pca_dims / 2 bytes per record) and 16-bit affine [|z_hat|^2 + outside2, sqrt(outside2)] terms.
  std::vector<float> nav_lo, nav_step;
  std::vector<uint16_t> nav_terms;
  ivf_graph::TermAffine nav_affine;
  ivf_graph::LineVector<uint8_t> nav_q4;
  // Neighbour graph by record (CSR: graph[graph_offsets[r] .. graph_offsets[r + 1]], degree <= graph_k).
  std::vector<uint32_t> graph_offsets, graph;
  uint32_t graph_k = 0;
  IVFGraphBuildStats stats;
  std::shared_ptr<ivf_graph::EnginePool> engines;  // reusable query scratch, set once the index is complete

  size_t fines() const { return lists * fine_per_coarse; }
  size_t dimensions() const { return config.dimensions; }
  bool has_nav() const { return !nav_q4.empty(); }
  size_t nav_bytes() const { return pca_dims / 2; }
  size_t nav_blocks() const { return pca_dims / ivf_graph::block_dims; }
};

namespace ivf_graph {
// Packs interleaved [t0, t1] FP32 pairs into per-column 16-bit unsigned affine codes (65,536 levels over [min, max]).
void pack_affine_u16_terms(const std::vector<float>& src, std::vector<uint16_t>& dst, TermAffine& affine);
// Builds derived TieredQ serving state (releases encoder cache, warms GEMM basis, flattens L1 codebooks).
void prepare_tq_serving(IVFGraphIndex::State& s);
// Trains and encodes an index over rows (ivf_graph_build.cpp).
std::unique_ptr<IVFGraphIndex::State> build_state(const IVFGraphConfig& config, const float* rows, size_t count);
}  // namespace ivf_graph
}  // namespace tq
