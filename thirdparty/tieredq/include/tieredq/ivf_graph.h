// IVFGraphIndex: a two-level IVF over PCA space with bit-plane residual sketches, a CSR RNG navigable graph,
// and an SQ8, FP16, or TieredQ final rerank.
//
// Build: PCA basis (pca_dims, zero-padded past the input width) from a seeded sample; coarse lists by e-means in PCA
// space; fine cells by e-means inside each list; 4-bit Gaussian-clipped codes of every fine centroid and of every row's
// residual to its fine centroid ("sketch"), stored bit-plane split (2-bit MSBs of the first 128 PCA dims scanned first,
// the rest completed for survivors); optional k-NN graph from a self-search with reverse edges.
// Search per query: project, rank coarse lists on the first coarse_dims PCA dims, rank the shortlisted lists' fine cells
// (MSB pass, then exact 4-bit for the best), scan the selected cells' sketches (MSB pass, then exact 4-bit for the best
// `refine`), rerank the best `rerank` with the final store, optionally expand graph neighbours of the best results.
// L2 routing (normalize rows and queries for cosine); scores are -|q - x|^2 from the final store (larger is better;
// with final_stage == tieredq and final_metric cosine/inner_product, scores are 2 * sim - 2, matching -|q - x|^2 on
// unit-normalized vectors).
#pragma once
#include "tieredq/tieredq.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tq {
// Rows the final rerank reads: per-dimension min/max uint8 (dimensions bytes per row), binary16 (2x), or compact
// TieredQ codes (final_code_bits / 8 + 5 bytes per row).
enum class IVFGraphFinal : uint32_t { sq8 = 0, fp16 = 1, tieredq = 2 };
// How the build keeps the rows' PCA projections (rows x pca_dims) between stages: held as float32 or float16, or
// not held and re-projected by each stage (stream: lowest RAM, costs projections in proportion to dimensions).
// fp16 and stream yield a slightly different, equivalent partition.
enum class IVFGraphProjections : uint32_t { fp32 = 0, fp16 = 1, stream = 2 };

// Search widths; IVFGraphIndex::search_params(effort) derives them from the index's list count.
struct IVFGraphSearch {
  uint32_t shortlist = 32;    // coarse lists whose fine cells are ranked
  uint32_t fine_cells = 80;   // fine cells whose sketches are scanned
  uint32_t rerank = 20;       // sketch survivors scored by the final store
  uint32_t refine = 140;      // MSB-pass survivors completed to exact 4-bit sketch scores (0: rank on the MSB pass)
  uint32_t ef = 0;            // best-first graph search beam width (0, or no graph: IVF only)
  TieredQKernel kernel = TieredQKernel::automatic;  // automatic, scalar, avx2, avx512 or neon
};

struct IVFGraphConfig {
  uint32_t dimensions = 0;       // required
  uint32_t coarse_lists = 0;     // 0: automatic_lists(rows)
  uint32_t fine_per_coarse = 32;
  uint32_t pca_dims = 0;         // 0: min(256, dimensions rounded up to 64), at least 128; else a multiple of 64 >= 128
                                 // (PCA dims past the input width are zero)
  uint32_t coarse_dims = 64;     // leading PCA dims that rank coarse lists; even, at most pca_dims
  IVFGraphFinal final_stage = IVFGraphFinal::sq8;
  uint32_t final_code_bits = 0;  // tieredq final bit budget (0: 2 * dimensions); ignored for sq8 / fp16
  TieredQMetric final_metric = TieredQMetric::l2;  // tieredq final metric (l2 preserves -|q-x|^2; cosine/ip for unit norm)
  uint32_t graph_k = 24;         // max RNG graph degree per row; 0 builds no graph (pure IVF, faster builds)
  std::optional<IVFGraphSearch> graph_search;  // unset: automatic_graph_search(lists)
  float gamma = 0.5f;            // weight of the energy outside the PCA subspace in sketch scores
  uint32_t pca_sample = 32768;
  uint32_t sample_rows_per_list = 256;  // coarse training sample per list
  double coarse_epochs = 2.5;
  double fine_epochs = 2.5;
  uint64_t seed = 42;
  // Unset: stream when dimensions <= 2 x pca_dims (re-projecting is cheap), else fp16. Build-only (not serialized).
  std::optional<IVFGraphProjections> projections;

  // The power of two nearest sqrt(rows), at least 16 and at most rows (256 at 100K, 1024 at 1M rows).
  static uint32_t automatic_lists(size_t rows);
  uint32_t resolved_pca_dims() const;
  uint32_t resolved_final_code_bits() const;
  IVFGraphProjections resolved_projections() const;
  // Self-search widths of the graph build for an index of `lists` coarse lists.
  static IVFGraphSearch automatic_graph_search(uint32_t lists);
  void validate() const;
};

struct IVFGraphBuildStats {
  double pca_s = 0, project_s = 0, coarse_s = 0, fine_s = 0, encode_s = 0, graph_s = 0;
};

class IVFGraphIndex {
 public:
  // Trains and builds over rows (count x config.dimensions, float32 row-major); row i is answered as id i.
  static IVFGraphIndex build(const IVFGraphConfig& config, const float* rows, size_t count);
  IVFGraphIndex(IVFGraphIndex&&) noexcept;
  IVFGraphIndex& operator=(IVFGraphIndex&&) noexcept;
  ~IVFGraphIndex();

  // Widths at a search effort (1: the default; larger is slower and more accurate). With a graph, uses a compact
  // scale-invariant 2-bit MSB seed (~1.5 sqrt(rows) * effort^0.25 rows) followed by a best-first RNG graph walk.
  // Its beam is normally 32 * effort; sparse cells with SQ8 or FP16 finals use more seeds and a narrower beam.
  // On dimensions > pca_dims, the walk runs on 4-bit PCA nav_q4 codes and reranks the top `rerank` candidates on
  // the final store. Without a graph (graph_k == 0), uses pure two-level IVF. Derived from
  // landmark-nomic-768 / DBpedia-1536 / SIFT-1M / GloVe-1.18M frontiers; recall is data dependent.
  IVFGraphSearch search_params(double effort = 1.0) const;
  // Results are rows x k, row-major: scores -|q - x|^2 from the final store, best first; slots past the live rows hold
  // id UINT32_MAX and score -inf. Queries are split across TieredQ's native thread pool. ids are row numbers, which
  // compact() changes; the uint64 overload below returns caller ids.
  void search(const float* queries, size_t rows, size_t k, const IVFGraphSearch& params, float* scores,
              uint32_t* ids) const;
  void search(const float* queries, size_t rows, size_t k, double effort, float* scores, uint32_t* ids) const {
    search(queries, rows, k, search_params(effort), scores, ids);
  }

  // Caller ids: row numbers unless given. Added rows are encoded for the final store with the trained model and every
  // search scores all of them, so compact() once they are more than a few percent. Ids that are live or repeated
  // throw std::invalid_argument; null ids continue after the largest one ever used.
  void add(const float* rows, size_t count, const uint64_t* ids = nullptr);
  bool contains(uint64_t id) const;
  // Deleted rows leave every result at once and their storage at compact(). Returns how many ids were live.
  size_t remove(const uint64_t* ids, size_t count);
  bool remove(uint64_t id) { return remove(&id, 1) == 1; }
  // Drops deleted rows and moves added ones into the partition and the graph, without retraining: ids, stored codes
  // and so scores stay, and the work follows the number of changed rows.
  void compact();
  // An allow list for searches until the index changes; an unknown id throws std::out_of_range.
  TieredQFilter make_filter(const uint64_t* ids, size_t count) const;
  // min(k, live rows or allowed rows): the results per query of the search below, which never pads.
  size_t result_width(size_t k, const TieredQFilter* filter = nullptr) const;
  // Results are rows x result_width(k, filter) with caller ids.
  void search(const float* queries, size_t rows, size_t k, const IVFGraphSearch& params, float* scores, uint64_t* ids,
              const TieredQFilter* filter = nullptr) const;

  size_t size() const;       // stored rows, deleted ones included
  size_t live_size() const;
  TieredQDrift drift() const;
  size_t added_rows() const;    // stored rows behind the built ones
  size_t clipped_rows() const;  // sq8 rows added with values outside the trained range that cost more than rounding does
  uint32_t dimensions() const;
  uint32_t lists() const;
  uint32_t graph_k() const;
  const IVFGraphConfig& config() const;
  IVFGraphBuildStats build_stats() const;  // zeros once deserialized
  // RAM the index holds: codes, sketches, final store, graph, ids and the routing model.
  size_t storage_bytes() const;
  std::vector<uint8_t> serialize() const;
  static IVFGraphIndex deserialize(const std::vector<uint8_t>& bytes);
  // The same bytes as a file, written and read in pieces; an existing file is replaced only by a complete one.
  void save(const std::string& path) const;
  static IVFGraphIndex load(const std::string& path);

  struct State;

 private:
  explicit IVFGraphIndex(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};
}  // namespace tq
