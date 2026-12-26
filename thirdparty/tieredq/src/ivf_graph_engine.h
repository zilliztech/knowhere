// IVFGraphIndex query engine: routes blocks of queries (projection and coarse scores as two sgemms) and finishes
// each query through the fine-cell, sketch/direct-seed, best-first graph walk (on SQ8 for low-dim or contiguous
// 128-B 4-bit PCA nav_q4 for high-dim) and final-store rerank stages (ivf_graph.h). One engine per thread.
#pragma once
#include "ivf_graph_kernels.h"
#include "ivf_graph_select.h"
#include "ivf_graph_state.h"
#include <utility>
#include <vector>

namespace tq::ivf_graph {
using Scored = std::pair<float, uint32_t>;  // squared distance, record

class QueryEngine {
 public:
  static constexpr size_t block_queries = 64;
  // input_rows (count x dimensions in input order) replaces the final store when set; nav_only scores
  // final candidates with nav_q4 (for fast high-dim graph self-search); skip_exact skips exact l2_sq8 rescore.
  QueryEngine(const IVFGraphIndex::State& state, const IVFGraphSearch& params,
              const float* input_rows = nullptr, bool nav_only = false, bool skip_exact = false);
  // Projects count <= block_queries queries and scores every coarse list for them.
  void route(const float* queries, size_t count);
  // Same from projected rows z (count x pca_dims) and their energy outside the PCA subspace.
  void route_projected(const float* z, const float* outside2, size_t count);
  // Best k of routed query `slot` (query: its float row, may be null when nav_only), ascending squared distance.
  void finish(size_t slot, const float* query, size_t k, std::vector<Scored>& out);

 private:
  struct Weights {
    float scale = 1, offset = 0;  // <z, decoded> ~ offset + scale * sum_d w_d code_d
  };
  Weights quantize(const float* z, const float* lo, const float* step);
  void coarse_scores(size_t count);
  void rank_fine_cells(const float* z);
  void scan_sketches(const float* z, float resid);
  void seed_fine_cells(const float* query, bool use_nav);
  float cell_score(uint32_t pos);  // full fine score of a cell, computed once per query
  void prepare_nav(const float* z, float resid);
  float score_nav(uint32_t rec) const;
  void prepare_final(size_t slot, const float* query);
  float score_final_fast(const float* query, uint32_t rec) const;
  float score_final_exact(const float* query, uint32_t rec) const;
  void append_final(const float* query, const uint32_t* records, size_t count, bool use_nav);
  void expand(const float* query);
  void walk_graph(const float* query, uint32_t ef, bool use_nav);

  const IVFGraphIndex::State& state_;
  const IVFGraphSearch& params_;
  const Kernels& kernels_;
  const float* input_rows_;
  bool nav_only_, skip_exact_;
  size_t tail_blocks_, suffix_bytes_, nav_blocks_, nav_bytes_, tq_stride_;
  // Routed block.
  std::vector<float> z_, resid_, coarse_;
  std::vector<TieredQQuery> tq_queries_;
  TieredQQuery tq_single_;
  const TieredQQuery* tq_query_ = nullptr;
  float tq_dist_offset_ = 0, tq_dist_scale_ = 1;
  // Lazy per-manifold query cache when tq_codec->manifolds() > 1 (projects only manifolds hit by rerank candidates).
  mutable std::vector<TieredQQuery> tq_m_queries_;
  mutable std::vector<uint8_t> tq_m_ready_;
  mutable std::vector<float> tq_m_scale_, tq_m_offset_;
  // Per-query state.
  std::vector<int8_t> fine_w_, sketch_w_, nav_w_;
  std::vector<int16_t> sq8_w_;
  float query_norm2_ = 0, sq8_w_scale_ = 1;
  Weights fine_q_, sketch_q_, nav_q_;
  float sketch_offset_ = 0, sketch_scale_ = 0, resid_weight_ = 0;
  float nav_t0_step_ = 0, nav_offset_ = 0, nav_scale_ = 0, nav_resid_step_ = 0;
  std::vector<float> pos_score_;
  std::vector<uint32_t> pos_epoch_;
  uint32_t epoch_ = 0;
  std::vector<uint32_t> coarse_sel_, fine_sel_, selection_, positions_, records_;
  std::vector<int32_t> hi_dots_, suffix_dots_;
  std::vector<float> scores_, exact_, centered_;
  std::vector<Scored> best_;
  std::vector<uint64_t> seen_;
  std::vector<uint32_t> touched_words_;
  SelectScratch select_;
};

class HeldProjections;
// Builds state.graph / state.graph_offsets (CSR RNG-pruned navigable graph, degree <= config.graph_k)
// from a fast IVF self-search + forward/reverse RNG pruning, deterministic independent of thread count.
void build_graph(IVFGraphIndex::State& state, const float* rows, const HeldProjections* held,
                 const float* outside2, const IVFGraphSearch& params);
}  // namespace tq::ivf_graph
