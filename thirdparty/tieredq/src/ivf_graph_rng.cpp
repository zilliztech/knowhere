// IVFGraphIndex navigable RNG graph builder: fast MSB-only IVF self-search (returning C candidates per record
// scored on record-ordered SQ8 or high-dim 128-B nav_q4) with immediate forward RNG pruning, followed by
// deterministic reverse-edge merging and RNG pruning into CSR (graph_offsets, graph). Bit-for-bit deterministic
// independent of OpenMP thread count, and avoids allocating an N x C candidate matrix.
#include "ivf_graph_engine.h"
#include "ivf_graph_kernels.h"
#include "ivf_graph_projector.h"
#include "tieredq_blas_threads.h"
#include "tieredq_layout.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <omp.h>
#include <vector>

namespace tq::ivf_graph {
namespace {
constexpr float i16_dot_budget = 2.0e9f;
constexpr float i16_max_weight = 16383.0f;
constexpr float rng_alpha2 = 1.0f;  // exact HNSW/RNG heuristic: compact mean degree (~12-18) + diverse bridges

// Symmetric per-thread distance scorer over compact record-ordered codes:
//   high-dim (has_nav): 4-bit PCA nav_q4 + gamma-weighted outside energy
//   low-dim SQ8       : centered int16 dot_u8_i16 + l2_sq8_pair
//   low-dim FP16      : l2_fp16
//   low-dim TieredQ   : raw FP32 input rows (preserving full RNG graph quality)
class RecordScorer {
 public:
  RecordScorer(const IVFGraphIndex::State& s, const Kernels& k, const float* rows)
      : s_(s), k_(k), rows_(rows), dims_(s.dimensions()), use_nav_(s.has_nav()),
        is_sq8_(!use_nav_ && s.config.final_stage == IVFGraphFinal::sq8),
        is_f32_(!use_nav_ && s.config.final_stage == IVFGraphFinal::tieredq),
        nav_blocks_(s.nav_blocks()), nav_bytes_(s.nav_bytes()), gamma_(s.config.gamma),
        step2_(is_sq8_ ? dims_ : 0), w_(is_sq8_ ? dims_ : 0), q_(is_sq8_ || is_f32_ || use_nav_ ? 0 : dims_) {
    if (is_sq8_)
      for (size_t d = 0; d < dims_; ++d) step2_[d] = s.sq8_step[d] * s.sq8_step[d];
  }

  void prepare(uint32_t rec) {
    rec_ = rec;
    if (use_nav_ || is_f32_) return;
    if (is_sq8_) {
      const uint8_t* c = s_.sq8.data() + size_t(rec) * dims_;
      float max_w = 0;
      for (size_t d = 0; d < dims_; ++d) max_w = std::max(max_w, std::abs(step2_[d] * (float(c[d]) - 128.0f)));
      const float limit = std::min(i16_max_weight, i16_dot_budget / (255.0f * float(std::max<size_t>(dims_, 1))));
      w_scale_ = max_w > 0 ? max_w / limit : 1.0f;
      const float inv = 1.0f / w_scale_;
      int64_t w_sum = 0;
      for (size_t d = 0; d < dims_; ++d) {
        const int16_t w = int16_t(std::lrintf(step2_[d] * (float(c[d]) - 128.0f) * inv));
        w_[d] = w;
        w_sum += w;
      }
      rec_norm2_ = s_.sq8_norm2[rec] + 256.0f * w_scale_ * float(w_sum);
    } else {
      tieredq_detail::half_decode_row(s_.fp16.data() + size_t(rec) * dims_, q_.data(), dims_);
    }
  }

  float dist_to(uint32_t nb) const {
    if (use_nav_) return nav_pair(rec_, nb);
    if (is_f32_) return k_.l2_f32(rows_ + size_t(s_.ids[rec_]) * dims_, rows_ + size_t(s_.ids[nb]) * dims_, dims_);
    if (is_sq8_) {
      const int32_t dot = k_.dot_u8_i16(w_.data(), s_.sq8.data() + size_t(nb) * dims_, dims_);
      return std::max(0.0f, rec_norm2_ + s_.sq8_norm2[nb] - 2.0f * w_scale_ * float(dot));
    }
    return k_.l2_fp16(q_.data(), s_.fp16.data() + size_t(nb) * dims_, dims_);
  }

  float pair_dist(uint32_t a, uint32_t b, std::vector<float>& scratch) const {
    if (use_nav_) return nav_pair(a, b);
    if (is_f32_) return k_.l2_f32(rows_ + size_t(s_.ids[a]) * dims_, rows_ + size_t(s_.ids[b]) * dims_, dims_);
    if (is_sq8_)
      return k_.l2_sq8_pair(s_.sq8_step.data(), s_.sq8.data() + size_t(a) * dims_, s_.sq8.data() + size_t(b) * dims_,
                            dims_);
    scratch.resize(dims_);
    tieredq_detail::half_decode_row(s_.fp16.data() + size_t(a) * dims_, scratch.data(), dims_);
    return k_.l2_fp16(scratch.data(), s_.fp16.data() + size_t(b) * dims_, dims_);
  }

 private:
  float nav_pair(uint32_t a, uint32_t b) const {
    const float pca_d2 = k_.l2_nibble_pair(s_.nav_step.data(), nav_blocks_, s_.nav_q4.data() + size_t(a) * nav_bytes_,
                                           s_.nav_q4.data() + size_t(b) * nav_bytes_);
    const float oa = s_.nav_affine.lo[1] + s_.nav_affine.step[1] * float(s_.nav_terms[2 * size_t(a) + 1]);
    const float ob = s_.nav_affine.lo[1] + s_.nav_affine.step[1] * float(s_.nav_terms[2 * size_t(b) + 1]);
    return std::max(0.0f, pca_d2 + oa * oa + ob * ob - 2.0f * gamma_ * oa * ob);
  }

  const IVFGraphIndex::State& s_;
  const Kernels& k_;
  const float* rows_;
  size_t dims_;
  bool use_nav_, is_sq8_, is_f32_;
  size_t nav_blocks_, nav_bytes_;
  float gamma_;
  uint32_t rec_ = 0;
  std::vector<float> step2_;
  std::vector<int16_t> w_;
  float rec_norm2_ = 0, w_scale_ = 1;
  std::vector<float> q_;
};

// RNG heuristic: given candidates sorted by ascending (dist, id), keep c iff for every kept u,
// alpha2 * d2(u, c) > d2(r, c).
size_t rng_prune(const std::vector<Scored>& cands, size_t max_deg, float alpha2, const RecordScorer& scorer,
                 uint32_t* out, std::vector<float>& pair_scratch) {
  size_t kept = 0;
  for (size_t i = 0; i < cands.size() && kept < max_deg; ++i) {
    const uint32_t c = cands[i].second;
    const float d_rc = cands[i].first;
    bool occluded = false;
    for (size_t j = 0; j < kept; ++j) {
      if (alpha2 * scorer.pair_dist(out[j], c, pair_scratch) <= d_rc) {
        occluded = true;
        break;
      }
    }
    if (!occluded) out[kept++] = c;
  }
  return kept;
}
}  // namespace

void build_graph(IVFGraphIndex::State& state, const float* rows, const HeldProjections* held,
                 const float* outside2, const IVFGraphSearch& params) {
  const size_t n = state.rows, max_deg = state.config.graph_k;
  if (n <= 1 || max_deg == 0) {
    state.graph_offsets.assign(n + 1, 0);
    state.graph.clear();
    state.graph_k = uint32_t(max_deg);
    return;
  }

  const size_t pca = state.pca_dims, dims = state.dimensions(), block = QueryEngine::block_queries;
  const size_t cand_k = std::min<size_t>(n, std::max<size_t>(48, 2 * max_deg) + 1);
  IVFGraphSearch self = params;
  self.hops = 0;
  self.ef = 0;
  self.rerank = std::max<uint32_t>(self.rerank, uint32_t(cand_k));
  self.refine = state.sketch_suffix.empty() ? 0u : std::max<uint32_t>(self.refine, uint32_t(cand_k) * 2);

  // Stage 1: Self-search every record and immediately RNG-prune forward edges into flat n x max_deg.
  std::vector<uint32_t> fwd_flat(n * max_deg, 0);
  std::vector<uint32_t> fwd_deg(n, 0);
  const Kernels& k = kernels(self.kernel);
  const size_t blocks = (n + block - 1) / block;
  const tieredq_detail::BlasThreads single_blas(1);
  const float* graph_input_rows =
      (!state.has_nav() && state.config.final_stage == IVFGraphFinal::tieredq) ? rows : nullptr;
#pragma omp parallel
  {
    QueryEngine engine(state, self, graph_input_rows, state.has_nav(), true);
    RecordScorer scorer(state, k, rows);
    std::vector<float> z_block(held ? block * pca : 0), outside_block(held ? block : 0);
    std::vector<float> query_block(held ? 0 : block * dims);
    std::vector<Scored> best, cands;
    std::vector<float> pair_scratch;
    cands.reserve(cand_k);
#pragma omp for schedule(dynamic, 1)
    for (size_t b = 0; b < blocks; ++b) {
      const size_t first = b * block, count = std::min(block, n - first);
      if (held) {
        for (size_t j = 0; j < count; ++j) {
          const size_t row = state.ids[first + j];
          held->copy_row(row, z_block.data() + j * pca);
          outside_block[j] = outside2[row];
        }
        engine.route_projected(z_block.data(), outside_block.data(), count);
      } else {
        for (size_t j = 0; j < count; ++j)
          std::copy_n(rows + size_t(state.ids[first + j]) * dims, dims, query_block.data() + j * dims);
        engine.route(query_block.data(), count);
      }
      for (size_t j = 0; j < count; ++j) {
        const uint32_t rec = uint32_t(first + j);
        const float* q_row = state.has_nav() ? nullptr : (rows + size_t(state.ids[rec]) * dims);
        engine.finish(j, q_row, cand_k, best);
        cands.clear();
        if (state.has_nav()) {
          scorer.prepare(rec);
          for (const auto& item : best)
            if (item.second != rec) cands.emplace_back(scorer.dist_to(item.second), item.second);
          std::sort(cands.begin(), cands.end());
        } else {
          for (const auto& item : best)
            if (item.second != rec) cands.emplace_back(std::max(0.0f, item.first), item.second);
        }
        fwd_deg[rec] = uint32_t(rng_prune(cands, max_deg, rng_alpha2, scorer, fwd_flat.data() + size_t(rec) * max_deg,
                                          pair_scratch));
      }
    }
  }

  // Stage 2: Build reverse-edge CSR deterministically and merge + RNG-prune overflowing nodes into final CSR.
  std::vector<std::atomic<uint32_t>> rev_deg(n);
  for (auto& d : rev_deg) d.store(0, std::memory_order_relaxed);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; ++r)
    for (uint32_t e = 0; e < fwd_deg[r]; ++e)
      rev_deg[fwd_flat[r * max_deg + e]].fetch_add(1, std::memory_order_relaxed);

  std::vector<uint32_t> rev_offsets(n + 1, 0);
  for (size_t r = 0; r < n; ++r) rev_offsets[r + 1] = rev_offsets[r] + rev_deg[r].load(std::memory_order_relaxed);
  for (size_t r = 0; r < n; ++r) rev_deg[r].store(0, std::memory_order_relaxed);
  std::vector<uint32_t> rev_edges(rev_offsets[n]);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; ++r)
    for (uint32_t e = 0; e < fwd_deg[r]; ++e) {
      const uint32_t dst = fwd_flat[r * max_deg + e];
      rev_edges[rev_offsets[dst] + rev_deg[dst].fetch_add(1, std::memory_order_relaxed)] = uint32_t(r);
    }
  std::vector<std::atomic<uint32_t>>().swap(rev_deg);

  std::vector<uint32_t> out_flat(n * max_deg, 0);
  std::vector<uint32_t> out_deg(n, 0);
  const size_t max_rev_cands = std::max<size_t>(64, 4 * max_deg);
#pragma omp parallel
  {
    RecordScorer scorer(state, k, rows);
    std::vector<uint32_t> merged;
    std::vector<Scored> cands;
    std::vector<float> pair_scratch;
#pragma omp for schedule(dynamic, 256)
    for (size_t r = 0; r < n; ++r) {
      merged.clear();
      for (uint32_t e = 0; e < fwd_deg[r]; ++e) merged.push_back(fwd_flat[r * max_deg + e]);
      for (uint32_t e = rev_offsets[r]; e < rev_offsets[r + 1]; ++e) merged.push_back(rev_edges[e]);
      std::sort(merged.begin(), merged.end());
      merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
      merged.erase(std::remove(merged.begin(), merged.end(), uint32_t(r)), merged.end());
      if (merged.empty()) continue;
      uint32_t* dst = out_flat.data() + r * max_deg;
      // Fast path: when combined degree already fits max_deg, skip scoring and RNG pruning.
      if (merged.size() <= max_deg) {
        std::copy(merged.begin(), merged.end(), dst);
        out_deg[r] = uint32_t(merged.size());
        continue;
      }
      scorer.prepare(uint32_t(r));
      cands.clear();
      cands.reserve(merged.size());
      for (const uint32_t nb : merged) cands.emplace_back(scorer.dist_to(nb), nb);
      const size_t keep = std::min(cands.size(), max_rev_cands);
      std::partial_sort(cands.begin(), cands.begin() + std::ptrdiff_t(keep), cands.end());
      cands.resize(keep);
      out_deg[r] = uint32_t(rng_prune(cands, max_deg, rng_alpha2, scorer, dst, pair_scratch));
    }
  }
  fwd_flat = {};
  fwd_deg = {};
  rev_offsets = {};
  rev_edges = {};

  state.graph_offsets.assign(n + 1, 0);
  for (size_t r = 0; r < n; ++r) state.graph_offsets[r + 1] = state.graph_offsets[r] + out_deg[r];
  state.graph.resize(state.graph_offsets[n]);
#pragma omp parallel for schedule(static)
  for (size_t r = 0; r < n; ++r)
    std::copy_n(out_flat.data() + r * max_deg, out_deg[r], state.graph.data() + state.graph_offsets[r]);
  state.graph_k = uint32_t(max_deg);
}
}  // namespace tq::ivf_graph
