// IVFGraphIndex query engine (ivf_graph_engine.h). Scores are squared-distance estimates (smaller is better)
// with query-only constants dropped:
//   fine cell f : |c_f|^2 - 2 <z, c_f>
//   sketch x    : cell(f_x) + |e_x|^2 + 2 <c_f, e_x> + o_x^2 - 2 <z, e_x> - 2 gamma o_q o_x   (e_x = z_x - c_f)
//   nav_q4 x    : |z_hat_x|^2 + o_x^2 - 2 <z, z_hat_x> - 2 gamma o_q o_x
// where o is the norm outside the PCA subspace. The MSB pass scores each code as 4 * msb + 1.5 and moves the energy
// of the unseen dims into o (bit-plane layout: ivf_graph_state.h).
#include "ivf_graph_engine.h"
#include "ivf_graph_select.h"
#include "tieredq_train_linalg.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace tq::ivf_graph {
namespace {
constexpr float int8_max = 127.0f;
constexpr float msb_center = 1.5f;  // mean of the two unseen LSBs
constexpr float msb_step = 4.0f;
constexpr uint32_t expanded_bit = uint32_t{1} << 31;
constexpr uint32_t record_mask = expanded_bit - 1;
constexpr size_t final_ahead = 3;
constexpr float i16_dot_budget = 2.0e9f;  // keeps sum_d (255 * w_d) strictly inside int32
constexpr float i16_max_weight = 16383.0f;

// Row-major out (rows x outputs) = a (rows x inner, leading dimension lda) * b^T (b: outputs x inner).
void gemm_abt(const float* a, size_t rows, size_t inner, size_t lda, const float* b, size_t outputs, float* out) {
  const char transpose = 'T', normal = 'N';
  const int m = int(outputs), n = int(rows), k = int(inner), ldb = int(inner), ld_a = int(lda), ldc = int(outputs);
  const float one = 1.0f, zero = 0.0f;
  tieredq_detail::TrainingLinalg::get().gemm(&transpose, &normal, &m, &n, &k, &one, b, &ldb, a, &ld_a, &zero, out,
                                             &ldc);
}
}  // namespace

QueryEngine::QueryEngine(const IVFGraphIndex::State& state, const IVFGraphSearch& params,
                         const float* input_rows, bool nav_only, bool skip_exact)
    : state_(state), params_(params), kernels_(kernels(params.kernel)), input_rows_(input_rows),
      nav_only_(nav_only && state.has_nav()), skip_exact_(skip_exact), tail_blocks_(suffix_blocks(state.pca_dims)),
      suffix_bytes_(ivf_graph::suffix_bytes(state.pca_dims)), nav_blocks_(state.nav_blocks()),
      nav_bytes_(state.nav_bytes()), tq_stride_(state.tq_plan.row_bytes), pos_score_(state.fines()),
      pos_epoch_(state.fines(), 0), seen_((state.rows + 63) / 64, 0) {}

void QueryEngine::route(const float* queries, size_t count) {
  const size_t dims = state_.dimensions(), pca = state_.pca_dims;
  z_.resize(count * pca);
  if (count == 1)
    kernels_.gemv_abt(queries, dims, state_.basis.data(), pca, z_.data());
  else
    gemm_abt(queries, count, dims, dims, state_.basis.data(), pca, z_.data());
  resid_.resize(count);
  const bool has_outside = dims > pca;
  for (size_t j = 0; j < count; ++j) {
    float* z = z_.data() + j * pca;
    float z_norm2 = 0;
    for (size_t p = 0; p < pca; ++p) {
      z[p] -= state_.basis_offset[p];
      if (has_outside) z_norm2 += z[p] * z[p];
    }
    if (has_outside) {
      const float centered2 = kernels_.l2_f32(queries + j * dims, state_.mean.data(), dims);
      resid_[j] = std::sqrt(std::max(centered2 - z_norm2, 0.0f));
    } else {
      resid_[j] = 0.0f;
    }
  }
  coarse_scores(count);
  if (!input_rows_ && !nav_only_ && state_.config.final_stage == IVFGraphFinal::tieredq &&
      state_.tq_codec->manifolds() == 1) {
    // Small cosine/ip batches are memory-bandwidth bound on the FP32 GEMM basis; FP16 panels cut traffic 2x.
    if (count <= 4 && state_.config.final_metric != TieredQMetric::l2)
      tq_queries_ = state_.tq_codec->query_weights(queries, count);
    else
      tq_queries_ = state_.tq_codec->query_weights_gemm(queries, count);
  } else {
    tq_queries_.clear();
  }
}

void QueryEngine::route_projected(const float* z, const float* outside2, size_t count) {
  z_.assign(z, z + count * state_.pca_dims);
  resid_.resize(count);
  for (size_t j = 0; j < count; ++j) resid_[j] = std::sqrt(std::max(outside2[j], 0.0f));
  coarse_scores(count);
  tq_queries_.clear();
}

void QueryEngine::coarse_scores(size_t count) {
  const size_t lists = state_.lists;
  coarse_.resize(count * lists);
  if (count == 1)
    kernels_.gemv_abt(z_.data(), state_.coarse_dims, state_.coarse.data(), lists, coarse_.data());
  else
    gemm_abt(z_.data(), count, state_.coarse_dims, state_.pca_dims, state_.coarse.data(), lists, coarse_.data());
  for (size_t j = 0; j < count; ++j)
    for (size_t c = 0; c < lists; ++c) coarse_[j * lists + c] = state_.coarse_norm[c] - 2.0f * coarse_[j * lists + c];
}

QueryEngine::Weights QueryEngine::quantize(const float* z, const float* lo, const float* step) {
  const size_t pca = state_.pca_dims;
  float max_abs = 0, offset = 0;
  for (size_t d = 0; d < pca; ++d) {
    max_abs = std::max(max_abs, std::abs(z[d] * step[d]));
    offset += z[d] * lo[d];
  }
  return {max_abs > 0 ? max_abs / int8_max : 1.0f, offset};
}

namespace {
void quantized_weights(const float* z, const float* step, size_t dims, float scale, std::vector<int8_t>& out) {
  out.resize(dims);
  for (size_t d = 0; d < dims; ++d) out[d] = int8_t(std::lrintf(z[d] * step[d] / scale));
}
// sum_{d < plane_dims} z_d (lo_d + 1.5 step_d): the offset of the MSB pass
float msb_offset(const float* z, const float* lo, const float* step) {
  float offset = 0;
  for (size_t d = 0; d < plane_dims; ++d) offset += z[d] * (lo[d] + msb_center * step[d]);
  return offset;
}
}  // namespace

void QueryEngine::rank_fine_cells(const float* z) {
  const auto& s = state_;
  const size_t m = s.fine_per_coarse;
  fine_q_ = quantize(z, s.fine_lo.data(), s.fine_step.data());
  quantized_weights(z, s.fine_step.data(), s.pca_dims, fine_q_.scale, fine_w_);

  // MSB pass over every cell of the shortlisted lists
  const size_t cells = coarse_sel_.size() * m;
  const float hi_offset = -2.0f * msb_offset(z, s.fine_lo.data(), s.fine_step.data());
  const float hi_scale = -2.0f * msb_step * fine_q_.scale;
  hi_dots_.resize(cells);
  scores_.resize(cells);
  for (size_t i = 0; i < coarse_sel_.size(); ++i) {
    const size_t first = size_t(coarse_sel_[i]) * m;
    kernels_.plane_rows(fine_w_.data(), s.fine_hi.data() + first * plane_bytes, plane_bytes, nullptr, m,
                        hi_dots_.data() + i * m);
    for (size_t j = 0; j < m; ++j)
      scores_[i * m + j] = s.fine_hi_bias[first + j] + hi_offset + hi_scale * float(hi_dots_[i * m + j]);
  }
  // exact 4-bit scores for the best of them
  const size_t keep = std::min<size_t>(cells, size_t(params_.fine_cells) * 8 / 5 + 96);
  select_about(scores_.data(), cells, keep, selection_, select_);
  positions_.resize(selection_.size());
  for (size_t i = 0; i < selection_.size(); ++i)
    positions_[i] = coarse_sel_[selection_[i] / m] * uint32_t(m) + selection_[i] % m;
  suffix_dots_.resize(positions_.size());
  kernels_.suffix_rows(fine_w_.data(), tail_blocks_, s.fine_suffix.data(), suffix_bytes_, positions_.data(),
                       positions_.size(), suffix_dots_.data());
  const float offset = -2.0f * fine_q_.offset, scale = -2.0f * fine_q_.scale;
  exact_.resize(positions_.size());
  for (size_t i = 0; i < positions_.size(); ++i) {
    const uint32_t pos = positions_[i];
    exact_[i] = s.fine_bias[pos] + offset + scale * float(4 * hi_dots_[selection_[i]] + suffix_dots_[i]);
    pos_score_[pos] = exact_[i];
    pos_epoch_[pos] = epoch_;
  }
  select_smallest(exact_.data(), exact_.size(), params_.fine_cells, selection_, select_);
  fine_sel_.resize(selection_.size());
  for (size_t i = 0; i < selection_.size(); ++i) fine_sel_[i] = positions_[selection_[i]];
  std::sort(fine_sel_.begin(), fine_sel_.end());  // records in address order
}

float QueryEngine::cell_score(uint32_t pos) {
  if (pos_epoch_[pos] == epoch_) return pos_score_[pos];
  const auto& s = state_;
  int32_t hi = 0, suffix = 0;
  kernels_.plane_rows(fine_w_.data(), s.fine_hi.data() + size_t(pos) * plane_bytes, plane_bytes, nullptr, 1, &hi);
  kernels_.suffix_rows(fine_w_.data(), tail_blocks_, s.fine_suffix.data() + size_t(pos) * suffix_bytes_,
                       suffix_bytes_, nullptr, 1, &suffix);
  pos_score_[pos] = s.fine_bias[pos] - 2.0f * fine_q_.offset - 2.0f * fine_q_.scale * float(4 * hi + suffix);
  pos_epoch_[pos] = epoch_;
  return pos_score_[pos];
}

void QueryEngine::scan_sketches(const float* z, float resid) {
  const auto& s = state_;
  sketch_q_ = quantize(z, s.sketch_lo.data(), s.sketch_step.data());
  quantized_weights(z, s.sketch_step.data(), s.pca_dims, sketch_q_.scale, sketch_w_);
  sketch_offset_ = -2.0f * sketch_q_.offset;
  sketch_scale_ = -2.0f * sketch_q_.scale;
  resid_weight_ = 2.0f * s.config.gamma * resid;

  // MSB pass over every record of the selected cells
  float tail_norm2 = 0;
  for (size_t d = plane_dims; d < s.pca_dims; ++d) tail_norm2 += z[d] * z[d];
  const float p1_offset = -2.0f * msb_offset(z, s.sketch_lo.data(), s.sketch_step.data());
  const float p1_scale = -2.0f * msb_step * sketch_q_.scale;
  const float p1_resid = 2.0f * s.config.gamma * std::sqrt(resid * resid + tail_norm2);
  const float p1_t0_step = s.sketch_hi_affine.step[0];
  const float p1_resid_step = p1_resid * s.sketch_hi_affine.step[1];
  const float p1_eff_offset = p1_offset + s.sketch_hi_affine.lo[0] - p1_resid * s.sketch_hi_affine.lo[1];
  size_t total = 0;
  for (const uint32_t pos : fine_sel_) total += s.record_offsets[pos + 1] - s.record_offsets[pos];
  records_.resize(total);
  hi_dots_.resize(total);
  scores_.resize(total);
  size_t at = 0;
  for (const uint32_t pos : fine_sel_) {
    const uint32_t first = s.record_offsets[pos], count = s.record_offsets[pos + 1] - first;
    if (!count) continue;
    std::iota(records_.begin() + std::ptrdiff_t(at), records_.begin() + std::ptrdiff_t(at + count), first);
    kernels_.plane_scores_u16(sketch_w_.data(), s.sketch_hi.data() + size_t(first) * plane_bytes, count,
                              s.sketch_hi_terms.data() + 2 * size_t(first), p1_t0_step, pos_score_[pos] + p1_eff_offset,
                              p1_scale, p1_resid_step, hi_dots_.data() + at, scores_.data() + at);
    at += count;
  }
  const size_t rerank = params_.rerank;
  const size_t target = (params_.refine > 0 && !s.sketch_suffix.empty()) ? std::max<size_t>(params_.refine, rerank) : rerank;
  select_smallest(scores_.data(), scores_.size(), target, selection_, select_);
  if (params_.refine == 0 || s.sketch_suffix.empty() || selection_.size() <= rerank) {
    for (auto& sel : selection_) sel = records_[sel];
    return;
  }
  // exact 4-bit scores of the survivors
  positions_.resize(selection_.size());
  for (size_t i = 0; i < selection_.size(); ++i) positions_[i] = records_[selection_[i]];
  suffix_dots_.resize(positions_.size());
  kernels_.suffix_rows(sketch_w_.data(), tail_blocks_, s.sketch_suffix.data(), suffix_bytes_, positions_.data(),
                       positions_.size(), suffix_dots_.data());
  exact_.resize(positions_.size());
  const float full_t0_step = s.sketch_full_affine.step[0];
  const float full_resid_step = resid_weight_ * s.sketch_full_affine.step[1];
  const float full_eff_offset = sketch_offset_ + s.sketch_full_affine.lo[0] - resid_weight_ * s.sketch_full_affine.lo[1];
  for (size_t i = 0; i < positions_.size(); ++i) {
    const uint32_t rec = positions_[i];
    const uint16_t* terms = s.sketch_full_terms.data() + 2 * size_t(rec);
    const int32_t dot = 4 * hi_dots_[selection_[i]] + suffix_dots_[i];
    exact_[i] = float(terms[0]) * full_t0_step + full_eff_offset + pos_score_[s.record_cell[rec]] +
                sketch_scale_ * float(dot) - full_resid_step * float(terms[1]);
  }
  select_smallest(exact_.data(), exact_.size(), rerank, selection_, select_);
  for (auto& sel : selection_) sel = positions_[sel];
}

void QueryEngine::prepare_nav(const float* z, float resid) {
  const auto& s = state_;
  nav_q_ = quantize(z, s.nav_lo.data(), s.nav_step.data());
  quantized_weights(z, s.nav_step.data(), s.pca_dims, nav_q_.scale, nav_w_);
  const float rw = 2.0f * s.config.gamma * resid;
  nav_t0_step_ = s.nav_affine.step[0];
  nav_offset_ = -2.0f * nav_q_.offset + s.nav_affine.lo[0] - rw * s.nav_affine.lo[1];
  nav_scale_ = -2.0f * nav_q_.scale;
  nav_resid_step_ = rw * s.nav_affine.step[1];
}

float QueryEngine::score_nav(uint32_t rec) const {
  const auto& s = state_;
  const int32_t dot = kernels_.nibble_dot(nav_w_.data(), nav_blocks_, s.nav_q4.data() + size_t(rec) * nav_bytes_);
  const uint16_t* terms = s.nav_terms.data() + 2 * size_t(rec);
  return float(terms[0]) * nav_t0_step_ + nav_offset_ + nav_scale_ * float(dot) - nav_resid_step_ * float(terms[1]);
}

void QueryEngine::prepare_final(size_t slot, const float* query) {
  const auto& s = state_;
  if (!query || input_rows_) return;
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    if (s.tq_codec->manifolds() > 1) {
      const size_t active = s.tq_codec->manifolds();
      tq_m_queries_.resize(active);
      tq_m_ready_.assign(active, 0);
      tq_m_scale_.assign(active, 2.0f);
      tq_m_offset_.assign(active, 2.0f);
      return;
    }
    if (slot < tq_queries_.size()) {
      tq_query_ = &tq_queries_[slot];
    } else {
      tq_single_ = s.tq_codec->query_weights(query);
      tq_query_ = &tq_single_;
    }
    if (s.config.final_metric == TieredQMetric::l2) {
      const auto [scale, offset] = tieredq_detail::TieredQAccess::score_map(*s.tq_codec, query);
      tq_dist_scale_ = float(scale);
      tq_dist_offset_ = float(-offset);
    } else {
      tq_dist_scale_ = 2.0f;
      tq_dist_offset_ = 2.0f;
    }
    return;
  }
  if (s.config.final_stage != IVFGraphFinal::sq8) return;
  const size_t dims = s.dimensions();
  centered_.resize(dims);
  sq8_w_.resize(dims);
  // Center the dot product around code 128 so |u|^2 and sq8_norm2 stay near the true vector energy (no cancellation).
  float norm2 = 0, max_w = 0;
  for (size_t d = 0; d < dims; ++d) {
    const float u = query[d] - s.sq8_lo[d];
    centered_[d] = u;
    const float uc = u - 128.0f * s.sq8_step[d];
    norm2 += uc * uc;
    max_w = std::max(max_w, std::abs(uc * s.sq8_step[d]));
  }
  const float limit = std::min(i16_max_weight, i16_dot_budget / (255.0f * float(std::max<size_t>(dims, 1))));
  sq8_w_scale_ = max_w > 0 ? max_w / limit : 1.0f;
  const float inv = 1.0f / sq8_w_scale_;
  int64_t w_sum = 0;
  for (size_t d = 0; d < dims; ++d) {
    const float uc = centered_[d] - 128.0f * s.sq8_step[d];
    const int16_t w = int16_t(std::lrintf(uc * s.sq8_step[d] * inv));
    sq8_w_[d] = w;
    w_sum += w;
  }
  query_norm2_ = norm2 + 256.0f * sq8_w_scale_ * float(w_sum);
}

float QueryEngine::score_final_fast(const float* query, uint32_t rec) const {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  if (input_rows_) return kernels_.l2_f32(query, input_rows_ + size_t(s.ids[rec]) * dims, dims);
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const uint8_t* doc = s.tq_codes.data() + size_t(rec) * tq_stride_;
    if (s.tq_codec->manifolds() > 1) {
      const uint32_t m = s.tq_codec->manifold_of_centroid(doc[s.tq_plan.code_bytes]);
      if (!tq_m_ready_[m]) {
        const TieredQ& sub = s.tq_codec->manifold(m);
        tq_m_queries_[m] = sub.query_weights(query);
        if (s.config.final_metric == TieredQMetric::l2) {
          const auto [scale, offset] = tieredq_detail::TieredQAccess::score_map(sub, query);
          tq_m_scale_[m] = float(scale);
          tq_m_offset_[m] = float(-offset);
        }
        tq_m_ready_[m] = 1;
      }
      const float raw = kernels_.tq_score(s.tq_plans[m], doc, tq_m_queries_[m]);
      return tq_m_offset_[m] - tq_m_scale_[m] * raw;
    }
    const float raw = kernels_.tq_score(s.tq_plan, doc, *tq_query_);
    return tq_dist_offset_ - tq_dist_scale_ * raw;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16)
    return kernels_.l2_fp16(query, s.fp16.data() + size_t(rec) * dims, dims);
  const int32_t dot = kernels_.dot_u8_i16(sq8_w_.data(), s.sq8.data() + size_t(rec) * dims, dims);
  return query_norm2_ + s.sq8_norm2[rec] - 2.0f * sq8_w_scale_ * float(dot);
}

float QueryEngine::score_final_exact(const float* query, uint32_t rec) const {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  if (input_rows_) return kernels_.l2_f32(query, input_rows_ + size_t(s.ids[rec]) * dims, dims);
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const uint8_t* doc = s.tq_codes.data() + size_t(rec) * tq_stride_;
    if (s.tq_codec->manifolds() > 1) {
      const uint32_t m = s.tq_codec->manifold_of_centroid(doc[s.tq_plan.code_bytes]);
      if (!tq_m_ready_[m]) {
        const TieredQ& sub = s.tq_codec->manifold(m);
        tq_m_queries_[m] = sub.query_weights(query);
        if (s.config.final_metric == TieredQMetric::l2) {
          const auto [scale, offset] = tieredq_detail::TieredQAccess::score_map(sub, query);
          tq_m_scale_[m] = float(scale);
          tq_m_offset_[m] = float(-offset);
        }
        tq_m_ready_[m] = 1;
      }
      const float raw = kernels_.tq_score(s.tq_plans[m], doc, tq_m_queries_[m]);
      return tq_m_offset_[m] - tq_m_scale_[m] * raw;
    }
    const float raw = kernels_.tq_score(s.tq_plan, doc, *tq_query_);
    return tq_dist_offset_ - tq_dist_scale_ * raw;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16)
    return kernels_.l2_fp16(query, s.fp16.data() + size_t(rec) * dims, dims);
  return kernels_.l2_sq8(centered_.data(), s.sq8_step.data(), s.sq8.data() + size_t(rec) * dims, dims);
}

void QueryEngine::seed_fine_cells(const float* query, bool use_nav) {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  const bool is_sq8 = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::sq8;
  const bool is_tq = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::tieredq;
  if (use_nav || is_sq8) {
    for (const uint32_t pos : fine_sel_) {
      const uint32_t first = s.record_offsets[pos], last = s.record_offsets[pos + 1];
      const size_t count = last - first;
      if (!count) continue;
      scores_.resize(count);
      if (use_nav) {
        kernels_.nav_scores_batch(nav_w_.data(), nav_blocks_, s.nav_q4.data() + size_t(first) * nav_bytes_, nav_bytes_,
                                  s.nav_terms.data() + 2 * size_t(first), nullptr, count, nav_t0_step_, nav_offset_,
                                  nav_scale_, nav_resid_step_, scores_.data());
      } else {
        kernels_.sq8_scores_batch(sq8_w_.data(), s.sq8.data() + size_t(first) * dims, dims,
                                  s.sq8_norm2.data() + first, nullptr, count, query_norm2_, -2.0f * sq8_w_scale_,
                                  scores_.data());
      }
      for (size_t i = 0; i < count; ++i) best_.emplace_back(scores_[i], first + uint32_t(i));
    }
    return;
  }
  for (const uint32_t pos : fine_sel_) {
    const uint32_t first = s.record_offsets[pos], last = s.record_offsets[pos + 1];
    for (uint32_t rec = first; rec < last; ++rec) {
      if (rec + final_ahead < last && is_tq)
        kernel_detail::prefetch_bytes(s.tq_codes.data() + size_t(rec + final_ahead) * tq_stride_, tq_stride_);
      best_.emplace_back(score_final_fast(query, rec), rec);
    }
  }
}

void QueryEngine::append_final(const float* query, const uint32_t* records, size_t count, bool use_nav) {
  const auto& s = state_;
  if (use_nav) {
    scores_.resize(count);
    kernels_.nav_scores_batch(nav_w_.data(), nav_blocks_, s.nav_q4.data(), nav_bytes_, s.nav_terms.data(), records,
                              count, nav_t0_step_, nav_offset_, nav_scale_, nav_resid_step_, scores_.data());
    for (size_t i = 0; i < count; ++i) best_.emplace_back(scores_[i], records[i]);
    return;
  }
  const size_t dims = s.dimensions();
  if (input_rows_) {
    for (size_t i = 0; i < count; ++i)
      best_.emplace_back(kernels_.l2_f32(query, input_rows_ + size_t(s.ids[records[i]]) * dims, dims), records[i]);
    return;
  }
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    const uint8_t* base = s.tq_codes.data();
    for (size_t i = 0; i < count; ++i) {
      if (i + final_ahead < count)
        kernel_detail::prefetch_bytes(base + size_t(records[i + final_ahead]) * tq_stride_, tq_stride_);
      best_.emplace_back(score_final_fast(query, records[i]), records[i]);
    }
    return;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16) {
    auto row = [&](size_t i) { return s.fp16.data() + size_t(records[i]) * dims; };
    for (size_t i = 0; i < count; ++i) {
      if (i + final_ahead < count) kernel_detail::prefetch_bytes(row(i + final_ahead), dims * sizeof(uint16_t));
      best_.emplace_back(kernels_.l2_fp16(query, row(i), dims), records[i]);
    }
    return;
  }
  scores_.resize(count);
  kernels_.sq8_scores_batch(sq8_w_.data(), s.sq8.data(), dims, s.sq8_norm2.data(), records, count, query_norm2_,
                            -2.0f * sq8_w_scale_, scores_.data());
  for (size_t i = 0; i < count; ++i) best_.emplace_back(scores_[i], records[i]);
}

void QueryEngine::expand(const float* query) {
  const auto& s = state_;
  const size_t fan = params_.expand_k;
  touched_words_.clear();
  auto first_visit = [&](uint32_t rec) {
    const uint32_t w = rec >> 6;
    uint64_t& word = seen_[w];
    const uint64_t bit = uint64_t{1} << (rec & 63);
    if (word & bit) return false;
    if (word == 0) touched_words_.push_back(w);
    word |= bit;
    return true;
  };
  for (const auto& b : best_) first_visit(b.second & record_mask);
  for (uint32_t hop = 0; hop < params_.hops; ++hop) {
    const size_t from = std::min<size_t>(params_.expand_from, best_.size());
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(from), best_.end());
    positions_.clear();
    for (size_t i = 0; i < from; ++i) {
      if (best_[i].second & expanded_bit) continue;
      const uint32_t rec = best_[i].second;
      best_[i].second = rec | expanded_bit;
      const uint32_t begin = s.graph_offsets[rec];
      const uint32_t end = std::min<uint32_t>(s.graph_offsets[rec + 1], begin + uint32_t(fan));
      for (uint32_t e = begin; e < end; ++e)
        if (first_visit(s.graph[e])) positions_.push_back(s.graph[e]);
    }
    if (positions_.empty()) break;
    const size_t count = positions_.size();
    if (s.sketch_suffix.empty()) {
      scores_.resize(count);
      if (s.has_nav()) {
        for (size_t i = 0; i < count; ++i) scores_[i] = score_nav(positions_[i]);
      } else {
        for (size_t i = 0; i < count; ++i) scores_[i] = score_final_fast(query, positions_[i]);
      }
    } else {
      hi_dots_.resize(count);
      suffix_dots_.resize(count);
      kernels_.plane_rows(sketch_w_.data(), s.sketch_hi.data(), plane_bytes, positions_.data(), count, hi_dots_.data());
      kernels_.suffix_rows(sketch_w_.data(), tail_blocks_, s.sketch_suffix.data(), suffix_bytes_, positions_.data(),
                           count, suffix_dots_.data());
      scores_.resize(count);
      const float full_t0_step = s.sketch_full_affine.step[0];
      const float full_resid_step = resid_weight_ * s.sketch_full_affine.step[1];
      const float full_eff_offset = sketch_offset_ + s.sketch_full_affine.lo[0] - resid_weight_ * s.sketch_full_affine.lo[1];
      for (size_t i = 0; i < count; ++i) {
        const uint32_t rec = positions_[i];
        const uint16_t* terms = s.sketch_full_terms.data() + 2 * size_t(rec);
        scores_[i] = float(terms[0]) * full_t0_step + full_eff_offset + cell_score(s.record_cell[rec]) +
                     sketch_scale_ * float(4 * hi_dots_[i] + suffix_dots_[i]) - full_resid_step * float(terms[1]);
      }
    }
    select_smallest(scores_.data(), count, params_.expand_exact, selection_, select_);
    for (auto& sel : selection_) sel = positions_[sel];
    append_final(query, selection_.data(), selection_.size(), false);
  }
  for (const uint32_t w : touched_words_) seen_[w] = 0;
}

void QueryEngine::walk_graph(const float* query, uint32_t ef, bool use_nav) {
  const auto& s = state_;
  const size_t dims = s.dimensions();
  const bool is_sq8 = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::sq8;
  const bool is_fp16 = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::fp16;
  const bool is_tq = !use_nav && !input_rows_ && s.config.final_stage == IVFGraphFinal::tieredq;
  const size_t beam = std::max<size_t>(ef, 1);

  touched_words_.clear();
  auto first_visit = [&](uint32_t rec) {
    const uint32_t w = rec >> 6;
    uint64_t& word = seen_[w];
    const uint64_t bit = uint64_t{1} << (rec & 63);
    if (word & bit) return false;
    if (word == 0) touched_words_.push_back(w);
    word |= bit;
    return true;
  };

  // Deduplicate and sort initial seeds into a flat sorted beam (LinearPool).
  size_t unique_seeds = 0;
  for (size_t i = 0; i < best_.size(); ++i) {
    const uint32_t rec = best_[i].second & record_mask;
    if (first_visit(rec)) best_[unique_seeds++] = {best_[i].first, rec};
  }
  best_.resize(unique_seeds);
  if (best_.size() > beam) {
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(beam), best_.end());
    best_.resize(beam);
  } else {
    std::sort(best_.begin(), best_.end());
  }
  best_.reserve(beam + 1);

  const uint32_t* offsets = s.graph_offsets.data();
  const uint32_t* edges = s.graph.data();
  const uint8_t* sq8_data = s.sq8.data();
  const float* sq8_norm2 = s.sq8_norm2.data();
  const uint16_t* fp16_data = s.fp16.data();
  const uint8_t* tq_data = s.tq_codes.data();
  const uint8_t* nav_data = s.nav_q4.data();
  const uint16_t* nav_terms = s.nav_terms.data();

  size_t cur = 0;
  while (cur < best_.size()) {
    const uint32_t node = best_[cur].second;
    best_[cur].second = node | expanded_bit;
    while (cur < best_.size() && (best_[cur].second & expanded_bit)) ++cur;

    const uint32_t begin = offsets[node], end = offsets[node + 1];
    positions_.clear();
    for (uint32_t e = begin; e < end; ++e) {
      const uint32_t nb = edges[e];
      if (!first_visit(nb)) continue;
      positions_.push_back(nb);
      if (use_nav) {
        kernel_detail::prefetch_bytes(nav_data + size_t(nb) * nav_bytes_, nav_bytes_);
        __builtin_prefetch(nav_terms + 2 * size_t(nb));
      } else if (is_sq8) {
        kernel_detail::prefetch_bytes(sq8_data + size_t(nb) * dims, dims);
        __builtin_prefetch(sq8_norm2 + nb);
      } else if (is_fp16) {
        kernel_detail::prefetch_bytes(fp16_data + size_t(nb) * dims, dims * sizeof(uint16_t));
      } else if (is_tq) {
        kernel_detail::prefetch_bytes(tq_data + size_t(nb) * tq_stride_, tq_stride_);
      }
    }
    if (cur < best_.size()) {
      const uint32_t next_node = best_[cur].second;
      __builtin_prefetch(offsets + next_node);
      __builtin_prefetch(edges + offsets[next_node]);
    }
    const size_t n_pos = positions_.size();
    if (!n_pos) continue;
    const bool batch_score = use_nav || is_sq8;
    if (batch_score) {
      scores_.resize(n_pos);
      if (use_nav) {
        kernels_.nav_scores_batch(nav_w_.data(), nav_blocks_, nav_data, nav_bytes_, nav_terms, positions_.data(), n_pos,
                                  nav_t0_step_, nav_offset_, nav_scale_, nav_resid_step_, scores_.data());
      } else {
        kernels_.sq8_scores_batch(sq8_w_.data(), sq8_data, dims, sq8_norm2, positions_.data(), n_pos, query_norm2_,
                                  -2.0f * sq8_w_scale_, scores_.data());
      }
    }
    for (size_t pi = 0; pi < n_pos; ++pi) {
      const uint32_t nb = positions_[pi];
      const float d = batch_score ? scores_[pi] : score_final_fast(query, nb);
      const size_t sz = best_.size();
      if (sz == beam && d >= best_[sz - 1].first) continue;
      size_t lo = 0, hi = sz;
      while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (best_[mid].first < d)
          lo = mid + 1;
        else
          hi = mid;
      }
      if (sz < beam) {
        best_.push_back({0.0f, 0u});
        if (lo < sz) std::move_backward(best_.begin() + std::ptrdiff_t(lo), best_.begin() + std::ptrdiff_t(sz),
                                        best_.begin() + std::ptrdiff_t(sz + 1));
      } else if (lo + 1 < beam) {
        std::move_backward(best_.begin() + std::ptrdiff_t(lo), best_.begin() + std::ptrdiff_t(beam - 1),
                           best_.begin() + std::ptrdiff_t(beam));
      }
      best_[lo] = {d, nb};
      if (lo < cur) cur = lo;
    }
  }
  for (const uint32_t w : touched_words_) seen_[w] = 0;
}

void QueryEngine::finish(size_t slot, const float* query, size_t k, std::vector<Scored>& out) {
  const auto& s = state_;
  if (++epoch_ == 0) {
    std::fill(pos_epoch_.begin(), pos_epoch_.end(), 0);
    epoch_ = 1;
  }
  const float* z = z_.data() + slot * s.pca_dims;
  select_smallest(coarse_.data() + slot * s.lists, s.lists, params_.shortlist, coarse_sel_, select_);
  std::sort(coarse_sel_.begin(), coarse_sel_.end());
  rank_fine_cells(z);

  best_.clear();
  const bool use_walk = params_.ef > 0 && s.graph_k > 0;
  const bool use_nav = (use_walk || nav_only_ || (params_.hops > 0 && s.sketch_suffix.empty())) && s.has_nav();
  if (use_nav) prepare_nav(z, resid_[slot]);
  if (!nav_only_) prepare_final(slot, query);

  const bool direct_seed = use_walk && params_.refine == 0 && params_.fine_cells <= 8 && !input_rows_;
  if (direct_seed) {
    seed_fine_cells(query, use_nav);
  } else {
    scan_sketches(z, resid_[slot]);
    append_final(query, selection_.data(), selection_.size(), use_nav);
  }

  if (use_walk && !best_.empty()) {
    const uint32_t beam = use_nav ? std::max({params_.ef, params_.rerank, uint32_t(k)})
                                  : std::max<uint32_t>(params_.ef, uint32_t(k));
    walk_graph(query, beam, use_nav);
  } else if (params_.hops > 0 && s.graph_k > 0 && !best_.empty()) {
    expand(query);
  }

  if (nav_only_) {
    const size_t found = std::min(k, best_.size());
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
    out.resize(found);
    for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
    return;
  }

  const size_t found = std::min(k, best_.size());
  if (use_nav && use_walk) {
    // High-dim nav_q4 walk: rerank the top `rerank` beam candidates on the full-dim final store.
    const size_t rr = std::min<size_t>(best_.size(), std::max<size_t>(found, params_.rerank));
    positions_.resize(rr);
    for (size_t i = 0; i < rr; ++i) positions_[i] = best_[i].second & record_mask;
    best_.clear();
    append_final(query, positions_.data(), rr, false);
    std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
    if (!input_rows_ && s.config.final_stage == IVFGraphFinal::sq8) {
      for (size_t i = 0; i < found; ++i) {
        const uint32_t rec = best_[i].second & record_mask;
        best_[i] = {score_final_exact(query, rec), rec};
      }
      std::sort(best_.begin(), best_.begin() + std::ptrdiff_t(found));
    }
    out.resize(found);
    for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
    return;
  }

  // Exact rescore of the top-k when SQ8 fast dot was used, so returned scores match -|q - x|^2.
  const bool do_exact = !skip_exact_ && !input_rows_ && s.config.final_stage == IVFGraphFinal::sq8;
  if (!use_walk) std::partial_sort(best_.begin(), best_.begin() + std::ptrdiff_t(found), best_.end());
  if (do_exact) {
    for (size_t i = 0; i < found; ++i) {
      const uint32_t rec = best_[i].second & record_mask;
      best_[i] = {score_final_exact(query, rec), rec};
    }
    std::sort(best_.begin(), best_.begin() + std::ptrdiff_t(found));
  }
  out.resize(found);
  for (size_t i = 0; i < found; ++i) out[i] = {best_[i].first, best_[i].second & record_mask};
}
}  // namespace tq::ivf_graph
