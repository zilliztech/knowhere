// IVFGraphIndex build, encoding stages (ivf_graph_build.h): fine centroid codes and the chain-ordered cell
// layout, bit-plane residual sketches of the rows with their score terms, and the SQ8 / FP16 / TieredQ final store.
#include "ivf_graph_build.h"
#include "tieredq_encode.h"
#include "tieredq_layout.h"
#include "training_rng.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <omp.h>

namespace tq::tieredq_detail {
void TieredQAccess::release_encoder(TieredQ& c) { c.encoder_ = std::make_shared<LazyEncoder>(); }
}  // namespace tq::tieredq_detail

namespace tq::ivf_graph {
namespace {
namespace tqd = tieredq_detail;
using State = IVFGraphIndex::State;
constexpr float fine_span = 2.55f;    // Gaussian clip of fine centroid codes, in standard deviations
constexpr float sketch_span = 2.40f;  // Gaussian clip of residual sketch codes
constexpr float code_levels = 15.0f;
constexpr float sq8_levels = 255.0f;

// Per-dimension grid lo + step * code (16 levels) covering mean +- span standard deviations.
void gaussian_grid(const std::vector<double>& sum, const std::vector<double>& sum2, double count, float span,
                   std::vector<float>& lo, std::vector<float>& step) {
  lo.resize(sum.size());
  step.resize(sum.size());
  for (size_t d = 0; d < sum.size(); ++d) {
    const double mean = sum[d] / std::max(count, 1.0);
    const double sd = std::sqrt(std::max(sum2[d] / std::max(count, 1.0) - mean * mean, 0.0)) + 1e-12;
    lo[d] = float(mean - span * sd);
    step[d] = float(2.0 * span * sd / code_levels);
  }
}

uint8_t code4(float value, float lo, float step) {
  return uint8_t(std::clamp(std::rint((value - lo) / step), 0.0f, code_levels));
}

// Bit-plane split of pca_dims 4-bit codes into the MSB plane and the suffix (ivf_graph_state.h).
void pack_bitplane(const uint8_t* codes, size_t pca, uint8_t* hi, uint8_t* suffix) {
  for (size_t j = 0; j < plane_bytes; ++j) {
    uint8_t msb = 0, lsb = 0;
    for (size_t part = 0; part < 4; ++part) {
      const uint8_t c = codes[part * plane_bytes + j];
      msb |= uint8_t((c >> 2) << (2 * part));
      lsb |= uint8_t((c & 3) << (2 * part));
    }
    hi[j] = msb;
    suffix[j] = lsb;
  }
  for (size_t b = 0; b < suffix_blocks(pca); ++b)
    for (size_t j = 0; j < block_dims / 2; ++j) {
      const size_t d = plane_dims + b * block_dims + j;
      suffix[plane_bytes + b * block_dims / 2 + j] = uint8_t(codes[d] | (codes[d + block_dims / 2] << 4));
    }
}

// Visit order of points (count x dims): a greedy nearest-neighbour chain from the point farthest from their mean;
// skipped points go last. Points close in space become neighbours in memory.
std::vector<uint32_t> chain_order(const float* points, size_t count, size_t dims, const std::vector<bool>& skip) {
  std::vector<float> mean(dims, 0.0f);
  size_t live = 0;
  for (size_t i = 0; i < count; ++i) {
    if (skip[i]) continue;
    ++live;
    for (size_t d = 0; d < dims; ++d) mean[d] += points[i * dims + d];
  }
  for (auto& v : mean) v /= float(std::max<size_t>(live, 1));
  auto dist = [&](const float* a, const float* b) {
    float sum = 0;
    for (size_t d = 0; d < dims; ++d) sum += (a[d] - b[d]) * (a[d] - b[d]);
    return sum;
  };
  std::vector<uint32_t> order;
  std::vector<bool> used(skip);
  size_t current = count;
  float farthest = -1;
  for (size_t i = 0; i < count; ++i)
    if (!skip[i] && dist(points + i * dims, mean.data()) > farthest) farthest = dist(points + i * dims, mean.data()), current = i;
  while (current < count) {
    order.push_back(uint32_t(current));
    used[current] = true;
    size_t next = count;
    float nearest = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < count; ++i)
      if (!used[i] && dist(points + i * dims, points + current * dims) < nearest)
        nearest = dist(points + i * dims, points + current * dims), next = i;
    current = next;
  }
  for (size_t i = 0; i < count; ++i)
    if (skip[i]) order.push_back(uint32_t(i));
  return order;
}

}  // namespace

std::vector<uint32_t> layout_cells(State& s, const FinePartition& part, const std::vector<float>& coarse,
                                   std::vector<float>& decoded) {
  const size_t pca = s.pca_dims, m = s.fine_per_coarse, fines = s.fines(), lists = s.lists;
  std::vector<uint32_t> cell_rows(fines, 0);
  for (const uint32_t c : part.cell) ++cell_rows[c];
  std::vector<double> sum(pca, 0.0), sum2(pca, 0.0);
  size_t used = 0;
  for (size_t f = 0; f < fines; ++f) {
    if (!cell_rows[f]) continue;
    ++used;
    for (size_t d = 0; d < pca; ++d) {
      const double v = part.centroids[f * pca + d];
      sum[d] += v;
      sum2[d] += v * v;
    }
  }
  gaussian_grid(sum, sum2, double(used), fine_span, s.fine_lo, s.fine_step);
  std::vector<uint8_t> codes(fines * pca);
  std::vector<float> by_cell(fines * pca);
#pragma omp parallel for schedule(static)
  for (size_t f = 0; f < fines; ++f)
    for (size_t d = 0; d < pca; ++d) {
      const uint8_t c = code4(part.centroids[f * pca + d], s.fine_lo[d], s.fine_step[d]);
      codes[f * pca + d] = c;
      by_cell[f * pca + d] = s.fine_lo[d] + s.fine_step[d] * float(c);
    }

  // coarse lists into slots, each list's cells into positions slot * m + i, both along chains
  std::vector<bool> empty_list(lists);
  for (size_t l = 0; l < lists; ++l) {
    size_t rows = 0;
    for (size_t i = 0; i < m; ++i) rows += cell_rows[l * m + i];
    empty_list[l] = rows == 0;
  }
  std::vector<float> coarse_head(lists * s.coarse_dims);
  for (size_t l = 0; l < lists; ++l)
    std::copy_n(coarse.data() + l * pca, s.coarse_dims, coarse_head.data() + l * s.coarse_dims);
  const auto slot_list = chain_order(coarse_head.data(), lists, s.coarse_dims, empty_list);
  s.coarse.resize(lists * s.coarse_dims);
  s.coarse_norm.resize(lists);
  std::vector<uint32_t> position(fines);
#pragma omp parallel for schedule(dynamic, 16)
  for (size_t slot = 0; slot < lists; ++slot) {
    const size_t list = slot_list[slot];
    const float* head = coarse_head.data() + list * s.coarse_dims;
    std::copy_n(head, s.coarse_dims, s.coarse.data() + slot * s.coarse_dims);
    s.coarse_norm[slot] = std::inner_product(head, head + s.coarse_dims, head, 0.0f);
    std::vector<bool> empty(m);
    for (size_t i = 0; i < m; ++i) empty[i] = cell_rows[list * m + i] == 0;
    const auto order = chain_order(by_cell.data() + list * m * pca, m, pca, empty);
    for (size_t i = 0; i < m; ++i) position[list * m + order[i]] = uint32_t(slot * m + i);
  }

  const size_t suffix = suffix_bytes(pca);
  s.fine_hi.resize(fines * plane_bytes);
  s.fine_suffix.resize(fines * suffix);
  s.fine_bias.resize(fines);
  s.fine_hi_bias.resize(fines);
  decoded.resize(fines * pca);
  s.record_offsets.assign(fines + 1, 0);
#pragma omp parallel for schedule(static)
  for (size_t f = 0; f < fines; ++f) {
    const size_t pos = position[f];
    const uint8_t* c = codes.data() + f * pca;
    pack_bitplane(c, pca, s.fine_hi.data() + pos * plane_bytes, s.fine_suffix.data() + pos * suffix);
    std::copy_n(by_cell.data() + f * pca, pca, decoded.data() + pos * pca);
    float bias = 0, hi_bias = 0;
    for (size_t d = 0; d < pca; ++d) bias += by_cell[f * pca + d] * by_cell[f * pca + d];
    for (size_t d = 0; d < plane_dims; ++d) {
      const float v = s.fine_lo[d] + s.fine_step[d] * (1.5f + 4.0f * float(c[d] >> 2));
      hi_bias += v * v;
    }
    const float empty = std::numeric_limits<float>::infinity();
    s.fine_bias[pos] = cell_rows[f] ? bias : empty;
    s.fine_hi_bias[pos] = cell_rows[f] ? hi_bias : empty;
    s.record_offsets[pos + 1] = cell_rows[f];
  }
  std::partial_sum(s.record_offsets.begin(), s.record_offsets.end(), s.record_offsets.begin());
  return position;
}

void group_records(State& s, const FinePartition& part, const std::vector<uint32_t>& position) {
  const size_t n = s.rows;
  s.ids.resize(n);
  s.record_cell.resize(n);
  std::vector<uint32_t> cursor(s.record_offsets.begin(), s.record_offsets.end() - 1);
  for (size_t r = 0; r < n; ++r) {
    const uint32_t pos = position[part.cell[r]], rec = cursor[pos]++;
    s.ids[rec] = uint32_t(r);
    s.record_cell[rec] = pos;
  }
}

ResidualMoments residual_moments(const State& s, const float* z, const std::vector<float>& decoded) {
  const size_t pca = s.pca_dims, n = s.rows;
  ResidualMoments out{std::vector<double>(pca, 0.0), std::vector<double>(pca, 0.0)};
#pragma omp parallel
  {
    std::vector<double> local(pca, 0.0), local2(pca, 0.0);
#pragma omp for schedule(static)
    for (size_t rec = 0; rec < n; ++rec) {
      const float* zr = z + size_t(s.ids[rec]) * pca;
      const float* c = decoded.data() + size_t(s.record_cell[rec]) * pca;
      for (size_t d = 0; d < pca; ++d) {
        const double v = zr[d] - c[d];
        local[d] += v;
        local2[d] += v * v;
      }
    }
#pragma omp critical
    for (size_t d = 0; d < pca; ++d) out.sum[d] += local[d], out.sum2[d] += local2[d];
  }
  return out;
}

// sum(z - c) = sum_f (S_f - n_f c_f), sum(z - c)^2 = sum z^2 - 2 sum_f c_f S_f + sum_f n_f c_f^2 per dimension, with
// S_f the cell's sum(z) and n_f its rows.
ResidualMoments residual_moments(const State& s, const CellSums& sums, const std::vector<uint32_t>& position,
                                 const std::vector<float>& decoded) {
  const size_t pca = s.pca_dims;
  ResidualMoments out{std::vector<double>(pca, 0.0), std::vector<double>(pca, 0.0)};
  for (size_t list = 0; list < s.lists; ++list)
    for (size_t d = 0; d < pca; ++d) out.sum2[d] += sums.list_sq[list * pca + d];
  for (size_t f = 0; f < s.fines(); ++f) {
    const size_t pos = position[f];
    const double rows = double(s.record_offsets[pos + 1] - s.record_offsets[pos]);
    const double* cell_sum = sums.cell_sum.data() + f * pca;
    const float* c = decoded.data() + pos * pca;
    for (size_t d = 0; d < pca; ++d) {
      out.sum[d] += cell_sum[d] - rows * c[d];
      out.sum2[d] += rows * double(c[d]) * c[d] - 2.0 * c[d] * cell_sum[d];
    }
  }
  return out;
}

void set_sketch_grid(State& s, const ResidualMoments& moments, SketchTermBuffers& terms, bool full_sketch) {
  gaussian_grid(moments.sum, moments.sum2, double(s.rows), sketch_span, s.sketch_lo, s.sketch_step);
  const size_t n = s.rows;
  s.sketch_hi.resize(n * plane_bytes);
  terms.hi.resize(2 * n);
  if (full_sketch) {
    s.sketch_suffix.resize(n * suffix_bytes(s.pca_dims));
    terms.full.resize(2 * n);
  }
}

void set_nav_grid(State& s, const std::vector<double>& sum, const std::vector<double>& sum2, SketchTermBuffers& terms) {
  gaussian_grid(sum, sum2, double(s.rows), fine_span, s.nav_lo, s.nav_step);
  const size_t n = s.rows;
  s.nav_q4.resize(n * s.nav_bytes());
  terms.nav.resize(2 * n);
}

void encode_sketches(State& s, SketchTermBuffers& terms, size_t first, size_t count, const float* z, bool record_order,
                     const float* outside2, const std::vector<float>& decoded) {
  const size_t pca = s.pca_dims, suffix = suffix_bytes(pca);
  const bool full_sketch = !s.sketch_suffix.empty();
  const bool do_nav = s.has_nav();
  const size_t n_blocks = s.nav_blocks(), n_bytes = s.nav_bytes();
#pragma omp parallel
  {
    std::vector<uint8_t> codes(pca), nav_codes(do_nav ? pca : 0);
#pragma omp for schedule(static)
    for (size_t rec = first; rec < first + count; ++rec) {
      const size_t row = s.ids[rec];
      const float* zr = z + (record_order ? rec - first : row) * pca;
      const float* c = decoded.data() + size_t(s.record_cell[rec]) * pca;
      const float outside = outside2[row];
      float hi_term = 0, tail2 = 0;
      if (full_sketch) {
        float norm2 = 0, cross = 0;
        for (size_t d = 0; d < pca; ++d) {
          codes[d] = code4(zr[d] - c[d], s.sketch_lo[d], s.sketch_step[d]);
          const float e = s.sketch_lo[d] + s.sketch_step[d] * float(codes[d]);
          norm2 += e * e;
          cross += c[d] * e;
          if (d >= plane_dims) tail2 += e * e;
        }
        for (size_t d = 0; d < plane_dims; ++d) {
          const float v = s.sketch_lo[d] + s.sketch_step[d] * (1.5f + 4.0f * float(codes[d] >> 2));
          hi_term += v * v + 2.0f * c[d] * v;
        }
        pack_bitplane(codes.data(), pca, s.sketch_hi.data() + rec * plane_bytes, s.sketch_suffix.data() + rec * suffix);
        terms.full[2 * rec] = norm2 + 2.0f * cross + outside;
        terms.full[2 * rec + 1] = std::sqrt(outside);
      } else {
        // MSB-only sketch for graph-mode seeding: encode 2-bit MSBs of plane_dims and residual tail energy.
        for (size_t d = 0; d < plane_dims; ++d) {
          const uint8_t c4 = code4(zr[d] - c[d], s.sketch_lo[d], s.sketch_step[d]);
          codes[d] = c4;
          const float v = s.sketch_lo[d] + s.sketch_step[d] * (1.5f + 4.0f * float(c4 >> 2));
          hi_term += v * v + 2.0f * c[d] * v;
        }
        for (size_t d = plane_dims; d < pca; ++d) {
          const float e = zr[d] - c[d];
          tail2 += e * e;
        }
        uint8_t* hi_dst = s.sketch_hi.data() + rec * plane_bytes;
        for (size_t j = 0; j < plane_bytes; ++j) {
          uint8_t msb = 0;
          for (size_t part = 0; part < 4; ++part) msb |= uint8_t((codes[part * plane_bytes + j] >> 2) << (2 * part));
          hi_dst[j] = msb;
        }
      }
      const float hi_outside = outside + tail2;
      terms.hi[2 * rec] = hi_term + hi_outside;
      terms.hi[2 * rec + 1] = std::sqrt(hi_outside);
      if (do_nav) {
        float nav_norm2 = 0;
        for (size_t d = 0; d < pca; ++d) {
          nav_codes[d] = code4(zr[d], s.nav_lo[d], s.nav_step[d]);
          const float v = s.nav_lo[d] + s.nav_step[d] * float(nav_codes[d]);
          nav_norm2 += v * v;
        }
        uint8_t* dst = s.nav_q4.data() + rec * n_bytes;
        for (size_t b = 0; b < n_blocks; ++b)
          for (size_t j = 0; j < block_dims / 2; ++j) {
            const size_t d = b * block_dims + j;
            dst[b * (block_dims / 2) + j] = uint8_t(nav_codes[d] | (nav_codes[d + block_dims / 2] << 4));
          }
        terms.nav[2 * rec] = nav_norm2 + outside;
        terms.nav[2 * rec + 1] = std::sqrt(outside);
      }
    }
  }
}

void pack_affine_u16_terms(const std::vector<float>& src, std::vector<uint16_t>& dst, TermAffine& affine) {
  constexpr float u16_max = 65535.0f;
  if (src.empty()) {
    dst.clear();
    affine = {};
    return;
  }
  const size_t pairs = src.size() / 2;
  constexpr float inf = std::numeric_limits<float>::infinity();
  float min0 = inf, max0 = -inf, min1 = inf, max1 = -inf;
  for (size_t i = 0; i < pairs; ++i) {
    const float v0 = src[2 * i], v1 = src[2 * i + 1];
    min0 = std::min(min0, v0);
    max0 = std::max(max0, v0);
    min1 = std::min(min1, v1);
    max1 = std::max(max1, v1);
  }
  affine.lo[0] = min0;
  affine.lo[1] = min1;
  affine.step[0] = max0 > min0 ? (max0 - min0) / u16_max : 0.0f;
  affine.step[1] = max1 > min1 ? (max1 - min1) / u16_max : 0.0f;
  const float inv0 = affine.step[0] > 0.0f ? 1.0f / affine.step[0] : 0.0f;
  const float inv1 = affine.step[1] > 0.0f ? 1.0f / affine.step[1] : 0.0f;
  dst.resize(src.size());
#pragma omp parallel for schedule(static) if (pairs >= 4096)
  for (size_t i = 0; i < pairs; ++i) {
    dst[2 * i] = inv0 > 0.0f ? uint16_t(std::clamp(std::rint((src[2 * i] - min0) * inv0), 0.0f, u16_max)) : 0;
    dst[2 * i + 1] = inv1 > 0.0f ? uint16_t(std::clamp(std::rint((src[2 * i + 1] - min1) * inv1), 0.0f, u16_max)) : 0;
  }
}

void finalize_sketch_terms(State& s, SketchTermBuffers& terms) {
  pack_affine_u16_terms(terms.hi, s.sketch_hi_terms, s.sketch_hi_affine);
  terms.hi = {};
  pack_affine_u16_terms(terms.full, s.sketch_full_terms, s.sketch_full_affine);
  terms.full = {};
  pack_affine_u16_terms(terms.nav, s.nav_terms, s.nav_affine);
  terms.nav = {};
}

void prepare_tq_serving(State& s) {
  if (!s.tq_codec) return;
  const size_t global_cb = s.tq_codec->code_bytes();
  const bool compact = s.tq_plan.compact_meta;
  const size_t global_rb = compact ? (global_cb + 3) : s.tq_codec->bytes_per_vector();

  auto build_sub_plan = [&](const TieredQ& sub, uint8_t cid_offset) {
    TqPlan plan;
    plan.code_bytes = global_cb;
    plan.row_bytes = global_rb;
    plan.cid_offset = cid_offset;
    plan.compact_meta = compact;
    const auto& codec_levels = tqd::TieredQAccess::levels(sub);
    std::vector<uint32_t> table_offsets(codec_levels.size(), UINT32_MAX);
    for (const auto& t : sub.tiers()) {
      if (table_offsets[t.bits] == UINT32_MAX) {
        table_offsets[t.bits] = uint32_t(plan.levels.size());
        const auto& book = codec_levels[t.bits];
        plan.levels.insert(plan.levels.end(), book.begin(), book.end());
      }
      plan.tiers.push_back({t.bit_offset, t.start, t.dimensions, t.bits, table_offsets[t.bits]});
    }
    plan.levels.resize(plan.levels.size() + 32, 0.0f);
    if (compact) {
      const size_t k = sub.config().num_centroids;
      plan.f_lo.assign(s.tq_plan.f_lo.begin() + cid_offset, s.tq_plan.f_lo.begin() + cid_offset + k);
      plan.f_step.assign(s.tq_plan.f_step.begin() + cid_offset, s.tq_plan.f_step.begin() + cid_offset + k);
      plan.c_lo.assign(s.tq_plan.c_lo.begin() + cid_offset, s.tq_plan.c_lo.begin() + cid_offset + k);
      plan.c_step.assign(s.tq_plan.c_step.begin() + cid_offset, s.tq_plan.c_step.begin() + cid_offset + k);
    }
    return plan;
  };

  s.tq_plans.clear();
  if (s.tq_codec->manifolds() == 1) {
    tqd::TieredQAccess::release_encoder(*s.tq_codec);
    tqd::TieredQAccess::compact(*s.tq_codec);
    tqd::TieredQAccess::warm_gemm_basis(*s.tq_codec);
    auto plan = build_sub_plan(*s.tq_codec, 0);
    s.tq_plan = std::move(plan);
    return;
  }

  s.tq_plan.code_bytes = global_cb;
  s.tq_plan.row_bytes = global_rb;
  const size_t active = s.tq_codec->manifolds();
  const uint32_t stride_c = s.tq_codec->local_centroids_stride();
  s.tq_plans.reserve(active);
  for (size_t m = 0; m < active; ++m)
    s.tq_plans.push_back(build_sub_plan(s.tq_codec->manifold(m), uint8_t(m * stride_c)));
}

void encode_final(State& s, const float* rows) {
  const size_t dims = s.dimensions(), n = s.rows;
  if (s.config.final_stage == IVFGraphFinal::tieredq) {
    constexpr size_t tq_sample_limit = 32768;
    constexpr size_t tq_max_centroids = 256;
    constexpr size_t encode_slab_bytes = size_t{32} << 20;
    const size_t sample_n = std::min<size_t>(n, tq_sample_limit);
    auto picked = tqd::TrainingRng(s.config.seed).choice(n, sample_n);
    std::sort(picked.begin(), picked.end());
    std::vector<uint32_t> sample_ids(sample_n);
    for (size_t i = 0; i < sample_n; ++i) sample_ids[i] = uint32_t(picked[i]);

    TieredQConfig tq_cfg;
    tq_cfg.dimensions = uint32_t(dims);
    tq_cfg.code_bits = s.config.resolved_final_code_bits();
    tq_cfg.num_centroids = uint32_t(std::clamp<size_t>(sample_n / 2, 1, tq_max_centroids));
    tq_cfg.target_mode = TieredQIndexMode::full;
    tq_cfg.fine_tiers = false;
    tq_cfg.metric = s.config.final_metric;
    tq_cfg.manifolds = 0;
    tq_cfg.expected_rows = n;
    s.tq_codec = TieredQ::train_sampled(tq_cfg, rows, n, sample_ids.data(), sample_n, s.config.seed);

    const size_t raw_stride = s.tq_codec->bytes_per_vector();
    const size_t cb = s.tq_codec->code_bytes();
    const bool use_compact = uint64_t(s.tq_codec->config().code_bits) * 4 <= uint64_t(dims) * 9;
    const size_t slab_rows = std::clamp<size_t>(encode_slab_bytes / (dims * sizeof(float)), 1024, 16384);
    std::vector<float> slab(std::min(n, slab_rows) * dims);

    if (!use_compact) {
      // High-precision (>= 3 bits/dim) rerank keeps exact FP16 metadata to avoid ~0.5 pp outlier stretch.
      s.tq_codes.resize(n * raw_stride);
      for (size_t first = 0; first < n; first += slab_rows) {
        const size_t count = std::min(slab_rows, n - first);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < count; ++i)
          std::copy_n(rows + size_t(s.ids[first + i]) * dims, dims, slab.data() + i * dims);
        s.tq_codec->encode(slab.data(), count, s.tq_codes.data() + first * raw_stride);
      }
      s.tq_plan.compact_meta = false;
      prepare_tq_serving(s);
      return;
    }

    const size_t compact_stride = cb + 3;
    const size_t K = s.tq_codec->config().num_centroids;
    const tqd::Layout layout{cb};

    // Stream slabs into compact (code_bytes + 3) rows + temporary float metadata for exact per-centroid calibration.
    s.tq_codes.resize(n * compact_stride);
    std::vector<float> raw_yf(n), raw_corr(n);
    constexpr float inf = std::numeric_limits<float>::infinity();
    std::vector<float> fmin(K, inf), fmax(K, -inf), cmin(K, inf), cmax(K, -inf);
    std::vector<uint8_t> seen(K, 0);

    std::vector<uint8_t> raw_slab(std::min(n, slab_rows) * raw_stride);
    for (size_t first = 0; first < n; first += slab_rows) {
      const size_t count = std::min(slab_rows, n - first);
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < count; ++i)
        std::copy_n(rows + size_t(s.ids[first + i]) * dims, dims, slab.data() + i * dims);
      s.tq_codec->encode(slab.data(), count, raw_slab.data());
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < count; ++i) {
        const uint8_t* src = raw_slab.data() + i * raw_stride;
        uint8_t* dst = s.tq_codes.data() + (first + i) * compact_stride;
        std::memcpy(dst, src, cb + 1);
        raw_yf[first + i] = std::sqrt(std::max(0.0f, layout.factor(src)));
        raw_corr[first + i] = layout.correction(src);
      }
      for (size_t i = 0; i < count; ++i) {
        const uint8_t c = s.tq_codes[(first + i) * compact_stride + cb];
        seen[c] = 1;
        fmin[c] = std::min(fmin[c], raw_yf[first + i]);
        fmax[c] = std::max(fmax[c], raw_yf[first + i]);
        cmin[c] = std::min(cmin[c], raw_corr[first + i]);
        cmax[c] = std::max(cmax[c], raw_corr[first + i]);
      }
    }
    s.tq_plan.compact_meta = true;
    s.tq_plan.f_lo.assign(K, 0.0f);
    s.tq_plan.f_step.assign(K, 0.0f);
    s.tq_plan.c_lo.assign(K, 0.0f);
    s.tq_plan.c_step.assign(K, 0.0f);
    std::vector<float> f_inv(K, 0.0f), c_inv(K, 0.0f);
    for (size_t c = 0; c < K; ++c) {
      if (!seen[c]) continue;
      s.tq_plan.f_lo[c] = fmin[c];
      s.tq_plan.f_step[c] = fmax[c] > fmin[c] ? (fmax[c] - fmin[c]) / 255.0f : 0.0f;
      s.tq_plan.c_lo[c] = cmin[c];
      s.tq_plan.c_step[c] = cmax[c] > cmin[c] ? (cmax[c] - cmin[c]) / 255.0f : 0.0f;
      f_inv[c] = s.tq_plan.f_step[c] > 0.0f ? 1.0f / s.tq_plan.f_step[c] : 0.0f;
      c_inv[c] = s.tq_plan.c_step[c] > 0.0f ? 1.0f / s.tq_plan.c_step[c] : 0.0f;
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
      uint8_t* dst = s.tq_codes.data() + i * compact_stride;
      const uint8_t c = dst[cb];
      dst[cb + 1] = f_inv[c] > 0.0f ? uint8_t(std::clamp<long>(std::lround((raw_yf[i] - s.tq_plan.f_lo[c]) * f_inv[c]), 0, 255)) : 0;
      dst[cb + 2] = c_inv[c] > 0.0f ? uint8_t(std::clamp<long>(std::lround((raw_corr[i] - s.tq_plan.c_lo[c]) * c_inv[c]), 0, 255)) : 0;
    }
    prepare_tq_serving(s);
    return;
  }
  if (s.config.final_stage == IVFGraphFinal::fp16) {
    s.fp16.resize(n * dims);
#pragma omp parallel for schedule(static)
    for (size_t rec = 0; rec < n; ++rec)
      for (size_t d = 0; d < dims; ++d) s.fp16[rec * dims + d] = tqd::half_encode(rows[size_t(s.ids[rec]) * dims + d]);
    return;
  }
  std::vector<float> lo(dims, std::numeric_limits<float>::infinity()), hi(dims, -std::numeric_limits<float>::infinity());
  for (size_t r = 0; r < n; ++r)
    for (size_t d = 0; d < dims; ++d) lo[d] = std::min(lo[d], rows[r * dims + d]), hi[d] = std::max(hi[d], rows[r * dims + d]);
  s.sq8_lo = lo;
  s.sq8_step.resize(dims);
  for (size_t d = 0; d < dims; ++d) s.sq8_step[d] = (hi[d] - lo[d]) / sq8_levels;
  s.sq8.resize(n * dims);
  s.sq8_norm2.resize(n);
#pragma omp parallel for schedule(static)
  for (size_t rec = 0; rec < n; ++rec) {
    float norm2 = 0;
    for (size_t d = 0; d < dims; ++d) {
      const float step = s.sq8_step[d], x = rows[size_t(s.ids[rec]) * dims + d];
      const uint8_t code = step > 0 ? uint8_t(std::clamp(std::rint((x - lo[d]) / step), 0.0f, sq8_levels)) : 0;
      s.sq8[rec * dims + d] = code;
      const float v = step * (float(code) - 128.0f);
      norm2 += v * v;
    }
    s.sq8_norm2[rec] = norm2;
  }
}
}  // namespace tq::ivf_graph
