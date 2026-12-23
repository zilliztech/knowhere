// Multi-manifold TieredQ VQ codec and multi-manifold TieredQIVFIndex build/search/serialization.
// Partitions vectors into M local manifolds (automatic via held-out rate-distortion inversion against exact
// serving RAM overhead, or explicit M in [2, 16]) with K_local = min(config.num_centroids, 256 / M) so
// (m, local_cid) packs into the existing 1-byte centroid slot with zero extra metadata bytes per vector.
#include "tieredq/tieredq.h"
#include "ivf_graph_state.h"
#include "tieredq_basis_panels.h"
#include "tieredq_blas_threads.h"
#include "tieredq_decode.h"
#include "tieredq_fast_fine.h"
#include "tieredq_fast_scan.h"
#include "tieredq_heap.h"
#include "tieredq_index_read.h"
#include "tieredq_io.h"
#include "tieredq_ivf_assign.h"
#include "tieredq_ivf_coarse.h"
#include "tieredq_ivf_router.h"
#include "tieredq_layout.h"
#include "tieredq_metric.h"
#include "tieredq_search.h"
#include "tieredq_train_codebook.h"
#include "tieredq_train_codebook_data.h"
#include "tieredq_train_linalg.h"
#include "training_rng.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <omp.h>
#include <queue>
#include <stdexcept>
#include <utility>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::CoarseQuantizer;
using tieredq_detail::CoarseRouter;
using tieredq_detail::fast_list_alignment;
using tieredq_detail::Layout;
using tieredq_detail::product;
using tieredq_detail::selection_block;
using tieredq_detail::TopK;

namespace {
constexpr uint32_t ivf_multi_manifold_payload_version = 7;
constexpr uint32_t padding_id = UINT32_MAX;
constexpr size_t min_auto_rows = 32768;
constexpr size_t min_rows_per_auto_manifold = 1024;
constexpr size_t min_rows_per_manifold = 4;
constexpr size_t max_gate_centroid_sample = 2048;
constexpr size_t gate_held_out_divisor = 4;
constexpr size_t gate_block_rows = 1024;
constexpr size_t gate_peak_workspace_bytes = size_t(128) << 20;
constexpr size_t max_coarse_sample = 32768;
constexpr size_t scan_chunk_docs = 1024;
constexpr double auto_min_net_bytes_per_row = 0.25;
constexpr double isotropic_stop_saved_bytes = 0.15;
constexpr uint64_t coarse_sample_salt = 0x517cc1b727220a95ULL;
constexpr uint64_t gate_sample_salt = 0x9e3779b97f4a7c15ULL;

double seconds_since(std::chrono::steady_clock::time_point started) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

size_t aligned_down(size_t value) { return value / fast_list_alignment * fast_list_alignment; }

void normalize_rows_copy(const float* src, size_t count, size_t d, std::vector<float>& dst) {
  dst.resize(product(count, d));
#pragma omp parallel for schedule(static) if(count >= 1024 && !omp_in_parallel())
  for (size_t i = 0; i < count; ++i)
    tieredq_detail::normalize_row(src + i * d, d, dst.data() + i * d);
}

void compute_half_norms(const std::vector<float>& centroids, size_t count, size_t d, std::vector<float>& out) {
  out.resize(count);
  for (size_t m = 0; m < count; ++m) {
    double sum = 0.0;
    const float* c = centroids.data() + m * d;
    for (size_t j = 0; j < d; ++j) sum += double(c[j]) * c[j];
    out[m] = float(0.5 * sum);
  }
}

// Exact Gaussian Lloyd-Max distortion table E[(Z - Q_b(Z))^2] for b = 0..8 matching TieredQ::train_model.
const std::array<double, 9>& gate_distortion_table() {
  static const std::array<double, 9> table = [] {
    std::array<double, 9> t{};
    t[0] = 1.0;
    const auto& books = tieredq_detail::gaussian_codebooks();
    for (unsigned b = 1; b <= 8; ++b) t[b] = tieredq_detail::distortion(books[b]);
    return t;
  }();
  return table;
}

// Per-rank bit cap matching TieredQ::train_model, with headroom so global distortion inversion never saturates.
unsigned gate_max_bits(const TieredQConfig& config) {
  const uint32_t d = config.dimensions;
  const bool fast_additive = config.target_mode == TieredQIndexMode::fast && config.metric != TieredQMetric::l2;
  const uint32_t ceil_rate = (config.code_bits + d - 1) / d;
  unsigned cap = config.max_scan_bits
      ? std::min<unsigned>(config.max_scan_bits, 8u)
      : (fast_additive ? std::clamp<unsigned>(ceil_rate, 4u, 8u) : 8u);
  if (uint64_t(config.code_bits) > uint64_t(cap - 1) * d) cap = std::min<unsigned>(8u, cap + 1);
  return cap;
}

// Greedy MSE bit allocation on fitted eigenvalues, evaluated on held-out projected energies.
// Returns {total_held_out_distortion, coded_dimensions}.
std::pair<double, size_t> local_held_out_distortion(const std::vector<double>& evals,
                                                    const std::vector<double>& held_energy,
                                                    const std::array<double, 9>& err,
                                                    uint32_t code_bits, unsigned max_bits) {
  const size_t d = evals.size();
  std::vector<unsigned> bits(d, 0);
  std::priority_queue<std::pair<double, size_t>> gains;
  for (size_t j = 0; j < d; ++j) {
    if (evals[j] > 0.0) gains.push({evals[j] * (err[0] - err[1]), j});
  }
  for (uint32_t used = 0; used < code_bits && !gains.empty(); ++used) {
    const size_t j = gains.top().second;
    gains.pop();
    const unsigned b = ++bits[j];
    if (b < max_bits) gains.push({evals[j] * (err[b] - err[b + 1]), j});
  }
  double dist = 0.0;
  size_t coded = 0;
  for (size_t j = 0; j < d; ++j) {
    dist += held_energy[j] * err[bits[j]];
    if (bits[j] > 0) ++coded;
  }
  return {dist, coded};
}

// Monotonically non-increasing global held-out distortion curve D_global(B) for B = 0..d*max_bits.
struct GlobalDistortionCurve {
  std::vector<double> dist;
  size_t coded_at_budget = 0;

  static GlobalDistortionCurve build(const std::vector<double>& evals, const std::vector<double>& held_energy,
                                     const std::array<double, 9>& err, uint32_t code_bits, unsigned max_bits) {
    const size_t d = evals.size();
    struct Step {
      double gain;
      uint32_t dim;
      uint8_t from_bits;
    };
    std::vector<Step> steps;
    steps.reserve(d * max_bits);
    for (size_t j = 0; j < d; ++j) {
      const double v = std::max(0.0, evals[j]);
      for (unsigned b = 0; b < max_bits; ++b) {
        steps.push_back({v * (err[b] - err[b + 1]), uint32_t(j), uint8_t(b)});
      }
    }
    std::sort(steps.begin(), steps.end(), [](const Step& a, const Step& b) {
      return a.gain != b.gain ? a.gain > b.gain : (a.dim != b.dim ? a.dim < b.dim : a.from_bits < b.from_bits);
    });
    GlobalDistortionCurve curve;
    curve.dist.resize(steps.size() + 1);
    double total = 0.0;
    for (double e : held_energy) total += e;
    curve.dist[0] = total;
    std::vector<uint8_t> used(d, 0);
    for (size_t i = 0; i < steps.size(); ++i) {
      const auto& s = steps[i];
      total = std::max(0.0, total - held_energy[s.dim] * (err[s.from_bits] - err[s.from_bits + 1]));
      curve.dist[i + 1] = total;
      if (i < code_bits && !used[s.dim]) { used[s.dim] = 1; ++curve.coded_at_budget; }
    }
    return curve;
  }

  // Exact non-parametric inverse: continuous B_eq where D_global(B_eq) == target_dist.
  double equivalent_bits(double target_dist) const {
    if (dist.empty() || target_dist >= dist.front()) return 0.0;
    if (target_dist <= dist.back()) return double(dist.size() - 1);
    const auto it = std::lower_bound(dist.begin(), dist.end(), target_dist, std::greater<double>());
    if (it == dist.begin()) return 0.0;
    if (it == dist.end()) return double(dist.size() - 1);
    const size_t pos = size_t(it - dist.begin());
    const double prev = dist[pos - 1], curr = dist[pos];
    if (!(prev > curr)) return double(pos);
    return double(pos - 1) + (prev - target_dist) / (prev - curr);
  }
};

// Uncentered second moments of a row group: lower triangle of sum x x^T, sum x, and row count.
struct GroupMoments {
  std::vector<float> scatter;
  std::vector<double> sum;
  size_t rows = 0;
  explicit GroupMoments(size_t d) : scatter(product(d, d), 0.0f), sum(d, 0.0) {}
};

struct GateBasisResult {
  std::vector<double> evals;
  std::vector<double> held_energy;
  bool ok = false;
};

// Streams residuals x - centroid in fixed-size blocks so no full gate_rows x d copy is allocated.
struct GateRows {
  const float* sample;
  size_t d;
  bool normalize;
  const std::vector<float>& centroids;
  const std::vector<uint32_t>& centroid_of;
  const std::vector<uint32_t>& sample_row;

  template<class Visit> void for_each_block(const std::vector<uint32_t>& ids, Visit visit) const {
    if (ids.empty()) return;
    std::vector<float> block(product(std::min(ids.size(), gate_block_rows), d));
    for (size_t first = 0; first < ids.size(); first += gate_block_rows) {
      const size_t count = std::min(gate_block_rows, ids.size() - first);
      for (size_t i = 0; i < count; ++i) {
        const uint32_t id = ids[first + i];
        const float* x = sample + size_t(sample_row[id]) * d;
        const float* c = centroids.data() + size_t(centroid_of[id]) * d;
        float* out = block.data() + i * d;
        if (normalize) tieredq_detail::normalize_row(x, d, out);
        else std::copy_n(x, d, out);
        for (size_t j = 0; j < d; ++j) out[j] -= c[j];
      }
      visit(block.data(), count);
    }
  }

  GroupMoments moments(const std::vector<uint32_t>& ids) const {
    GroupMoments result(d);
    const char lower = 'L', normal = 'N';
    const int dim = int(d);
    const float one = 1.0f;
    const auto& linalg = tieredq_detail::TrainingLinalg::get();
    for_each_block(ids, [&](const float* block, size_t count) {
      const int n = int(count);
      linalg.syrk_f32(&lower, &normal, &dim, &n, &one, block, &dim, &one, result.scatter.data(), &dim);
      for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < d; ++j) result.sum[j] += block[i * d + j];
    });
    result.rows = ids.size();
    return result;
  }

  // Fits PCA basis to `fitted` and returns {eigenvalues, held-out projected energies}.
  GateBasisResult fit_and_score(GroupMoments fitted, const std::vector<uint32_t>& held_out) const {
    GateBasisResult out;
    if (fitted.rows < 2 || held_out.empty()) return out;
    const auto& linalg = tieredq_detail::TrainingLinalg::get();
    const int dim = int(d);
    std::vector<float> mean(d);
    for (size_t j = 0; j < d; ++j) mean[j] = float(fitted.sum[j] / double(fitted.rows));
    const float scale = 1.0f / float(fitted.rows);
    for (size_t col = 0; col < d; ++col) {
      for (size_t row = col; row < d; ++row) {
        float& v = fitted.scatter[col * d + row];
        v = v * scale - mean[col] * mean[row];
      }
    }
    const char vectors = 'V', lower = 'L', transposed = 'T', normal = 'N';
    std::vector<float> eigenvalues(d);
    {
      int lwork = -1, liwork = -1, info = 0, iwork_size = 0;
      float work_size = 0.0f;
      linalg.eigen_f32(&vectors, &lower, &dim, fitted.scatter.data(), &dim, eigenvalues.data(),
                       &work_size, &lwork, &iwork_size, &liwork, &info);
      lwork = std::max(int(work_size), 1 + 6 * dim + 2 * dim * dim);
      liwork = std::max(iwork_size, 3 + 5 * dim);
      std::vector<float> work(static_cast<size_t>(lwork));
      std::vector<int> iwork(static_cast<size_t>(liwork));
      linalg.eigen_f32(&vectors, &lower, &dim, fitted.scatter.data(), &dim, eigenvalues.data(),
                       work.data(), &lwork, iwork.data(), &liwork, &info);
      if (info != 0) return out;
    }
    std::vector<float> projected(product(std::min(held_out.size(), gate_block_rows), d));
    std::vector<double> energy(d, 0.0);
    std::vector<float> offset(d, 0.0f);
    for (size_t j = 0; j < d; ++j)
      offset[j] = tieredq_detail::fast_query_dot(mean.data(), fitted.scatter.data() + j * d, d);
    for_each_block(held_out, [&](const float* block, size_t count) {
      const int n = int(count);
      const float one = 1.0f, zero = 0.0f;
      linalg.gemm(&transposed, &normal, &dim, &n, &dim, &one, fitted.scatter.data(), &dim, block, &dim,
                  &zero, projected.data(), &dim);
      for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < d; ++j) {
          const float v = projected[i * d + j] - offset[j];
          energy[j] += double(v) * v;
        }
    });
    out.evals.resize(d);
    for (size_t j = 0; j < d; ++j) out.evals[j] = std::max(0.0, double(eigenvalues[j]));
    out.held_energy = std::move(energy);
    out.ok = true;
    return out;
  }
};

// Exact serving RAM delta (bytes/row) of M manifolds over M = 1: FP16 rank panels, L2 lift maps,
// centroid delta, manifold centroids, and flat-index Elias-Fano ID overhead.
double extra_serving_ram_bytes_per_row(const TieredQConfig& config, uint64_t n_est, uint32_t M,
                                       size_t coded_global, const std::vector<size_t>& coded_locals) {
  const size_t d = config.dimensions;
  const bool is_l2 = config.metric == TieredQMetric::l2;
  const size_t md = d + (is_l2 ? 1 : 0);
  const size_t lift_bytes = is_l2 ? 8 * (d + 1) * (d + 1) : 0;
  const size_t k_1 = std::max<size_t>(1, config.num_centroids);
  const size_t k_local = std::min<size_t>(256u / M, k_1);
  const size_t model_1 = tieredq_detail::basis_panel_size(md, coded_global) * sizeof(uint16_t) +
                         lift_bytes + 4 * k_1 * md;
  size_t model_m = 4 * M * k_local * md + 4 * M * d;
  for (size_t c : coded_locals)
    model_m += tieredq_detail::basis_panel_size(md, c) * sizeof(uint16_t) + lift_bytes;
  const double delta_model = (double(model_m) - double(model_1)) / double(n_est);
  const double ef_ids = (std::log2(double(M)) + 2.5) / 8.0;
  return delta_model + ef_ids;
}

// Pareto-optimal automatic manifold count selector (M in {1, 2, 4, 8}):
// Shares one 75/25 held-out split, one K=32 shared-centroid residualization, and one global PCA across all
// candidates, then directly inverts the global held-out distortion curve to measure exact equivalent code bytes
// saved per row vs exact extra serving RAM per row.
uint32_t select_auto_manifolds(const float* sample, size_t rows, const TieredQConfig& config, uint64_t seed) {
  const uint64_t n_est = config.expected_rows ? config.expected_rows : uint64_t(rows);
  if (n_est < min_auto_rows || rows < 2 * min_rows_per_auto_manifold) return 1;

  const size_t d = config.dimensions;
  const size_t gate_rows = std::min<size_t>(rows, max_coarse_sample);
  const bool normalize = config.metric == TieredQMetric::cosine;
  tieredq_detail::TrainingRng rng(seed ^ gate_sample_salt);
  std::vector<uint32_t> sample_row(gate_rows);
  if (gate_rows == rows) {
    std::iota(sample_row.begin(), sample_row.end(), 0u);
  } else {
    const auto picked = rng.choice(rows, gate_rows);
    for (size_t i = 0; i < gate_rows; ++i) sample_row[i] = uint32_t(picked[i]);
  }
  std::vector<uint8_t> is_held_out(gate_rows, 0);
  for (const auto id : rng.choice(gate_rows, gate_rows / gate_held_out_divisor)) is_held_out[size_t(id)] = 1;

  std::vector<uint32_t> all_fit, all_held;
  all_fit.reserve(gate_rows);
  all_held.reserve(gate_rows / gate_held_out_divisor + 1);
  for (size_t i = 0; i < gate_rows; ++i)
    (is_held_out[i] ? all_held : all_fit).push_back(uint32_t(i));
  if (all_fit.size() < 2 || all_held.empty()) return 1;

  const auto copy_row = [&](size_t id, float* out) {
    const float* x = sample + size_t(sample_row[id]) * d;
    if (normalize) tieredq_detail::normalize_row(x, d, out);
    else std::copy_n(x, d, out);
  };

  // Fit shared K=32 centroids once on a bounded subset of fitting rows, then assign all gate rows.
  const size_t centroid_rows = std::min<size_t>(all_fit.size(), max_gate_centroid_sample);
  const size_t k_shared = std::min<size_t>(32, std::max<size_t>(8, centroid_rows / 16));
  std::vector<uint32_t> centroid_of(gate_rows);
  std::vector<float> centroids;
  {
    std::vector<float> subset(product(centroid_rows, d));
    const auto picked = rng.choice(all_fit.size(), centroid_rows);
    for (size_t i = 0; i < centroid_rows; ++i) copy_row(all_fit[size_t(picked[i])], subset.data() + i * d);
    const auto quantizer = tieredq_detail::train_coarse(subset.data(), centroid_rows, d, k_shared, seed ^ gate_sample_salt, 10);
    centroids = quantizer.centroids();
    for (size_t first = 0; first < gate_rows; first += centroid_rows) {
      const size_t count = std::min(centroid_rows, gate_rows - first);
      for (size_t i = 0; i < count; ++i) copy_row(first + i, subset.data() + i * d);
      quantizer.assign(subset.data(), count, centroid_of.data() + first);
    }
  }

  const GateRows gate{sample, d, normalize, centroids, centroid_of, sample_row};
  const auto& err = gate_distortion_table();
  const unsigned max_bits = gate_max_bits(config);

  // Global PCA & distortion curve computed once and shared across all candidate M.
  GateBasisResult global_res;
  {
    const tieredq_detail::BlasThreads single_blas(1);
    const tieredq_detail::BlasThreadCap cap(1);
    global_res = gate.fit_and_score(gate.moments(all_fit), all_held);
  }
  if (!global_res.ok) return 1;
  const auto global_curve = GlobalDistortionCurve::build(global_res.evals, global_res.held_energy, err,
                                                         config.code_bits, max_bits);
  if (global_curve.dist.empty() || !(global_curve.dist.front() > 0.0)) return 1;

  // Bound peak concurrent ssyevd workspace RAM (~12 * d^2 bytes per worker) for high dimensions (d >= 1536).
  const size_t bytes_per_worker = std::max<size_t>(1, product(size_t(12), product(d, d)));
  const size_t ram_cap_workers = std::max<size_t>(1, gate_peak_workspace_bytes / bytes_per_worker);

  uint32_t best_m = 1;
  double best_net = auto_min_net_bytes_per_row;
  bool has_prev = false;
  double prev_saved = 0.0, prev_net = 0.0;
  size_t prev_avg_coded = global_curve.coded_at_budget;

  for (uint32_t M : {2u, 4u, 8u}) {
    if (rows < size_t(M) * min_rows_per_auto_manifold || k_shared < M) break;
    if (has_prev) {
      // Locally isotropic data (like GloVe) shows near-zero subspace gain at M = 2; skip larger M.
      if (prev_saved <= isotropic_stop_saved_bytes) break;
      // High-d / small-N regime (like DBpedia): when M = 2 already loses RAM and M's model cost alone far exceeds
      // any plausible submodular gain, avoid running M extra eigendecompositions.
      const std::vector<size_t> est_coded(M, prev_avg_coded);
      const double est_dram = extra_serving_ram_bytes_per_row(config, n_est, M, global_curve.coded_at_budget, est_coded);
      if (prev_net < 0.0 && est_dram > 4.0 * std::max(0.0, prev_saved) + 1.0) break;
    }

    const auto grouping = tieredq_detail::train_coarse(centroids.data(), k_shared, d, M,
                                                       seed ^ (gate_sample_salt + M), 15);
    std::vector<uint32_t> manifold_of(k_shared);
    grouping.assign(centroids.data(), k_shared, manifold_of.data());

    std::vector<std::vector<uint32_t>> fit_ids(M), held_ids(M);
    for (uint32_t id : all_fit) fit_ids[manifold_of[centroid_of[id]]].push_back(id);
    for (uint32_t id : all_held) held_ids[manifold_of[centroid_of[id]]].push_back(id);

    double local_dist = 0.0;
    size_t scored_held = 0;
    std::vector<size_t> coded_locals(M, global_curve.coded_at_budget);
    bool failed = false;

    const size_t workers = std::max<size_t>(1, std::min<size_t>({size_t(M), size_t(omp_get_max_threads()), ram_cap_workers}));
    {
      const tieredq_detail::BlasThreads single_blas(1);
#pragma omp parallel for schedule(dynamic) num_threads(workers) if(workers > 1 && !omp_in_parallel())
      for (int mi = 0; mi < int(M); ++mi) {
        const tieredq_detail::BlasThreadCap cap(1);
        const auto& fit = fit_ids[size_t(mi)];
        const auto& held = held_ids[size_t(mi)];
        if (fit.size() < 2 || held.empty()) continue;
        const auto res = gate.fit_and_score(gate.moments(fit), held);
        if (!res.ok) {
#pragma omp critical(tieredq_manifold_gate)
          failed = true;
          continue;
        }
        const auto [dist_m, coded_m] = local_held_out_distortion(res.evals, res.held_energy, err,
                                                                 config.code_bits, max_bits);
#pragma omp critical(tieredq_manifold_gate)
        {
          local_dist += dist_m;
          scored_held += held.size();
          coded_locals[size_t(mi)] = coded_m;
        }
      }
    }
    if (failed || !scored_held) continue;
    if (scored_held < all_held.size()) local_dist *= double(all_held.size()) / double(scored_held);

    const double eq_bits = global_curve.equivalent_bits(local_dist);
    const double saved = (eq_bits - double(config.code_bits)) / 8.0;
    const double dram = extra_serving_ram_bytes_per_row(config, n_est, M, global_curve.coded_at_budget, coded_locals);
    const double net = saved - dram;
    if (net > best_net) {
      best_net = net;
      best_m = M;
    }

    size_t coded_sum = 0;
    for (size_t c : coded_locals) coded_sum += c;
    prev_avg_coded = coded_sum / M;
    prev_saved = saved;
    prev_net = net;
    has_prev = true;
  }
  return best_m;
}

// Tracks top-k global hits across probed manifolds without allocating full global ID arrays during the scan.
class ManifoldTopK {
 public:
  struct Entry {
    float score;
    uint32_t list;
    uint32_t pos;
  };
  explicit ManifoldTopK(size_t k) : k_(k) { heap_.reserve(k); }
  float threshold() const { return heap_.size() < k_ ? -std::numeric_limits<float>::infinity() : heap_.front().score; }
  bool full() const { return heap_.size() >= k_; }
  void push(float score, uint32_t list, uint32_t pos) {
    if (!k_) return;
    if (heap_.size() < k_) {
      heap_.push_back({score, list, pos});
      if (heap_.size() == k_) std::make_heap(heap_.begin(), heap_.end(), worse_);
      return;
    }
    if (score <= heap_.front().score) return;
    std::pop_heap(heap_.begin(), heap_.end(), worse_);
    heap_.back() = {score, list, pos};
    std::push_heap(heap_.begin(), heap_.end(), worse_);
  }
  const std::vector<Entry>& entries() const { return heap_; }
 private:
  static bool worse_(const Entry& a, const Entry& b) { return a.score > b.score; }
  size_t k_ = 0;
  std::vector<Entry> heap_;
};

// Prepares one query for a probed manifold's native/scalar fast-scan backend and scans any list range with fixed_cid.
struct PreparedManifoldQuery {
  uint32_t manifold = 0;
  double scale = 1.0;
  double offset = 0.0;
  bool is_l2 = false;
  bool fine = false;
  bool lookup_range = false;
  tieredq_detail::FastScanBackend backend = tieredq_detail::FastScanBackend::scalar;
  tieredq_detail::LookupRangeBounds lookup_bounds{};
  TieredQQuery fine_weights{};
#ifdef TQ_X86
  tieredq_detail::FastScanQueryX86 x86{};
  bool code_range = false;
  size_t code_prefix_rank = 0;
  std::vector<tieredq_detail::CodeTableSegment> code_segments;
  tieredq_detail::FastRangeBounds code_bounds{};
  std::vector<float> code_centers, code_corrections;
#endif
#ifdef TQ_NEON
  tieredq_detail::FastScanQuery neon{};
#endif
  tieredq_detail::FastScanScalarQuery scalar{};
};

PreparedManifoldQuery prepare_manifold_query(uint32_t manifold_idx, const TieredQ& model, const TieredQ& scan_model,
                                             const tieredq_detail::FastScanCache& cache, double scale, double offset,
                                             bool fine, const TieredQQuery* fine_weights, const float* q_model,
                                             TieredQPruning pruning) {
  using namespace tieredq_detail;
  PreparedManifoldQuery state;
  state.manifold = manifold_idx;
  state.scale = scale;
  state.offset = offset;
  state.is_l2 = (model.config().metric == TieredQMetric::l2);
  state.fine = fine;
  state.backend = fast_scan_backend(cache);

  const TieredQQuery* weights_ptr = nullptr;
  if (fine && fine_weights) {
    state.fine_weights = *fine_weights;
    weights_ptr = &state.fine_weights;
  }
  auto prepare_lookup_from_weights = [&](const TieredQQuery& q) {
    return fast_lookup_query(*cache.lookup, fast_query_output(cache, q));
  };

#ifdef TQ_X86
  if (state.backend == FastScanBackend::avx512 || state.backend == FastScanBackend::avx2) {
    if (weights_ptr) {
      if (cache.lookup) state.x86.lookup = prepare_lookup_from_weights(*weights_ptr);
      else state.x86 = fast_scan_query_x86(cache, *weights_ptr);
    } else {
      state.x86 = fast_scan_query_x86(cache, scan_model, q_model);
    }
    state.lookup_range = lookup_range_scan_supported(cache, scan_model.tiers(), pruning.prefix_tiers, pruning.confidence);
    if (state.lookup_range) {
      state.lookup_bounds = prepare_lookup_range_bounds(cache, scan_model.tiers(), state.x86.lookup,
                                                        pruning.prefix_tiers, pruning.confidence);
    }
    const size_t code_prefix_tiers = pruning.prefix_tiers == TieredQPruning::automatic_prefix
        ? fast_range_prefix_tiers : pruning.prefix_tiers;
    if (state.backend == FastScanBackend::avx512 &&
        fast_range_checkpoint_supported(cache, scan_model.tiers(), code_prefix_tiers)) {
      state.code_range = true;
      state.code_prefix_rank = scan_model.tiers()[code_prefix_tiers].start;
      state.code_segments = code_table_segments(cache);
      state.code_bounds = prepare_fast_range_bounds(cache, scan_model.tiers(), state.x86.codes,
                                                    code_prefix_tiers, pruning.confidence);
      const CentroidTiles tiles(cache, 1, [&](size_t) -> const TieredQQuery& { return state.x86.codes; });
      const size_t k = state.x86.codes.centroid_scores.size();
      state.code_centers.assign(tiles.scores(0), tiles.scores(0) + k * fast_code_query_tile_avx512);
      state.code_corrections.assign(tiles.corrections(0), tiles.corrections(0) + k * fast_code_query_tile_avx512);
    }
    return state;
  }
#endif
#ifdef TQ_NEON
  if (state.backend == FastScanBackend::neon) {
    if (weights_ptr) {
      if (cache.lookup) state.neon.lookup = prepare_lookup_from_weights(*weights_ptr);
      else state.neon = fast_scan_query(cache, *weights_ptr);
    } else if (cache.lookup) {
      state.neon.lookup = scan_model.has_query_decoder()
          ? fast_lookup_query(*cache.lookup, scan_model.learned_query_output(q_model))
          : prepare_fast_lookup_query(*cache.lookup, q_model, FastQueryBasis::from(scan_model));
    } else {
      state.neon = fast_scan_query(cache, scan_model.model_query_weights(q_model));
    }
    state.lookup_range = lookup_range_scan_supported(cache, scan_model.tiers(), pruning.prefix_tiers, pruning.confidence);
    if (state.lookup_range) {
      state.lookup_bounds = prepare_lookup_range_bounds(cache, scan_model.tiers(), state.neon.lookup,
                                                        pruning.prefix_tiers, pruning.confidence);
    }
    return state;
  }
#endif
  if (weights_ptr) {
    if (cache.lookup) state.scalar.lookup = prepare_lookup_from_weights(*weights_ptr);
    else state.scalar = fast_scan_query_scalar(cache, *weights_ptr);
  } else {
    state.scalar = fast_scan_query_scalar(cache, scan_model, q_model);
  }
  return state;
}

void scan_manifold_chunk(const tieredq_detail::FastScanCache& cache, const PreparedManifoldQuery& state,
                         size_t first, size_t documents, float* out, float local_threshold, int fixed_cid) {
  using namespace tieredq_detail;
#ifdef TQ_X86
  if (state.backend == FastScanBackend::avx512 || state.backend == FastScanBackend::avx2) {
    if (state.code_range) {
      const FastRangeCheckpoint checkpoint{state.code_prefix_rank, state.code_bounds, local_threshold};
      scan_range_code_blocks_avx512(cache, state.code_segments, state.x86.codes.weights.data(),
                                    state.code_centers.data(), state.code_corrections.data(),
                                    first, documents, out, checkpoint, fixed_cid);
      return;
    }
    if (state.lookup_range) {
      scan_range_lookup(cache, state.x86.lookup, first, documents, out, {state.lookup_bounds, local_threshold}, fixed_cid);
      return;
    }
    if (state.backend == FastScanBackend::avx512)
      scan_fast_avx512_tile_cid(cache, &state.x86, 1, first, documents, out, documents, fixed_cid);
    else
      scan_fast_avx2_tile_cid(cache, &state.x86, 1, first, documents, out, documents, fixed_cid);
    return;
  }
#endif
#ifdef TQ_NEON
  if (state.backend == FastScanBackend::neon) {
    if (state.lookup_range) {
      scan_range_lookup(cache, state.neon.lookup, first, documents, out, {state.lookup_bounds, local_threshold}, fixed_cid);
      return;
    }
    scan_fast_neon_tile_cid(cache, &state.neon, 1, first, documents, out, documents, fixed_cid);
    return;
  }
#endif
  scan_fast_scalar_tile(cache, &state.scalar, 1, first, documents, out, documents, fixed_cid);
}
}  // namespace

// ---- Multi-manifold TieredQ codec ----

TieredQ TieredQ::train_multi_manifold(TieredQConfig config, const float* sample, size_t rows, uint64_t seed) {
  config.validate();
  if (!sample && rows) bad("null vector data");
  if (rows > INT32_MAX) bad("training sample exceeds INT32_MAX rows");
  for (size_t i = 0; i < product(rows, config.dimensions); ++i)
    if (!std::isfinite(sample[i])) bad("nonfinite vector data");

  uint32_t target_m = config.manifolds;
  if (target_m == 0) target_m = select_auto_manifolds(sample, rows, config, seed);
  if (target_m <= 1) {
    TieredQConfig single = config;
    single.manifolds = 1;
    return TieredQ::train(single, sample, rows, seed);
  }
  if (rows < std::max<size_t>(2, size_t(target_m) * min_rows_per_manifold)) {
    bad("multi-manifold training needs at least 4 rows per manifold");
  }

  const size_t d = config.dimensions;
  const bool is_cos = (config.metric == TieredQMetric::cosine);
  std::vector<float> coarse_src_buf;
  const float* coarse_src = sample;
  if (is_cos) {
    normalize_rows_copy(sample, rows, d, coarse_src_buf);
    coarse_src = coarse_src_buf.data();
  }

  const size_t c_sample_n = std::min<size_t>(rows, max_coarse_sample);
  std::vector<float> c_sample_buf;
  const float* c_sample = coarse_src;
  if (c_sample_n < rows) {
    tieredq_detail::TrainingRng rng(seed ^ coarse_sample_salt);
    const auto picked = rng.choice(rows, c_sample_n);
    c_sample_buf.resize(product(c_sample_n, d));
    for (size_t i = 0; i < c_sample_n; ++i)
      std::copy_n(coarse_src + size_t(picked[i]) * d, d, c_sample_buf.data() + i * d);
    c_sample = c_sample_buf.data();
  }
  auto quant = tieredq_detail::train_coarse(c_sample, c_sample_n, d, target_m, seed ^ coarse_sample_salt, 20);
  std::vector<uint32_t> assign(rows);
  quant.assign(coarse_src, rows, assign.data());

  // Filter out degenerate (< min_rows_per_manifold) manifolds and reassign their rows to active ones.
  std::vector<uint32_t> counts(target_m, 0);
  for (uint32_t c : assign) ++counts[c];
  std::vector<uint32_t> active_old;
  for (uint32_t m = 0; m < target_m; ++m)
    if (counts[m] >= min_rows_per_manifold) active_old.push_back(m);
  if (active_old.size() <= 1) {
    TieredQConfig single = config;
    single.manifolds = 1;
    return TieredQ::train(single, sample, rows, seed);
  }
  const auto raw_centroids = quant.centroids();
  const size_t active = active_old.size();
  std::vector<float> active_centroids(product(active, d));
  for (size_t m = 0; m < active; ++m)
    std::copy_n(raw_centroids.data() + size_t(active_old[m]) * d, d, active_centroids.data() + m * d);
  if (active < target_m) {
    quant = CoarseQuantizer::from(active_centroids, active, d);
    quant.assign(coarse_src, rows, assign.data());
  }

  std::vector<std::vector<uint32_t>> members(active);
  for (size_t i = 0; i < rows; ++i) members[assign[i]].push_back(uint32_t(i));

  const uint32_t k_local = std::min<uint32_t>(uint32_t(256u / active), std::max<uint32_t>(1u, config.num_centroids));
  std::vector<std::optional<TieredQ>> built_sub(active);
  std::exception_ptr failure;
  std::mutex failure_mutex;

  const size_t workers = std::max<size_t>(1, std::min<size_t>(active, size_t(omp_get_max_threads())));
  const tieredq_detail::BlasThreads single_blas(1);
#pragma omp parallel num_threads(workers) if(workers > 1 && !omp_in_parallel())
  {
    const tieredq_detail::BlasThreadCap cap(1);
#pragma omp for schedule(dynamic)
    for (ptrdiff_t mi = 0; mi < ptrdiff_t(active); ++mi) {
      const size_t m = size_t(mi);
      try {
        const auto& ids = members[m];
        std::vector<float> sub(product(ids.size(), d));
        for (size_t i = 0; i < ids.size(); ++i) std::copy_n(sample + size_t(ids[i]) * d, d, sub.data() + i * d);
        TieredQConfig lcfg = config;
        lcfg.manifolds = 1;
        lcfg.expected_rows = 0;
        lcfg.num_centroids = uint32_t(std::clamp<size_t>(ids.size() / 2, 1, k_local));
        TieredQ subcodec = TieredQ::train(lcfg, sub.data(), ids.size(), seed ^ uint64_t(m));
        tieredq_detail::TieredQAccess::release_encoder(subcodec);
        tieredq_detail::TieredQAccess::compact(subcodec);
        built_sub[m] = std::move(subcodec);
      } catch (...) {
        std::lock_guard lock(failure_mutex);
        if (!failure) failure = std::current_exception();
      }
    }
  }
  if (failure) std::rethrow_exception(failure);

  std::vector<TieredQ> subcodecs;
  subcodecs.reserve(active);
  for (size_t m = 0; m < active; ++m) subcodecs.push_back(std::move(*built_sub[m]));

  TieredQ model;
  model.config_ = config;
  model.config_.manifolds = uint32_t(active);
  model.config_.num_centroids = uint32_t(active * k_local);
  model.local_centroids_stride_ = k_local;
  size_t max_cb = 0;
  uint32_t max_bits = 0;
  for (const auto& sub : subcodecs) {
    max_cb = std::max(max_cb, sub.code_bytes());
    max_bits = std::max(max_bits, sub.config().code_bits);
  }
  model.manifold_code_bytes_ = max_cb;
  model.config_.code_bits = max_bits;
  model.manifold_centroids_ = std::move(active_centroids);
  compute_half_norms(model.manifold_centroids_, active, d, model.manifold_half_norms_);
  model.manifolds_ = std::move(subcodecs);
  return model;
}

uint32_t TieredQ::nearest_manifold(const float* row) const {
  if (manifolds_.empty()) return 0;
  const size_t d = config_.dimensions;
  const size_t active = manifolds_.size();
  std::vector<float> norm_buf;
  const float* x = row;
  if (config_.metric == TieredQMetric::cosine) {
    norm_buf.resize(d);
    tieredq_detail::normalize_row(row, d, norm_buf.data());
    x = norm_buf.data();
  }
  uint32_t best_m = 0;
  float best_score = -std::numeric_limits<float>::infinity();
  for (size_t m = 0; m < active; ++m) {
    const float dot = tieredq_detail::fast_query_dot(x, manifold_centroids_.data() + m * d, d);
    const float score = dot - manifold_half_norms_[m];
    if (score > best_score) { best_score = score; best_m = uint32_t(m); }
  }
  return best_m;
}

void TieredQ::assign_manifolds(const float* rows, size_t count, uint32_t* out) const {
  if (!count) return;
  if (manifolds_.empty()) { std::fill_n(out, count, 0u); return; }
  const size_t d = config_.dimensions;
  const size_t active = manifolds_.size();
  const bool is_cos = (config_.metric == TieredQMetric::cosine);
#pragma omp parallel for schedule(static) if(count >= 1024 && !omp_in_parallel())
  for (size_t i = 0; i < count; ++i) {
    const float* row = rows + i * d;
    std::vector<float> norm_buf;
    const float* x = row;
    if (is_cos) {
      norm_buf.resize(d);
      tieredq_detail::normalize_row(row, d, norm_buf.data());
      x = norm_buf.data();
    }
    uint32_t best_m = 0;
    float best_score = -std::numeric_limits<float>::infinity();
    for (size_t m = 0; m < active; ++m) {
      const float dot = tieredq_detail::fast_query_dot(x, manifold_centroids_.data() + m * d, d);
      const float score = dot - manifold_half_norms_[m];
      if (score > best_score) { best_score = score; best_m = uint32_t(m); }
    }
    out[i] = best_m;
  }
}

void TieredQ::encode_multi_manifold(const float* rows, size_t count, uint8_t* out, float* corrections) const {
  if (!count) return;
  const size_t d = config_.dimensions, active = manifolds_.size();
  const size_t cb = code_bytes(), stride = bytes_per_vector();
  std::vector<uint32_t> assign(count);
  assign_manifolds(rows, count, assign.data());
  std::vector<std::vector<uint32_t>> groups(active);
  for (size_t i = 0; i < count; ++i) groups[assign[i]].push_back(uint32_t(i));

  for (size_t m = 0; m < active; ++m) {
    const auto& ids = groups[m];
    if (ids.empty()) continue;
    const TieredQ& sub = manifolds_[m];
    const size_t sub_cb = sub.code_bytes(), sub_stride = sub.bytes_per_vector();
    std::vector<float> buf(product(ids.size(), d));
    for (size_t i = 0; i < ids.size(); ++i) std::copy_n(rows + size_t(ids[i]) * d, d, buf.data() + i * d);
    std::vector<uint8_t> enc(product(ids.size(), sub_stride));
    std::vector<float> sub_corr(corrections ? ids.size() : 0);
    sub.encode(buf.data(), ids.size(), enc.data(), corrections ? sub_corr.data() : nullptr);
    const uint32_t base_cid = uint32_t(m * local_centroids_stride_);
    for (size_t i = 0; i < ids.size(); ++i) {
      const uint8_t* src = enc.data() + i * sub_stride;
      uint8_t* dst = out + size_t(ids[i]) * stride;
      std::memcpy(dst, src, sub_cb);
      if (sub_cb < cb) std::memset(dst + sub_cb, 0, cb - sub_cb);
      dst[cb] = uint8_t(base_cid + src[sub_cb]);
      std::memcpy(dst + cb + 1, src + sub_cb + 1, 4);
      if (corrections) corrections[ids[i]] = sub_corr[i];
    }
  }
}

// Groups a bounded window of rows by manifold; each sub-codec decodes its rows from and to their places.
void TieredQ::decode_multi_manifold(const uint8_t* payload, size_t count, float* rows, TieredQReconstruction mode,
                                    float* offsets) const {
  constexpr size_t window_rows = size_t(1) << 16;
  const size_t d = config_.dimensions, active = manifolds_.size();
  const size_t cb = code_bytes(), stride = bytes_per_vector();
  std::vector<std::vector<uint32_t>> groups(active);
  for (size_t first = 0; first < count; first += window_rows) {
    const uint8_t* window = payload + first * stride;
    for (auto& ids : groups) ids.clear();
    for (size_t i = 0; i < std::min(window_rows, count - first); ++i) {
      const uint32_t m = manifold_of_centroid(window[i * stride + cb]);
      if (m >= active) bad("invalid multi-manifold centroid id");
      groups[m].push_back(uint32_t(i));
    }
    for (size_t m = 0; m < active; ++m)
      manifolds_[m].decode_rows({window, stride, cb, uint32_t(m * local_centroids_stride_), groups[m].data(), groups[m].size(),
                                 rows + first * d, offsets ? offsets + first : nullptr}, mode);
  }
}

TieredQQuery TieredQ::query_multi_manifold(const float* vector) const {
  TieredQQuery q;
  auto mq = std::make_shared<std::vector<TieredQQuery>>();
  mq->reserve(manifolds_.size());
  q.manifold_score_maps.reserve(manifolds_.size());
  for (const auto& sub : manifolds_) {
    mq->push_back(sub.query(vector));
    q.manifold_score_maps.push_back(sub.score_map(vector));
  }
  q.manifold_queries = std::move(mq);
  return q;
}

void TieredQ::score_multi_manifold(const uint8_t* payload, size_t count, const TieredQQuery& query,
                                   float* scores, TieredQKernel kernel) const {
  if (!query.manifold_queries || query.manifold_queries->size() != manifolds_.size() ||
      query.manifold_score_maps.size() != manifolds_.size())
    bad("multi-manifold query mismatch");
  if (!count) return;
  if (!payload || !scores) bad("null scoring buffer");
  const size_t active = manifolds_.size(), cb = code_bytes(), stride = bytes_per_vector();
  std::vector<std::vector<uint32_t>> groups(active);
  for (size_t i = 0; i < count; ++i) {
    const uint8_t gcid = payload[i * stride + cb];
    const uint32_t m = manifold_of_centroid(gcid);
    if (m >= active || local_centroid(gcid) >= manifolds_[m].config().num_centroids) bad("invalid multi-manifold centroid id");
    groups[m].push_back(uint32_t(i));
  }
  const bool is_l2 = (config_.metric == TieredQMetric::l2);
  for (size_t m = 0; m < active; ++m) {
    const auto& ids = groups[m];
    if (ids.empty()) continue;
    const TieredQ& sub = manifolds_[m];
    const size_t sub_cb = sub.code_bytes(), sub_stride = sub.bytes_per_vector();
    std::vector<uint8_t> sub_rows(product(ids.size(), sub_stride));
    for (size_t i = 0; i < ids.size(); ++i) {
      const uint8_t* src = payload + size_t(ids[i]) * stride;
      uint8_t* dst = sub_rows.data() + i * sub_stride;
      std::memcpy(dst, src, sub_cb);
      dst[sub_cb] = local_centroid(src[cb]);
      std::memcpy(dst + sub_cb + 1, src + cb + 1, 4);
    }
    std::vector<float> sc(ids.size());
    sub.score(sub_rows.data(), ids.size(), (*query.manifold_queries)[m], sc.data(), kernel);
    const auto [scale, offset] = query.manifold_score_maps[m];
    for (size_t i = 0; i < ids.size(); ++i)
      scores[ids[i]] = is_l2 ? float(scale * double(sc[i]) + offset) : sc[i];
  }
}

std::vector<uint8_t> TieredQ::serialize_multi_manifold() const {
  tieredq_detail::Writer w;
  w.u32(config_.dimensions);
  w.u32(config_.code_bits);
  w.u32(config_.num_centroids);
  w.u32(config_.rotate_tiers);
  w.u32(multi_manifold_model_format);
  w.u32(uint32_t(config_.metric));
  w.u32(uint32_t(manifolds_.size()));
  w.u32(local_centroids_stride_);
  w.u32(uint32_t(manifold_code_bytes_));
  w.floats(manifold_centroids_);
  for (const auto& sub : manifolds_) {
    const auto bytes = sub.serialize();
    w.u64(bytes.size());
    w.data.insert(w.data.end(), bytes.begin(), bytes.end());
  }
  return std::move(w.data);
}

TieredQ TieredQ::deserialize_multi_manifold(tieredq_detail::Reader& r, TieredQConfig cfg) {
  const uint32_t metric = r.u32();
  if (metric > uint32_t(TieredQMetric::l2)) bad("invalid multi-manifold metric");
  cfg.metric = TieredQMetric(metric);
  const uint32_t m_count = r.u32();
  const uint32_t k_local = r.u32();
  const uint32_t cb = r.u32();
  if (m_count < 2 || m_count > 16 || !k_local || uint64_t(m_count) * k_local > 256)
    bad("invalid multi-manifold header");
  cfg.manifolds = m_count;
  cfg.validate();

  auto centroids = r.floats();
  if (centroids.size() != product(m_count, cfg.dimensions)) bad("invalid multi-manifold centroids");
  std::vector<TieredQ> subcodecs;
  subcodecs.reserve(m_count);
  size_t max_cb = 0;
  for (uint32_t m = 0; m < m_count; ++m) {
    const uint64_t len = r.u64();
    if (!len || len > r.remaining()) bad("truncated multi-manifold subcodec");
    std::vector<uint8_t> bytes(static_cast<size_t>(len));
    r.bytes(bytes.data(), bytes.size());
    auto sub = TieredQ::deserialize(bytes);
    if (sub.manifolds() != 1 || sub.config().dimensions != cfg.dimensions || sub.config().metric != cfg.metric ||
        sub.config().num_centroids > k_local)
      bad("multi-manifold subcodec mismatch");
    max_cb = std::max(max_cb, sub.code_bytes());
    subcodecs.push_back(std::move(sub));
  }
  if (r.remaining() || cb != max_cb) bad("multi-manifold trailing bytes or code width mismatch");

  TieredQ model;
  model.config_ = cfg;
  model.local_centroids_stride_ = k_local;
  model.manifold_code_bytes_ = cb;
  model.manifold_centroids_ = std::move(centroids);
  compute_half_norms(model.manifold_centroids_, m_count, cfg.dimensions, model.manifold_half_norms_);
  model.manifolds_ = std::move(subcodecs);
  return model;
}

// ---- Multi-manifold TieredQIVFIndex (flat global IVF lists mapped to manifolds + lists=0 implicit centroid) ----

void TieredQIVFIndex::build_multi_manifold(const RowLoader& rows, size_t count) {
  const TieredQ& model = codec();
  const size_t d = model.config().dimensions;
  const size_t active = model.manifolds();
  build_stats_ = {};

  if (!count) {
    list_begin_.assign(lists(), 0);
    list_rows_.assign(lists(), 0);
    ids_ = tieredq_detail::EliasFanoLists::encode({}, lists());
    manifold_docs_.clear();
    list_manifold_.clear();
    list_local_cid_.clear();
    size_ = 0;
    router_.reset();
    return;
  }

  constexpr size_t chunk_rows = 16384;
  std::vector<uint32_t> row_list(count);
  size_t num_lists = 0;

  if (coarse_lists_ > 0) {
    // Flat global coarse lists: preserves exact global Voronoi boundaries across all manifolds!
    row_list = coarse_lists(rows, count);
    num_lists = coarse_lists_;
    list_manifold_.resize(num_lists);
    list_local_cid_.clear();
    const auto list_centroids = coarse_->centroids();
    for (size_t l = 0; l < num_lists; ++l)
      list_manifold_[l] = uint8_t(model.nearest_manifold(list_centroids.data() + l * d));
  } else {
    // lists == 0: total lists = sum_m subcodec[m].num_centroids (<= 256), with implicit centroid (-3 B/v)!
    list_manifold_.clear();
    list_local_cid_.clear();
    std::vector<uint32_t> m_list_offset(active);
    for (size_t m = 0; m < active; ++m) {
      m_list_offset[m] = uint32_t(list_manifold_.size());
      const uint32_t km = model.manifold(m).config().num_centroids;
      for (uint32_t c = 0; c < km; ++c) {
        list_manifold_.push_back(uint8_t(m));
        list_local_cid_.push_back(uint8_t(c));
      }
    }
    num_lists = list_manifold_.size();
  }

  const auto enc_start = std::chrono::steady_clock::now();
  list_begin_.assign(num_lists, 0);
  list_rows_.assign(num_lists, 0);
  std::vector<std::vector<uint32_t>> list_ids(num_lists);

  if (coarse_lists_ > 0) {
    for (size_t i = 0; i < count; ++i) list_ids[row_list[i]].push_back(uint32_t(i));
    for (size_t l = 0; l < num_lists; ++l) list_rows_[l] = uint32_t(list_ids[l].size());
  }

  // Group global lists by manifold (for lists > 0) or partition rows by manifold first (for lists == 0).
  std::vector<std::vector<uint32_t>> m_lists(active);
  for (size_t l = 0; l < num_lists; ++l) m_lists[list_manifold_[l]].push_back(uint32_t(l));

  std::vector<std::vector<uint32_t>> m_row_ids;
  if (coarse_lists_ == 0) {
    m_row_ids.resize(active);
    std::vector<uint32_t> chunk_ids(std::min(chunk_rows, count));
    std::vector<float> chunk_buf(product(chunk_ids.size(), d));
    std::vector<uint32_t> chunk_m(chunk_ids.size());
    for (size_t first = 0; first < count; first += chunk_rows) {
      const size_t n = std::min(chunk_rows, count - first);
      std::iota(chunk_ids.begin(), chunk_ids.begin() + n, uint32_t(first));
      rows(chunk_ids.data(), n, chunk_buf.data());
      model.assign_manifolds(chunk_buf.data(), n, chunk_m.data());
      for (size_t i = 0; i < n; ++i) m_row_ids[chunk_m[i]].push_back(uint32_t(first + i));
    }
  }

  // Build each manifold's contiguous fast-scan TieredQIndex in parallel (BlasThreads(1) outside OpenMP).
  std::vector<std::unique_ptr<TieredQIndex>> built_docs(active);
  std::mutex loader_mutex, failure_mutex;
  std::exception_ptr failure;
  const size_t workers = std::max<size_t>(1, std::min<size_t>(active, size_t(omp_get_max_threads())));
  const tieredq_detail::BlasThreads single_blas(1);

#pragma omp parallel num_threads(workers) if(workers > 1 && !omp_in_parallel())
  {
    const tieredq_detail::BlasThreadCap cap(1);
#pragma omp for schedule(dynamic)
    for (ptrdiff_t mi = 0; mi < ptrdiff_t(active); ++mi) {
      const size_t m = size_t(mi);
      try {
        TieredQ sub = model.manifold(m);
        auto docs = std::make_unique<TieredQIndex>(sub, TieredQIndexMode::fast);
        const size_t stride = sub.bytes_per_vector();

        if (coarse_lists_ > 0) {
          size_t m_total = 0;
          for (uint32_t l : m_lists[m]) m_total += list_ids[l].size();
          if (m_total) {
            size_t cursor = 0;
            bool reserved = false;
            std::vector<float> buf;
            std::vector<uint8_t> enc_chunk;
            for (uint32_t l : m_lists[m]) {
              list_begin_[l] = uint32_t(cursor);
              const auto& ids = list_ids[l];
              if (ids.empty()) continue;
              for (size_t off = 0; off < ids.size(); off += chunk_rows) {
                const size_t n = std::min(chunk_rows, ids.size() - off);
                buf.resize(product(n, d));
                {
                  std::lock_guard lock(loader_mutex);
                  rows(ids.data() + off, n, buf.data());
                }
                enc_chunk.resize(product(n, stride));
                sub.encode(buf.data(), n, enc_chunk.data());
                docs->add_encoded(enc_chunk.data(), n);
                if (!reserved) {
                  if (m_total > n) docs->reserve_rows(m_total);
                  reserved = true;
                }
                cursor += n;
              }
            }
          }
        } else {
          // lists == 0: encode manifold's rows, group by local_cid, stream ordered chunks with implicit centroid!
          const auto& gids = m_row_ids[m];
          const size_t n_m = gids.size();
          const uint32_t km = sub.config().num_centroids;
          const size_t cb = sub.code_bytes();
          if (n_m) {
            std::vector<uint8_t> raw_enc(product(n_m, stride));
            std::vector<float> buf;
            for (size_t off = 0; off < n_m; off += chunk_rows) {
              const size_t n = std::min(chunk_rows, n_m - off);
              buf.resize(product(n, d));
              {
                std::lock_guard lock(loader_mutex);
                rows(gids.data() + off, n, buf.data());
              }
              sub.encode(buf.data(), n, raw_enc.data() + off * stride);
            }
            std::vector<float>().swap(buf);
            std::vector<std::vector<uint32_t>> local_pos(km);
            for (size_t i = 0; i < n_m; ++i) local_pos[raw_enc[i * stride + cb]].push_back(uint32_t(i));

            std::vector<uint8_t> chunk_ord;
            chunk_ord.reserve(product(std::min(n_m, chunk_rows), stride));
            size_t cursor = 0;
            bool reserved = false;
            auto flush_chunk = [&]() {
              if (chunk_ord.empty()) return;
              const size_t n_flush = chunk_ord.size() / stride;
              docs->add_encoded(chunk_ord.data(), n_flush);
              if (!reserved) {
                if (n_m > n_flush) docs->reserve_rows(n_m);
                reserved = true;
              }
              chunk_ord.clear();
            };
            for (uint32_t c = 0; c < km; ++c) {
              const uint32_t l = m_lists[m][c];
              list_begin_[l] = uint32_t(cursor);
              list_rows_[l] = uint32_t(local_pos[c].size());
              list_ids[l].reserve(local_pos[c].size());
              for (uint32_t pos : local_pos[c]) {
                const uint8_t* src = raw_enc.data() + size_t(pos) * stride;
                chunk_ord.insert(chunk_ord.end(), src, src + stride);
                list_ids[l].push_back(gids[pos]);
                ++cursor;
                if (chunk_ord.size() >= product(chunk_rows, stride)) flush_chunk();
              }
            }
            flush_chunk();
            if (docs->fast_) docs->fast_->centroid = {};
          }
        }
        tieredq_detail::TieredQAccess::release_encoder(docs->codec_);
        tieredq_detail::TieredQAccess::compact(docs->codec_);
        built_docs[m] = std::move(docs);
      } catch (...) {
        std::lock_guard lock(failure_mutex);
        if (!failure) failure = std::current_exception();
      }
    }
  }
  if (failure) std::rethrow_exception(failure);

  manifold_docs_.clear();
  manifold_docs_.reserve(active);
  for (size_t m = 0; m < active; ++m) manifold_docs_.push_back(std::move(*built_docs[m]));
  std::vector<uint32_t> final_list_of(count, 0);
  for (size_t l = 0; l < num_lists; ++l)
    for (uint32_t gid : list_ids[l]) final_list_of[gid] = uint32_t(l);
  ids_ = tieredq_detail::EliasFanoLists::encode(final_list_of, num_lists);
  size_ = count;
  build_stats_.encode_s = seconds_since(enc_start);

  const auto r_start = std::chrono::steady_clock::now();
  refresh_router();
  build_stats_.router_s = seconds_since(r_start);
}

std::vector<uint32_t> TieredQIVFIndex::probe_lists_multi_manifold(const float* query, size_t nprobe,
                                                                  TieredQRouting routing) const {
  if (!query) bad("null query");
  if (routing.mode == TieredQRouting::Mode::router && !router_) bad("router search needs build_router() on a built index");
  const size_t probes = std::clamp<size_t>(nprobe, 1, lists());
  const TieredQ& model = codec();
  const size_t d = model.config().dimensions;
  const bool is_cos = (model.config().metric == TieredQMetric::cosine);
  const bool is_l2 = (model.config().metric == TieredQMetric::l2);

  std::vector<float> q_norm;
  const float* q_metric = query;
  if (is_cos) {
    q_norm.resize(d);
    tieredq_detail::normalize_row(query, d, q_norm.data());
    q_metric = q_norm.data();
  }

  if (coarse_) {
    const float* coarse_query = input_space_coarse_ ? query : q_metric;
    if (router_ && routing.mode != TieredQRouting::Mode::exact)
      return router_->probe_order(*coarse_, coarse_query, probes, routing.super_probes);
    std::vector<float> closeness(lists());
    coarse_->closeness(coarse_query, 1, closeness.data());
    std::vector<uint32_t> order;
    for (uint32_t l = 0; l < lists(); ++l) if (list_rows_[l]) order.push_back(l);
    const size_t take = std::min(probes, order.size());
    std::partial_sort(order.begin(), order.begin() + take, order.end(), [&](uint32_t a, uint32_t b) {
      return closeness[a] != closeness[b] ? closeness[a] > closeness[b] : a < b;
    });
    order.resize(take);
    return order;
  }

  // lists == 0: rank all active manifolds' local centroids directly on exact global metric scale!
  std::vector<std::pair<float, uint32_t>> scored;
  scored.reserve(lists());
  std::vector<float> lifted;
  for (size_t m = 0; m < model.manifolds(); ++m) {
    const TieredQ& sub = model.manifold(m);
    const size_t md = sub.model_dimensions();
    const float* q_c = q_metric;
    double scale = 1.0, offset = 0.0;
    if (is_l2) {
      lifted.resize(md);
      sub.lift_queries(query, 1, lifted.data());
      q_c = lifted.data();
      std::tie(scale, offset) = sub.score_map(query);
    }
    const float* cents = sub.centroids_.data();
    const float* hnorms = sub.centroid_half_norms_.data();
    for (uint32_t l = 0; l < lists(); ++l) {
      if (list_manifold_[l] != m || !list_rows_[l]) continue;
      const uint32_t cid = list_local_cid_[l];
      const float dot = tieredq_detail::fast_query_dot(q_c, cents + size_t(cid) * md, md);
      const float gs = is_l2 ? float(scale * double(dot) + offset) : (dot - hnorms[cid]);
      scored.push_back({gs, l});
    }
  }
  const size_t take = std::min(probes, scored.size());
  auto better = [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };
  std::partial_sort(scored.begin(), scored.begin() + take, scored.end(), better);
  std::vector<uint32_t> out;
  out.reserve(take);
  for (size_t i = 0; i < take; ++i) out.push_back(scored[i].second);
  return out;
}

void TieredQIVFIndex::search_rows_multi_manifold(const float* queries, size_t rows, size_t k, size_t nprobe,
                                                 float* scores, uint32_t* ids, TieredQPruning pruning,
                                                 TieredQRouting routing) const {
  if (!(pruning.confidence >= 0) || !std::isfinite(pruning.confidence)) bad("invalid pruning");
  if (routing.mode == TieredQRouting::Mode::router && !router_) bad("router search needs build_router() on a built index");
  if (!rows || !k || !size_) return;
  if (!queries || !scores || !ids) bad("null search buffer");

  const TieredQ& model = codec();
  const size_t d = model.config().dimensions;
  const size_t active = model.manifolds();
  const size_t found = std::min(k, size_);
  const size_t probes = std::clamp<size_t>(nprobe, 1, lists());
  const bool is_l2 = (model.config().metric == TieredQMetric::l2);
  const bool is_cos = (model.config().metric == TieredQMetric::cosine);
  const bool routed = router_ && routing.mode != TieredQRouting::Mode::exact;

  // Validate queries & precompute flat coarse closeness in one batch GEMM when applicable.
  for (size_t i = 0; i < product(rows, d); ++i)
    if (!std::isfinite(queries[i])) bad("nonfinite query data");

  std::vector<float> q_norm_all;
  const float* q_metric_all = queries;
  if (is_cos) {
    normalize_rows_copy(queries, rows, d, q_norm_all);
    q_metric_all = q_norm_all.data();
  }
  std::vector<float> coarse_closeness;
  if (coarse_ && !routed) {
    coarse_closeness.resize(product(rows, lists()));
    const float* c_q = input_space_coarse_ ? queries : q_metric_all;
    coarse_->closeness(c_q, rows, coarse_closeness.data());
  }

  const size_t workers = std::max<size_t>(1, std::min<size_t>(rows, size_t(omp_get_max_threads())));
  std::exception_ptr failure;
  std::mutex failure_mutex;

#pragma omp parallel for schedule(dynamic) num_threads(workers) if(workers > 1 && !omp_in_parallel())
  for (size_t row = 0; row < rows; ++row) {
    try {
      const float* q_raw = queries + row * d;
      const float* q_metric = q_metric_all + row * d;

      // Stage 1: Select top `probes` global lists (flat Voronoi ranking!).
      std::vector<uint32_t> selected;
      if (coarse_) {
        if (routed) {
          const float* c_q = input_space_coarse_ ? q_raw : q_metric;
          selected = router_->probe_order(*coarse_, c_q, probes, routing.super_probes);
        } else {
          const float* cl = coarse_closeness.data() + row * lists();
          selected.reserve(lists());
          for (uint32_t l = 0; l < lists(); ++l) if (list_rows_[l]) selected.push_back(l);
          const size_t take = std::min(probes, selected.size());
          if (take < selected.size()) {
            std::partial_sort(selected.begin(), selected.begin() + take, selected.end(), [&](uint32_t a, uint32_t b) {
              return cl[a] != cl[b] ? cl[a] > cl[b] : a < b;
            });
            selected.resize(take);
          } else {
            std::sort(selected.begin(), selected.end(), [&](uint32_t a, uint32_t b) {
              return cl[a] != cl[b] ? cl[a] > cl[b] : a < b;
            });
          }
        }
      } else {
        selected = probe_lists_multi_manifold(q_raw, probes, routing);
      }

      // Stage 2: Lazily prepare ONLY the manifolds owning >= 1 selected list!
      std::vector<int> m_slot(active, -1);
      std::vector<PreparedManifoldQuery> prepared;
      prepared.reserve(active);
      std::vector<float> lifted_tmp;
      bool any_fine = false;
      for (uint32_t l : selected) {
        const uint32_t m = list_manifold_[l];
        if (m_slot[m] >= 0 || !manifold_docs_[m].fast_) continue;
        m_slot[m] = int(prepared.size());
        const TieredQIndex& docs = manifold_docs_[m];
        const TieredQ& sub = docs.codec();
        const TieredQ& scan_sub = docs.scan_codec();
        const auto [scale, offset] = sub.score_map(q_raw);
        const bool fine = (docs.fine_tiers_ != nullptr);
        const float* q_model = q_metric;
        if (is_l2) {
          lifted_tmp.resize(sub.model_dimensions());
          sub.lift_queries(q_raw, 1, lifted_tmp.data());
          q_model = lifted_tmp.data();
        }
        std::vector<TieredQQuery> fq;
        if (fine) fq = docs.fine_query_weights(q_model, 1);
        prepared.push_back(prepare_manifold_query(m, sub, scan_sub, *docs.fast_, scale, offset, fine,
                                                  fine ? &fq[0] : nullptr, q_model, pruning));
        any_fine |= fine;
      }

      // Stage 3: Scan selected lists in probe order with shared global TopK threshold for range pruning.
      std::vector<float> chunk(scan_chunk_docs);
      std::vector<TieredQHit> global_hits;

      if (!any_fine) {
        ManifoldTopK top(found);
        for (uint32_t l : selected) {
          const uint32_t m = list_manifold_[l];
          const int slot = m_slot[m];
          if (slot < 0) continue;
          const auto& state = prepared[size_t(slot)];
          const auto& cache = *manifold_docs_[m].fast_;
          const int fixed_cid = coarse_lists_ == 0 ? int(list_local_cid_[l]) : -1;
          const size_t first = list_begin_[l], end = first + list_rows_[l];
          for (size_t doc = aligned_down(first); doc < end;) {
            const size_t documents = std::min(end, (doc / scan_chunk_docs + 1) * scan_chunk_docs) - doc;
            float local_thresh = -std::numeric_limits<float>::infinity();
            if (top.full()) {
              local_thresh = state.is_l2 ? float((double(top.threshold()) - state.offset) / state.scale) : top.threshold();
            }
            scan_manifold_chunk(cache, state, doc, documents, chunk.data(), local_thresh, fixed_cid);
            const size_t live_begin = first > doc ? first - doc : 0;
            for (size_t i = live_begin; i < documents; ++i) {
              const float gs = state.is_l2 ? float(state.scale * double(chunk[i]) + state.offset) : chunk[i];
              top.push(gs, l, uint32_t(doc + i - first));
            }
            doc += documents;
          }
        }
        const auto& entries = top.entries();
        std::vector<uint32_t> ls(entries.size()), ps(entries.size()), gids(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) { ls[i] = entries[i].list; ps[i] = entries[i].pos; }
        if (!entries.empty()) ids_.ids(ls.data(), ps.data(), entries.size(), gids.data());
        global_hits.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) global_hits.push_back({entries[i].score, gids[i]});
      } else {
        // Fine-tier path: scan per manifold, rescore fine suffix per manifold, then merge on exact metric scale.
        std::vector<std::vector<uint32_t>> m_sel(prepared.size());
        for (uint32_t l : selected) {
          const int slot = m_slot[list_manifold_[l]];
          if (slot >= 0) m_sel[size_t(slot)].push_back(l);
        }
        for (size_t slot = 0; slot < prepared.size(); ++slot) {
          if (m_sel[slot].empty()) continue;
          const auto& state = prepared[slot];
          const uint32_t m = state.manifold;
          const TieredQIndex& docs = manifold_docs_[m];
          const auto& cache = *docs.fast_;
          const size_t local_k = std::min(found, docs.size());
          const size_t depth = state.fine ? tieredq_detail::fine_candidate_depth(local_k, docs.size()) : local_k;
          TopK local_top(depth);
          for (uint32_t l : m_sel[slot]) {
            const int fixed_cid = coarse_lists_ == 0 ? int(list_local_cid_[l]) : -1;
            const size_t first = list_begin_[l], end = first + list_rows_[l];
            for (size_t doc = aligned_down(first); doc < end;) {
              const size_t documents = std::min(end, (doc / scan_chunk_docs + 1) * scan_chunk_docs) - doc;
              scan_manifold_chunk(cache, state, doc, documents, chunk.data(), local_top.threshold(), fixed_cid);
              for (size_t b = first > doc ? first - doc : 0; b < documents; b += selection_block)
                local_top.add(chunk.data() + b, std::min(selection_block, documents - b), doc + b);
              doc += documents;
            }
          }
          auto lhits = local_top.finish();
          if (state.fine && !lhits.empty()) {
            std::vector<std::vector<TieredQHit>> batch{std::move(lhits)};
            docs.rescore_candidates(&state.fine_weights, batch, local_k);
            lhits = std::move(batch[0]);
          }
          // Map local doc index inside manifold_docs_[m] back to (list l, pos) -> global_id.
          for (const auto& h : lhits) {
            uint32_t found_l = UINT32_MAX, found_pos = 0;
            for (uint32_t l : m_sel[slot]) {
              if (h.id >= list_begin_[l] && h.id < list_begin_[l] + list_rows_[l]) {
                found_l = l; found_pos = h.id - list_begin_[l]; break;
              }
            }
            if (found_l == UINT32_MAX) continue;
            uint32_t gid = 0;
            ids_.ids(&found_l, &found_pos, 1, &gid);
            const float gs = state.is_l2 ? float(state.scale * double(h.score) + state.offset) : h.score;
            global_hits.push_back({gs, gid});
          }
        }
      }

      std::sort(global_hits.begin(), global_hits.end(), tieredq_detail::better_hit);
      if (global_hits.size() > found) global_hits.resize(found);
      for (size_t i = 0; i < found; ++i) {
        const bool filled = i < global_hits.size();
        scores[row * found + i] = filled ? global_hits[i].score : -std::numeric_limits<float>::infinity();
        ids[row * found + i] = filled ? global_hits[i].id : padding_id;
      }
    } catch (...) {
      std::lock_guard lock(failure_mutex);
      if (!failure) failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
}

void TieredQIVFIndex::write_multi_manifold(tieredq_detail::Writer& writer) const {
  writer.u32(ivf_multi_manifold_payload_version);
  writer.u32(coarse_lists_);
  writer.u32(uint32_t(input_space_coarse_));
  writer.u32(uint32_t(lists()));
  writer.u64(size_);
  writer.u32(uint32_t(manifold_docs_.size()));
  writer.data.insert(writer.data.end(), list_manifold_.begin(), list_manifold_.end());
  writer.u32(uint32_t(list_local_cid_.size()));
  writer.data.insert(writer.data.end(), list_local_cid_.begin(), list_local_cid_.end());
  for (uint32_t v : list_begin_) writer.u32(v);
  for (uint32_t v : list_rows_) writer.u32(v);
  const auto& words = ids_.words();
  writer.u64(words.size());
  for (uint64_t word : words) writer.u64(word);
  writer.u32(uint32_t(coarse_ != nullptr));
  if (coarse_) {
    const auto cents = coarse_->centroids();
    writer.floats(cents);
  }
  writer.u32(uint32_t(router_config_ != nullptr));
  if (router_config_) {
    CoarseRouter::write_config(writer, *router_config_);
    writer.u32(uint32_t(router_ != nullptr));
    if (router_) {
      const auto rbytes = router_->serialize();
      writer.u64(rbytes.size());
      writer.data.insert(writer.data.end(), rbytes.begin(), rbytes.end());
    }
  }
  for (const auto& docs : manifold_docs_) {
    writer.u64(docs.size());
    if (docs.size()) {
      const auto payload = docs.fast_payload();
      writer.u64(payload.size());
      writer.data.insert(writer.data.end(), payload.begin(), payload.end());
    }
  }
}

template<class Reader>
TieredQIVFIndex TieredQIVFIndex::read_multi_manifold(TieredQ model, Reader& reader) {
  const uint32_t coarse_lists = reader.u32();
  const uint32_t input_space = reader.u32();
  if (input_space > 1) bad("invalid multi-manifold coarse space flag");
  const uint32_t num_lists = reader.u32();
  const uint64_t total_size = reader.u64();
  const uint32_t m_count = reader.u32();
  if (m_count != model.manifolds() || !num_lists) bad("multi-manifold IVF header mismatch");

  TieredQIVFIndex index(std::move(model), coarse_lists);
  index.input_space_coarse_ = (input_space != 0);
  index.size_ = size_t(total_size);
  index.list_manifold_.resize(num_lists);
  reader.bytes(index.list_manifold_.data(), num_lists);
  const uint32_t cid_len = reader.u32();
  if (cid_len && cid_len != num_lists) bad("invalid multi-manifold local cid length");
  index.list_local_cid_.resize(cid_len);
  if (cid_len) reader.bytes(index.list_local_cid_.data(), cid_len);

  index.list_begin_.resize(num_lists);
  index.list_rows_.resize(num_lists);
  for (uint32_t i = 0; i < num_lists; ++i) index.list_begin_[i] = reader.u32();
  for (uint32_t i = 0; i < num_lists; ++i) index.list_rows_[i] = reader.u32();
  for (uint32_t i = 0; i < num_lists; ++i)
    if (index.list_manifold_[i] >= m_count) bad("invalid list manifold id");

  const uint64_t word_count = reader.u64();
  if (word_count > reader.remaining() / sizeof(uint64_t)) bad("invalid multi-manifold id words");
  std::vector<uint64_t> words(static_cast<size_t>(word_count));
  for (size_t i = 0; i < words.size(); ++i) words[i] = reader.u64();
  index.ids_ = tieredq_detail::EliasFanoLists::decode(index.list_rows_, std::move(words));

  const uint32_t has_coarse = reader.u32();
  if (has_coarse > 1) bad("invalid coarse flag");
  if (has_coarse) {
    const auto cents = reader.floats();
    if (cents.size() != product(coarse_lists, index.coarse_dimensions())) bad("invalid coarse centroids");
    index.coarse_ = std::make_shared<const CoarseQuantizer>(
        CoarseQuantizer::from(cents, coarse_lists, index.coarse_dimensions()));
    index.fixed_lists_ = true;
  }
  const uint32_t has_router = reader.u32();
  if (has_router > 1) bad("invalid router flag");
  if (has_router) {
    index.router_config_ = std::make_shared<const TieredQRouterConfig>(CoarseRouter::read_config(reader));
    const uint32_t built = reader.u32();
    if (built > 1 || (built && (!index.coarse_ || !index.size_))) bad("invalid multi-manifold router flag");
    if (built) {
      const uint64_t rlen = reader.u64();
      if (rlen > reader.remaining()) bad("truncated multi-manifold router");
      std::vector<uint8_t> rbytes(static_cast<size_t>(rlen));
      reader.bytes(rbytes.data(), rbytes.size());
      index.router_ = std::make_shared<const CoarseRouter>(
          CoarseRouter::deserialize(*index.coarse_, index.list_rows_, *index.router_config_, rbytes));
    }
  }

  index.manifold_docs_.clear();
  index.manifold_docs_.reserve(m_count);
  for (uint32_t m = 0; m < m_count; ++m) {
    const uint64_t m_rows = reader.u64();
    TieredQIndex docs(index.codec().manifold(m), TieredQIndexMode::fast);
    if (m_rows) {
      const uint64_t plen = reader.u64();
      if (plen > reader.remaining()) bad("truncated multi-manifold fast payload");
      tieredq_detail::BoundedReader pr{reader, static_cast<size_t>(plen)};
      docs.read_fast_payload(pr, size_t(m_rows), /*allow_implicit_centroid=*/coarse_lists == 0);
      if (pr.remaining()) bad("trailing multi-manifold fast payload");
    }
    index.manifold_docs_.push_back(std::move(docs));
  }
  if (reader.remaining()) bad("trailing multi-manifold IVF bytes");
  return index;
}

template TieredQIVFIndex TieredQIVFIndex::read_multi_manifold(TieredQ, tieredq_detail::Reader&);
template TieredQIVFIndex TieredQIVFIndex::read_multi_manifold(TieredQ, tieredq_detail::StreamReader&);

}  // namespace tq
