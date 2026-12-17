// IVFGraphIndex::build: PCA, projection, coarse and fine e-means in PCA space, then the encoding stages
// (ivf_graph_encode.cpp) and the optional graph (model: ivf_graph.h, layout: ivf_graph_state.h).
// With projections fp32 / fp16 it holds the projected rows z (rows x pca_dims) for the whole build; with stream, each
// stage re-projects the rows it needs: the coarse sample once, the assignment slab by slab, each list
// inside the fine loop and the records in record order for the sketches. fp16 and stream derive the sketch grid from
// per-cell sums; all modes keep the energy outside the PCA subspace (one float per row, from float32 projections).
#include "ivf_graph_build.h"
#include "ivf_graph_engine.h"
#include "ivf_graph_projector.h"
#include "tieredq_blas_threads.h"
#include "tieredq_ivf_assign.h"
#include "tieredq_layout.h"
#include "tieredq_train_emeans.h"
#include "tieredq_train_linalg.h"
#include "training_rng.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>

extern "C" {
void ssyrk_(const char*, const char*, const int*, const int*, const float*, const float*, const int*, const float*,
            float*, const int*);
void dsyevr_(const char*, const char*, const char*, const int*, double*, const int*, const double*, const double*,
             const int*, const int*, const double*, int*, double*, double*, const int*, int*, double*, const int*,
             int*, const int*, int*);
}

namespace tq {
namespace ivf_graph {
namespace {
namespace tqd = tieredq_detail;
using State = IVFGraphIndex::State;
using Clock = std::chrono::steady_clock;
constexpr size_t project_chunk = 8192;                   // rows per projection slab
constexpr size_t stream_slab_bytes = size_t{16} << 20;  // centred input rows per streaming projection slab
constexpr size_t min_stream_rows = 256;
constexpr size_t list_project_rows = 512;  // rows per projection inside the fine loop (one slab per thread)

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Eigenvectors of the sample's top pca_dims scatter directions as basis rows (pca_dims x dims; rows past the input
// width stay zero), with mean and basis_offset = basis mean.
void train_pca(State& s, const float* rows, size_t count) {
  const size_t dims = s.dimensions(), pca = s.pca_dims, kept = std::min(pca, dims);
  auto picked = tqd::TrainingRng(s.config.seed).choice(count, std::min<size_t>(count, s.config.pca_sample));
  std::sort(picked.begin(), picked.end());
  const size_t n = picked.size();
  std::vector<double> mean(dims, 0.0);
  for (const size_t r : picked)
    for (size_t d = 0; d < dims; ++d) mean[d] += rows[r * dims + d];
  s.mean.resize(dims);
  for (size_t d = 0; d < dims; ++d) s.mean[d] = float(mean[d] / double(n));
  std::vector<float> sample(n * dims);
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; ++i)
    for (size_t d = 0; d < dims; ++d) sample[i * dims + d] = rows[picked[i] * dims + d] - s.mean[d];

  std::vector<double> scatter(dims * dims);
  {
    std::vector<float> scatter32(dims * dims, 0.0f);
    const tqd::BlasThreads threads;
    const char lower = 'L', normal = 'N';
    const int di = int(dims), ni = int(n);
    const float one = 1.0f, zero = 0.0f;
    ssyrk_(&lower, &normal, &di, &ni, &one, sample.data(), &di, &zero, scatter32.data(), &di);
    std::copy(scatter32.begin(), scatter32.end(), scatter.begin());
  }
  sample = {};
  const char vectors = 'V', by_index = 'I', lower = 'L';
  const int di = int(dims), il = int(dims - kept + 1), iu = int(dims);
  const double none = 0.0;
  int found = 0, info = 0, lwork = -1, liwork = -1, iwork_query = 0;
  double work_query = 0;
  std::vector<double> values(dims), eigen(dims * kept);
  std::vector<int> support(2 * kept);
  dsyevr_(&vectors, &by_index, &lower, &di, scatter.data(), &di, &none, &none, &il, &iu, &none, &found, values.data(),
          eigen.data(), &di, support.data(), &work_query, &lwork, &iwork_query, &liwork, &info);
  lwork = int(work_query);
  liwork = iwork_query;
  std::vector<double> work(size_t(std::max(lwork, 1)));
  std::vector<int> iwork(size_t(std::max(liwork, 1)));
  dsyevr_(&vectors, &by_index, &lower, &di, scatter.data(), &di, &none, &none, &il, &iu, &none, &found, values.data(),
          eigen.data(), &di, support.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info != 0 || size_t(found) != kept) throw std::runtime_error("IVFGraphIndex: PCA eigensolver failed");
  s.basis.assign(pca * dims, 0.0f);
  s.basis_offset.assign(pca, 0.0f);
  for (size_t p = 0; p < kept; ++p) {
    const double* column = eigen.data() + (kept - 1 - p) * dims;  // ascending eigenvalues: largest last
    double offset = 0;
    for (size_t d = 0; d < dims; ++d) {
      s.basis[p * dims + d] = float(column[d]);
      offset += column[d] * s.mean[d];
    }
    s.basis_offset[p] = float(offset);
  }
}

// Rows per centred slab of a streaming projection: about stream_slab_bytes, at most project_chunk.
size_t stream_rows(const State& s) {
  return std::clamp<size_t>(stream_slab_bytes / (s.dimensions() * sizeof(float)), min_stream_rows, project_chunk);
}

// z = basis (x - mean) of every row into held, and the energy outside the PCA subspace.
void project_rows(const State& s, const Projector& projector, size_t count, HeldProjections& held,
                  std::vector<float>& outside2) {
  const size_t pca = s.pca_dims;
  outside2.resize(count);
  std::vector<float> slab(projector.slab_floats(std::min(count, project_chunk)));
  std::vector<float> block(held.half() ? std::min(count, project_chunk) * pca : 0);
  const tqd::BlasThreads threads;
  for (size_t first = 0; first < count; first += project_chunk) {
    const size_t n = std::min(project_chunk, count - first);
    float* z = held.half() ? block.data() : held.f32() + first * pca;
    projector.project(first, nullptr, n, slab.data(), z, outside2.data() + first, true);
    projector.outside_energy(z, n, outside2.data() + first);
    held.store(first, n, z);
  }
}

// Coarse e-means on a seeded sample of the projected rows: copied from held, or, when held is null, from the sample
// projected once (sample rows x pca_dims, well below the final store).
tqd::CoarseQuantizer train_coarse(const State& s, const Projector& projector, const HeldProjections* held,
                                  size_t count) {
  const size_t pca = s.pca_dims;
  const size_t sample = std::min(count, s.lists * size_t(s.config.sample_rows_per_list));
  auto picked = tqd::TrainingRng(s.config.seed).choice(count, sample);
  std::sort(picked.begin(), picked.end());
  std::vector<float> sample_z;
  if (!held) {
    const size_t slab_rows = stream_rows(s);
    std::vector<float> slab(projector.slab_floats(std::min(sample, slab_rows)));
    std::vector<uint32_t> ids(std::min(sample, slab_rows));
    sample_z.resize(sample * pca);
    const tqd::BlasThreads threads;
    for (size_t first = 0; first < sample; first += slab_rows) {
      const size_t rows = std::min(slab_rows, sample - first);
      for (size_t i = 0; i < rows; ++i) ids[i] = uint32_t(picked[first + i]);
      projector.project(0, ids.data(), rows, slab.data(), sample_z.data() + first * pca, nullptr, true);
    }
  }
  const tqd::TrainingRowSource source = [&](const uint32_t* positions, size_t n, float* out) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
      if (held)
        held->copy_row(picked[positions[i]], out + i * pca);
      else
        std::copy_n(sample_z.data() + size_t(positions[i]) * pca, pca, out + i * pca);
    }
  };
  TieredQCoarseTraining training;
  training.assignment_supers = 0;
  training.sample_rows_per_list = s.config.sample_rows_per_list;
  training.emeans_epochs = s.config.coarse_epochs;
  return tqd::train_coarse_rows(source, sample, pca, s.lists, s.config.seed, training);
}

// Every row's coarse list. float16 rows are decoded slab by slab; without held rows, rows are re-projected slab by
// slab and outside2 is filled on the way.
std::vector<uint32_t> assign_lists(const State& s, const tqd::CoarseQuantizer& coarse, const Projector& projector,
                                   const HeldProjections* held, size_t count, std::vector<float>& outside2) {
  std::vector<uint32_t> assignment(count);
  const tqd::BlasAssigner assigner(coarse);
  if (held && !held->half()) {
    assigner.assign(held->f32(), count, assignment.data());
    return assignment;
  }
  const size_t pca = s.pca_dims, slab_rows = held ? project_chunk : stream_rows(s);
  std::vector<float> slab(held ? 0 : projector.slab_floats(std::min(count, slab_rows)));
  std::vector<float> block(std::min(count, slab_rows) * pca);
  if (!held) outside2.resize(count);
  const tqd::BlasThreads threads;
  for (size_t first = 0; first < count; first += slab_rows) {
    const size_t n = std::min(slab_rows, count - first);
    if (held) {
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n; ++i) held->copy_row(first + i, block.data() + i * pca);
    } else {
      projector.project(first, nullptr, n, slab.data(), block.data(), outside2.data() + first, true);
      projector.outside_energy(block.data(), n, outside2.data() + first);
    }
    assigner.assign(block.data(), n, assignment.data() + first);
  }
  return assignment;
}

// Fine centroids (returns how many were trained, at least 1) and each row's label for one list's projected rows.
size_t cluster_list(const State& s, const float* rows, size_t n, size_t list, const std::vector<float>& coarse,
                    std::vector<float>& centroids, std::vector<uint32_t>& labels) {
  const size_t pca = s.pca_dims, trained = std::clamp<size_t>(n, 1, s.fine_per_coarse);
  labels.assign(n, 0);
  if (n >= 2 && trained >= 2) {
    centroids = tqd::train_emeans(rows, n, pca, trained, s.config.seed + list, s.config.fine_epochs);
    std::vector<float> half_norms(trained);
    for (size_t c = 0; c < trained; ++c)
      half_norms[c] = 0.5f * std::inner_product(centroids.begin() + std::ptrdiff_t(c * pca),
                                                centroids.begin() + std::ptrdiff_t((c + 1) * pca),
                                                centroids.begin() + std::ptrdiff_t(c * pca), 0.0f);
    tqd::nearest_centroids(centroids.data(), half_norms.data(), trained, pca, rows, n, labels.data());
  } else if (n > 0) {
    centroids.assign(pca, 0.0f);
    for (size_t i = 0; i < n; ++i)
      for (size_t d = 0; d < pca; ++d) centroids[d] += rows[i * pca + d] / float(n);
  } else {
    centroids.assign(coarse.begin() + std::ptrdiff_t(list * pca), coarse.begin() + std::ptrdiff_t((list + 1) * pca));
  }
  return trained;
}

// Adds a list's rows to its cells' sum(z) (cell_sum: the list's first cell) and to the list's sum(z^2).
void add_cell_sums(const float* rows, size_t n, size_t pca, const uint32_t* labels, double* cell_sum,
                   double* list_sq) {
  for (size_t i = 0; i < n; ++i) {
    const float* z = rows + i * pca;
    double* sum = cell_sum + size_t(labels[i]) * pca;
    for (size_t d = 0; d < pca; ++d) {
      sum[d] += z[d];
      list_sq[d] += double(z[d]) * z[d];
    }
  }
}

// Fine e-means inside every list (one list per thread), on rows copied from held or, when held is null, re-projected.
// sums (nullable) receives every cell's sum(z) and every list's sum(z^2).
FinePartition train_fine(const State& s, const Projector& projector, const HeldProjections* held, size_t count,
                         const std::vector<uint32_t>& list_of, const std::vector<float>& coarse, CellSums* sums) {
  const size_t pca = s.pca_dims, m = s.fine_per_coarse, lists = s.lists;
  std::vector<size_t> list_begin(lists + 1, 0);
  for (const uint32_t l : list_of) ++list_begin[l + 1];
  std::partial_sum(list_begin.begin(), list_begin.end(), list_begin.begin());
  std::vector<uint32_t> by_list(count);
  {
    std::vector<size_t> cursor(list_begin.begin(), list_begin.end() - 1);
    for (size_t r = 0; r < count; ++r) by_list[cursor[list_of[r]]++] = uint32_t(r);
  }
  FinePartition part{std::vector<float>(lists * m * pca), std::vector<uint32_t>(count)};
  const tqd::BlasThreads single_blas(1);
#pragma omp parallel
  {
    omp_set_num_threads(1);  // the trainer's own parallel regions run on this thread
    std::vector<float> rows, centroids, slab(held ? 0 : projector.slab_floats(list_project_rows));
    std::vector<uint32_t> labels;
#pragma omp for schedule(dynamic, 1)
    for (size_t list = 0; list < lists; ++list) {
      const size_t first = list_begin[list], n = list_begin[list + 1] - first;
      const uint32_t* members = by_list.data() + first;
      rows.resize(n * pca);
      if (held) {
        for (size_t i = 0; i < n; ++i) held->copy_row(members[i], rows.data() + i * pca);
      } else {
        for (size_t at = 0; at < n; at += list_project_rows)
          projector.project(0, members + at, std::min(list_project_rows, n - at), slab.data(),
                            rows.data() + at * pca, nullptr, false);
      }
      const size_t trained = cluster_list(s, rows.data(), n, list, coarse, centroids, labels);
      for (size_t i = 0; i < m; ++i)
        std::copy_n(centroids.data() + (i % trained) * pca, pca, part.centroids.data() + (list * m + i) * pca);
      for (size_t i = 0; i < n; ++i) part.cell[members[i]] = uint32_t(list * m + labels[i]);
      if (sums)
        add_cell_sums(rows.data(), n, pca, labels.data(), sums->cell_sum.data() + list * m * pca,
                      sums->list_sq.data() + list * pca);
    }
  }
  return part;
}

// Sketch codes of all records from slabs gathered in record order: decoded from float16 held rows, or re-projected
// when held is null.
void encode_sketches_gathered(State& s, SketchTermBuffers& terms, const Projector& projector, const HeldProjections* held,
                              const std::vector<float>& outside2, const std::vector<float>& decoded) {
  const size_t n = s.rows, pca = s.pca_dims, slab_rows = std::min(n, held ? project_chunk : stream_rows(s));
  std::vector<float> slab(held ? 0 : projector.slab_floats(slab_rows)), block(slab_rows * pca);
  const tqd::BlasThreads threads;
  for (size_t first = 0; first < n; first += slab_rows) {
    const size_t count = std::min(slab_rows, n - first);
    if (held) {
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < count; ++i) held->copy_row(s.ids[first + i], block.data() + i * pca);
    } else {
      projector.project(0, s.ids.data() + first, count, slab.data(), block.data(), nullptr, true);
    }
    encode_sketches(s, terms, first, count, block.data(), true, outside2.data(), decoded);
  }
}
}  // namespace

std::unique_ptr<State> build_state(const IVFGraphConfig& config, const float* rows, size_t count) {
  config.validate();
  if (!rows || count == 0) throw std::invalid_argument("IVFGraphIndex: build needs rows");
  if (count >= (size_t{1} << 31)) throw std::invalid_argument("IVFGraphIndex: at most 2^31 - 1 rows");
  if (config.final_stage == IVFGraphFinal::tieredq && count < 2)
    throw std::invalid_argument("IVFGraphIndex: tieredq final stage needs at least 2 rows");
  auto s = std::make_unique<State>();
  s->config = config;
  if (config.final_stage == IVFGraphFinal::tieredq) s->config.final_code_bits = config.resolved_final_code_bits();
  s->rows = count;
  s->lists = config.coarse_lists ? config.coarse_lists : IVFGraphConfig::automatic_lists(count);
  if (s->lists > count) throw std::invalid_argument("IVFGraphIndex: coarse_lists exceeds the row count");
  s->config.coarse_lists = uint32_t(s->lists);
  s->fine_per_coarse = config.fine_per_coarse;
  s->pca_dims = config.resolved_pca_dims();
  s->config.pca_dims = uint32_t(s->pca_dims);
  s->coarse_dims = config.coarse_dims;
  const auto mode = config.resolved_projections();
  s->config.projections = mode;
  const bool stream = mode == IVFGraphProjections::stream, exact = mode == IVFGraphProjections::fp32;

  auto start = Clock::now();
  train_pca(*s, rows, count);
  s->stats.pca_s = seconds_since(start);
  start = Clock::now();
  const Projector projector(*s, rows);
  std::vector<float> outside2;
  HeldProjections held_rows(stream ? 0 : count, s->pca_dims, mode == IVFGraphProjections::fp16);
  if (!stream) project_rows(*s, projector, count, held_rows, outside2);
  const HeldProjections* held = stream ? nullptr : &held_rows;
  s->stats.project_s = seconds_since(start);
  start = Clock::now();
  const auto coarse_model = train_coarse(*s, projector, held, count);
  const auto coarse = coarse_model.centroids();
  auto list_of = assign_lists(*s, coarse_model, projector, held, count, outside2);
  s->stats.coarse_s = seconds_since(start);
  start = Clock::now();
  CellSums sums;  // sketch statistics without a pass over float32 rows
  if (!exact) {
    sums.cell_sum.assign(s->fines() * s->pca_dims, 0.0);
    sums.list_sq.assign(s->lists * s->pca_dims, 0.0);
  }
  auto part = train_fine(*s, projector, held, count, list_of, coarse, exact ? nullptr : &sums);
  list_of = {};
  s->stats.fine_s = seconds_since(start);
  start = Clock::now();
  std::vector<float> decoded;
  const auto position = layout_cells(*s, part, coarse, decoded);
  group_records(*s, part, position);
  part = {};
  SketchTermBuffers term_bufs;
  set_sketch_grid(*s, exact ? residual_moments(*s, held->f32(), decoded) : residual_moments(*s, sums, position, decoded),
                  term_bufs, config.graph_k == 0);
  if (config.graph_k > 0 && s->dimensions() > s->pca_dims) {
    const size_t pca = s->pca_dims;
    std::vector<double> z_sum(pca, 0.0), z_sum2(pca, 0.0);
    if (exact) {
      const float* z = held->f32();
      for (size_t r = 0; r < count; ++r)
        for (size_t d = 0; d < pca; ++d) {
          const double v = z[r * pca + d];
          z_sum[d] += v;
          z_sum2[d] += v * v;
        }
    } else {
      for (size_t f = 0; f < s->fines(); ++f)
        for (size_t d = 0; d < pca; ++d) z_sum[d] += sums.cell_sum[f * pca + d];
      for (size_t l = 0; l < s->lists; ++l)
        for (size_t d = 0; d < pca; ++d) z_sum2[d] += sums.list_sq[l * pca + d];
    }
    set_nav_grid(*s, z_sum, z_sum2, term_bufs);
  }
  sums = {};
  if (exact)
    encode_sketches(*s, term_bufs, 0, count, held->f32(), false, outside2.data(), decoded);
  else
    encode_sketches_gathered(*s, term_bufs, projector, held, outside2, decoded);
  finalize_sketch_terms(*s, term_bufs);
  decoded = {};
  if (config.graph_k > 0) s->record_cell = {};  // only needed while encoding sketches or full-suffix IVF
  encode_final(*s, rows);
  s->stats.encode_s = seconds_since(start);
  if (config.graph_k > 0) {
    start = Clock::now();
    const auto params = config.graph_search.value_or(IVFGraphConfig::automatic_graph_search(uint32_t(s->lists)));
    build_graph(*s, rows, held, outside2.data(), params);
    s->stats.graph_s = seconds_since(start);
  }
  return s;
}
}  // namespace ivf_graph

uint32_t IVFGraphConfig::automatic_lists(size_t rows) {
  constexpr uint32_t min_lists = 16;
  const double root = std::sqrt(double(rows));
  uint32_t lists = min_lists;
  while (double(lists) * std::sqrt(2.0) < root) lists *= 2;  // nearest power of two on a log scale
  return uint32_t(std::min<size_t>(lists, std::max<size_t>(rows, 1)));
}

IVFGraphProjections IVFGraphConfig::resolved_projections() const {
  if (projections) return *projections;
  return dimensions <= 2 * resolved_pca_dims() ? IVFGraphProjections::stream : IVFGraphProjections::fp16;
}

uint32_t IVFGraphConfig::resolved_pca_dims() const {
  if (pca_dims) return pca_dims;
  constexpr uint32_t max_auto = 256, min_dims = uint32_t(ivf_graph::plane_dims), align = uint32_t(ivf_graph::block_dims);
  return std::clamp((dimensions + align - 1) / align * align, min_dims, max_auto);
}

uint32_t IVFGraphConfig::resolved_final_code_bits() const {
  return final_code_bits ? final_code_bits : 2 * dimensions;
}

IVFGraphSearch IVFGraphConfig::automatic_graph_search(uint32_t lists) {
  // Compact MSB-only self-search supplying ~48-64 candidates per record for RNG pruning (32/64/48/0 at 1024 lists).
  IVFGraphSearch p;
  p.shortlist = std::min<uint32_t>(lists, std::max<uint32_t>(16, uint32_t(std::lround(1.0 * std::sqrt(double(lists))))));
  p.fine_cells = 2 * p.shortlist;
  p.rerank = 48;
  p.refine = 0;
  p.hops = 0;
  p.ef = 0;
  return p;
}

void IVFGraphConfig::validate() const {
  auto fail = [](const char* message) { throw std::invalid_argument(std::string("IVFGraphConfig: ") + message); };
  if (dimensions == 0) fail("dimensions must be positive");
  const uint32_t pca = resolved_pca_dims();
  if (pca < ivf_graph::plane_dims || pca % ivf_graph::block_dims) fail("pca_dims must be a multiple of 64, >= 128");
  if (coarse_dims == 0 || coarse_dims > pca) fail("coarse_dims must be in [1, pca_dims]");
  if (fine_per_coarse == 0) fail("fine_per_coarse must be positive");
  if (!(gamma >= 0.0f) || !std::isfinite(gamma)) fail("gamma must be finite and non-negative");
  if (pca_sample == 0 || sample_rows_per_list == 0) fail("sample sizes must be positive");
  if (!(coarse_epochs > 0) || !(fine_epochs > 0)) fail("epochs must be positive");
  if (final_stage != IVFGraphFinal::sq8 && final_stage != IVFGraphFinal::fp16 &&
      final_stage != IVFGraphFinal::tieredq)
    fail("unknown final stage");
  if (final_metric != TieredQMetric::l2 && final_metric != TieredQMetric::cosine &&
      final_metric != TieredQMetric::inner_product)
    fail("unknown final metric");
  if (final_stage == IVFGraphFinal::tieredq) {
    const uint64_t bits = final_code_bits ? uint64_t(final_code_bits) : uint64_t(dimensions) * 2;
    if (bits == 0 || bits > uint64_t(dimensions) * 8) fail("final_code_bits must be in [1, 8 * dimensions]");
  }
  if (projections && *projections != IVFGraphProjections::fp32 && *projections != IVFGraphProjections::fp16 &&
      *projections != IVFGraphProjections::stream)
    fail("unknown projections mode");
}
}  // namespace tq
