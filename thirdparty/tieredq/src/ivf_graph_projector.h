// IVFGraphIndex build projection: z = basis (x - mean) of gathered input rows through a caller-owned centred slab
// and one sgemm per call, plus |x - mean|^2 and the energy outside the PCA subspace; and the held projections of all
// rows (float32 or float16). The streaming build re-projects the rows each stage needs instead of holding them
// (ivf_graph_build.cpp).
#pragma once
#include "ivf_graph_state.h"
#include "tieredq_layout.h"
#include "tieredq_train_linalg.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace tq::ivf_graph {
class Projector {
 public:
  Projector(const IVFGraphIndex::State& state, const float* rows) : state_(state), rows_(rows) {}

  size_t slab_floats(size_t count) const { return count * state_.dimensions(); }

  // z (count x pca_dims) of input rows ids[i] (ids null: first + i); norm2 (nullable) receives |x - mean|^2.
  // parallel: OpenMP centring with the caller's BLAS threads; otherwise serial (inside an OpenMP loop).
  void project(size_t first, const uint32_t* ids, size_t count, float* slab, float* z, float* norm2,
               bool parallel) const {
    if (parallel) {
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < count; ++i) centre(ids ? size_t(ids[i]) : first + i, slab + i * dims(), norm2, i);
    } else {
      for (size_t i = 0; i < count; ++i) centre(ids ? size_t(ids[i]) : first + i, slab + i * dims(), norm2, i);
    }
    const char transpose = 'T', normal = 'N';
    const int m = int(state_.pca_dims), cols = int(count), k = int(dims());
    const float one = 1.0f, zero = 0.0f;
    tieredq_detail::TrainingLinalg::get().gemm(&transpose, &normal, &m, &cols, &k, &one, state_.basis.data(), &k,
                                               slab, &k, &zero, z, &m);
  }

  // outside2 = max(norm2 - |z|^2, 0), in place over norm2.
  void outside_energy(const float* z, size_t count, float* norm2) const {
    const size_t pca = state_.pca_dims;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
      float inside = 0;
      for (size_t p = 0; p < pca; ++p) inside += z[i * pca + p] * z[i * pca + p];
      norm2[i] = std::max(norm2[i] - inside, 0.0f);
    }
  }

 private:
  size_t dims() const { return state_.dimensions(); }
  void centre(size_t row, float* out, float* norm2, size_t slot) const {
    const float* x = rows_ + row * dims();
    float sum = 0;
    for (size_t d = 0; d < dims(); ++d) {
      const float c = x[d] - state_.mean[d];
      out[d] = c;
      sum += c * c;
    }
    if (norm2) norm2[slot] = sum;
  }

  const IVFGraphIndex::State& state_;
  const float* rows_;
};

// Every row's projection (rows x pca_dims, input order) held as float32 or float16.
class HeldProjections {
 public:
  HeldProjections(size_t rows, size_t pca, bool half) : pca_(pca) {
    if (half)
      f16_.resize(rows * pca);
    else
      f32_.resize(rows * pca);
  }
  bool half() const { return !f16_.empty(); }
  size_t pca() const { return pca_; }
  float* f32() { return f32_.data(); }  // null when half
  const float* f32() const { return f32_.data(); }
  // Stores projected rows [first, first + count) given as float32.
  void store(size_t first, size_t count, const float* z) {
    if (!half()) return;  // float32 rows are projected in place
    uint16_t* out = f16_.data() + first * pca_;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count * pca_; ++i) out[i] = tieredq_detail::half_encode(z[i]);
  }
  // Row r: a pointer into the float32 rows, or decoded into scratch (pca floats).
  const float* row(size_t r, float* scratch) const {
    if (!half()) return f32_.data() + r * pca_;
    tieredq_detail::half_decode_row(f16_.data() + r * pca_, scratch, pca_);
    return scratch;
  }
  void copy_row(size_t r, float* out) const {
    const float* z = row(r, out);
    if (z != out) std::copy_n(z, pca_, out);
  }

 private:
  size_t pca_;
  std::vector<float> f32_;
  std::vector<uint16_t> f16_;
};
}  // namespace tq::ivf_graph
