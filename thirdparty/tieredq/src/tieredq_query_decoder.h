// Serving form of a learned query decoder: the caller's arrays packed once, when the decoder is installed, into the
// layout of the PCA query projection, so both projections run on the same kernels at the same cost.
#pragma once
#include "tieredq_query_projection_x86.h"
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tq::tieredq_detail {
struct PackedQueryDecoder {
  std::vector<uint16_t> basis_half;   // binary16 rank panels, see tieredq_basis_panels.h
  std::vector<float> rank_scale;      // scale * sigma, folded into the basis by the projection kernel
  std::vector<float> shift;           // per input dimension: basis . (scale * mean + offset)
  std::vector<float> centroids;       // num_centroids x inputs
  std::vector<float> corr_scale;      // per centroid, when every correction direction is a multiple of its centroid
  std::vector<float> corr_dirs;       // num_centroids x inputs, kept only when corr_scale cannot replace it
};

// The factors f with directions[c] = f[c] * centroids[c] up to float rounding, or nothing if any centroid has none.
// They save the second pass over the centroids, which otherwise costs as much as the first.
inline std::optional<std::vector<float>> centroid_multiples(const std::vector<float>& directions,
    const std::vector<float>& centroids,size_t inputs) {
  constexpr double relative_tolerance=1e-6;
  std::vector<float> factors(centroids.size()/inputs);
  for (size_t id=0;id<factors.size();++id) {
    const float* direction=directions.data()+id*inputs; const float* centroid=centroids.data()+id*inputs;
    double cross=0,centroid_energy=0,direction_energy=0,error=0;
    for (size_t i=0;i<inputs;++i) {
      cross+=double(direction[i])*centroid[i];
      centroid_energy+=double(centroid[i])*centroid[i];
      direction_energy+=double(direction[i])*direction[i];
    }
    const double factor=centroid_energy>0 ? cross/centroid_energy : 0;
    for (size_t i=0;i<inputs;++i) error+=std::pow(direction[i]-factor*centroid[i],2);
    if (!(error<=relative_tolerance*relative_tolerance*direction_energy)) return std::nullopt;
    factors[id]=float(factor);
  }
  return factors;
}

inline PackedQueryDecoder pack_query_decoder(TieredQ::QueryDecoder decoder,size_t inputs,
    const std::vector<float>& sigma,const std::vector<float>& mean) {
  const size_t ranks=sigma.size();
  PackedQueryDecoder packed;
  std::vector<uint16_t> rows(decoder.basis.size());
  for (size_t i=0;i<rows.size();++i) {
    rows[i]=half_encode(decoder.basis[i]);
    if (!std::isfinite(half_decode(rows[i]))) throw std::runtime_error("TieredQ: query decoder basis exceeds binary16");
  }
  packed.basis_half=basis_panels_from_rows(rows,inputs,ranks);
  packed.rank_scale.resize(ranks);
  for (size_t r=0;r<ranks;++r) packed.rank_scale[r]=decoder.scale[r]*sigma[r];
  packed.shift.resize(inputs);
  for (size_t i=0;i<inputs;++i) {
    double shift=0;
    for (size_t r=0;r<ranks;++r)
      shift+=double(decoder.basis[i*ranks+r])*(double(decoder.scale[r])*mean[r]+decoder.offset[r]);
    packed.shift[i]=float(shift);
  }
  if (auto factors=centroid_multiples(decoder.corr_dirs,decoder.centroids,inputs)) packed.corr_scale=std::move(*factors);
  else packed.corr_dirs=std::move(decoder.corr_dirs);
  packed.centroids=std::move(decoder.centroids);
  return packed;
}

inline void project_learned_queries(const PackedQueryDecoder& decoder,const float* vectors,size_t rows,TieredQQuery* out) {
  const size_t inputs=decoder.shift.size(),ranks=decoder.rank_scale.size(),centroids=decoder.centroids.size()/inputs;
  std::vector<float> weights(rows*ranks);
  project_basis_panels({decoder.basis_half.data(),inputs,ranks,decoder.rank_scale.data(),vectors,inputs,
      weights.data(),ranks},rows);
  for (size_t row=0;row<rows;++row) {
    const float* query=vectors+row*inputs;
    auto& prepared=out[row];
    prepared.weights.assign(weights.data()+row*ranks,weights.data()+(row+1)*ranks);
    prepared.centroid_scores.resize(centroids); prepared.correction_weights.resize(centroids);
    const float shift=fast_query_dot(query,decoder.shift.data(),inputs);
    for (size_t id=0;id<centroids;++id) {
      const float dot=fast_query_dot(query,decoder.centroids.data()+id*inputs,inputs);
      prepared.centroid_scores[id]=dot+shift;
      prepared.correction_weights[id]=decoder.corr_dirs.empty() ? dot*decoder.corr_scale[id]
          : fast_query_dot(query,decoder.corr_dirs.data()+id*inputs,inputs);
    }
  }
}
} // namespace tq::tieredq_detail
