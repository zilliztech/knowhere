// TieredQ row reconstruction: unpack a block of codes to projected residuals, multiply by the basis, add the centroid
// and invert the metric's lift. Multi-manifold models route rows to their manifold's codec, which reads and writes them
// in place. Workers follow the caller's OpenMP settings and own one bounded scratch block each; no BLAS is involved.
#include "tieredq/tieredq.h"
#include "tieredq_decode.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include <algorithm>
#include <numeric>
#include <omp.h>

namespace tq {
using tieredq_detail::bad;
using tieredq_detail::DecodeRows;
using tieredq_detail::DecodeScratch;
using tieredq_detail::Layout;

void TieredQ::decode(const uint8_t* payload,size_t count,float* rows,TieredQReconstruction mode,float* offsets) const {
  if (count && (!payload || !rows)) bad("null decoding buffer");
  if (!manifolds_.empty()) return decode_multi_manifold(payload,count,rows,mode,offsets);
  decode_rows({payload,bytes_per_vector(),code_bytes(),0,nullptr,count,rows,offsets},mode);
}
void TieredQ::decode_rows(const DecodeRows& in,TieredQReconstruction mode) const {
  using tieredq_detail::decode_block_rows;
  for (size_t i=0;i<in.count;++i) if (in.centroid(i)>=config_.num_centroids) bad("invalid centroid id");
  if (!in.count) return;
  const size_t blocks=(in.count+decode_block_rows-1)/decode_block_rows;
  const size_t workers=omp_in_parallel() ? 1 : std::min(blocks,size_t(std::max(1,omp_get_max_threads())));
  // Allocated before the parallel region, whose body cannot throw.
  std::vector<DecodeScratch> scratch(workers,DecodeScratch(std::min(in.count,decode_block_rows),coded_dimensions(),
                                                           model_dimensions(),config_.metric==TieredQMetric::l2));
#pragma omp parallel for schedule(static) num_threads(int(workers)) if(workers>1)
  for (size_t block=0;block<blocks;++block) {
    const size_t first=block*decode_block_rows;
    decode_block(in,first,std::min(decode_block_rows,in.count-first),mode,scratch[workers>1 ? omp_get_thread_num() : 0]);
  }
}
void TieredQ::decode_block(const DecodeRows& in,size_t first,size_t count,TieredQReconstruction mode,
                           DecodeScratch& scratch) const {
  const size_t d=config_.dimensions,model_d=model_dimensions(),m=coded_dimensions();
  const bool lifted=config_.metric==TieredQMetric::l2;
  const TieredQKernel kernel=kernel_available(TieredQKernel::neon) ? TieredQKernel::neon : TieredQKernel::automatic;
  const Layout layout{in.metadata_offset};
  for (size_t i=0;i<count;++i) unpack_projected(in.code(first+i),layout.factor(in.code(first+i)),scratch.projected.data()+i*m);

  // Scale of each row's centroid: the stored correction e adds c * e / |c|^2, the vector the scorer's weight stands for.
  double centroid_scale[tieredq_detail::decode_block_rows];
  for (size_t i=0;i<count;++i) {
    const double norm=2*double(centroid_half_norms_[in.centroid(first+i)]);
    const bool corrected=mode==TieredQReconstruction::score_equivalent && norm>0;
    centroid_scale[i]=corrected ? 1+layout.correction(in.code(first+i))/norm : 1;
  }
  tieredq_detail::multiply_map_panels(scratch.projected.data(),count,m,model_d,scratch,kernel,
    [&](size_t output,size_t live,float* panel) {
      if (basis_half_.empty()) tieredq_detail::gather_map_panel(basis_.data(),m,output,live,panel);
      else tieredq_detail::gather_half_basis_panel(basis_half_.data(),model_d,m,output,live,panel);
    },
    [&](size_t i,size_t output,size_t live,const float* residual) {
      const float* centroid=centroids_.data()+size_t(in.centroid(first+i))*model_d+output;
      float* out=(lifted ? scratch.lifted.data()+i*model_d : in.rows+in.id(first+i)*d)+output;
      for (size_t j=0;j<live;++j) out[j]=float(centroid_scale[i]*centroid[j]+residual[j]);
    });
  if (!lifted) {
    if (in.offsets) for (size_t i=0;i<count;++i) in.offsets[in.id(first+i)]=0;
    return;
  }
  // Invert the lift: [x/s, last] = row * base_map^-1, and base_map^-1 is the transposed query map.
  tieredq_detail::multiply_map_panels(scratch.lifted.data(),count,model_d,in.offsets ? model_d : d,scratch,kernel,
    [&](size_t output,size_t live,float* panel) {
      tieredq_detail::gather_map_panel(lift_query_map_.data(),model_d,output,live,panel);
    },
    [&](size_t i,size_t output,size_t live,const float* values) {
      const size_t id=in.id(first+i);
      float* out=in.rows+id*d+output;
      for (size_t j=0;j<std::min(live,d-output);++j) out[j]=values[j]*lift_scale_;
      if (output+live>d) in.offsets[id]=values[d-output]*lift_scale_*lift_scale_;
    });
}
void TieredQ::unpack_projected(const uint8_t* code,double factor,float* projected) const {
  for (const auto& t:tiers_) {
    const float* levels=levels_[t.bits].data();
    for (uint32_t j=0;j<t.dimensions;++j) {
      const size_t r=t.start+j;
      const float level=levels[tieredq_detail::read_wide_code(code,t.bit_offset+j*t.bits,t.bits)];
      projected[r]=float(mean_[r]+factor*(double(sigma_[r])*level));
    }
  }
}
} // namespace tq
