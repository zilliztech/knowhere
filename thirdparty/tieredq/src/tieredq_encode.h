// encoding: fused FP32 assignment/projection, FP32 SIMD coarse-to-fine scale search and exact ordered quantization,
// projected FP64 correction.
#pragma once
#include "tieredq_layout.h"
#include "tieredq_lookup_layout.h"
#include "tieredq_profile.h"
#include "tieredq_encode_grid.h"
#include "tieredq_encode_grid_f32.h"
#include "tieredq_encode_float.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace tq::tieredq_detail {
struct EncodingModel {
  size_t dimensions;
  const std::vector<float>& centroids;
  const std::vector<float>& mean;
  const std::vector<float>& sigma;
  const std::vector<std::vector<float>>& levels;
  const std::vector<TieredQTier>& tiers;
  // Scale search reads every stride-th rank of each tier (TieredQConfig::scale_search_stride); 1 reads all ranks.
  size_t scale_search_stride = 1;
};
struct EncoderState {
  const TieredQPanels& fused_panels;
  const std::vector<double>& centroid_projections;
  const std::vector<double>& half_norms;
  size_t projection_stride() const { return centroid_projections.size()/half_norms.size(); }
};
// Owned encoder-only state derived from an immutable model; serving never reads it.
struct EncoderData {
  TieredQPanels fused_panels;
  std::vector<double> centroid_projections, half_norms, centroid_mean_dots;
  std::unique_ptr<ScaleGridCodebooks> codebooks;
  size_t projection_stride() const { return centroid_projections.size()/half_norms.size(); }
  size_t bytes() const {
    return fused_panels.data.capacity()*sizeof(float)+
        (centroid_projections.capacity()+half_norms.capacity()+centroid_mean_dots.capacity())*sizeof(double);
  }
};
// Builds EncoderData on first use and keeps it; copies of one model share the instance.
class LazyEncoder {
 public:
  template<class Build> const EncoderData& get(Build build) {
    std::call_once(once_,[&] { data_=build(); ready_.store(true,std::memory_order_release); });
    return data_;
  }
  size_t bytes() const { return sizeof(*this)+(ready_.load(std::memory_order_acquire) ? data_.bytes() : 0); }
 private:
  std::once_flag once_;
  std::atomic<bool> ready_{false};
  EncoderData data_;
};
// The ranks a strided scale search reads, as a compact model: every stride-th rank of each tier, at least one per tier,
// so every bit width keeps a say in the scale. Empty for stride 1.
struct ScaleSearchSample {
  std::vector<size_t> ranks;
  std::vector<TieredQTier> tiers;
  std::vector<float> sigma, sigma_sq, z_f, v_sigma_f;
  std::vector<double> v, z;
  explicit ScaleSearchSample(const EncodingModel& model) {
    if (model.scale_search_stride<=1) return;
    for (const auto& tier:model.tiers) {
      auto sampled=tier; sampled.start=uint32_t(ranks.size()); sampled.dimensions=0;
      for (size_t j=0;j<tier.dimensions;j+=model.scale_search_stride) {
        const float s=model.sigma[tier.start+j];
        ranks.push_back(tier.start+j); sigma.push_back(s); sigma_sq.push_back(s*s); ++sampled.dimensions;
      }
      tiers.push_back(sampled);
    }
    v.resize(ranks.size()); z.resize(ranks.size());
    z_f.resize(ranks.size()); v_sigma_f.resize(ranks.size());
  }
  bool empty() const { return ranks.empty(); }
};
struct EncodingWorkspace {
  std::vector<double> v, z, chosen, inv_sigma;
  std::vector<uint32_t> chosen_codes;
  std::vector<float> z_f, v_sigma_f, sigma_sq_f;
  std::vector<size_t> varying_1bit;
  std::optional<ScaleGridCodebooks> owned_books;
  const ScaleGridCodebooks* books = nullptr;
  // Direct views kept for FP64 grid-kernel parity tests (test_tieredq_model.cpp).
  const std::array<std::vector<double>,widest_fine_code_bits+1>& thresholds;
  const std::array<std::array<double,16>,5>& small_levels;
  ScaleSearchSample sample;

  explicit EncodingWorkspace(const EncodingModel& model, const ScaleGridCodebooks* shared_books=nullptr)
      : v(model.sigma.size()), z(v.size()), chosen(v.size()), inv_sigma(v.size()), chosen_codes(v.size()),
        z_f(v.size()), v_sigma_f(v.size()), sigma_sq_f(v.size()),
        owned_books(shared_books ? std::nullopt : std::optional<ScaleGridCodebooks>(std::in_place, model.levels, model.tiers)),
        books(shared_books ? shared_books : &*owned_books),
        thresholds(books->thresholds_f64), small_levels(books->small_levels_f64),
        sample(model) {
    for (size_t r=0;r<model.sigma.size();++r) {
      inv_sigma[r]=1.0/double(model.sigma[r]);
      sigma_sq_f[r]=model.sigma[r]*model.sigma[r];
    }
    varying_1bit.reserve(16);
  }
};
// Coarse-to-fine search over the fixed grid: every coarse_grid_stride-th point plus the last, then the points within
// fine_grid_radius of the coarse winner (14 of 49 scores). On DBpedia-OpenAI-100k, landmark-nomic, GloVe and SIFT
// FP32 SIMD matches FP64 recall@10 while evaluating 8 scales/pass on AVX2 and 16 on AVX-512 (#69).
constexpr size_t coarse_grid_stride=7,fine_grid_radius=3;
static_assert((scale_grid_points-1)/coarse_grid_stride+2<=scale_grid_f32_lanes,"coarse grid fits one batch");
static_assert(2*fine_grid_radius<=scale_grid_f32_lanes,"fine grid fits one batch");
struct GridChoice { double energy=-INFINITY, dot=0; size_t point=0; };

inline void score_grid_points_f32(const std::vector<TieredQTier>& tiers,const std::vector<std::vector<float>>& levels,
                                  const ScaleGridRowF32& row,TieredQKernel kernel,
                                  const std::array<size_t,scale_grid_f32_lanes>& points,size_t count,
                                  float const_dot,float const_norm,GridChoice& choice) {
  std::array<float,scale_grid_f32_lanes> scales{},dots{},norms{};
  for (size_t i=0;i<scale_grid_f32_lanes;++i) scales[i]=float(scale_grid()[points[std::min(i,count-1)]]);
  scale_grid_terms_f32(tiers,levels,row,dots.data(),norms.data(),kernel,scales.data(),count);
  for (size_t i=0;i<count;++i) {
    const double d=double(dots[i])+double(const_dot);
    const double n=double(norms[i])+double(const_norm);
    const double energy=d*d/std::max(n,1e-30);
    if (energy>choice.energy || (energy==choice.energy && points[i]<choice.point))
      choice={energy,d,points[i]};
  }
}

// Coarse-to-fine search over the fixed 49-point grid: every 7th point plus the last (8 points, 1 AVX2 FP32 pass),
// then the ±3 neighbours of the coarse winner (≤6 points, 1 AVX2 FP32 pass). Preserves full 1-step resolution across
// [0.5, 2.0] with zero recall@10 loss across all bit widths and datasets (#69).
inline GridChoice coarse_to_fine_grid_f32(const std::vector<TieredQTier>& tiers,const std::vector<std::vector<float>>& levels,
                                          const ScaleGridCodebooks& books,const float* z_f,const float* v_sigma_f,
                                          const float* sigma_sq_f,std::vector<size_t>& varying_1bit,TieredQKernel kernel) {
  float const_dot=0.0f,const_norm=0.0f;
  const float min_scale=float(scale_grid()[0]),max_scale=float(scale_grid()[scale_grid_points-1]);
  factor_invariant_1bit(tiers,levels,books,z_f,v_sigma_f,sigma_sq_f,min_scale,max_scale,const_dot,const_norm,varying_1bit);
  const ScaleGridRowF32 row{z_f,v_sigma_f,sigma_sq_f,&books,&varying_1bit};
  GridChoice choice;
  std::array<size_t,scale_grid_f32_lanes> points{};
  size_t count=0;
  for (size_t point=0;point<scale_grid_points;point+=coarse_grid_stride) points[count++]=point;
  if (points[count-1]!=scale_grid_points-1) points[count++]=scale_grid_points-1;
  score_grid_points_f32(tiers,levels,row,kernel,points,count,const_dot,const_norm,choice);
  const size_t center=choice.point;
  count=0;
  for (size_t offset=1;offset<=fine_grid_radius;++offset) {
    if (center>=offset) points[count++]=center-offset;
    if (center+offset<scale_grid_points) points[count++]=center+offset;
  }
  if (count) score_grid_points_f32(tiers,levels,row,kernel,points,count,const_dot,const_norm,choice);
  return choice;
}

inline double scale_grid_search(const EncodingModel& model,double rms,EncodingWorkspace& work,
                              TieredQKernel kernel=TieredQKernel::automatic,
                              const double* shift=nullptr,double* decoded_chosen_out=nullptr) {
  const size_t m=work.z.size();
  const double inv_rms=1.0/rms;
  for (size_t r=0;r<m;++r) {
    work.z[r]*=inv_rms;
    work.z_f[r]=float(work.z[r]);
    work.v_sigma_f[r]=float(work.v[r]*double(model.sigma[r]));
  }
  auto& sample=work.sample;
  GridChoice choice;
  if (sample.empty()) {
    choice=coarse_to_fine_grid_f32(model.tiers,model.levels,*work.books,
                                   work.z_f.data(),work.v_sigma_f.data(),work.sigma_sq_f.data(),
                                   work.varying_1bit,kernel);
  } else {
    for (size_t i=0;i<sample.ranks.size();++i) {
      const size_t r=sample.ranks[i];
      sample.z_f[i]=work.z_f[r];
      sample.v_sigma_f[i]=work.v_sigma_f[r];
    }
    choice=coarse_to_fine_grid_f32(sample.tiers,model.levels,*work.books,
                                   sample.z_f.data(),sample.v_sigma_f.data(),sample.sigma_sq.data(),
                                   work.varying_1bit,kernel);
  }
  const double scale=scale_grid()[choice.point];
  // Final quantization and stored-factor dot stay in exact FP64 (O(1)-bucketed for wide tiers).
  return quantize_final_exact(model.tiers,model.levels,model.sigma,*work.books,
                              work.v.data(),work.z.data(),scale,work.chosen_codes.data(),
                              shift ? nullptr : work.chosen.data(),shift,decoded_chosen_out);
}

inline void quantize_row(const EncodingModel& model,const Layout& layout,const double* projection,
                             size_t cid,uint8_t* doc,EncodingWorkspace& work,TieredQKernel kernel) {
  const size_t m=model.sigma.size();
  double square=0,numerator=0;
  for (size_t r=0;r<m;++r) {
    work.v[r]=projection[r]-model.mean[r];
    work.z[r]=work.v[r]/model.sigma[r];
    square+=work.z[r]*work.z[r]; numerator+=work.v[r]*work.v[r];
  }
  const double rms=std::sqrt(square/m)+1e-30;
  const double best_dot=scale_grid_search(model,rms,work,kernel);
  std::fill_n(doc,layout.code_bytes+layout.metadata_bytes(),0); doc[layout.centroid_offset()]=uint8_t(cid);
  for (const auto& tier:model.tiers) for (size_t j=0;j<tier.dimensions;++j)
    write_code(doc,tier.bit_offset+j*tier.bits,tier.bits,work.chosen_codes[tier.start+j]);
  layout.store_half(doc,layout.factor_offset(),std::fabs(best_dot)>1e-12 ? numerator/best_dot : 0);
  const double factor=layout.factor(doc);
  for (size_t r=0;r<m;++r) work.chosen[r]=model.mean[r]+factor*work.chosen[r];
}

// Quantizes one row whose fused projection and centroid dots have already been computed in FP32 or FP64.
template<class Dot>
inline void finish_encoded_row(const EncodingModel& model,const Layout& layout,const float* row,const Dot* row_dots,
                               const double* centroid_projections,size_t projection_stride,
                               const double* half_norms,const double* centroid_mean_dots,size_t num_centroids,
                               uint8_t* doc,float* correction_out,EncodingWorkspace& work,TieredQKernel kernel) {
  const size_t d=model.dimensions,m=model.sigma.size();
  size_t cid=0; double best=INFINITY;
  for (size_t c=0;c<num_centroids;++c) {
    const double distance=half_norms[c]-double(row_dots[m+c]);
    if (distance<best) { best=distance; cid=c; }
  }
  const double* shift=centroid_projections+cid*projection_stride;
  double square=0,numerator=0;
  for (size_t r=0;r<m;++r) {
    const double v=(double(row_dots[r])-shift[r])-double(model.mean[r]);
    const double z=v*work.inv_sigma[r];
    work.v[r]=v; work.z[r]=z;
    square+=z*z; numerator+=v*v;
  }
  const double rms=std::sqrt(square/m)+1e-30;
  double decoded_chosen=0;
  const double best_dot=scale_grid_search(model,rms,work,kernel,shift,&decoded_chosen);
  // Pack sequential tier codes 32 bits at a time instead of per-code byte read-modify-writes.
  uint64_t bitbuf=0;
  unsigned bitlen=0;
  size_t byte_pos=0,expected_bit=0;
  bool sequential=true;
  for (const auto& tier:model.tiers) {
    if (tier.bit_offset!=expected_bit) { sequential=false; break; }
    expected_bit+=size_t(tier.dimensions)*tier.bits;
  }
  if (sequential) {
    for (const auto& tier:model.tiers) {
      const unsigned b=tier.bits;
      const uint32_t* codes=work.chosen_codes.data()+tier.start;
      for (size_t j=0;j<tier.dimensions;++j) {
        bitbuf|=uint64_t(codes[j])<<bitlen;
        bitlen+=b;
        if (bitlen>=32) {
          std::memcpy(doc+byte_pos,&bitbuf,4);
          byte_pos+=4;
          bitbuf>>=32;
          bitlen-=32;
        }
      }
    }
    while (bitlen>0) {
      doc[byte_pos++]=uint8_t(bitbuf&0xffu);
      bitbuf>>=8;
      bitlen=bitlen>=8 ? bitlen-8 : 0;
    }
    while (byte_pos<layout.code_bytes) doc[byte_pos++]=0;
  } else {
    std::fill_n(doc,layout.code_bytes,uint8_t(0));
    for (const auto& tier:model.tiers) for (size_t j=0;j<tier.dimensions;++j)
      write_code(doc,tier.bit_offset+j*tier.bits,tier.bits,work.chosen_codes[tier.start+j]);
  }
  doc[layout.centroid_offset()]=uint8_t(cid);
  layout.store_half(doc,layout.factor_offset(),std::fabs(best_dot)>1e-12 ? numerator/best_dot : 0);
  const double factor=layout.factor(doc);
  const double decoded=(centroid_mean_dots ? centroid_mean_dots[cid] : [&] {
    double s=0; for (size_t r=0;r<m;++r) s+=double(model.mean[r])*shift[r]; return s;
  }())+factor*decoded_chosen;
  // Use the already-computed <x, c> - |c|^2 when well-conditioned; fall back to (x - c) . c near cancellation.
  const double c_norm_sq=2.0*half_norms[cid];
  const double approx_exact=double(row_dots[m+cid])-c_norm_sq;
  double exact=approx_exact;
  if (!std::isfinite(approx_exact) || std::fabs(approx_exact)<=1e-3*c_norm_sq) {
    const float* center=model.centroids.data()+cid*d;
    exact=0;
    for (size_t j=0;j<d;++j) exact+=(double(row[j])-center[j])*center[j];
  }
  layout.store_half(doc,layout.correction_offset(),exact-decoded);
  if (correction_out) *correction_out=layout.correction(doc);
}

inline void encode_block(const EncodingModel& model,const EncoderState& encoder,const Layout& layout,const float* rows,size_t count,
                            uint8_t* output,float* corrections,TieredQKernel kernel=TieredQKernel::automatic, StageProfile* sink=nullptr) {
  StageProfile profile("tieredq_encode_worker_seconds",sink);
  const size_t d=model.dimensions,stride=layout.code_bytes+layout.metadata_bytes();
  const size_t projection_stride=encoder.projection_stride(),fused_stride=encoder.fused_panels.padded_columns();
  std::vector<float> fused(count*fused_stride);
  profile.mark("workspace");
  float_matrix(rows,count,d,encoder.fused_panels,fused.data(),fused_stride,kernel);
  const bool all_finite=std::all_of(fused.begin(),fused.end(),[](float value) { return std::isfinite(value); });
  std::vector<double> dots;
  // Finite FP32 inputs can overflow a dot product; retain the FP64 range on that rare block.
  if (!all_finite) {
    dots.resize(fused.size());
    const std::vector<double> input(rows,rows+count*d);
    ordered_matrix(input.data(),count,encoder.fused_panels,dots.data(),kernel);
  }
  profile.mark("assignment_projection");
  EncodingWorkspace work(model);
  for (size_t i=0;i<count;++i) {
    uint8_t* doc=output+i*stride;
    float* corr=corrections ? corrections+i : nullptr;
    if (all_finite)
      finish_encoded_row(model,layout,rows+i*d,fused.data()+i*fused_stride,encoder.centroid_projections.data(),
                         projection_stride,encoder.half_norms.data(),nullptr,encoder.half_norms.size(),
                         doc,corr,work,kernel);
    else
      finish_encoded_row(model,layout,rows+i*d,dots.data()+i*fused_stride,encoder.centroid_projections.data(),
                         projection_stride,encoder.half_norms.data(),nullptr,encoder.half_norms.size(),
                         doc,corr,work,kernel);
  }
  profile.mark("quantization_correction");
}
} // namespace tq::tieredq_detail
