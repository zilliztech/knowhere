// Fine tiers in fast indexes (#26, #86): splits one unified TieredQ code into a fast-scanned prefix stored in the
// nibble-lookup cache and the remaining fine bits packed into a compact side row, with zero duplicate code bytes. Each
// active prefix tier has its own conditional-expectation codebook.
// Refitted splits (IVF indexes) fit the prefix rows' factor and correction to the prefix reconstruction, so the scan
// ranks as a model of the prefix's own width would; the full code's pair moves to the end of each fine row, where
// rescoring reads it. Other splits (flat indexes) share the full code's pair between both passes.
#pragma once
#include "tieredq_fine_dots.h"
#include "tieredq/tieredq.h"
#include "tieredq_fast_rows.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_lookup_layout.h"
#include "tieredq_train_codebook.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include "tieredq_parallel.h"
#include <string>
#include <vector>

namespace tq::tieredq_detail {

// Narrow per-tier split prefixes (1-2 bits/dim) rescore a deeper shortlist so Pass 2 recovers full-code recall (#86).
constexpr size_t split_min_candidates=192;
constexpr size_t split_candidates_per_k_multiplier=4;
// High-residual prefixes (> 5% relative variance) need deeper Pass-1 shortlists at large N (#89).
constexpr double split_depth_residual_floor=0.05;
constexpr double split_depth_residual_scale=8.0;
constexpr size_t split_max_auto_candidates=1024;
// The variance a dropped residual adds to a prefix score falls with 1 / dimensions, so above this width refitted
// prefixes need fewer extra candidates (#54: Landmark, d = 768, loses no recall@10 at 192 of the 435 it scanned;
// GloVe, d = 100, still gains at 1,024). Prefixes sharing the full code's metadata keep the full depth.
constexpr size_t split_depth_reference_dimensions=128;
// Automatic prefix planner targets <= 12% residual variance and rejects/relaxes plans above 15% (#89).
constexpr double split_target_residual=0.12;
constexpr double split_max_acceptable_residual=0.15;
// Prefix budget cap (2/3 of total code bits) allows 3-bit-dominated models to use a 2-bit/dim prefix (#89).
constexpr uint32_t split_prefix_cap_num=2,split_prefix_cap_den=3;
// Batch rescoring decodes the distinct candidates of this many queries at a time (bounding its row buffer), in pieces
// of consecutive documents.
constexpr size_t fine_rescore_query_chunk=1024,fine_decode_docs=256;
// Readers of fine rows and rescored prefix rows may load 8 bytes from any field's first byte.
constexpr size_t fine_read_slack=sizeof(uint64_t);
inline uint32_t read_field(const uint8_t* data,uint32_t offset,uint32_t mask) {
  uint64_t window; std::memcpy(&window,data+offset/CHAR_BIT,sizeof(window));
  return uint32_t(window>>(offset%CHAR_BIT))&mask;
}

struct PrefixBookStats {
  std::vector<float> levels;
  double distortion = 1.0;
};

// Exact unit-Gaussian conditional expectation E[Z | code >> (b - p) = c] and distortion of the top p bits of any
// sorted b-bit codebook. Works unchanged on Lloyd-Max, additive, or refined codebooks.
inline PrefixBookStats prefix_book_from_levels(const std::vector<float>& full_levels,uint32_t prefix_bits) {
  if (!prefix_bits) return {{},1.0};
  const size_t full_size=full_levels.size();
  const size_t prefix_size=size_t(1)<<prefix_bits;
  if (prefix_size>=full_size) return {full_levels,distortion(full_levels)};
  const size_t sub=full_size/prefix_size;
  PrefixBookStats out;
  out.levels.resize(prefix_size);
  double dist=0.0;
  for (size_t cp=0;cp<prefix_size;++cp) {
    const size_t lo_idx=cp*sub,hi_idx=(cp+1)*sub;
    const double lo=lo_idx ? 0.5*(double(full_levels[lo_idx-1])+double(full_levels[lo_idx])) : -INFINITY;
    const double hi=hi_idx<full_size ? 0.5*(double(full_levels[hi_idx-1])+double(full_levels[hi_idx])) : INFINITY;
    const double mass=cdf(hi)-cdf(lo);
    const double first=pdf(lo)-pdf(hi);
    const double mu=mass>1e-15 ? first/mass : 0.5*(double(full_levels[lo_idx])+double(full_levels[hi_idx-1]));
    out.levels[cp]=float(mu);
    dist+=mass+xpdf(lo)-xpdf(hi)-2.0*mu*first+mu*mu*mass;
  }
  out.distortion=std::max(0.0,dist);
  return out;
}

struct FastFine {
  // One model tier or sub-tier: its prefix field in prefix rows (prefix_bits may be 0 for tail tiers) and fine field in fine rows.
  struct SplitPiece { uint32_t model_tier, dimensions, prefix_bits; };
  struct Tier {
    uint32_t start, dimensions, bits, prefix_bits, prefix_offset, fine_bits, fine_offset;
    uint32_t source_offset = 0;
  };
  TieredQ prefix;              // the scan's model view
  std::vector<Tier> tiers;
  size_t fine_bytes = 0;       // per document
  // Prefix-row decoding tables of the prefix view's fast storage geometry, which the model alone determines.
  std::shared_ptr<const FastRowReader> reader;
  // Per-prefix-tier conditional-expectation codebooks for narrow splits.
  std::vector<std::vector<float>> prefix_books;
  double prefix_residual = 0.0;
  bool refitted = false;       // refitted prefix metadata; fine rows end with the full code's factor and correction

  static constexpr size_t full_metadata_bytes=2*sizeof(uint16_t);
  size_t fine_row_bytes() const { return fine_bytes+(refitted ? full_metadata_bytes : 0); }
  // The full code's metadata, laid out as in a payload row: at the end of a refitted fine row, else in the prefix row.
  const uint8_t* full_metadata(const uint8_t* prefix_row,const uint8_t* fine_row) const {
    return refitted ? fine_row+fine_bytes : prefix_row+Layout{prefix.code_bytes()}.factor_offset();
  }
  static float full_factor(const uint8_t* metadata) { return half_decode(uint16_t(metadata[0]|metadata[1]<<8)); }
  static float full_correction(const uint8_t* metadata) { return half_decode(uint16_t(metadata[2]|metadata[3]<<8)); }

  // Per-coordinate state for refitting: centroid projections (centroids x stride) and the ranks' scales.
  struct PrefixRefit {
    const std::vector<std::vector<float>>& levels;
    const std::vector<float>& sigma;
    const std::vector<double>& centroid_projections;
    size_t stride;
  };

  static size_t candidate_depth_for(size_t k,size_t documents,double residual,
                                    size_t dimensions=split_depth_reference_dimensions) {
    size_t depth=std::max(split_min_candidates,k*split_candidates_per_k_multiplier);
    if (residual>split_depth_residual_floor && documents>depth) {
      const double excess=residual-split_depth_residual_floor;
      const double narrowing=std::min(1.0,double(split_depth_reference_dimensions)/double(dimensions));
      const double scaled=std::sqrt(double(documents))*excess*split_depth_residual_scale*narrowing;
      const size_t adaptive=std::min(split_max_auto_candidates,size_t(std::ceil(scaled)));
      depth=std::max(depth,adaptive);
    }
    return std::min(documents,depth);
  }

  size_t candidate_depth(size_t k,size_t documents) const {
    return candidate_depth_for(k,documents,prefix_residual,
                               refitted ? prefix.config().dimensions : split_depth_reference_dimensions);
  }

  static double compute_prefix_residual(const std::vector<Tier>& tiers,
                                        const std::vector<std::vector<float>>& full_levels,
                                        const std::vector<float>& sigma) {
    double v_total=0.0,v_full=0.0,v_prefix=0.0;
    for (const auto& t:tiers) {
      double sum_sq=0.0;
      for (uint32_t j=0;j<t.dimensions;++j) {
        const double s=sigma[t.start+j];
        sum_sq+=s*s;
      }
      const auto& book=full_levels[t.bits];
      const double full_d=distortion(book);
      const double pref_d=t.prefix_bits ? prefix_book_from_levels(book,t.prefix_bits).distortion : 1.0;
      v_total+=sum_sq;
      v_full+=sum_sq*full_d;
      v_prefix+=sum_sq*pref_d;
    }
    return v_total>0.0 ? std::max(0.0,(v_prefix-v_full)/v_total) : 0.0;
  }

  static std::vector<Tier> layout_per_tier(const std::vector<TieredQTier>& model_tiers,
                                           const std::vector<uint32_t>& prefix_bits_per_tier,size_t& fine_bytes) {
    std::vector<Tier> tiers; uint32_t prefix_offset=0,fine_offset=0;
    for (size_t i=0;i<model_tiers.size();++i) {
      const auto& t=model_tiers[i];
      const uint32_t pbits=prefix_bits_per_tier[i],fbits=t.bits-pbits;
      tiers.push_back({t.start,t.dimensions,t.bits,pbits,prefix_offset,fbits,fine_offset,t.bit_offset});
      prefix_offset+=t.dimensions*pbits; fine_offset+=t.dimensions*fbits;
    }
    fine_bytes=(fine_offset+CHAR_BIT-1)/CHAR_BIT;
    return tiers;
  }

  static std::vector<Tier> layout_pieces(const std::vector<TieredQTier>& model_tiers,
                                         const std::vector<SplitPiece>& pieces,size_t& fine_bytes) {
    std::vector<uint32_t> consumed(model_tiers.size(),0);
    std::vector<Tier> tiers;
    uint32_t prefix_offset=0,fine_offset=0;
    for (const auto& sp:pieces) {
      if (sp.model_tier>=model_tiers.size() || !sp.dimensions) bad("invalid split piece");
      const auto& parent=model_tiers[sp.model_tier];
      const uint32_t off=consumed[sp.model_tier];
      if (sp.dimensions>parent.dimensions-off || sp.prefix_bits>parent.bits) bad("invalid split extent");
      consumed[sp.model_tier]+=sp.dimensions;
      const uint32_t fine_bits=parent.bits-sp.prefix_bits;
      tiers.push_back({parent.start+off,sp.dimensions,parent.bits,sp.prefix_bits,prefix_offset,
                       fine_bits,fine_offset,parent.bit_offset+off*parent.bits});
      prefix_offset+=sp.dimensions*sp.prefix_bits;
      fine_offset+=sp.dimensions*fine_bits;
    }
    fine_bytes=(fine_offset+CHAR_BIT-1)/CHAR_BIT;
    return tiers;
  }

  static std::vector<SplitPiece> plan_split_pieces(const std::vector<TieredQTier>& model_tiers,
      const std::vector<std::vector<float>>& levels,const std::vector<float>& sigma,
      const TieredQConfig& config,bool has_query_decoder,uint32_t target_prefix_bits=0,uint32_t max_prefix_width=0) {
    std::vector<SplitPiece> pieces;
    const auto widths=plan_split_prefix(model_tiers,levels,sigma,config,has_query_decoder,
                                        target_prefix_bits,max_prefix_width,&pieces);
    if (pieces.empty()) {
      for (size_t i=0;i<widths.size();++i)
        pieces.push_back({uint32_t(i),model_tiers[i].dimensions,widths[i]});
    }
    return pieces;
  }

  // Spectrum-adaptive RD planner for zero-extra-RAM two-stage nibble splitting (#86).
  // Assigns p_t in {0, 1, 2, 4} (monotonically non-increasing across tiers) using exact conditional-expectation
  // distortion of the model's unmodified codebooks. Returns empty when 1-pass scanning is already preferred.
  static std::vector<uint32_t> plan_split_prefix(const std::vector<TieredQTier>& model_tiers,
                                                 const std::vector<std::vector<float>>& levels,
                                                 const std::vector<float>& sigma,
                                                 const TieredQConfig& config,
                                                 bool has_query_decoder,uint32_t target_prefix_bits=0,
                                                 uint32_t max_prefix_width=0,
                                                 std::vector<SplitPiece>* pieces=nullptr) {
    if (model_tiers.empty()) return {};
    uint64_t realized=0;
    for (const auto& t:model_tiers) realized+=uint64_t(t.dimensions)*t.bits;
    if (target_prefix_bits>=realized) return {};
    const bool needs_lookup=!fast_lookup_supported(model_tiers);
    const uint32_t model_dims=uint32_t(config.dimensions+(config.metric==TieredQMetric::l2 ? 1 : 0));
    if (!target_prefix_bits && !needs_lookup) {
      if (!config.fine_tiers || config.target_mode==TieredQIndexMode::full || has_query_decoder) return {};
      if (sigma.size()<16 || config.code_bits<64) return {};
      if (config.code_bits<512u || config.code_bits<=2*model_dims) return {};
    }

    const size_t ntiers=model_tiers.size();
    const double power=config.metric!=TieredQMetric::l2 && target_prefix_bits>=model_dims && target_prefix_bits ? 1.5 : 1.0;
    std::vector<double> tier_weight(ntiers);
    std::vector<double> tier_var(ntiers,0.0);
    std::vector<std::array<double,5>> dist(ntiers);
    std::vector<double> full_dist(ntiers,0.0);
    double v_total=0.0,v_full=0.0;
    for (size_t i=0;i<ntiers;++i) {
      const auto& t=model_tiers[i];
      double sum_sq=0.0;
      for (uint32_t j=0;j<t.dimensions;++j) {
        const double s=sigma[t.start+j];
        sum_sq+=s*s;
      }
      tier_var[i]=sum_sq/double(t.dimensions);
      tier_weight[i]=target_prefix_bits ? std::pow(std::max(0.0,tier_var[i]),power) : tier_var[i];
      const auto& book=levels[t.bits];
      full_dist[i]=distortion(book);
      dist[i][0]=1.0;
      dist[i][1]=prefix_book_from_levels(book,std::min<uint32_t>(1u,t.bits)).distortion;
      dist[i][2]=t.bits>=2 ? prefix_book_from_levels(book,2u).distortion : dist[i][1];
      dist[i][3]=dist[i][2];
      dist[i][4]=t.bits>=4 ? prefix_book_from_levels(book,4u).distortion : dist[i][2];
      v_total+=double(t.dimensions)*tier_var[i];
      v_full+=double(t.dimensions)*tier_var[i]*full_dist[i];
    }

    // Target relative residual variance:
    // - Steep spectra (DBPedia-1536, Landmark-768, SIFT-128) stop near 1.0-1.5 b/d;
    // - Flat spectra (GloVe-100) spread ~2.0 b/d across all coordinates.
    const uint32_t total_bits=uint32_t(realized);
    const uint32_t min_prefix_bits=std::min<uint32_t>(
        total_bits,std::max<uint32_t>(model_dims,std::min<uint32_t>(192u,total_bits*3/5)));
    const uint32_t hard_cap_bits=std::max<uint32_t>(
        min_prefix_bits,uint32_t(uint64_t(total_bits)*split_prefix_cap_num/split_prefix_cap_den));

    std::vector<uint32_t> p(ntiers,0);
    uint32_t used=0;
    double v_cur=v_total;
    auto next_width=[](uint32_t cur,uint32_t cap) -> uint32_t {
      if (cur==0) return cap>=1 ? 1u : 0u;
      if (cur==1) return cap>=2 ? 2u : 0u;
      if (cur==2) return cap>=4 ? 4u : 0u;
      return 0u;
    };
    const uint32_t width_cap=target_prefix_bits && max_prefix_width ?
        std::min<uint32_t>(max_prefix_width,lookup_code_bits) : lookup_code_bits;
    auto gain_per_bit=[&](size_t i,uint32_t nxt) {
      return tier_weight[i]*(dist[i][p[i]]-dist[i][nxt])/double(nxt-p[i]);
    };
    auto current_rel=[&]() { return v_total>0 ? (v_cur-v_full)/v_total : 0.0; };
    auto run_greedy=[&](uint32_t cap_bits) {
      while (true) {
        if (!target_prefix_bits && current_rel()<=split_target_residual && used>=min_prefix_bits) break;
        size_t best_i=ntiers;
        double best_gain=-1.0;
        uint32_t best_next=0;
        for (size_t i=0;i<ntiers;++i) {
          if (!p[i] && i>0 && !p[i-1]) continue;
          const uint32_t cap=std::min<uint32_t>(width_cap,model_tiers[i].bits);
          const uint32_t nxt=next_width(p[i],cap);
          if (!nxt) continue;
          // Automatic splits enforce monotonically non-increasing prefix widths so wide tiers cannot be bypassed.
          if (!target_prefix_bits && i>0 && nxt>p[i-1]) continue;
          const uint32_t step_bits=model_tiers[i].dimensions*(nxt-p[i]);
          if (uint64_t(used)+step_bits>=realized) continue;
          if (target_prefix_bits) {
            if (step_bits>target_prefix_bits-used) continue;
          } else if (used>=model_dims && used+step_bits>cap_bits) continue;
          const double gain=gain_per_bit(i,nxt);
          if (gain>best_gain) { best_gain=gain; best_i=i; best_next=nxt; }
        }
        if (best_i==ntiers || (!target_prefix_bits && best_gain<=0.0)) break;
        const uint32_t d=model_tiers[best_i].dimensions;
        v_cur-=double(d)*tier_var[best_i]*(dist[best_i][p[best_i]]-dist[best_i][best_next]);
        used+=d*(best_next-p[best_i]);
        p[best_i]=best_next;
      }
    };
    run_greedy(hard_cap_bits);
    if (!target_prefix_bits && needs_lookup && current_rel()>split_max_acceptable_residual)
      run_greedy(uint32_t(realized-1));
    if (target_prefix_bits) {
      const uint64_t rem=std::min<uint64_t>(target_prefix_bits-used,realized-1-used);
      size_t split_i=ntiers;
      uint32_t split_next=0,k_up=0;
      if (pieces && rem) {
        double best_gain=-1.0;
        for (size_t i=0;i<ntiers;++i) {
          if (i && !p[i-1]) continue;
          const uint32_t nxt=next_width(p[i],std::min(width_cap,model_tiers[i].bits));
          if (!nxt) continue;
          const double gain=gain_per_bit(i,nxt);
          if (gain>best_gain) {
            best_gain=gain;
            split_i=i;
            split_next=nxt;
          }
        }
        if (split_i<ntiers) {
          const uint32_t delta=split_next-p[split_i];
          k_up=uint32_t(std::min<uint64_t>(rem/delta,model_tiers[split_i].dimensions-1));
          const uint32_t align=split_next==1 ? 4u : split_next==2 ? 2u : 1u;
          if (used && k_up>=align) k_up-=k_up%align;
          const size_t active_after=1+std::count_if(p.begin(),p.end(),[](uint32_t w) { return w>0; });
          if (active_after<=widest_fine_code_bits || !p.back()) used+=k_up*delta;
          else k_up=0;
        }
      }
      if (!used && pieces && model_tiers.front().bits && width_cap && realized>1) {
        split_i=0;
        split_next=k_up=used=1;
      }
      if (k_up) {
        for (size_t i=0;i<ntiers;++i) {
          const uint32_t leading=i==split_i ? k_up : 0;
          if (leading) pieces->push_back({uint32_t(i),leading,split_next});
          if (leading<model_tiers[i].dimensions)
            pieces->push_back({uint32_t(i),model_tiers[i].dimensions-leading,p[i]});
        }
        return {};
      }
      if (used && used<realized) return p;
      return {};
    }
    if (needs_lookup && !used) {
      p[0]=std::min<uint32_t>(lookup_code_bits,model_tiers[0].bits);
      used=model_tiers[0].dimensions*p[0];
    }
    if (!used || used>=realized) return {};
    // Enforce contiguous leading active ranks (p_t > 0 must precede p_t == 0).
    bool seen_zero=false;
    for (size_t i=0;i<ntiers;++i) {
      if (!p[i]) seen_zero=true;
      else if (seen_zero) return {};
    }
    if (!target_prefix_bits && !needs_lookup &&
        (current_rel()>split_max_acceptable_residual ||
         uint64_t(used)*split_prefix_cap_den>uint64_t(total_bits)*split_prefix_cap_num)) return {};
    return p;
  }

  // Loaded fine rows leave every bit past the last fine field zero and hold finite metadata.
  void validate_fine_rows(const uint8_t* rows,size_t count) const {
    const auto& last=tiers.back();
    const uint32_t used=(last.fine_offset+last.dimensions*last.fine_bits)%CHAR_BIT;
    for (size_t i=0;i<count;++i) {
      const uint8_t* metadata=rows+i*fine_row_bytes()+fine_bytes;
      if (used && metadata[-1]>>used) bad("nonzero fine-row padding");
      if (refitted && (!std::isfinite(full_factor(metadata)) || !std::isfinite(full_correction(metadata))))
        bad("nonfinite fine-row metadata");
    }
  }
  static std::vector<TieredQTier> prefix_tiers(const std::vector<Tier>& tiers) {
    std::vector<TieredQTier> out;
    for (const auto& t:tiers) {
      if (!t.prefix_bits) continue;
      out.push_back({t.start,t.dimensions,t.prefix_bits,0,t.prefix_offset});
    }
    return out;
  }

  static std::vector<std::vector<float>> build_prefix_books(const std::vector<Tier>& tiers,
                                                            const std::vector<std::vector<float>>& full_levels) {
    std::vector<std::vector<float>> books;
    for (const auto& t:tiers) {
      if (!t.prefix_bits) continue;
      books.push_back(prefix_book_from_levels(full_levels[t.bits],t.prefix_bits).levels);
    }
    return books;
  }

  // Copies total_bits starting at src_bit into zeroed dst starting at dst_bit (used for contiguous non-fine tiers).
  static void copy_bit_range(const uint8_t* src, size_t src_bit, uint8_t* dst, size_t dst_bit, size_t total_bits) {
    if (!total_bits) return;
    if ((src_bit & 7) == 0 && (dst_bit & 7) == 0) {
      const size_t full_bytes = total_bits >> 3, rem = total_bits & 7;
      if (full_bytes) std::memcpy(dst + (dst_bit >> 3), src + (src_bit >> 3), full_bytes);
      if (rem) dst[(dst_bit >> 3) + full_bytes] |= uint8_t(src[(src_bit >> 3) + full_bytes] & ((1u << rem) - 1));
      return;
    }
    size_t copied = 0;
    while (copied < total_bits) {
      const size_t n = std::min<size_t>(8, total_bits - copied);
      const size_t sb = src_bit + copied, db = dst_bit + copied;
      const unsigned s_off = unsigned(sb & 7), d_off = unsigned(db & 7);
      uint32_t val = uint32_t(src[sb >> 3]) >> s_off;
      if (s_off + n > 8) val |= uint32_t(src[(sb >> 3) + 1]) << (8 - s_off);
      val &= (1u << n) - 1;
      dst[db >> 3] |= uint8_t(val << d_off);
      if (d_off + n > 8) dst[(db >> 3) + 1] |= uint8_t(val >> (8 - d_off));
      copied += n;
    }
  }

  // Replaces a prefix row's copied metadata by the pair that fits its own reconstruction. The full code stands in for
  // the row: factor' = |v|^2 / <v, v'>, and correction' keeps the score error along the centroid zero.
  void refit_metadata(const PrefixRefit& refit,const Layout& full,const uint8_t* row,const Layout& narrow,
                      uint8_t* prefix_row) const {
    const double* centroid=refit.centroid_projections.data()+size_t(row[full.centroid_offset()])*refit.stride;
    // The factor scales the ranks the prefix covers, as a codec of those ranks alone would. L2 keeps the energy of all
    // ranks: its lifted queries weigh every rank alike, and covering only the prefix lost up to 0.3 pt recall@10 on SIFT.
    const bool all_ranks=prefix.config().metric==TieredQMetric::l2;
    double energy=0,overlap=0,full_along=0,prefix_along=0;
    size_t book_index=0;
    for (const auto& t:tiers) {
      const float* book=refit.levels[t.bits].data();
      const float* prefix_book=t.prefix_bits ? prefix_books[book_index++].data() : nullptr;
      for (uint32_t j=0;j<t.dimensions;++j) {
        const uint32_t code=read_wide_code(row,t.source_offset+j*t.bits,t.bits);
        const double sigma=refit.sigma[t.start+j],shift=centroid[t.start+j];
        const double value=sigma*book[code],coarse=prefix_book ? sigma*prefix_book[code>>t.fine_bits] : 0.0;
        if (prefix_book || all_ranks) energy+=value*value;
        overlap+=value*coarse;
        full_along+=shift*value; prefix_along+=shift*coarse;
      }
    }
    if (overlap<=0) return;  // a degenerate row keeps the full code's metadata
    const double factor=full.factor(row);
    narrow.store_half(prefix_row,narrow.factor_offset(),factor*energy/overlap);
    narrow.store_half(prefix_row,narrow.correction_offset(),
                      full.correction(row)+factor*full_along-narrow.factor(prefix_row)*prefix_along);
  }

  // Full-width payload rows -> prefix payload rows (same metadata unless refit is given) and fine rows.
  void split(const TieredQ& model,const uint8_t* rows,size_t count,uint8_t* prefix_rows,uint8_t* fine_rows,
             size_t fine_stride=0,const PrefixRefit* refit=nullptr) const {
    if (!fine_stride) fine_stride=fine_row_bytes();
    if (fine_stride<fine_row_bytes()) bad("short fine stride");
    if (refitted && prefix_rows && !refit) bad("refitted prefix rows need refitted metadata");
    const Layout full_layout{model.code_bytes()},prefix_layout{prefix.code_bytes()};
    const size_t model_stride=model.bytes_per_vector(),model_code=model.code_bytes();
    const size_t prefix_stride=prefix.bytes_per_vector(),prefix_code=prefix.code_bytes();
    const size_t metadata_bytes=model_stride-model_code;
    size_t first_nonfine=tiers.size();
    for (size_t ti=0;ti<tiers.size();++ti) {
      if (!tiers[ti].fine_bits) { first_nonfine=ti; break; }
    }
    bool contiguous_nonfine=first_nonfine<tiers.size();
    size_t nonfine_bits=0;
    const size_t nonfine_src_bit=contiguous_nonfine ? tiers[first_nonfine].source_offset : 0;
    const size_t nonfine_dst_bit=contiguous_nonfine ? tiers[first_nonfine].prefix_offset : 0;
    for (size_t ti=first_nonfine;ti<tiers.size() && contiguous_nonfine;++ti) {
      if (tiers[ti].fine_bits || !tiers[ti].prefix_bits || tiers[ti].source_offset!=nonfine_src_bit+nonfine_bits ||
          tiers[ti].prefix_offset!=nonfine_dst_bit+nonfine_bits) {
        contiguous_nonfine=false;
      } else {
        nonfine_bits+=size_t(tiers[ti].dimensions)*tiers[ti].bits;
      }
    }
    const size_t per_code_tiers=contiguous_nonfine ? first_nonfine : tiers.size();
    tieredq_detail::parallel_for_chunks(count, [&](size_t chunk_begin, size_t chunk_end, size_t) {
      for (size_t i = chunk_begin; i < chunk_end; ++i) {
        const uint8_t* row=rows+i*model_stride;
        uint8_t* out=prefix_rows ? prefix_rows+i*prefix_stride : nullptr;
        uint8_t* fine=fine_rows ? fine_rows+i*fine_stride : nullptr;
        if (out) std::memset(out,0,prefix_code);
        if (fine) std::memset(fine,0,fine_stride);
        for (size_t ti=0;ti<per_code_tiers;++ti) {
          const auto& t=tiers[ti];
          const uint32_t pbits=t.prefix_bits,fmask=(1u<<t.fine_bits)-1;
          const uint32_t s_off=t.source_offset;
          if (!pbits) {
            if (fine) copy_bit_range(row,s_off,fine,t.fine_offset,size_t(t.dimensions)*t.bits);
            continue;
          }
          for (uint32_t j=0;j<t.dimensions;++j) {
            const uint32_t code=read_wide_code(row,s_off+j*t.bits,t.bits);
            if (out) write_code(out,t.prefix_offset+j*pbits,pbits,code>>t.fine_bits);
            if (fine && t.fine_bits) write_code(fine,t.fine_offset+j*t.fine_bits,t.fine_bits,code&fmask);
          }
        }
        if (out && contiguous_nonfine && nonfine_bits) copy_bit_range(row,nonfine_src_bit,out,nonfine_dst_bit,nonfine_bits);
        if (out) std::memcpy(out+prefix_code,row+model_code,metadata_bytes);
        if (out && refit) refit_metadata(*refit,full_layout,row,prefix_layout,out);
        if (fine && refitted) std::memcpy(fine+fine_bytes,row+full_layout.factor_offset(),full_metadata_bytes);
      }
    }, count>=256 ? 0 : 1);
  }

  void extract_fine(const TieredQ& model,const uint8_t* rows,size_t count,uint8_t* fine_rows,size_t fine_stride=0) const {
    split(model,rows,count,nullptr,fine_rows,fine_stride);
  }

  // Reassembles full-width model payload rows from prefix rows and fine rows (exact inverse of split).
  void join(const TieredQ& model,const uint8_t* prefix_rows,const uint8_t* fine_rows,size_t count,
            uint8_t* model_rows) const {
    const size_t model_stride=model.bytes_per_vector(),model_code=model.code_bytes();
    const size_t prefix_stride=prefix.bytes_per_vector(),prefix_code=prefix.code_bytes();
    for (size_t i=0;i<count;++i) {
      const uint8_t* row=prefix_rows+i*prefix_stride;
      const uint8_t* fine=fine_rows+i*fine_row_bytes();
      uint8_t* out=model_rows+i*model_stride;
      std::memset(out,0,model_code);
      for (size_t ti=0;ti<tiers.size();++ti) {
        const auto& t=tiers[ti];
        if (!t.prefix_bits) {
          copy_bit_range(fine,t.fine_offset,out,t.source_offset,size_t(t.dimensions)*t.bits);
          continue;
        }
        for (uint32_t j=0;j<t.dimensions;++j) {
          const uint32_t hi=read_wide_code(row,t.prefix_offset+j*t.prefix_bits,t.prefix_bits);
          const uint32_t lo=t.fine_bits ? read_wide_code(fine,t.fine_offset+j*t.fine_bits,t.fine_bits) : 0;
          write_code(out,t.source_offset+j*t.bits,t.bits,(hi<<t.fine_bits)|lo);
        }
      }
      out[model_code]=row[prefix_code];
      std::memcpy(out+Layout{model_code}.factor_offset(),full_metadata(row,fine),full_metadata_bytes);
    }
  }

  // sum_r weights[r] * level(code_r) of one document at full width: the codec's per-row dot before its factor.
  // Both rows need fine_read_slack readable bytes past their end.
  float dot(const std::vector<std::vector<float>>& levels,const uint8_t* prefix_row,const uint8_t* fine_row,
            const float* weights) const {
    float sum=0;
    for (const auto& t:tiers) {
      const uint32_t pbits=t.prefix_bits,prefix_mask=(1u<<pbits)-1,fine_mask=(1u<<t.fine_bits)-1;
      const float* book=levels[t.bits].data(); const float* w=weights+t.start;
      if (!pbits) {
        for (uint32_t j=0;j<t.dimensions;++j) sum+=w[j]*book[read_field(fine_row,t.fine_offset+j*t.fine_bits,fine_mask)];
        continue;
      }
      if (pbits==CHAR_BIT && t.prefix_offset%CHAR_BIT==0) {
        // Byte prefixes (8-bit prefix width).
        const uint8_t* p=prefix_row+t.prefix_offset/CHAR_BIT;
        if (!t.fine_bits) { for (uint32_t j=0;j<t.dimensions;++j) sum+=w[j]*book[p[j]]; continue; }
        for (uint32_t j=0;j<t.dimensions;++j)
          sum+=w[j]*book[uint32_t(p[j])<<t.fine_bits|read_field(fine_row,t.fine_offset+j*t.fine_bits,fine_mask)];
        continue;
      }
      if (!t.fine_bits) {
        for (uint32_t j=0;j<t.dimensions;++j) sum+=w[j]*book[read_field(prefix_row,t.prefix_offset+j*pbits,prefix_mask)];
        continue;
      }
      for (uint32_t j=0;j<t.dimensions;++j)
        sum+=w[j]*book[read_field(prefix_row,t.prefix_offset+j*pbits,prefix_mask)<<t.fine_bits|
                       read_field(fine_row,t.fine_offset+j*t.fine_bits,fine_mask)];
    }
    return sum;
  }

  // dot() of `count` documents, row i given by prefix_row(i) and fine_row(i); emit(i, dot) in document order.
  template<class PrefixRow,class FineRow,class Emit>
  void for_each_dot(const std::vector<std::vector<float>>& levels,const float* weights,size_t count,
                    PrefixRow&& prefix_row,FineRow&& fine_row,Emit&& emit) const {
    size_t i=0;
    if (fine_dot_lanes_supported()) for (;i+fine_dot_lanes<=count;i+=fine_dot_lanes) {
      const uint8_t* prefix_rows[fine_dot_lanes]; const uint8_t* fine_rows[fine_dot_lanes]; float dots[fine_dot_lanes];
      for (size_t lane=0;lane<fine_dot_lanes;++lane) { prefix_rows[lane]=prefix_row(i+lane); fine_rows[lane]=fine_row(i+lane); }
      fine_dots(tiers,levels,prefix_rows,prefix.code_bytes(),fine_rows,fine_bytes,weights,dots);
      for (size_t lane=0;lane<fine_dot_lanes;++lane) emit(i+lane,dots[lane]);
    }
    for (;i<count;++i) emit(i,dot(levels,prefix_row(i),fine_row(i),weights));
  }
};

} // namespace tq::tieredq_detail
