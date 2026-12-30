// Scanned prefix of a given size for TieredQListBlocks: how many leading bits of each rank's code to scan.
// Widths 0..4 take unit steps, best gain first, as training allocates a codec of that size. Width 3 is what keeps the
// prefix close to such a codec: without it (widths 1, 2 and 4 only) score errors at 1 bit per dimension doubled.
// The scan kernels store 3-bit codes without padding only for one additive codebook (tieredq_lookup_layout.h), so all
// 3-bit prefixes share one, fitted to the cell means of the codes they cut.
// Not for L2, whose whitened queries weigh every rank alike: this allocation drops more ranks and lost up to 1.9 pt of
// the true top 10 among 20 candidates on GloVe at 1 bit per dimension, so L2 splits as TieredQIVFIndex does.
#pragma once
#include "tieredq_fast_fine.h"
#include "tieredq_train_codebook.h"
#include "tieredq_train_codebook_data.h"

namespace tq::tieredq_detail {
struct ListPrefix {
  std::vector<FastFine::SplitPiece> pieces;
  std::vector<std::vector<float>> books;  // of the pieces with prefix bits, in order
};

// Gaussian masses of the cells that the top prefix_bits of a sorted codebook's codes select.
inline std::vector<double> prefix_cell_masses(const std::vector<float>& levels,uint32_t prefix_bits) {
  const auto masses=gaussian_code_masses(levels);
  std::vector<double> cells(size_t(1)<<prefix_bits,0.0);
  for (size_t code=0;code<masses.size();++code) cells[code*cells.size()/masses.size()]+=masses[code];
  return cells;
}
// Least-squares additive codebook {b} U {b + delta} for the 3-bit prefix cells of tiers, weighted by their variance.
inline std::vector<float> additive_prefix_book(const std::vector<TieredQTier>& tiers,
                                               const std::vector<std::vector<float>>& levels,
                                               const std::vector<double>& variance) {
  // The sorted codes b and b + delta of the Gaussian-optimal additive codebook.
  constexpr std::array<std::array<size_t,2>,split_levels/2> pairs{{{0,1},{2,4},{3,5},{6,7}}};
  constexpr double grid=1<<20;  // sums of values on this grid are exact in float, as the kernels' split requires
  std::array<double,split_levels> mass{},mean{};
  for (size_t i=0;i<tiers.size();++i) {
    if (tiers[i].bits<split_code_bits) continue;
    const auto& book=levels[tiers[i].bits];
    const auto cells=prefix_cell_masses(book,split_code_bits);
    const auto means=prefix_book_from_levels(book,split_code_bits).levels;
    for (size_t c=0;c<split_levels;++c) {
      const double weight=variance[i]*tiers[i].dimensions*cells[c];
      mass[c]+=weight; mean[c]+=weight*means[c];
    }
  }
  if (std::any_of(mass.begin(),mass.end(),[](double m) { return !(m>0); })) return {};
  for (size_t c=0;c<split_levels;++c) mean[c]/=mass[c];
  double gap=0,total=0;
  for (const auto [low,high]:pairs) {
    const double weight=mass[low]*mass[high]/(mass[low]+mass[high]);
    gap+=weight*(mean[high]-mean[low]); total+=weight;
  }
  const double delta=std::round(gap/total*grid)/grid;
  std::vector<float> book(split_levels);
  for (const auto [low,high]:pairs) {
    const double base=(mass[low]*mean[low]+mass[high]*(mean[high]-delta))/(mass[low]+mass[high]);
    book[low]=float(std::round(base*grid)/grid); book[high]=float(std::round(base*grid)/grid+delta);
  }
  if (!std::is_sorted(book.begin(),book.end()) || !additive_three_split(book)) return {};
  return book;
}

// Mean variance of the ranks of each tier.
inline std::vector<double> tier_variances(const std::vector<TieredQTier>& tiers,const std::vector<float>& sigma) {
  std::vector<double> variance;
  for (const auto& tier:tiers) {
    double sum=0;
    for (uint32_t j=0;j<tier.dimensions;++j) sum+=double(sigma[tier.start+j])*sigma[tier.start+j];
    variance.push_back(sum/tier.dimensions);
  }
  return variance;
}
// Distortion of every prefix width (0..4) of the codebooks, by code width.
using PrefixErrors=std::array<std::array<double,lookup_code_bits+1>,widest_fine_code_bits+1>;
inline PrefixErrors prefix_errors(const std::vector<std::vector<float>>& levels,const std::vector<float>& three) {
  PrefixErrors error{};
  for (uint32_t bits=1;bits<levels.size();++bits) {
    if (levels[bits].empty()) continue;
    for (uint32_t width=0;width<=std::min(lookup_code_bits,bits);++width)
      error[bits][width]=prefix_book_from_levels(levels[bits],width).distortion;
    if (bits<split_code_bits || three.empty()) continue;
    const auto cells=prefix_cell_masses(levels[bits],split_code_bits);
    const auto means=prefix_book_from_levels(levels[bits],split_code_bits).levels;
    for (size_t c=0;c<split_levels;++c) error[bits][split_code_bits]+=cells[c]*std::pow(double(means[c])-three[c],2);
  }
  return error;
}

// At most target_bits (fewer than the code has) of stored prefix per row. Tiers are cut in rank order, so the prefix
// covers leading ranks; one tier may be cut at two widths to use up the target.
inline ListPrefix plan_list_prefix(const std::vector<TieredQTier>& tiers,const std::vector<double>& variance,
                                   const std::vector<std::vector<float>>& levels,const TieredQConfig& config,uint32_t target_bits) {
  const size_t count=tiers.size();
  const double power=target_bits>=config.dimensions ? 1.5 : 1.0;  // as training weighs ranks
  std::vector<double> weight(count);
  for (size_t i=0;i<count;++i) weight[i]=std::pow(std::max(0.0,variance[i]),power);
  const auto three=additive_prefix_book(tiers,levels,variance);
  const auto errors=prefix_errors(levels,three);

  std::vector<uint32_t> width(count,0);
  LookupWidthCounts coded{};  // ranks per width
  for (const auto& tier:tiers) coded[0]+=tier.dimensions;
  const auto stored_bits=[&](size_t raised,uint32_t ranks) {  // with `ranks` of one tier a step wider
    auto dimensions=coded;
    dimensions[width[raised]]-=ranks; dimensions[width[raised]+1]+=ranks;
    dimensions[0]=0;
    return lookup_group_bytes(lookup_group_count(dimensions,/*split=*/true))*CHAR_BIT;
  };
  size_t cut=count; uint32_t cut_ranks=0;
  while (true) {
    size_t best=count; double best_gain=0;
    for (size_t i=0;i<count;++i) {
      if (width[i]==std::min(lookup_code_bits,tiers[i].bits) || (i && !width[i-1])) continue;
      if (three.empty() && width[i]+1==split_code_bits) continue;
      const auto& error=errors[tiers[i].bits];
      const double gain=weight[i]*(error[width[i]]-error[width[i]+1]);
      if (gain>best_gain) { best_gain=gain; best=i; }
    }
    if (best==count) break;
    if (stored_bits(best,tiers[best].dimensions)<=target_bits) {
      coded[width[best]]-=tiers[best].dimensions; coded[++width[best]]+=tiers[best].dimensions;
      continue;
    }
    if (count==widest_fine_code_bits) break;  // no room for one more tier
    uint32_t ranks=tiers[best].dimensions-1;
    while (ranks && stored_bits(best,ranks)>target_bits) --ranks;
    if (ranks) { cut=best; cut_ranks=ranks; }
    break;
  }

  ListPrefix out;
  const auto add=[&](size_t tier,uint32_t ranks,uint32_t bits) {
    if (!ranks) return;
    out.pieces.push_back({uint32_t(tier),ranks,bits});
    if (bits) out.books.push_back(bits==split_code_bits ? three : prefix_book_from_levels(levels[tiers[tier].bits],bits).levels);
  };
  for (size_t i=0;i<count;++i) {
    const uint32_t raised=i==cut ? cut_ranks : 0;
    add(i,raised,width[i]+1); add(i,tiers[i].dimensions-raised,width[i]);
  }
  return out;
}

// Prepares freshly allocated tiers (one entry per rank) for a scanned prefix of target_bits: tiers end where the
// prefix changes width, so the rotation within a tier never mixes ranks it codes differently, and codebooks refine the
// best codebook of their prefix width. Tiers and codebooks stay as they are when the pieces exceed the tier limit.
inline void fit_tiers_to_prefix(const std::vector<TieredQTier>& ranks,const std::vector<double>& variance,
                                const TieredQConfig& config,std::vector<TieredQTier>& tiers,
                                std::vector<std::vector<float>>& levels) {
  std::vector<TieredQTier> pieces;
  std::vector<LookupWidthCounts> ranks_at(levels.size());  // per code width, ranks of each prefix width
  uint32_t offset=0,previous_width=0;
  for (const auto& rank:plan_list_prefix(ranks,variance,levels,config,config.prefix_bits).pieces) {
    const uint32_t bits=ranks[rank.model_tier].bits;
    ++ranks_at[bits][rank.prefix_bits];
    if (pieces.empty() || pieces.back().bits!=bits || previous_width!=rank.prefix_bits)
      pieces.push_back({rank.model_tier,0,bits,0,offset});
    ++pieces.back().dimensions; offset+=bits; previous_width=rank.prefix_bits;
  }
  if (pieces.size()>widest_fine_code_bits) return;
  tiers=std::move(pieces);
  for (uint32_t bits=2;bits<=widest_code_bits;++bits) {
    const auto& counts=ranks_at[bits];
    const auto width=uint32_t(std::max_element(counts.begin()+1,counts.end())-counts.begin());
    if (!counts[width] || width>=bits) continue;
    levels[bits]=refined_prefix_codebook(width==split_code_bits ? additive_three_codebook() : gaussian_codebooks()[width],bits-width);
  }
}
} // namespace tq::tieredq_detail
