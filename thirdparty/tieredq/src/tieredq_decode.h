// Inverse projection kernels for TieredQ::decode: x = B p for blocks of rows, one panel of output dimensions at a time.
// Each output panel gathers its slice of the row-major map (binary16 rank panels, FP32 basis rows or lift rows) into a
// cache-resident K-major FP32 panel and multiplies the whole row block by it, so no FP32 copy of the basis is ever held.
// The multiply is the encoder's row-invariant float_matrix: a row decodes to the same bits in any batch.
#pragma once
#include "tieredq_basis_panels.h"
#include "tieredq_encode_float.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tq::tieredq_detail {
// Rows sharing one gathered panel: enough to amortize the gather, few enough to keep the projected block in L2.
constexpr size_t decode_block_rows=128;
constexpr size_t decode_panel_width=TieredQPanels::PANEL;

// Codec rows to reconstruct. ids selects payload rows and the output rows they write (null: 0..count-1 in order).
struct DecodeRows {
  const uint8_t* payload;
  size_t stride,metadata_offset;
  uint32_t centroid_base;  // stored centroid id of the model's centroid 0
  const uint32_t* ids;
  size_t count;
  float* rows;
  float* offsets;  // null: not requested
  // Rows that hold a prefix of each code: their tiers and a codebook per tier (null: the model's whole codes).
  const std::vector<TieredQTier>* prefix_tiers=nullptr;
  const std::vector<std::vector<float>>* prefix_books=nullptr;
  size_t id(size_t i) const { return ids ? ids[i] : i; }
  const uint8_t* code(size_t i) const { return payload+id(i)*stride; }
  uint32_t centroid(size_t i) const { return uint32_t(code(i)[metadata_offset])-centroid_base; }
};

struct DecodeScratch {
  std::vector<float> projected;  // rows x coded ranks
  std::vector<float> panel;      // depth x decode_panel_width
  std::vector<float> products;   // rows x decode_panel_width
  std::vector<float> lifted;     // rows x model dimensions (L2 only)
  DecodeScratch(size_t rows,size_t ranks,size_t dimensions,bool lift):
    projected(rows*ranks),panel(std::max(ranks,lift ? dimensions : 0)*decode_panel_width),
    products(rows*decode_panel_width),lifted(lift ? rows*dimensions : 0) {}
};

// panel[k * width + j] = map[(first + j) * depth + k] for a row-major map.
inline void gather_map_panel(const float* map,size_t depth,size_t first,size_t live,float* panel) {
  for (size_t j=0;j<live;++j) {
    const float* row=map+(first+j)*depth;
    for (size_t k=0;k<depth;++k) panel[k*decode_panel_width+j]=row[k];
  }
}
// gather_map_panel for a binary16 basis stored as rank panels (tieredq_basis_panels.h).
inline void gather_half_basis_panel(const uint16_t* basis,size_t inputs,size_t ranks,size_t first,size_t live,float* panel) {
  float values[basis_panel_ranks];
  for (size_t rank=0;rank<ranks;rank+=basis_panel_ranks) {
    const size_t live_ranks=std::min(basis_panel_ranks,ranks-rank);
    for (size_t j=0;j<live;++j) {
      half_decode_row(basis+basis_panel_position(inputs,first+j,rank),values,basis_panel_ranks);
      for (size_t r=0;r<live_ranks;++r) panel[(rank+r)*decode_panel_width+j]=values[r];
    }
  }
}

// Multiplies input (rows x depth) by the transposed map (outputs x depth). gather(first, live, panel) fills one panel of
// outputs; emit(row, first, live, values) receives each row's slice of the product.
template<class Gather,class Emit>
void multiply_map_panels(const float* input,size_t rows,size_t depth,size_t outputs,DecodeScratch& scratch,
                         TieredQKernel kernel,Gather gather,Emit emit) {
  for (size_t first=0;first<outputs;first+=decode_panel_width) {
    const size_t live=std::min(decode_panel_width,outputs-first);
    gather(first,live,scratch.panel.data());
    panel_matrix(input,rows,depth,PanelSpan<float>{scratch.panel.data(),depth,decode_panel_width},
                 scratch.products.data(),decode_panel_width,kernel);
    for (size_t i=0;i<rows;++i) emit(i,first,live,scratch.products.data()+i*decode_panel_width);
  }
}
} // namespace tq::tieredq_detail
