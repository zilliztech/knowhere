// Shared query preparation for AVX2 and AVX-512 fast scans; contains no ISA-specific instructions.
#pragma once
#include "tieredq_scan_lookup_x86.h"
#include "tieredq_fast_dispatch.h"
namespace tq::tieredq_detail {
struct FastScanQueryX86 {
  FastScanLookupQuery lookup;
};

inline FastScanQueryX86 fast_scan_query_x86(const FastScanCache& cache,
    const TieredQ& codec,const float* vector) {
  FastScanQueryX86 query;
  query.lookup=codec.has_query_decoder() ? fast_lookup_query(*cache.lookup,codec.learned_query_output(vector))
                                         : prepare_fast_lookup_query(*cache.lookup,vector,FastQueryBasis::from(codec));
  return query;
}

} // namespace tq::tieredq_detail
