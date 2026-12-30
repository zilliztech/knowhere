// Which lists a query of TieredQIVFIndex scans when every list is ranked.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tq::tieredq_detail {
// A search scans at least this many lists, and more until they hold this many searchable rows.
struct ProbeTarget {
  size_t lists;
  size_t rows=0;
};

// The target of a filtered search. The nearest allowed rows spread over more lists than the nearest of all rows, and
// a clustered filter leaves a query's own lists nearly empty. Asking for the rows that nprobe average lists hold, times
// the square root of the allowed share, keeps recall near that of unfiltered searches; the share itself is too few for
// clustered filters (#54).
inline ProbeTarget filtered_probes(size_t nprobe,size_t lists,size_t rows,size_t allowed) {
  const double average_list=double(rows)/double(lists),share=double(allowed)/double(rows);
  return {nprobe,std::min(allowed,size_t(std::ceil(double(nprobe)*average_list*std::sqrt(share))))};
}

// The nonempty lists of highest closeness that meet the target, or all of them; ties go to the lower list id.
inline std::vector<uint32_t> lists_to_probe(const float* closeness,const std::vector<uint32_t>& list_rows,ProbeTarget target) {
  std::vector<uint32_t> order;
  for (uint32_t list=0;list<list_rows.size();++list) if (list_rows[list]) order.push_back(list);
  const auto nearer=[&](uint32_t a,uint32_t b) {
    return closeness[a]>closeness[b] || (closeness[a]==closeness[b] && a<b);
  };
  size_t taken=0,held=0,step=std::max<size_t>(1,target.lists);
  while (taken<order.size() && (taken<target.lists || held<target.rows)) {
    const size_t sorted=std::min(order.size(),taken+step);
    std::partial_sort(order.begin()+taken,order.begin()+sorted,order.end(),nearer);
    while (taken<sorted && (taken<target.lists || held<target.rows)) held+=list_rows[order[taken++]];
    step*=2;
  }
  order.resize(taken);
  return order;
}
} // namespace tq::tieredq_detail
