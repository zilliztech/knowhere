#pragma once

#include <algorithm>
#include <cstdint>

#include "index/sparse/searcher/searcher.h"
#include "knowhere/bitsetview.h"

namespace knowhere::sparse::inverted {

inline constexpr float kDefaultSharedFilterThreshold = 0.999f;

inline bool
CanUseSharedFilter(const BitsetView& bitset, float threshold) {
    // Mapped IDs require scalar tests. A threshold of 1 disables sharing even when
    // a large, partially filtered bitmap rounds to a filter ratio of 1.0f.
    return threshold < 1.0f && bitset.is_bitmap() && !bitset.has_out_ids() && !bitset.empty();
}

inline bool
ShouldUseSharedFilter(const BitsetView& bitset, uint32_t rows, float threshold = kDefaultSharedFilterThreshold) {
    return rows != 0 && CanUseSharedFilter(bitset, threshold) && bitset.has_known_count() && bitset.size() == rows &&
           bitset.filter_ratio() >= threshold;
}

// A required filter clause shared by all posting lists in a query.
class SharedFilter {
 public:
    SharedFilter(const BitsetView& bitset, uint32_t max_vec_id, float threshold = kDefaultSharedFilterThreshold)
        : bounds(GetFilterBounds(bitset, max_vec_id)),
          shared(ShouldUseSharedFilter(bitset, max_vec_id, threshold)),
          bitset_(bitset) {
    }

    const FilterBounds bounds;
    const bool shared;

    template <typename IndexType>
    auto
    posting_cursor(const IndexType& index, uint32_t dim_id) const {
        return GetFilteredPostingListCursor(index, dim_id, shared ? BitsetView{} : bitset_, bounds);
    }

    uint32_t
    advance(uint32_t target) const {
        if (target >= bounds.upper_bound) {
            return bounds.upper_bound;
        }
        if (target <= bounds.lower_bound) {
            return bounds.lower_bound;
        }
        return static_cast<uint32_t>(std::min<size_t>(bitset_.next_valid_index(target), bounds.upper_bound));
    }

 private:
    BitsetView bitset_;
};

}  // namespace knowhere::sparse::inverted
