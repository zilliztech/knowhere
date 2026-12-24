#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace knowhere::sparse::inverted {

// Find the first ID >= target at or after pos in a sorted, uncompressed posting list.
// Shared MaxScore filters often advance by just a few postings per eligible document.
inline size_t
SeekUnfilteredPosting(std::span<const uint32_t> ids, size_t pos, uint32_t target) noexcept {
    if (pos >= ids.size() || ids[pos] >= target) {
        return std::min(pos, ids.size());
    }

    constexpr size_t kScanSize = 16;
    constexpr size_t kMaxStep = 256;
    const auto* first = ids.data() + pos + 1;
    const auto* last = ids.data() + ids.size();

    // Probe the ends of successively larger ranges. Only probe complete ranges,
    // so the final fixed-size scan cannot read past the end of the list.
    for (size_t step = kScanSize; step <= kMaxStep && static_cast<size_t>(last - first) >= step; step *= 2) {
        if (first[step - 1] < target) {
            first += step;
            continue;
        }

        // Halve the range until 16 IDs remain. Counting the
        // smaller IDs in this sorted range lets the compiler vectorize the scan.
        for (size_t half = step / 2; half >= kScanSize; half /= 2) {
            if (first[half - 1] < target) {
                first += half;
            }
        }
        uint32_t offset = 0;
        for (size_t i = 0; i < kScanSize; ++i) {
            offset += first[i] < target;
        }
        return static_cast<size_t>(first - ids.data()) + offset;
    }

    // Bound the number of probes on long jumps, including sparse non-essential lists.
    return static_cast<size_t>(std::lower_bound(first, last, target) - ids.data());
}

}  // namespace knowhere::sparse::inverted
