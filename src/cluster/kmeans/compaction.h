// Copyright (c) KIOXIA Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace knowhere::kmeans_detail {

struct GroupBin {
    uint64_t rows = 0;
    uint32_t anchor = 0;
    std::vector<uint32_t> members;
};

template <typename Distance>
void
AbsorbUnderfilledBins(std::vector<GroupBin>& bins, uint64_t min_rows, uint64_t max_rows, Distance distance) {
    if (min_rows == 0 || bins.size() < 2) {
        return;
    }
    // A merge only consumes space. A bin with no compatible neighbor cannot
    // gain one later, so each underfilled bin needs just one pass.
    for (auto& tail : bins) {
        if (tail.rows == 0 || tail.rows >= min_rows) {
            continue;
        }
        GroupBin* target = nullptr;
        double nearest = std::numeric_limits<double>::infinity();
        for (auto& candidate : bins) {
            if (&candidate == &tail || candidate.rows == 0 || candidate.rows > max_rows - tail.rows) {
                continue;
            }
            const double d = distance(tail.anchor, candidate.anchor);
            if (d < nearest) {
                nearest = d;
                target = &candidate;
            }
        }
        if (target) {
            target->members.insert(target->members.end(), tail.members.begin(), tail.members.end());
            target->rows += tail.rows;
            tail.rows = 0;
        }
    }
    std::erase_if(bins, [](const GroupBin& bin) { return bin.rows == 0; });
}

}  // namespace knowhere::kmeans_detail
