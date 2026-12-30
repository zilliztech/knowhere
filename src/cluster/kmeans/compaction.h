// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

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
        float nearest = std::numeric_limits<float>::max();
        for (auto& candidate : bins) {
            if (&candidate == &tail || candidate.rows == 0 || candidate.rows > max_rows - tail.rows) {
                continue;
            }
            const float d = static_cast<float>(distance(tail.anchor, candidate.anchor));
            if (target == nullptr || d < nearest) {
                nearest = d;
                target = &candidate;
            }
        }
        if (target != nullptr) {
            target->members.insert(target->members.end(), tail.members.begin(), tail.members.end());
            target->rows += tail.rows;
            tail.rows = 0;
        }
    }
    std::erase_if(bins, [](const GroupBin& bin) { return bin.rows == 0; });
}

}  // namespace knowhere::kmeans_detail
