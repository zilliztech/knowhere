// Copyright (C) 2019-2024 Zilliz. All rights reserved.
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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

#include <faiss/MetricType.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/utils/Heap.h>

namespace faiss {
namespace cppcontrib {
namespace knowhere {

inline size_t
clamp_sorted_valid_ids_count(const idx_t ntotal, const int32_t* valid_ids, const size_t valid_count) {
    if (valid_count == 0 || ntotal <= 0 || valid_ids == nullptr) {
        return 0;
    }
    if (static_cast<uint64_t>(ntotal) > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return valid_count;
    }
    return static_cast<size_t>(
        std::lower_bound(valid_ids, valid_ids + valid_count, static_cast<int32_t>(ntotal)) - valid_ids);
}

// C is CMax<> or CMin<>
template<typename C, typename DistanceComputerT>
void brute_force_search_impl_selected(
    const idx_t ntotal,
    DistanceComputerT& __restrict qdis,
    const int32_t* __restrict valid_ids,
    const size_t valid_count,
    const idx_t k,
    float* __restrict distances,
    idx_t* __restrict labels
) {
    static_assert(std::is_same_v<typename C::T, float>);
    static_assert(std::is_same_v<typename C::TI, idx_t>);

    const size_t limit = clamp_sorted_valid_ids_count(ntotal, valid_ids, valid_count);
    auto max_heap = std::make_unique<std::pair<float, idx_t>[]>(k);
    idx_t n_added = 0;
    auto push_candidate = [&](const float distance, const idx_t idx) {
        if (n_added < k) {
            n_added += 1;
            heap_push<C>(n_added, max_heap.get(), distance, idx);
        } else if (C::cmp(max_heap[0].first, distance)) {
            heap_replace_top<C>(k, max_heap.get(), distance, idx);
        }
    };

    size_t pos = 0;
    for (; pos + 4 <= limit; pos += 4) {
        const idx_t id0 = valid_ids[pos];
        const idx_t id1 = valid_ids[pos + 1];
        const idx_t id2 = valid_ids[pos + 2];
        const idx_t id3 = valid_ids[pos + 3];
        float d0, d1, d2, d3;
        qdis.distances_batch_4(id0, id1, id2, id3, d0, d1, d2, d3);
        push_candidate(d0, id0);
        push_candidate(d1, id1);
        push_candidate(d2, id2);
        push_candidate(d3, id3);
    }
    for (; pos < limit; ++pos) {
        const idx_t idx = valid_ids[pos];
        push_candidate(qdis(idx), idx);
    }

    const idx_t len = std::min(n_added, idx_t(k));
    for (idx_t i = 0; i < len; i++) {
        labels[len - i - 1] = max_heap[0].second;
        distances[len - i - 1] = max_heap[0].first;
        heap_pop<C>(len - i, max_heap.get());
    }

    if (len < k) {
        for (idx_t idx = len; idx < k; idx++) {
            labels[idx] = -1;
            distances[idx] = C::neutral();
        }
    }
}

template<typename ResultHandlerT, typename DistanceComputerT>
void brute_force_range_search_impl_selected(
    const idx_t ntotal,
    DistanceComputerT& __restrict qdis,
    const int32_t* __restrict valid_ids,
    const size_t valid_count,
    ResultHandlerT& __restrict rres
) {
    const size_t limit = clamp_sorted_valid_ids_count(ntotal, valid_ids, valid_count);
    size_t pos = 0;
    for (; pos + 4 <= limit; pos += 4) {
        const idx_t id0 = valid_ids[pos];
        const idx_t id1 = valid_ids[pos + 1];
        const idx_t id2 = valid_ids[pos + 2];
        const idx_t id3 = valid_ids[pos + 3];
        float d0, d1, d2, d3;
        qdis.distances_batch_4(id0, id1, id2, id3, d0, d1, d2, d3);
        rres.add_result(d0, id0);
        rres.add_result(d1, id1);
        rres.add_result(d2, id2);
        rres.add_result(d3, id3);
    }
    for (; pos < limit; ++pos) {
        const idx_t idx = valid_ids[pos];
        rres.add_result(qdis(idx), idx);
    }
}

// C is CMax<> or CMin<>
template<typename C, typename DistanceComputerT, typename FilterT>
void brute_force_search_impl(
    const idx_t ntotal,
    DistanceComputerT& __restrict qdis,
    const FilterT& __restrict filter,
    const idx_t k,
    float* __restrict distances,
    idx_t* __restrict labels
) {
    static_assert(std::is_same_v<typename C::T, float>);
    static_assert(std::is_same_v<typename C::TI, idx_t>);

    auto max_heap = std::make_unique<std::pair<float, idx_t>[]>(k);
    idx_t n_added = 0;
    for (idx_t idx = 0; idx < ntotal; ++idx) {
        if (filter.is_member(idx)) {
            const float distance = qdis(idx);
            if (n_added < k) {
                n_added += 1;
                heap_push<C>(n_added, max_heap.get(), distance, idx);
            } else if (C::cmp(max_heap[0].first, distance)) {
                heap_replace_top<C>(k, max_heap.get(), distance, idx);
            }
        }
    }

    const idx_t len = std::min(n_added, idx_t(k));
    for (idx_t i = 0; i < len; i++) {
        labels[len - i - 1] = max_heap[0].second;
        distances[len - i - 1] = max_heap[0].first;

        heap_pop<C>(len - i, max_heap.get());
    }

    // fill leftovers
    if (len < k) {
        for (idx_t idx = len; idx < k; idx++) {
            labels[idx] = -1;
            distances[idx] = C::neutral();
        }
    }
}

// C is CMax<> or CMin<>
template<typename ResultHandlerT, typename DistanceComputerT, typename FilterT>
void brute_force_range_search_impl(
    const idx_t ntotal,
    DistanceComputerT& __restrict qdis,
    const FilterT& __restrict filter,
    ResultHandlerT& __restrict rres
) {
    for (idx_t idx = 0; idx < ntotal; ++idx) {
        if (filter.is_member(idx)) {
            const float distance = qdis(idx);
            rres.add_result(distance, idx);
        }
    }
}

}
}
}
