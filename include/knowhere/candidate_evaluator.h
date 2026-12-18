// Copyright (C) 2026 Zilliz. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace knowhere {

enum class CandidateEvalStatus : uint32_t { Success = 0, InvalidArgument = 1, Failed = 2 };

enum class FilterStrategy : uint8_t { Pre = 0, In = 1 };

// Creates one private mutable workspace. context is the query-owned factory;
// output is caller-owned and receives an opaque worker on success, nullptr on
// failure. The factory and query sources must outlive all workers.
using CandidateCreateWorkerFn = CandidateEvalStatus (*)(const void* context, void** output) noexcept;
// Destroys a worker through its originating library; nullptr is allowed.
using CandidateDestroyWorkerFn = void (*)(void* worker) noexcept;
// row_ids are segment row offsets in [0, row_count). Masks use ceil(count / 64)
// words, low bit first; null active_mask means all lanes in [0, count) are
// active. Inactive IDs are never read. On CandidateEvalStatus::Success,
// accepted_mask has bit i set iff active lane i evaluates to TRUE (rejected
// lanes, inactive lanes, and tail padding bits >= count must be cleared to 0).
using CandidateEvalBatchFn = CandidateEvalStatus (*)(void* worker, const int32_t* row_ids, size_t count,
                                                     const uint64_t* active_mask, uint64_t* accepted_mask) noexcept;

// Borrowed during a synchronous search; worker state is private to a search task.
// estimated_filter_ratio carries the caller's sampled filter-out ratio in [0.0f, 1.0f]
// when available, or -1.0f when unknown/unsampled so backends avoid redundant sampling.
// No STL ownership crosses libraries.
struct CandidateEvaluatorView {
    size_t row_count = 0;
    float estimated_filter_ratio = -1.0f;
    const void* context = nullptr;
    CandidateCreateWorkerFn create_worker = nullptr;
    CandidateDestroyWorkerFn destroy_worker = nullptr;
    CandidateEvalBatchFn eval_batch = nullptr;

    bool
    valid() const noexcept {
        const bool ratio_ok =
            std::isfinite(estimated_filter_ratio) &&
            (estimated_filter_ratio == -1.0f || (estimated_filter_ratio >= 0.0f && estimated_filter_ratio <= 1.0f));
        return row_count != 0 && row_count <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1 &&
               ratio_ok && context != nullptr && create_worker != nullptr && destroy_worker != nullptr &&
               eval_batch != nullptr;
    }
};

static_assert(std::is_standard_layout_v<CandidateEvaluatorView>);
static_assert(std::is_trivially_copyable_v<CandidateEvaluatorView>);

}  // namespace knowhere
