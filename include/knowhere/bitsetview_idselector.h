// Copyright (C) 2019-2023 Zilliz. All rights reserved.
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

#include <faiss/impl/IDSelector.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "knowhere/bitsetview.h"

namespace knowhere {

struct BitsetViewIDSelector final : faiss::IDSelector {
    const BitsetView bitset_view;

    inline BitsetViewIDSelector(BitsetView bitset_view) : bitset_view{bitset_view} {
    }

    inline bool
    is_member(faiss::idx_t id) const override final {
        // it is by design that bitset_view.empty() is not tested here
        return (!bitset_view.test(id));
    }
};

// Task-private selector for Fusing In-Filter (FilterStrategy::In).
// Evaluates mandatory visibility exclusions first, then invokes the borrowed
// CandidateEvaluatorView through a private worker owned by one search task.
struct FusingBitsetIDSelector final : faiss::IDSelector {
    const BitsetView bitset_view;
    const CandidateEvaluatorView* evaluator = nullptr;
    void* worker = nullptr;

    explicit FusingBitsetIDSelector(BitsetView view) : bitset_view(view), evaluator(view.candidate_evaluator()) {
        if (evaluator == nullptr || !evaluator->valid()) {
            throw std::invalid_argument("fusing selector requires a valid candidate evaluator");
        }
        const auto status = evaluator->create_worker(evaluator->context, &worker);
        if (status != CandidateEvalStatus::Success || worker == nullptr) {
            throw std::runtime_error("failed to create candidate evaluator worker");
        }
    }

    ~FusingBitsetIDSelector() override {
        if (evaluator != nullptr && evaluator->destroy_worker != nullptr && worker != nullptr) {
            evaluator->destroy_worker(worker);
        }
        evaluator = nullptr;
        worker = nullptr;
    }

    FusingBitsetIDSelector(const FusingBitsetIDSelector&) = delete;
    FusingBitsetIDSelector&
    operator=(const FusingBitsetIDSelector&) = delete;

    inline bool
    is_prescreened_rejected(faiss::idx_t id) const noexcept {
        return bitset_view.test_mandatory(id);
    }

    inline uint64_t
    eval_batch64(const int32_t* row_ids, size_t count, uint64_t active_mask) const {
        assert(count <= 64);
        if (count == 0 || active_mask == 0) {
            return 0;
        }
        uint64_t accepted = 0;
        const auto status = evaluator->eval_batch(worker, row_ids, count, &active_mask, &accepted);
        if (status != CandidateEvalStatus::Success) {
            throw std::runtime_error("candidate evaluator batch evaluation failed");
        }
        return accepted;
    }

    inline bool
    is_member(faiss::idx_t id) const override final {
        if (is_prescreened_rejected(id)) {
            return false;
        }
        const auto row_id = static_cast<int32_t>(id);
        uint64_t accepted = 0;
        const auto status = evaluator->eval_batch(worker, &row_id, 1, nullptr, &accepted);
        if (status != CandidateEvalStatus::Success) {
            throw std::runtime_error("candidate evaluator single-row evaluation failed");
        }
        return (accepted & 1ULL) != 0;
    }
};

}  // namespace knowhere
