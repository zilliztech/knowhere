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

#include "knowhere/cluster/cluster.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

#include "knowhere/comp/time_recorder.h"
#include "knowhere/dataset.h"
#include "knowhere/expected.h"
#include "knowhere/log.h"

#ifdef NOT_COMPILE_FOR_SWIG
#include "knowhere/prometheus_client.h"
#include "knowhere/tracer.h"
#endif

namespace knowhere {

inline Status
LoadConfig(Config* cfg, const Json& json, knowhere::PARAM_TYPE param_type, const std::string& method,
           std::string* const msg = nullptr) {
    Json json_(json);
    auto res = Config::FormatAndCheck(*cfg, json_, msg);
    LOG_KNOWHERE_DEBUG_ << method << " config dump: " << json_.dump();
    RETURN_IF_ERROR(res);
    return Config::Load(*cfg, json_, param_type, msg);
}

template <typename T>
inline expected<DataSetPtr>
Cluster<T>::Train(const DataSet& dataset, const Json& json) noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        auto cfg = this->node->CreateConfig();
        std::string msg;
        auto status = LoadConfig(cfg.get(), json, knowhere::CLUSTER, "Train", &msg);
        if (status != Status::success) {
            return expected<DataSetPtr>::Err(status, msg);
        }
        return this->node->Train(dataset, *cfg);
    });
}

template <typename T>
inline expected<DataSetPtr>
Cluster<T>::Assign(const DataSet& dataset) noexcept {
    return GuardedCall([&]() { return this->node->Assign(dataset); });
}

template <typename T>
inline expected<DataSetPtr>
Cluster<T>::Assign(const DataSet& dataset, const Json& json) noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        auto cfg = this->node->CreateConfig();
        std::string msg;
        auto status = LoadConfig(cfg.get(), json, knowhere::CLUSTER, "Assign", &msg);
        if (status != Status::success) {
            return expected<DataSetPtr>::Err(status, msg);
        }
        return this->node->Assign(dataset, *cfg);
    });
}

template <typename T>
inline expected<DataSetPtr>
Cluster<T>::AssignWithDistance(const DataSet& dataset, const Json& json) noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        auto cfg = this->node->CreateConfig();
        std::string msg;
        auto status = LoadConfig(cfg.get(), json, knowhere::CLUSTER, "AssignWithDistance", &msg);
        if (status != Status::success) {
            return expected<DataSetPtr>::Err(status, msg);
        }
        return this->node->AssignWithDistance(dataset, *cfg);
    });
}

template <typename T>
inline expected<CompactionResult>
Cluster<T>::BuildCompactionPlan(const std::vector<uint64_t>& centroid_counts, const Json& json) noexcept {
    return GuardedCall([&]() -> expected<CompactionResult> {
        auto cfg = this->node->CreateConfig();
        std::string msg;
        auto status = LoadConfig(cfg.get(), json, knowhere::CLUSTER, "BuildCompactionPlan", &msg);
        if (status != Status::success) {
            return expected<CompactionResult>::Err(status, msg);
        }
        return this->node->BuildCompactionPlan(centroid_counts, *cfg);
    });
}

template <typename T>
inline expected<DataSetPtr>
Cluster<T>::GetCentroids() const noexcept {
    return GuardedCall([&]() { return this->node->GetCentroids(); });
}

template <typename T>
inline Status
Cluster<T>::SetCentroids(const DataSet& centroids) noexcept {
    return GuardedCall([&]() { return this->node->SetCentroids(centroids); });
}

template <typename T>
inline std::string
Cluster<T>::Type() const noexcept {
    return GuardedCall([&]() { return this->node->Type(); });
}

namespace {

void
CheckTensorSize(uint64_t rows, int64_t dim, size_t element_bytes) {
    if (rows >
        static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max()) / element_bytes / static_cast<uint64_t>(dim)) {
        throw StatusException(Status::arithmetic_overflow, "centroid tensor exceeds addressable size");
    }
}

size_t
ValidateSpec(const CentroidDriftSpec& spec) {
    if (spec.centroid_count == 0 || spec.dim <= 0) {
        throw StatusException(Status::invalid_args, "centroid count and dimension must be positive");
    }
    if (spec.format != DataFormatEnum::fp32 && spec.format != DataFormatEnum::fp16 &&
        spec.format != DataFormatEnum::bf16) {
        throw StatusException(Status::invalid_args, "centroid drift requires fp32, fp16 or bf16");
    }
    if (spec.metric != metric::L2 && spec.metric != metric::COSINE) {
        throw StatusException(Status::invalid_metric_type, "centroid drift requires L2 or COSINE");
    }
    size_t bytes = spec.format == DataFormatEnum::fp32 ? sizeof(fp32) : sizeof(fp16);
    CheckTensorSize(spec.centroid_count, spec.dim, bytes);
    return bytes;
}

bool
SameSpec(const CentroidDriftSpec& left, const CentroidDriftSpec& right) {
    return left.centroid_count == right.centroid_count && left.dim == right.dim && left.format == right.format &&
           left.metric == right.metric;
}

void
ValidateRows(const DataSet& rows, const std::vector<uint32_t>& offsets, const CentroidDriftSpec& spec) {
    size_t bytes = ValidateSpec(spec);
    const auto count = rows.GetRows();
    if (rows.GetIsSparse() || rows.GetIsChunk() || rows.HasEmbListMetadata() || count < 0 ||
        rows.GetDim() != spec.dim || (count > 0 && !rows.GetTensor())) {
        throw StatusException(Status::invalid_args, "expected a contiguous dense tensor in snapshot dimension");
    }
    CheckTensorSize(count, spec.dim, bytes);
    if (offsets.size() != static_cast<uint64_t>(count) ||
        std::any_of(offsets.begin(), offsets.end(), [&](auto offset) { return offset >= spec.centroid_count; })) {
        throw StatusException(Status::invalid_args, "each row requires one offset within the frozen snapshot");
    }
}

void
ValidatePartial(const CentroidPartial& part) {
    ValidateSpec(part.spec);
    const size_t buckets = part.offsets.size();
    CheckTensorSize(buckets, part.spec.dim, sizeof(double));
    if (buckets > part.spec.centroid_count || part.counts.size() != buckets ||
        part.sums.size() != buckets * static_cast<size_t>(part.spec.dim)) {
        throw StatusException(Status::invalid_args, "invalid sparse centroid partial shape");
    }
    for (size_t i = 0; i < buckets; ++i) {
        if (part.offsets[i] >= part.spec.centroid_count || (i && part.offsets[i - 1] >= part.offsets[i]) ||
            part.counts[i] == 0) {
            throw StatusException(Status::invalid_args, "partial requires sorted unique nonempty centroid buckets");
        }
    }
    if (!std::all_of(part.sums.begin(), part.sums.end(), [](double v) { return std::isfinite(v); })) {
        throw StatusException(Status::invalid_args, "partial contains non-finite coordinate sums");
    }
}

bool
MatchesFrozenOffsets(const CentroidPartial& part, const std::vector<uint32_t>& frozen_offsets) {
    if (part.offsets.size() > frozen_offsets.size()) {
        return false;
    }
    std::unordered_map<uint32_t, uint64_t> remaining;
    remaining.reserve(part.offsets.size());
    for (size_t i = 0; i < part.offsets.size(); ++i) {
        remaining.emplace(part.offsets[i], part.counts[i]);
    }
    for (const auto offset : frozen_offsets) {
        const auto it = remaining.find(offset);
        if (it == remaining.end()) {
            return false;
        }
        if (--it->second == 0) {
            remaining.erase(it);
        }
    }
    return remaining.empty();
}

uint64_t
AddCounts(uint64_t left, uint64_t right) {
    if (right > std::numeric_limits<uint64_t>::max() - left) {
        throw StatusException(Status::arithmetic_overflow, "centroid count overflow");
    }
    return left + right;
}

}  // namespace

expected<CentroidPartial>
MergeCentroidPartials(const CentroidPartial& left, const CentroidPartial& right, uint32_t max_buckets) noexcept {
    return GuardedCall([&]() -> expected<CentroidPartial> {
        ValidatePartial(left);
        ValidatePartial(right);
        if (!SameSpec(left.spec, right.spec)) {
            return expected<CentroidPartial>::Err(Status::invalid_args, "incompatible centroid partials");
        }
        size_t merged_buckets = 0;
        for (size_t li = 0, ri = 0; li < left.offsets.size() || ri < right.offsets.size();) {
            if (merged_buckets == max_buckets) {
                return expected<CentroidPartial>::Err(Status::invalid_args, "merged partial exceeds bucket budget");
            }
            const uint32_t a = li < left.offsets.size() ? left.offsets[li] : UINT32_MAX;
            const uint32_t b = ri < right.offsets.size() ? right.offsets[ri] : UINT32_MAX;
            if (a == b) {
                ++li;
                ++ri;
            } else if (a < b) {
                ++li;
            } else {
                ++ri;
            }
            ++merged_buckets;
        }
        CentroidPartial out{.spec = left.spec, .offsets = {}, .counts = {}, .sums = {}};
        const size_t dim = static_cast<size_t>(out.spec.dim);
        CheckTensorSize(merged_buckets, out.spec.dim, sizeof(double));
        out.offsets.reserve(merged_buckets);
        out.counts.reserve(merged_buckets);
        out.sums.reserve(merged_buckets * dim);
        size_t i = 0, j = 0;
        while (i < left.offsets.size() || j < right.offsets.size()) {
            // UINT32_MAX is outside the valid offset range even when K is UINT32_MAX.
            const uint32_t a = i < left.offsets.size() ? left.offsets[i] : UINT32_MAX;
            const uint32_t b = j < right.offsets.size() ? right.offsets[j] : UINT32_MAX;
            out.offsets.push_back(std::min(a, b));
            if (a == b) {
                out.counts.push_back(AddCounts(left.counts[i], right.counts[j]));
                for (size_t d = 0; d < dim; ++d) {
                    const double sum = left.sums[i * dim + d] + right.sums[j * dim + d];
                    if (!std::isfinite(sum)) {
                        return expected<CentroidPartial>::Err(Status::arithmetic_overflow, "centroid sum overflow");
                    }
                    out.sums.push_back(sum);
                }
                ++i;
                ++j;
            } else {
                const auto& part = a < b ? left : right;
                const size_t row = a < b ? i++ : j++;
                out.counts.push_back(part.counts[row]);
                const auto start = part.sums.begin() + row * dim;
                out.sums.insert(out.sums.end(), start, start + dim);
            }
        }
        return out;
    });
}

template <typename T>
expected<CentroidPartial>
Cluster<T>::AccumulateCentroidRows(const DataSet& rows, const std::vector<uint32_t>& frozen_offsets,
                                   const CentroidDriftSpec& spec) const noexcept {
    return GuardedCall([&]() -> expected<CentroidPartial> {
        if (node == nullptr) {
            return expected<CentroidPartial>::Err(Status::invalid_cluster_error, "cluster node is null");
        }
        ValidateRows(rows, frozen_offsets, spec);
        auto result = node->AccumulateCentroidRows(rows, frozen_offsets, spec);
        if (result.has_value()) {
            const auto& part = result.value();
            try {
                ValidatePartial(part);
            } catch (const StatusException& e) {
                return expected<CentroidPartial>::Err(Status::cluster_inner_error, e.what());
            }
            if (!SameSpec(spec, part.spec) || !MatchesFrozenOffsets(part, frozen_offsets)) {
                return expected<CentroidPartial>::Err(Status::cluster_inner_error,
                                                      "backend returned incompatible partial");
            }
        }
        return result;
    });
}

template <typename T>
expected<DataSetPtr>
Cluster<T>::FinalizeCentroidCandidate(uint32_t first_offset, const std::vector<uint64_t>& historical_counts,
                                      const CentroidPartial& partial) const noexcept {
    return GuardedCall([&]() -> expected<DataSetPtr> {
        if (node == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_cluster_error, "cluster node is null");
        }
        ValidatePartial(partial);
        const uint32_t k = partial.spec.centroid_count;
        if (first_offset > k || historical_counts.size() > k - first_offset) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "candidate slice exceeds snapshot");
        }
        for (size_t i = 0; i < partial.offsets.size(); ++i) {
            const auto offset = partial.offsets[i];
            if (offset < first_offset || offset - first_offset >= historical_counts.size()) {
                return expected<DataSetPtr>::Err(Status::invalid_args, "partial lies outside candidate slice");
            }
            AddCounts(historical_counts[offset - first_offset], partial.counts[i]);
        }
        auto result = node->FinalizeCentroidCandidate(first_offset, historical_counts, partial);
        if (result.has_value()) {
            const auto& data = result.value();
            if (!data || !data->GetIsOwner() || data->GetIsChunk() || data->GetIsSparse() ||
                data->HasEmbListMetadata() || data->GetDim() != partial.spec.dim ||
                data->GetRows() != static_cast<int64_t>(historical_counts.size()) ||
                (!historical_counts.empty() && !data->GetTensor())) {
                return expected<DataSetPtr>::Err(Status::cluster_inner_error, "backend returned malformed candidate");
            }
        }
        return result;
    });
}

template <typename T>
expected<std::vector<uint8_t>>
Cluster<T>::MeasureCentroidOwnership(const DataSet& rows, const std::vector<uint32_t>& frozen_offsets,
                                     const CentroidDriftSpec& spec) const noexcept {
    return GuardedCall([&]() -> expected<std::vector<uint8_t>> {
        if (node == nullptr) {
            return expected<std::vector<uint8_t>>::Err(Status::invalid_cluster_error, "cluster node is null");
        }
        ValidateRows(rows, frozen_offsets, spec);
        auto result = node->MeasureCentroidOwnership(rows, frozen_offsets, spec);
        if (result.has_value()) {
            const auto& hits = result.value();
            if (hits.size() != frozen_offsets.size() ||
                std::any_of(hits.begin(), hits.end(), [](auto hit) { return hit > 1; })) {
                return expected<std::vector<uint8_t>>::Err(Status::cluster_inner_error,
                                                           "backend returned malformed hits");
            }
        }
        return result;
    });
}

template class Cluster<ClusterNode>;

}  // namespace knowhere
