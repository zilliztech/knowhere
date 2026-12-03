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

#ifndef KNOWHERE_CENTROID_DRIFT_H
#define KNOWHERE_CENTROID_DRIFT_H

#include <cstdint>
#include <vector>

#include "knowhere/comp/index_param.h"
#include "knowhere/expected.h"
#include "knowhere/operands.h"

namespace knowhere {

// K, dimension, and scalar representation of the frozen centroid snapshot.
// The caller pins the same snapshot across all batches and shards of one update.
// DataSet tensors carry raw pointers. For each batch the caller supplies rows * dim
// contiguous scalar values in format and keeps their storage alive for the call.
// The facade validates shape and addressable size; the backend verifies that
// the snapshot and node type agree with the spec.
struct CentroidDriftSpec {
    uint32_t centroid_count = 0;
    int64_t dim = 0;
    DataFormatEnum format = DataFormatEnum::fp32;
    MetricType metric;
};

// Each sorted unique offset represents one nonempty bucket of new rows.
// counts[i] > 0 and sums[i * dim + j] is the sum of coordinate j in the
// metric's workspace (raw for L2, row-normalized for COSINE).
struct CentroidPartial {
    CentroidDriftSpec spec;
    std::vector<uint32_t> offsets;
    std::vector<uint64_t> counts;
    std::vector<double> sums;
};

// Merge two owned partials from the same snapshot, with a hard bound on
// distinct output buckets. Callers can shard by offset to bound memory.
// Malformed shapes, incompatible specs and budget excess return invalid_args,
// unsupported metrics invalid_metric_type, and numeric overflow arithmetic_overflow.
expected<CentroidPartial>
MergeCentroidPartials(const CentroidPartial& left, const CentroidPartial& right, uint32_t max_buckets) noexcept;

}  // namespace knowhere

#endif  // KNOWHERE_CENTROID_DRIFT_H
