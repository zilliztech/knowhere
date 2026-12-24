// Copyright (C) 2019-2023 Zilliz. All rights reserved.
// Copyright (C) 2026 Fujitsu Limited. All rights reserved.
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

#include <cstddef>

#include "knowhere/operands.h"

// SVE2 L2 distance kernels. Built with -march=armv9-a+sve2 and only selected at
// run time when the CPU reports HWCAP2_SVE2 (see hook.cc). They override the
// matching SVE kernels; everything else stays on the SVE path.
//
// The declarations are only visible where the definitions exist:
// - __ARM_FEATURE_SVE2: distances_sve2.cc itself, built with +sve2;
// - KNOWHERE_USE_SVE2: hook.cc (built without +sve2). CMake only defines it when
//   distances_sve2.cc is built with +sve2.
// Using these kernels anywhere else is a compile error instead of a link error.
#if defined(__ARM_FEATURE_SVE2) || defined(KNOWHERE_USE_SVE2)

namespace faiss {
namespace cppcontrib {
namespace knowhere {

float
fp16_vec_L2sqr_sve2(const ::knowhere::fp16* x, const ::knowhere::fp16* y, size_t d);

float
fp16_vec_norm_L2sqr_sve2(const ::knowhere::fp16* x, size_t d);

void
fp16_vec_L2sqr_batch_4_sve2(const ::knowhere::fp16* x, const ::knowhere::fp16* y0, const ::knowhere::fp16* y1,
                            const ::knowhere::fp16* y2, const ::knowhere::fp16* y3, const size_t d, float& dis0,
                            float& dis1, float& dis2, float& dis3);

}  // namespace knowhere
}  // namespace cppcontrib
}  // namespace faiss

#endif  // defined(__ARM_FEATURE_SVE2) || defined(KNOWHERE_USE_SVE2)
