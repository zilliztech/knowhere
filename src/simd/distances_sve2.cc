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

#include "distances_sve2.h"

#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>

// fp16 L2 kernels using SVE2 FCVTLT (L2, L2 batch_4) and FMLALB/FMLALT (norm).
//
// The SVE kernels widen a vector of fp16 to fp32 as
//     lo = FCVT(TRN1(v, v)), hi = FCVT(TRN2(v, v))
// FCVT (.S <- .H) reads the bottom half of each 32-bit container, i.e. the even
// fp16 lanes, so the TRN1 is a no-op shuffle. TRN2 moves the odd lanes down.
// SVE2 FCVTLT widens the odd (top) lanes directly:
//     lo = FCVT(v), hi = FCVTLT(v)
// which removes both shuffles. The loop structure and the fp32 arithmetic are
// the same as the SVE kernels, so the results are bitwise identical to them.

namespace faiss {
namespace cppcontrib {
namespace knowhere {

namespace {

inline const __fp16*
as_fp16(const ::knowhere::fp16* p) {
    return reinterpret_cast<const __fp16*>(p);
}

}  // namespace

float
fp16_vec_L2sqr_sve2(const ::knowhere::fp16* x, const ::knowhere::fp16* y, size_t d) {
    svfloat32_t sum1 = svdup_f32(0.0f);
    svfloat32_t sum2 = svdup_f32(0.0f);
    size_t i = 0;

    svbool_t pg_16 = svptrue_b16();
    svbool_t pg_32 = svptrue_b32();

    while (i < d) {
        if (d - i < svcnth())
            pg_16 = svwhilelt_b16(i, d);

        svfloat16_t a_fp16 = svld1_f16(pg_16, as_fp16(x + i));
        svfloat16_t b_fp16 = svld1_f16(pg_16, as_fp16(y + i));

        svfloat32_t a_fp32_low = svcvt_f32_f16_x(pg_32, a_fp16);
        svfloat32_t a_fp32_high = svcvtlt_f32_f16_x(pg_32, a_fp16);
        svfloat32_t b_fp32_low = svcvt_f32_f16_x(pg_32, b_fp16);
        svfloat32_t b_fp32_high = svcvtlt_f32_f16_x(pg_32, b_fp16);

        svfloat32_t diff_fp32_low = svsub_f32_m(pg_32, a_fp32_low, b_fp32_low);
        svfloat32_t diff_fp32_high = svsub_f32_m(pg_32, a_fp32_high, b_fp32_high);

        sum1 = svmla_f32_m(pg_32, sum1, diff_fp32_low, diff_fp32_low);
        sum2 = svmla_f32_m(pg_32, sum2, diff_fp32_high, diff_fp32_high);

        i += svcnth();
    }

    svfloat32_t total_sum = svadd_f32_m(pg_32, sum1, sum2);
    return svaddv_f32(pg_32, total_sum);
}

// Norm: SVE2 FMLALB/FMLALT multiply fp16 lanes and accumulate straight into fp32
// (bottom = even lanes, top = odd lanes), with no conversion at all. The square of
// an fp16 value is exact in fp32 (11-bit significand -> at most 22 bits), so the
// fused multiply-add rounds exactly like the SVE kernel's separate multiply and add,
// and sum1/sum2 see the same lanes in the same order: results are bitwise identical.
float
fp16_vec_norm_L2sqr_sve2(const ::knowhere::fp16* x, size_t d) {
    svfloat32_t sum1 = svdup_f32(0.0f);
    svfloat32_t sum2 = svdup_f32(0.0f);
    size_t i = 0;

    svbool_t pg_16 = svptrue_b16();
    const svbool_t pg_32 = svptrue_b32();

    while (i < d) {
        if (d - i < svcnth())
            pg_16 = svwhilelt_b16(i, d);

        // Lanes the load left inactive are +0.0 and add 0.
        svfloat16_t a_fp16 = svld1_f16(pg_16, as_fp16(x + i));

        sum1 = svmlalb_f32(sum1, a_fp16, a_fp16);  // FMLALB: even lanes
        sum2 = svmlalt_f32(sum2, a_fp16, a_fp16);  // FMLALT: odd lanes

        i += svcnth();
    }

    return svaddv_f32(pg_32, sum1) + svaddv_f32(pg_32, sum2);
}

// The SVE tier has no fp16 batch_4 kernel (the hook leaves it on the scalar
// reference). Same per-y arithmetic as fp16_vec_L2sqr_sve2, with x widened once,
// so each distance is bitwise identical to fp16_vec_L2sqr_sve2(x, y_k, d).
void
fp16_vec_L2sqr_batch_4_sve2(const ::knowhere::fp16* x, const ::knowhere::fp16* y0, const ::knowhere::fp16* y1,
                            const ::knowhere::fp16* y2, const ::knowhere::fp16* y3, const size_t d, float& dis0,
                            float& dis1, float& dis2, float& dis3) {
    svfloat32_t lo0 = svdup_f32(0.0f), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    svfloat32_t lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
    size_t i = 0;

    svbool_t pg_16 = svptrue_b16();
    const svbool_t pg_32 = svptrue_b32();

    auto acc = [&](svfloat16_t y_fp16, svfloat32_t x_low, svfloat32_t x_high, svfloat32_t& lo, svfloat32_t& hi) {
        svfloat32_t diff_low = svsub_f32_m(pg_32, x_low, svcvt_f32_f16_x(pg_32, y_fp16));
        svfloat32_t diff_high = svsub_f32_m(pg_32, x_high, svcvtlt_f32_f16_x(pg_32, y_fp16));
        lo = svmla_f32_m(pg_32, lo, diff_low, diff_low);
        hi = svmla_f32_m(pg_32, hi, diff_high, diff_high);
    };

    while (i < d) {
        if (d - i < svcnth())
            pg_16 = svwhilelt_b16(i, d);

        svfloat16_t x_fp16 = svld1_f16(pg_16, as_fp16(x + i));
        svfloat32_t x_low = svcvt_f32_f16_x(pg_32, x_fp16);
        svfloat32_t x_high = svcvtlt_f32_f16_x(pg_32, x_fp16);

        acc(svld1_f16(pg_16, as_fp16(y0 + i)), x_low, x_high, lo0, hi0);
        acc(svld1_f16(pg_16, as_fp16(y1 + i)), x_low, x_high, lo1, hi1);
        acc(svld1_f16(pg_16, as_fp16(y2 + i)), x_low, x_high, lo2, hi2);
        acc(svld1_f16(pg_16, as_fp16(y3 + i)), x_low, x_high, lo3, hi3);

        i += svcnth();
    }

    dis0 = svaddv_f32(pg_32, svadd_f32_m(pg_32, lo0, hi0));
    dis1 = svaddv_f32(pg_32, svadd_f32_m(pg_32, lo1, hi1));
    dis2 = svaddv_f32(pg_32, svadd_f32_m(pg_32, lo2, hi2));
    dis3 = svaddv_f32(pg_32, svadd_f32_m(pg_32, lo3, hi3));
}

}  // namespace knowhere
}  // namespace cppcontrib
}  // namespace faiss

#endif  // __ARM_FEATURE_SVE2
