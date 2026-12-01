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

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "catch2/matchers/catch_matchers_floating_point.hpp"
#include "knowhere/comp/knowhere_config.h"
#include "simd/distances_ref.h"
#include "simd/hook.h"
#include "utils.h"

template <typename DataType>
std::unique_ptr<DataType[]>
GenRandomVector(int dim, int rows, int seed, int range = 128) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<> distrib(-1.0 * range, 1.0 * (range - 1));
    auto x = std::make_unique<DataType[]>(rows * dim);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < dim; j++) {
            x[i * dim + j] = (DataType)distrib(rng);
        }
    }
    return x;
}

template <typename DataType>
std::unique_ptr<DataType[]>
ConvertVector(float* data, int dim, int rows) {
    auto x = std::make_unique<DataType[]>(rows * dim);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < dim; j++) {
            x[i * dim + j] = (DataType)data[i * dim + j];
        }
    }
    return x;
}
TEST_CASE("Test minhash function") {
    auto simd_type = knowhere::KnowhereConfig::SimdType::AVX512;
    knowhere::KnowhereConfig::SetSimdType(simd_type);
    constexpr size_t seed = 111;
    SECTION("test binary search function with comprehensive corner cases") {
        auto size = GENERATE(as<size_t>{}, 1, 2, 4, 7, 8, 12, 14, 16, 21, 28, 32, 35, 42, 49, 56, 64, 111, 128, 256,
                             1000, 2221, 5555);
        auto iteration = GENERATE(0, 1, 2, 3, 4);
        auto seed = 12345 + iteration * 1000;
        auto x = GenRandomVector<uint64_t>(size, 1, seed, 100000);
        std::sort(x.get(), x.get() + size);
        auto key = x[1000 % size];
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, key));

        uint64_t first_key = x[0];
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, first_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, first_key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, first_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, first_key));

        uint64_t last_key = x[size - 1];
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, last_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, last_key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, last_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, last_key));

        uint64_t mid_key = x[size / 2];
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, mid_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, mid_key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, mid_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, mid_key));

        if (x[0] > 0) {
            uint64_t smaller_key = x[0] - 1;
            CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, smaller_key),
                     faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, smaller_key));
            CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, smaller_key),
                     faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, smaller_key));
        }

        uint64_t larger_key = x[size - 1] + 1;
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, larger_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, larger_key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, larger_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, larger_key));

        if (size > 1) {
            for (size_t i = 0; i < size - 1; ++i) {
                if (x[i + 1] > x[i] + 1) {
                    uint64_t gap_key = x[i] + 1;
                    CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, gap_key),
                             faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, gap_key));
                    CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, gap_key),
                             faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, gap_key));
                    break;
                }
            }
        }
        if (size >= 8) {
            uint64_t simd_boundary_key = x[7];
            CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, simd_boundary_key),
                     faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, simd_boundary_key));
            CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, simd_boundary_key),
                     faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, simd_boundary_key));
        }

        if (size >= 16) {
            uint64_t double_simd_key = x[15];
            CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, double_simd_key),
                     faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, double_simd_key));
            CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, double_simd_key),
                     faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, double_simd_key));
        }

        uint64_t zero_key = 0;
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, zero_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, zero_key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, zero_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, zero_key));

        uint64_t max_key = UINT64_MAX;
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(x.get(), size, max_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(x.get(), size, max_key));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(x.get(), size, max_key),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(x.get(), size, max_key));
    }

    SECTION("test binary search edge cases") {
        uint64_t* empty_arr = nullptr;
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(empty_arr, 0, 42),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(empty_arr, 0, 42));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(empty_arr, 0, 42),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(empty_arr, 0, 42));

        uint64_t single_arr[] = {100};
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(single_arr, 1, 100),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(single_arr, 1, 100));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(single_arr, 1, 99),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(single_arr, 1, 99));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(single_arr, 1, 101),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(single_arr, 1, 101));

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(single_arr, 1, 100),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(single_arr, 1, 100));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(single_arr, 1, 99),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(single_arr, 1, 99));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(single_arr, 1, 101),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(single_arr, 1, 101));

        uint64_t identical_arr[] = {50, 50, 50, 50, 50, 50, 50, 50, 50, 50};
        size_t identical_size = sizeof(identical_arr) / sizeof(identical_arr[0]);

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(identical_arr, identical_size, 50),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(identical_arr, identical_size, 50));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(identical_arr, identical_size, 49),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(identical_arr, identical_size, 49));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(identical_arr, identical_size, 51),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(identical_arr, identical_size, 51));

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(identical_arr, identical_size, 50),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(identical_arr, identical_size, 50));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(identical_arr, identical_size, 49),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(identical_arr, identical_size, 49));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(identical_arr, identical_size, 51),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(identical_arr, identical_size, 51));

        uint64_t strict_inc[] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25};
        size_t strict_size = sizeof(strict_inc) / sizeof(strict_inc[0]);

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(strict_inc, strict_size, 1),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(strict_inc, strict_size, 1));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(strict_inc, strict_size, 25),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(strict_inc, strict_size, 25));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(strict_inc, strict_size, 13),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(strict_inc, strict_size, 13));

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(strict_inc, strict_size, 2),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(strict_inc, strict_size, 2));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(strict_inc, strict_size, 14),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(strict_inc, strict_size, 14));

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(strict_inc, strict_size, 2),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(strict_inc, strict_size, 2));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(strict_inc, strict_size, 14),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(strict_inc, strict_size, 14));

        uint64_t many_dups[] = {1, 1, 1, 5, 5, 5, 5, 5, 10, 10, 15, 15, 15};
        size_t dups_size = sizeof(many_dups) / sizeof(many_dups[0]);

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(many_dups, dups_size, 1),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(many_dups, dups_size, 1));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(many_dups, dups_size, 5),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(many_dups, dups_size, 5));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(many_dups, dups_size, 10),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(many_dups, dups_size, 10));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_eq(many_dups, dups_size, 15),
                 faiss::cppcontrib::knowhere::u64_binary_search_eq_ref(many_dups, dups_size, 15));

        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(many_dups, dups_size, 1),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(many_dups, dups_size, 1));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(many_dups, dups_size, 5),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(many_dups, dups_size, 5));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(many_dups, dups_size, 3),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(many_dups, dups_size, 3));
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_binary_search_ge(many_dups, dups_size, 12),
                 faiss::cppcontrib::knowhere::u64_binary_search_ge_ref(many_dups, dups_size, 12));
    }
    SECTION("test minhash distance") {
        auto dim = GENERATE(as<size_t>{}, 1, 2, 4, 7, 8, 12, 14, 16, 21, 28, 32, 35, 42, 49, 56, 64, 128, 256);
        auto u64_x = GenRandomVector<uint64_t>(dim, 4, seed);
        auto u64_y = GenRandomVector<uint64_t>(dim, 1, seed + 222);
        auto u32_x = GenRandomVector<uint32_t>(dim, 4, seed);
        auto u32_y = GenRandomVector<uint32_t>(dim, 1, seed + 222);
        float res_dis[4], gt_ids[4];
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_jaccard_distance((const char*)u64_x.get(), (const char*)u64_x.get(),
                                                                   dim, 8),
                 1.0);
        CHECK_EQ(faiss::cppcontrib::knowhere::u64_jaccard_distance((const char*)u64_x.get(), (const char*)u64_y.get(),
                                                                   dim, 8),
                 faiss::cppcontrib::knowhere::u64_jaccard_distance_ref((const char*)u64_x.get(),
                                                                       (const char*)u64_y.get(), dim, 8));
        CHECK_EQ(faiss::cppcontrib::knowhere::u32_jaccard_distance((const char*)u32_x.get(), (const char*)u32_x.get(),
                                                                   dim, 4),
                 1.0);
        CHECK_EQ(faiss::cppcontrib::knowhere::u32_jaccard_distance((const char*)u32_x.get(), (const char*)u32_y.get(),
                                                                   dim, 4),
                 faiss::cppcontrib::knowhere::u32_jaccard_distance_ref((const char*)u32_x.get(),
                                                                       (const char*)u32_y.get(), dim, 4));
        faiss::cppcontrib::knowhere::u32_jaccard_distance_batch_4(
            (const char*)(&u32_y[0]), (const char*)(&u32_x[0]), (const char*)(&u32_x[1]), (const char*)(&u32_x[2]),
            (const char*)(&u32_x[3]), dim, 4, res_dis[0], res_dis[1], res_dis[2], res_dis[3]);
        faiss::cppcontrib::knowhere::u32_jaccard_distance_batch_4_ref(
            (const char*)(&u32_y[0]), (const char*)(&u32_x[0]), (const char*)(&u32_x[1]), (const char*)(&u32_x[2]),
            (const char*)(&u32_x[3]), dim, 4, gt_ids[0], gt_ids[1], gt_ids[2], gt_ids[3]);
        CHECK_EQ(res_dis[0], gt_ids[0]);
        CHECK_EQ(res_dis[1], gt_ids[1]);
        CHECK_EQ(res_dis[2], gt_ids[2]);
        CHECK_EQ(res_dis[3], gt_ids[3]);
        faiss::cppcontrib::knowhere::u64_jaccard_distance_batch_4(
            (const char*)(&u64_y[0]), (const char*)(&u64_x[0]), (const char*)(&u64_x[1]), (const char*)(&u64_x[2]),
            (const char*)(&u64_x[3]), dim, 8, res_dis[0], res_dis[1], res_dis[2], res_dis[3]);
        faiss::cppcontrib::knowhere::u64_jaccard_distance_batch_4_ref(
            (const char*)(&u64_y[0]), (const char*)(&u64_x[0]), (const char*)(&u64_x[1]), (const char*)(&u64_x[2]),
            (const char*)(&u64_x[3]), dim, 8, gt_ids[0], gt_ids[1], gt_ids[2], gt_ids[3]);
        CHECK_EQ(res_dis[0], gt_ids[0]);
        CHECK_EQ(res_dis[1], gt_ids[1]);
        CHECK_EQ(res_dis[2], gt_ids[2]);
        CHECK_EQ(res_dis[3], gt_ids[3]);
    }
}
TEST_CASE("MinHash binary search returns the first matching position", "[simd]") {
    namespace simd = faiss::cppcontrib::knowhere;
    knowhere::KnowhereConfig::SetSimdType(knowhere::KnowhereConfig::SimdType::AVX512);

    auto check_search = [](auto eq, auto ge) {
        CHECK_EQ(eq(nullptr, 0, 7), -1);
        CHECK_EQ(ge(nullptr, 0, 7), -1);

        std::vector<uint64_t> all_equal(256, 7);
        CHECK_EQ(eq(all_equal.data(), all_equal.size(), 7), 0);
        CHECK_EQ(ge(all_equal.data(), all_equal.size(), 7), 0);
        CHECK_EQ(eq(all_equal.data(), all_equal.size(), 8), -1);
        CHECK_EQ(ge(all_equal.data(), all_equal.size(), 8), -1);

        std::vector<uint64_t> keys(300, 9);
        std::fill(keys.begin(), keys.begin() + 100, 3);
        std::fill(keys.begin() + 100, keys.begin() + 220, 7);
        CHECK_EQ(eq(keys.data(), keys.size(), 3), 0);
        CHECK_EQ(eq(keys.data(), keys.size(), 7), 100);
        CHECK_EQ(eq(keys.data(), keys.size(), 9), 220);
        CHECK_EQ(eq(keys.data(), keys.size(), 8), -1);
        CHECK_EQ(ge(keys.data(), keys.size(), 8), 220);
        CHECK_EQ(ge(keys.data(), keys.size(), 10), -1);
    };

    check_search(simd::u64_binary_search_eq, simd::u64_binary_search_ge);
}

TEST_CASE("Test distance") {
    using Catch::Approx;
    auto simd_type = GENERATE(as<knowhere::KnowhereConfig::SimdType>{}, knowhere::KnowhereConfig::SimdType::AVX512,
                              knowhere::KnowhereConfig::SimdType::AVX2, knowhere::KnowhereConfig::SimdType::SSE4_2,
                              knowhere::KnowhereConfig::SimdType::GENERIC, knowhere::KnowhereConfig::SimdType::AUTO);
    auto dim = GENERATE(as<size_t>{}, 1, 2, 4, 7, 8, 12, 14, 16, 21, 28, 32, 35, 42, 49, 56, 64, 128, 256);
    CAPTURE(simd_type, dim);

    LOG_KNOWHERE_INFO_ << "simd type: " << simd_type << ", dim: " << dim;
    knowhere::KnowhereConfig::SetSimdType(simd_type);

    const size_t nx = 1, ny = 4;

    // FP32 vector reductions use a different accumulation order from the scalar reference.
#if defined(__loongarch__)
    const float tolerance = 0.00001f;
#else
    const float tolerance = 0.000005f;
#endif
    const auto x = GenRandomVector<float>(dim, nx, 314);
    const auto y = GenRandomVector<float>(dim, ny, 271);

    // fp16's accuracy is 0.001, consider the accumulation of precision loss
    const float fp16_tolerance = 0.004f;
    const auto x_fp16 = ConvertVector<knowhere::fp16>(x.get(), nx, dim);
    const auto y_fp16 = ConvertVector<knowhere::fp16>(y.get(), ny, dim);

    // bf16's accuracy is 0.01, consider the accumulation of precision loss
    const float bf16_tolerance = 0.03f;
    const auto x_bf16 = ConvertVector<knowhere::bf16>(x.get(), nx, dim);
    const auto y_bf16 = ConvertVector<knowhere::bf16>(y.get(), ny, dim);

    // int8 should have no precision loss
    const float int8_tolerance = 0.000001f;
    const auto x_int8 = ConvertVector<knowhere::int8>(x.get(), nx, dim);
    const auto y_int8 = ConvertVector<knowhere::int8>(y.get(), ny, dim);

    // int8, for hnsw sq, obsolete
    const auto xi = ConvertVector<int8_t>(x.get(), nx, dim);
    const auto yi = ConvertVector<int8_t>(y.get(), ny, dim);

    SECTION("test single distance calculation") {
        // calculate the float result ref
        std::vector<float> ref_ip, ref_L2sqr, ref_L1, ref_Linf, ref_norm_L2sqr;
        for (size_t i = 0; i < ny; i++) {
            const float* x_data = x.get();
            const float* y_data = y.get() + dim;
            ref_ip.push_back(faiss::cppcontrib::knowhere::fvec_inner_product_ref(x_data, y_data, dim));
            ref_L2sqr.push_back(faiss::cppcontrib::knowhere::fvec_L2sqr_ref(x_data, y_data, dim));
            ref_L1.push_back(faiss::cppcontrib::knowhere::fvec_L1_ref(x_data, y_data, dim));
            ref_Linf.push_back(faiss::cppcontrib::knowhere::fvec_Linf_ref(x_data, y_data, dim));
            ref_norm_L2sqr.push_back(faiss::cppcontrib::knowhere::fvec_norm_L2sqr_ref(y_data, dim));
        }

        // float
        for (size_t i = 0; i < ny; i++) {
            const float* x_data = x.get();
            const float* y_data = y.get() + dim;
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fvec_inner_product(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_ip[i], tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fvec_L2sqr(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_L2sqr[i], tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fvec_L1(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_L1[i], tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fvec_Linf(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_Linf[i], tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fvec_norm_L2sqr(y_data, dim),
                         Catch::Matchers::WithinRel(ref_norm_L2sqr[i], tolerance));
        }

        // fp16
        for (size_t i = 0; i < ny; i++) {
            const knowhere::fp16* x_data = x_fp16.get();
            const knowhere::fp16* y_data = y_fp16.get() + dim;
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fp16_vec_inner_product(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_ip[i], fp16_tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fp16_vec_L2sqr(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_L2sqr[i], fp16_tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::fp16_vec_norm_L2sqr(y_data, dim),
                         Catch::Matchers::WithinRel(ref_norm_L2sqr[i], fp16_tolerance));
        }

        // bf16
        for (size_t i = 0; i < ny; i++) {
            const knowhere::bf16* x_data = x_bf16.get();
            const knowhere::bf16* y_data = y_bf16.get() + dim;
            REQUIRE_THAT(faiss::cppcontrib::knowhere::bf16_vec_inner_product(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_ip[i], bf16_tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::bf16_vec_L2sqr(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_L2sqr[i], bf16_tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::bf16_vec_norm_L2sqr(y_data, dim),
                         Catch::Matchers::WithinRel(ref_norm_L2sqr[i], bf16_tolerance));
        }
    }

    SECTION("test single distance calculation for int8") {
        // calculate the float result ref
        std::vector<float> ref_ip, ref_L2sqr, ref_norm_L2sqr;
        for (size_t i = 0; i < ny; i++) {
            const knowhere::int8* x_data = x_int8.get();
            const knowhere::int8* y_data = y_int8.get() + dim;
            ref_ip.push_back(faiss::cppcontrib::knowhere::int8_vec_inner_product_ref(x_data, y_data, dim));
            ref_L2sqr.push_back(faiss::cppcontrib::knowhere::int8_vec_L2sqr_ref(x_data, y_data, dim));
            ref_norm_L2sqr.push_back(faiss::cppcontrib::knowhere::int8_vec_norm_L2sqr_ref(y_data, dim));
        }

        // int8
        for (size_t i = 0; i < ny; i++) {
            const knowhere::int8* x_data = x_int8.get();
            const knowhere::int8* y_data = y_int8.get() + dim;
            REQUIRE_THAT(faiss::cppcontrib::knowhere::int8_vec_inner_product(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_ip[i], int8_tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::int8_vec_L2sqr(x_data, y_data, dim),
                         Catch::Matchers::WithinRel(ref_L2sqr[i], int8_tolerance));
            REQUIRE_THAT(faiss::cppcontrib::knowhere::int8_vec_norm_L2sqr(y_data, dim),
                         Catch::Matchers::WithinRel(ref_norm_L2sqr[i], int8_tolerance));
        }
    }

    // obsolete
    SECTION("test single distance calculation for hnsw sq") {
        // calculate the int32 result ref
        std::vector<int32_t> ref_ip, ref_L2sqr;
        for (size_t i = 0; i < ny; i++) {
            const int8_t* x_data = xi.get();
            const int8_t* y_data = yi.get() + dim;
            ref_ip.push_back(faiss::cppcontrib::knowhere::ivec_inner_product_ref(x_data, y_data, dim));
            ref_L2sqr.push_back(faiss::cppcontrib::knowhere::ivec_L2sqr_ref(x_data, y_data, dim));
        }

        // int8
        for (size_t i = 0; i < ny; i++) {
            const int8_t* x_data = xi.get();
            const int8_t* y_data = yi.get() + dim;
            CHECK_EQ(faiss::cppcontrib::knowhere::ivec_inner_product(x_data, y_data, dim), ref_ip[i]);
            CHECK_EQ(faiss::cppcontrib::knowhere::ivec_L2sqr(x_data, y_data, dim), ref_L2sqr[i]);
        }
    }

    SECTION("test batch_4 distance calculation") {
        // float
        {
            const float* x_data = x.get();
            std::vector<const float*> y_data{y.get(), y.get() + dim, y.get() + 2 * dim, y.get() + 3 * dim};

            // calculate the float result ref
            std::vector<float> ref_l2_batch_4(4), ref_ip_batch_4(4);
            faiss::cppcontrib::knowhere::fvec_inner_product_batch_4_ref(
                x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim, ref_ip_batch_4[0], ref_ip_batch_4[1],
                ref_ip_batch_4[2], ref_ip_batch_4[3]);
            faiss::cppcontrib::knowhere::fvec_L2sqr_batch_4_ref(x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim,
                                                                ref_l2_batch_4[0], ref_l2_batch_4[1], ref_l2_batch_4[2],
                                                                ref_l2_batch_4[3]);

            // float
            std::vector<float> l2_batch_4(4), ip_batch_4(4);
            faiss::cppcontrib::knowhere::fvec_inner_product_batch_4(x_data, y_data[0], y_data[1], y_data[2], y_data[3],
                                                                    dim, ip_batch_4[0], ip_batch_4[1], ip_batch_4[2],
                                                                    ip_batch_4[3]);
            faiss::cppcontrib::knowhere::fvec_L2sqr_batch_4(x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim,
                                                            l2_batch_4[0], l2_batch_4[1], l2_batch_4[2], l2_batch_4[3]);

            REQUIRE_THAT(ip_batch_4[0], Catch::Matchers::WithinRel(ref_ip_batch_4[0], tolerance));
            REQUIRE_THAT(ip_batch_4[1], Catch::Matchers::WithinRel(ref_ip_batch_4[1], tolerance));
            REQUIRE_THAT(ip_batch_4[2], Catch::Matchers::WithinRel(ref_ip_batch_4[2], tolerance));
            REQUIRE_THAT(ip_batch_4[3], Catch::Matchers::WithinRel(ref_ip_batch_4[3], tolerance));

            REQUIRE_THAT(l2_batch_4[0], Catch::Matchers::WithinRel(ref_l2_batch_4[0], tolerance));
            REQUIRE_THAT(l2_batch_4[1], Catch::Matchers::WithinRel(ref_l2_batch_4[1], tolerance));
            REQUIRE_THAT(l2_batch_4[2], Catch::Matchers::WithinRel(ref_l2_batch_4[2], tolerance));
            REQUIRE_THAT(l2_batch_4[3], Catch::Matchers::WithinRel(ref_l2_batch_4[3], tolerance));
        }

        // fp16
        {
#if defined(__aarch64__) && defined(__ARM_NEON)
            REQUIRE(faiss::cppcontrib::knowhere::fp16_vec_inner_product_batch_4 !=
                    faiss::cppcontrib::knowhere::fp16_vec_inner_product_batch_4_ref);
            REQUIRE(faiss::cppcontrib::knowhere::fp16_vec_L2sqr_batch_4 !=
                    faiss::cppcontrib::knowhere::fp16_vec_L2sqr_batch_4_ref);
#endif
            const knowhere::fp16* x_data = x_fp16.get();
            std::vector<const knowhere::fp16*> y_data{y_fp16.get(), y_fp16.get() + dim, y_fp16.get() + 2 * dim,
                                                      y_fp16.get() + 3 * dim};

            // calculate the fp16 result ref
            std::vector<float> ref_l2_batch_4(4), ref_ip_batch_4(4);
            faiss::cppcontrib::knowhere::fp16_vec_inner_product_batch_4_ref(
                x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim, ref_ip_batch_4[0], ref_ip_batch_4[1],
                ref_ip_batch_4[2], ref_ip_batch_4[3]);
            faiss::cppcontrib::knowhere::fp16_vec_L2sqr_batch_4_ref(x_data, y_data[0], y_data[1], y_data[2], y_data[3],
                                                                    dim, ref_l2_batch_4[0], ref_l2_batch_4[1],
                                                                    ref_l2_batch_4[2], ref_l2_batch_4[3]);

            std::vector<float> l2_batch_4(4), ip_batch_4(4);
            faiss::cppcontrib::knowhere::fp16_vec_inner_product_batch_4(x_data, y_data[0], y_data[1], y_data[2],
                                                                        y_data[3], dim, ip_batch_4[0], ip_batch_4[1],
                                                                        ip_batch_4[2], ip_batch_4[3]);
            faiss::cppcontrib::knowhere::fp16_vec_L2sqr_batch_4(x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim,
                                                                l2_batch_4[0], l2_batch_4[1], l2_batch_4[2],
                                                                l2_batch_4[3]);

            REQUIRE_THAT(ip_batch_4[0], Catch::Matchers::WithinRel(ref_ip_batch_4[0], tolerance));
            REQUIRE_THAT(ip_batch_4[1], Catch::Matchers::WithinRel(ref_ip_batch_4[1], tolerance));
            REQUIRE_THAT(ip_batch_4[2], Catch::Matchers::WithinRel(ref_ip_batch_4[2], tolerance));
            REQUIRE_THAT(ip_batch_4[3], Catch::Matchers::WithinRel(ref_ip_batch_4[3], tolerance));

            REQUIRE_THAT(l2_batch_4[0], Catch::Matchers::WithinRel(ref_l2_batch_4[0], tolerance));
            REQUIRE_THAT(l2_batch_4[1], Catch::Matchers::WithinRel(ref_l2_batch_4[1], tolerance));
            REQUIRE_THAT(l2_batch_4[2], Catch::Matchers::WithinRel(ref_l2_batch_4[2], tolerance));
            REQUIRE_THAT(l2_batch_4[3], Catch::Matchers::WithinRel(ref_l2_batch_4[3], tolerance));
        }

        // bf16
        {
            const knowhere::bf16* x_data = x_bf16.get();
            std::vector<const knowhere::bf16*> y_data{y_bf16.get(), y_bf16.get() + dim, y_bf16.get() + 2 * dim,
                                                      y_bf16.get() + 3 * dim};

            // calculate the bf16 result ref
            std::vector<float> ref_l2_batch_4(4), ref_ip_batch_4(4);
            faiss::cppcontrib::knowhere::bf16_vec_inner_product_batch_4_ref(
                x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim, ref_ip_batch_4[0], ref_ip_batch_4[1],
                ref_ip_batch_4[2], ref_ip_batch_4[3]);
            faiss::cppcontrib::knowhere::bf16_vec_L2sqr_batch_4_ref(x_data, y_data[0], y_data[1], y_data[2], y_data[3],
                                                                    dim, ref_l2_batch_4[0], ref_l2_batch_4[1],
                                                                    ref_l2_batch_4[2], ref_l2_batch_4[3]);

            std::vector<float> l2_batch_4(4), ip_batch_4(4);
            faiss::cppcontrib::knowhere::bf16_vec_inner_product_batch_4(x_data, y_data[0], y_data[1], y_data[2],
                                                                        y_data[3], dim, ip_batch_4[0], ip_batch_4[1],
                                                                        ip_batch_4[2], ip_batch_4[3]);
            faiss::cppcontrib::knowhere::bf16_vec_L2sqr_batch_4(x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim,
                                                                l2_batch_4[0], l2_batch_4[1], l2_batch_4[2],
                                                                l2_batch_4[3]);

            REQUIRE_THAT(ip_batch_4[0], Catch::Matchers::WithinRel(ref_ip_batch_4[0], tolerance));
            REQUIRE_THAT(ip_batch_4[1], Catch::Matchers::WithinRel(ref_ip_batch_4[1], tolerance));
            REQUIRE_THAT(ip_batch_4[2], Catch::Matchers::WithinRel(ref_ip_batch_4[2], tolerance));
            REQUIRE_THAT(ip_batch_4[3], Catch::Matchers::WithinRel(ref_ip_batch_4[3], tolerance));

            REQUIRE_THAT(l2_batch_4[0], Catch::Matchers::WithinRel(ref_l2_batch_4[0], tolerance));
            REQUIRE_THAT(l2_batch_4[1], Catch::Matchers::WithinRel(ref_l2_batch_4[1], tolerance));
            REQUIRE_THAT(l2_batch_4[2], Catch::Matchers::WithinRel(ref_l2_batch_4[2], tolerance));
            REQUIRE_THAT(l2_batch_4[3], Catch::Matchers::WithinRel(ref_l2_batch_4[3], tolerance));
        }

        // int8
        {
            const knowhere::int8* x_data = x_int8.get();
            std::vector<const knowhere::int8*> y_data{y_int8.get(), y_int8.get() + dim, y_int8.get() + 2 * dim,
                                                      y_int8.get() + 3 * dim};

            // calculate the int8 result ref
            std::vector<float> ref_l2_batch_4(4), ref_ip_batch_4(4);
            faiss::cppcontrib::knowhere::int8_vec_inner_product_batch_4_ref(
                x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim, ref_ip_batch_4[0], ref_ip_batch_4[1],
                ref_ip_batch_4[2], ref_ip_batch_4[3]);
            faiss::cppcontrib::knowhere::int8_vec_L2sqr_batch_4_ref(x_data, y_data[0], y_data[1], y_data[2], y_data[3],
                                                                    dim, ref_l2_batch_4[0], ref_l2_batch_4[1],
                                                                    ref_l2_batch_4[2], ref_l2_batch_4[3]);

            // int8
            std::vector<float> l2_batch_4(4), ip_batch_4(4);
            faiss::cppcontrib::knowhere::int8_vec_inner_product_batch_4(x_data, y_data[0], y_data[1], y_data[2],
                                                                        y_data[3], dim, ip_batch_4[0], ip_batch_4[1],
                                                                        ip_batch_4[2], ip_batch_4[3]);
            faiss::cppcontrib::knowhere::int8_vec_L2sqr_batch_4(x_data, y_data[0], y_data[1], y_data[2], y_data[3], dim,
                                                                l2_batch_4[0], l2_batch_4[1], l2_batch_4[2],
                                                                l2_batch_4[3]);

            REQUIRE_THAT(ip_batch_4[0], Catch::Matchers::WithinRel(ref_ip_batch_4[0], int8_tolerance));
            REQUIRE_THAT(ip_batch_4[1], Catch::Matchers::WithinRel(ref_ip_batch_4[1], int8_tolerance));
            REQUIRE_THAT(ip_batch_4[2], Catch::Matchers::WithinRel(ref_ip_batch_4[2], int8_tolerance));
            REQUIRE_THAT(ip_batch_4[3], Catch::Matchers::WithinRel(ref_ip_batch_4[3], int8_tolerance));

            REQUIRE_THAT(l2_batch_4[0], Catch::Matchers::WithinRel(ref_l2_batch_4[0], int8_tolerance));
            REQUIRE_THAT(l2_batch_4[1], Catch::Matchers::WithinRel(ref_l2_batch_4[1], int8_tolerance));
            REQUIRE_THAT(l2_batch_4[2], Catch::Matchers::WithinRel(ref_l2_batch_4[2], int8_tolerance));
            REQUIRE_THAT(l2_batch_4[3], Catch::Matchers::WithinRel(ref_l2_batch_4[3], int8_tolerance));
        }
    }

    SECTION("test ny distance calculation") {
        // calculate the float result ref
        auto ref_ip = std::make_unique<float[]>(ny);
        faiss::cppcontrib::knowhere::fvec_inner_products_ny_ref(ref_ip.get(), x.get(), y.get(), dim, ny);
        auto ref_l2 = std::make_unique<float[]>(ny);
        faiss::cppcontrib::knowhere::fvec_L2sqr_ny_ref(ref_l2.get(), x.get(), y.get(), dim, ny);

        auto ip_dis = std::make_unique<float[]>(ny);
        auto l2_dis = std::make_unique<float[]>(ny);

        faiss::cppcontrib::knowhere::fvec_inner_products_ny(ip_dis.get(), x.get(), y.get(), dim, ny);
        faiss::cppcontrib::knowhere::fvec_L2sqr_ny(l2_dis.get(), x.get(), y.get(), dim, ny);
        for (size_t i = 0; i < ny; i++) {
            REQUIRE_THAT(ip_dis[i], Catch::Matchers::WithinRel(ref_ip[i], tolerance));
            REQUIRE_THAT(l2_dis[i], Catch::Matchers::WithinRel(ref_l2[i], tolerance));
        }
    }

    SECTION("test transposed ny and nearest distance calculation") {
        constexpr size_t transposed_ny = 13;
        constexpr size_t d_offset = transposed_ny + 3;
        const auto transposed_source = GenRandomVector<float>(dim, transposed_ny, 911);
        std::vector<float> transposed_y(dim * d_offset, 0.0f);
        std::vector<float> y_sqlen(transposed_ny);
        for (size_t i = 0; i < transposed_ny; ++i) {
            y_sqlen[i] = faiss::cppcontrib::knowhere::fvec_norm_L2sqr_ref(transposed_source.get() + i * dim, dim);
            for (size_t j = 0; j < dim; ++j) {
                transposed_y[i + j * d_offset] = transposed_source[i * dim + j];
            }
        }

        std::vector<float> ref_distances(transposed_ny);
        std::vector<float> distances(transposed_ny);
        faiss::cppcontrib::knowhere::fvec_L2sqr_ny_transposed_ref(ref_distances.data(), x.get(), transposed_y.data(),
                                                                  y_sqlen.data(), dim, d_offset, transposed_ny);
        faiss::cppcontrib::knowhere::fvec_L2sqr_ny_transposed(distances.data(), x.get(), transposed_y.data(),
                                                              y_sqlen.data(), dim, d_offset, transposed_ny);
        for (size_t i = 0; i < transposed_ny; ++i) {
            REQUIRE_THAT(distances[i], Catch::Matchers::WithinRel(ref_distances[i], tolerance));
        }

        std::vector<float> nearest_buffer(transposed_ny);
        std::vector<float> ref_nearest_buffer(transposed_ny);
        const size_t nearest = faiss::cppcontrib::knowhere::fvec_L2sqr_ny_nearest(
            nearest_buffer.data(), x.get(), transposed_source.get(), dim, transposed_ny);
        const size_t ref_nearest = faiss::cppcontrib::knowhere::fvec_L2sqr_ny_nearest_ref(
            ref_nearest_buffer.data(), x.get(), transposed_source.get(), dim, transposed_ny);
        REQUIRE(nearest == ref_nearest);

        const size_t transposed_nearest = faiss::cppcontrib::knowhere::fvec_L2sqr_ny_nearest_y_transposed(
            nearest_buffer.data(), x.get(), transposed_y.data(), y_sqlen.data(), dim, d_offset, transposed_ny);
        const size_t ref_transposed_nearest = faiss::cppcontrib::knowhere::fvec_L2sqr_ny_nearest_y_transposed_ref(
            ref_nearest_buffer.data(), x.get(), transposed_y.data(), y_sqlen.data(), dim, d_offset, transposed_ny);
        REQUIRE(transposed_nearest == ref_transposed_nearest);
    }

    SECTION("test madd distance calculation") {
        const float bf = 3.14159;

        // calculate the float result ref
        auto ref_madd = std::make_unique<float[]>(dim);
        faiss::cppcontrib::knowhere::fvec_madd_ref(dim, x.get(), bf, y.get(), ref_madd.get());
        auto ref_madd_and_argmin = std::make_unique<float[]>(dim);
        faiss::cppcontrib::knowhere::fvec_madd_and_argmin_ref(dim, x.get(), bf, y.get(), ref_madd_and_argmin.get());

        auto madd_dis = std::make_unique<float[]>(dim);
        auto madd_and_argmin_dis = std::make_unique<float[]>(dim);

        faiss::cppcontrib::knowhere::fvec_madd(dim, x.get(), bf, y.get(), madd_dis.get());
        faiss::cppcontrib::knowhere::fvec_madd_and_argmin(dim, x.get(), bf, y.get(), madd_and_argmin_dis.get());
        for (size_t i = 0; i < dim; i++) {
            REQUIRE_THAT(madd_dis[i], Catch::Matchers::WithinRel(ref_madd[i], tolerance));
            REQUIRE_THAT(madd_and_argmin_dis[i], Catch::Matchers::WithinRel(ref_madd_and_argmin[i], tolerance));
        }
    }
}

#if defined(__unix__) || defined(__APPLE__)
TEST_CASE("fvec_L2sqr_ny does not read past buffer end", "[simd]") {
    knowhere::KnowhereConfig::SetSimdType(knowhere::KnowhereConfig::SimdType::AUTO);

    const long page_size_raw = sysconf(_SC_PAGESIZE);
    REQUIRE(page_size_raw > 0);
    const size_t page_size = static_cast<size_t>(page_size_raw);

    struct GuardedPage {
        uint8_t* base = nullptr;
        size_t page_size = 0;

        explicit GuardedPage(size_t ps) : page_size(ps) {
            void* mem = mmap(nullptr, 2 * page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            REQUIRE(mem != MAP_FAILED);
            base = static_cast<uint8_t*>(mem);
            REQUIRE(mprotect(base + page_size, page_size, PROT_NONE) == 0);
        }

        ~GuardedPage() {
            if (base != nullptr) {
                munmap(base, 2 * page_size);
            }
        }

        float*
        tail_buffer(size_t count) const {
            const size_t bytes = count * sizeof(float);
            REQUIRE(bytes <= page_size);
            return reinterpret_cast<float*>(base + page_size - bytes);
        }
    };

    GuardedPage x_page(page_size);
    GuardedPage y_page(page_size);

    const float tolerance = 0.000005f;
    const std::vector<size_t> dims = {1, 2, 4, 7, 8};
    const std::vector<size_t> nys = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33};

    for (size_t dim : dims) {
        const auto x_src = GenRandomVector<float>(dim, 1, 314 + static_cast<int>(dim));
        float* x = x_page.tail_buffer(dim);
        std::memcpy(x, x_src.get(), dim * sizeof(float));

        for (size_t ny : nys) {
            CAPTURE(dim, ny);
            const auto y_src = GenRandomVector<float>(dim, ny, 271 + static_cast<int>(dim * 31 + ny));
            float* y = y_page.tail_buffer(ny * dim);
            std::memcpy(y, y_src.get(), ny * dim * sizeof(float));

            std::vector<float> ref_dis(ny);
            std::vector<float> dis(ny);
            faiss::cppcontrib::knowhere::fvec_L2sqr_ny_ref(ref_dis.data(), x, y, dim, ny);
            faiss::cppcontrib::knowhere::fvec_L2sqr_ny(dis.data(), x, y, dim, ny);
            for (size_t i = 0; i < ny; ++i) {
                REQUIRE_THAT(dis[i], Catch::Matchers::WithinRel(ref_dis[i], tolerance));
            }

            std::vector<float> ref_nearest_buf(ny);
            std::vector<float> nearest_buf(ny);
            const size_t ref_nearest =
                faiss::cppcontrib::knowhere::fvec_L2sqr_ny_nearest_ref(ref_nearest_buf.data(), x, y, dim, ny);
            const size_t nearest =
                faiss::cppcontrib::knowhere::fvec_L2sqr_ny_nearest(nearest_buf.data(), x, y, dim, ny);
            REQUIRE(nearest == ref_nearest);
        }
    }
}
#endif
