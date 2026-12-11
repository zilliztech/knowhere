// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#include <random>
#include <thread>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "knowhere/comp/bloomfilter.h"

TEST_CASE("BloomFilter false positive rate", "[bloom_filter]") {
    const auto p = GENERATE(0.01, 0.001);
    const auto sequential_keys = GENERATE(false, true);
    CAPTURE(p, sequential_keys);
    constexpr size_t n = 100000;
    constexpr size_t queries = 1000000;

    knowhere::BloomFilter<uint64_t> bloom(n, p);
    std::mt19937_64 rng(42);
    std::vector<uint64_t> keys(n);
    for (size_t i = 0; i < n; ++i) {
        keys[i] = sequential_keys ? i : rng();
        bloom.add(keys[i]);
    }
    size_t false_negatives = 0;
    for (auto key : keys) {
        false_negatives += !bloom.contains(key);
    }
    REQUIRE(false_negatives == 0);

    // Random 64-bit queries collide with an inserted key with negligible probability.
    size_t false_positives = 0;
    for (size_t i = 0; i < queries; ++i) {
        false_positives += bloom.contains(sequential_keys ? n + i : rng());
    }
    const double fpr = static_cast<double>(false_positives) / queries;
    CAPTURE(fpr);
    REQUIRE(fpr < 1.5 * p);
}

TEST_CASE("BloomFilter concurrent add has no false negatives", "[bloom_filter]") {
    constexpr size_t n = 1 << 20;
    constexpr size_t num_threads = 8;
    std::mt19937_64 rng(7);
    std::vector<uint64_t> keys(n);
    for (auto& key : keys) {
        key = rng();
    }
    for (int run = 0; run < 5; ++run) {
        knowhere::BloomFilter<uint64_t> bloom(n, 0.01);
        std::vector<std::thread> threads;
        for (size_t t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, t]() {
                for (size_t i = t; i < n; i += num_threads) {
                    bloom.add(keys[i]);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        size_t false_negatives = 0;
        for (auto key : keys) {
            false_negatives += !bloom.contains(key);
        }
        CAPTURE(run);
        REQUIRE(false_negatives == 0);
    }
}
