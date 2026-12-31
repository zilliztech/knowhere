// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
// an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/index/index_node_thread_pool_wrapper.h"
#include "knowhere/sparse_utils.h"
#include "knowhere/utils.h"

namespace {

std::vector<uint8_t>
MakeBitmap(size_t num_bits, const std::vector<int64_t>& ids) {
    std::vector<uint8_t> bitset((num_bits + 7) / 8, 0);
    for (auto id : ids) {
        bitset[static_cast<size_t>(id) >> 3] |= static_cast<uint8_t>(1U << (static_cast<size_t>(id) & 7));
    }
    return bitset;
}

knowhere::IdArray
MakeIdArray(const std::vector<int32_t>& ids, knowhere::IdArray::Type type = knowhere::IdArray::Type::ARRAY) {
    knowhere::IdArray array;
    array.SetType(type);
    if (!ids.empty()) {
        if (type == knowhere::IdArray::Type::ARRAY) {
            array.Set(ids.data(), ids.size());
        } else {
            array.Append(ids.data(), ids.size());
        }
    }
    return array;
}

}  // namespace

TEST_CASE("BitsetView test filters ids outside the visible bitset", "[bitset]") {
    auto bits = MakeBitmap(4, {1});
    knowhere::BitsetView bitset(bits.data(), 4);

    REQUIRE_FALSE(bitset.test(0));
    REQUIRE(bitset.test(1));
    REQUIRE_FALSE(bitset.test(3));
    REQUIRE(bitset.test(4));
    REQUIRE(bitset.test(6));
    REQUIRE(bitset.test(-1));

    bitset.set_vector_count(7);
    REQUIRE(bitset.next_valid_index(3) == 3);
    REQUIRE(bitset.next_valid_index(4) == bitset.size());
    REQUIRE(bitset.previous_valid_index(7).value() == 3);
}

TEST_CASE("BitsetView test filters mapped ids outside out id view", "[bitset][id_map]") {
    auto bits = MakeBitmap(4, {2});
    const std::vector<int32_t> out_ids = {0, 2, 4};
    auto out_id_array = MakeIdArray(out_ids);

    knowhere::BitsetView bitset(bits.data(), 4);
    bitset.set_out_ids(out_id_array, out_ids.size());

    REQUIRE_FALSE(bitset.test(0));
    REQUIRE(bitset.test(1));
    REQUIRE(bitset.test(2));
    REQUIRE(bitset.test(3));
    REQUIRE(bitset.test(-1));
}

TEST_CASE("BitsetView direct test preserves identity-mapped bitmap access", "[bitset]") {
    auto bits = MakeBitmap(8, {1, 6});
    knowhere::BitsetView bitset(bits.data(), 8);

    REQUIRE(bitset.supports_direct_test(8));
    REQUIRE_FALSE(bitset.supports_direct_test(9));
    for (size_t i = 0; i < 8; ++i) {
        REQUIRE(bitset.test_direct(i) == bitset.test(static_cast<int64_t>(i)));
    }

    auto offset_bitset = bitset;
    offset_bitset.set_id_offset(1);
    REQUIRE_FALSE(offset_bitset.supports_direct_test(7));

    auto mapped_bitset = bitset;
    auto out_ids = MakeIdArray({0, 1, 2, 3, 4, 5, 6, 7});
    mapped_bitset.set_out_ids(out_ids, 8);
    REQUIRE_FALSE(mapped_bitset.supports_direct_test(8));
}

TEST_CASE("BitsetView helpers respect mapped out ids", "[bitset][id_map]") {
    auto bits = MakeBitmap(10, {2, 6});
    const std::vector<int32_t> out_ids = {6, 2, 8, 4};
    auto out_id_array = MakeIdArray(out_ids);

    knowhere::BitsetView bitset(bits.data(), 10);
    bitset.set_out_ids(out_id_array, out_ids.size());
    bitset.set_vector_count(out_ids.size());
    bitset.set_filter_count(2);

    REQUIRE(bitset.get_out_ids().is_array());
    REQUIRE(bitset.out_ids_count() == out_ids.size());
    REQUIRE(bitset.range_all_filtered(0, 2));
    REQUIRE_FALSE(bitset.range_all_filtered(0, 3));
    REQUIRE_FALSE(bitset.range_all_filtered(2, 4));
    REQUIRE_FALSE(bitset.previous_valid_index(2).has_value());
    REQUIRE(bitset.previous_valid_index(3).value() == 2);
    REQUIRE(bitset.previous_valid_index(4).value() == 3);
    REQUIRE(bitset.get_first_valid_index() == 2);
    REQUIRE(bitset.next_valid_index(1) == 2);
    REQUIRE(bitset.next_valid_index(3) == 3);
    REQUIRE(bitset.next_valid_index(4) == bitset.size());
    REQUIRE(bitset.filter_ratio() == Catch::Approx(0.5F));
}

TEST_CASE("BitsetView helpers respect append mapped out ids", "[bitset][id_map]") {
    auto bits = MakeBitmap(10, {2, 6});
    const std::vector<int32_t> values = {6, 2, 8, 4};
    auto out_id_array = MakeIdArray(values, knowhere::IdArray::Type::APPEND_ARRAY);
    knowhere::BitsetView bitset(bits.data(), 10);
    bitset.set_out_ids(out_id_array, values.size());
    bitset.set_vector_count(values.size());
    bitset.set_filter_count(2);

    REQUIRE(bitset.get_out_ids().is_append_array());
    REQUIRE(bitset.out_ids_count() == values.size());
    REQUIRE(bitset.range_all_filtered(0, 2));
    REQUIRE_FALSE(bitset.range_all_filtered(0, 3));
    REQUIRE_FALSE(bitset.range_all_filtered(2, 4));
    REQUIRE_FALSE(bitset.previous_valid_index(2).has_value());
    REQUIRE(bitset.previous_valid_index(3).value() == 2);
    REQUIRE(bitset.previous_valid_index(4).value() == 3);
    REQUIRE(bitset.get_first_valid_index() == 2);
    REQUIRE(bitset.next_valid_index(1) == 2);
    REQUIRE(bitset.next_valid_index(3) == 3);
    REQUIRE(bitset.next_valid_index(4) == bitset.size());
    REQUIRE(bitset.filter_ratio() == Catch::Approx(0.5F));
}

TEST_CASE("BitsetView helpers respect mapped out id windows", "[bitset][id_map]") {
    auto bits = MakeBitmap(8, {1});
    const std::vector<int32_t> values = {0, 1, 5};
    auto out_id_array = MakeIdArray(values);

    knowhere::BitsetView bitset(bits.data(), 8);
    bitset.set_id_offset(1);
    bitset.set_out_ids(out_id_array, values.size());
    bitset.set_vector_count(2);
    bitset.set_filter_count(1);

    REQUIRE(bitset.test(0));
    REQUIRE_FALSE(bitset.test(1));
    REQUIRE(bitset.range_all_filtered(0, 1));
    REQUIRE_FALSE(bitset.range_all_filtered(0, 2));
    REQUIRE(bitset.previous_valid_index(2).value() == 1);
    REQUIRE(bitset.get_first_valid_index() == 1);
    REQUIRE(bitset.next_valid_index(1) == 1);
    REQUIRE(bitset.next_valid_index(2) == bitset.size());
}

TEST_CASE("BitsetView helpers respect contiguous id windows", "[bitset]") {
    auto bits = MakeBitmap(8, {2});
    knowhere::BitsetView bitset(bits.data(), 8);
    bitset.set_id_offset(2);
    bitset.set_vector_count(2);
    bitset.set_filter_count(1);

    REQUIRE(bitset.test(0));
    REQUIRE_FALSE(bitset.test(1));
    REQUIRE(bitset.range_all_filtered(0, 1));
    REQUIRE_FALSE(bitset.range_all_filtered(0, 2));
    REQUIRE(bitset.previous_valid_index(2).value() == 1);
    REQUIRE(bitset.get_first_valid_index() == 1);
}

TEST_CASE("BitsetView scans both directions across word and block boundaries", "[bitset]") {
    constexpr size_t n = 2203;
    for (size_t offset : {0, 3, 63, 64}) {
        CAPTURE(offset);
        // Use an unaligned buffer with unfiltered bits just outside the visible window.
        std::vector<uint8_t> storage(1 + (offset + n + 1 + 7) / 8, 0xff);
        auto* bits = storage.data() + 1;
        auto unfilter = [&](size_t i) { bits[i / 8] &= ~(1U << (i % 8)); };
        if (offset > 0) {
            unfilter(offset - 1);
        }
        unfilter(offset + n);
        knowhere::BitsetView bitset(bits, offset + n + 1);
        bitset.set_id_offset(offset);
        bitset.set_vector_count(n);
        REQUIRE(bitset.get_first_valid_index() == n);
        REQUIRE_FALSE(bitset.previous_valid_index(n).has_value());

        const std::vector<size_t> valid{63, 64, 511, 512, 513, 1092, 2199};
        for (auto id : valid) {
            unfilter(offset + id);
        }
        REQUIRE(bitset.get_first_valid_index() == valid.front());
        for (size_t i = 0; i <= n; ++i) {
            CAPTURE(i);
            auto it = std::lower_bound(valid.begin(), valid.end(), i);
            REQUIRE(bitset.next_valid_index(i) == (it == valid.end() ? n : *it));
            const auto prev = bitset.previous_valid_index(i);
            REQUIRE(prev.has_value() == (it != valid.begin()));
            if (prev) {
                REQUIRE(*prev == *(it - 1));
            }
        }
        REQUIRE(bitset.next_valid_index(n + 1) == n);
    }
}

TEST_CASE("BitsetView counts filtered bits across bytes", "[bitset][count]") {
    auto bits = MakeBitmap(70, {0, 2, 7, 8, 31, 63, 69});
    knowhere::BitsetView bitset(bits.data(), 70);

    bitset.count_filtered_bits(0, 70);

    REQUIRE(bitset.size() == 70);
    REQUIRE(bitset.count() == 7);
    REQUIRE(bitset.filter_ratio() == Catch::Approx(0.1f));
    REQUIRE_FALSE(bitset.empty());
}

TEST_CASE("BitsetView distinguishes unknown count from known zero", "[bitset][count]") {
    auto bits = MakeBitmap(8, {1});
    knowhere::BitsetView bitset(bits.data(), 8);

    REQUIRE_FALSE(bitset.has_known_count());
    REQUIRE_FALSE(bitset.empty());
    REQUIRE_THROWS_AS(bitset.count(), std::logic_error);

    bitset.set_filter_count(0);
    REQUIRE(bitset.has_known_count());
    REQUIRE(bitset.empty());
    REQUIRE(bitset.count() == 0);
}

TEST_CASE("BitsetView counts only valid filtered bits with valid bitmap", "[bitset][count]") {
    auto bits = MakeBitmap(70, {0, 2, 7, 8, 31, 63, 69});
    auto valid_bitmap = MakeBitmap(70, {1, 2, 3, 7, 31, 32, 63, 68});
    knowhere::BitsetView bitset(bits.data(), 70);

    bitset.count_filtered_bits(0, 70, valid_bitmap.data());

    REQUIRE(bitset.size() == 8);
    REQUIRE(bitset.count() == 4);
    REQUIRE(bitset.filter_ratio() == Catch::Approx(0.5f));
    REQUIRE_FALSE(bitset.empty());
}

TEST_CASE("BitsetView retains a required ID boundary with zero filtered vectors", "[bitset][count]") {
    auto bits = MakeBitmap(5, {});
    knowhere::BitsetView bitset(bits.data(), 5);
    bitset.set_require_id_boundary(true);
    bitset.count_filtered_bits(0, 5);

    REQUIRE(bitset.count() == 0);
    REQUIRE(bitset.size() == 5);
    REQUIRE(bitset.filter_ratio() == 0.0F);
    REQUIRE_FALSE(bitset.empty());
    REQUIRE_FALSE(bitset.test(4));
    REQUIRE(bitset.test(5));

    auto copied = bitset;
    REQUIRE_FALSE(copied.empty());
    knowhere::BitsetView assigned;
    assigned = bitset;
    REQUIRE_FALSE(assigned.empty());

    // Immutable callers can still opt into the zero-filter fast path.
    copied.set_require_id_boundary(false);
    REQUIRE(copied.empty());
    REQUIRE_FALSE(bitset.empty());
}

TEST_CASE("BitsetView retains its mapped boundary after an append", "[bitset][count][id_map]") {
    auto bits = MakeBitmap(5, {});
    auto valid = MakeBitmap(5, {0, 2, 4});
    auto ids = MakeIdArray({0, 2, 4}, knowhere::IdArray::Type::APPEND_ARRAY);
    knowhere::BitsetView bitset(bits.data(), 5);
    bitset.set_out_ids(ids.Prefix(3), 3);
    bitset.set_require_id_boundary(true);
    bitset.count_filtered_bits(0, 5, valid.data());

    const int32_t appended = 5;
    ids.Append(&appended, 1);
    REQUIRE(bitset.out_ids_count() == 3);
    REQUIRE(bitset.size() == 3);
    REQUIRE(bitset.count() == 0);
    REQUIRE_FALSE(bitset.empty());
    REQUIRE_FALSE(bitset.test(2));
    REQUIRE(bitset.test(3));
}

TEST_CASE("BitsetView boundary requirement preserves an absent filter", "[bitset]") {
    knowhere::BitsetView bitset;
    bitset.set_require_id_boundary(true);
    REQUIRE(bitset.empty());
    REQUIRE(bitset.count() == 0);
}

TEST_CASE("BitsetView counts append valid bitmap", "[bitset][count][id_map]") {
    auto bits = MakeBitmap(8, {2, 5});
    auto valid_bytes = MakeBitmap(8, {1, 2, 4, 5, 7});
    knowhere::BitmapArray valid_bitmap;
    valid_bitmap.SetType(knowhere::BitmapArray::Type::APPEND_ARRAY);
    valid_bitmap.Append(valid_bytes.data(), 8);

    knowhere::BitsetView bitset(bits.data(), 8);
    bitset.count_filtered_bits(0, 8, valid_bitmap);

    REQUIRE(bitset.size() == 5);
    REQUIRE(bitset.count() == 2);
    REQUIRE(bitset.filter_ratio() == Catch::Approx(0.4f));
    REQUIRE_FALSE(bitset.empty());
}

TEST_CASE("BitsetView counts filtered bits in non-byte-aligned valid range", "[bitset][count]") {
    auto bits = MakeBitmap(80, {5, 7, 8, 11, 14, 15, 16, 18, 23, 24, 25, 70});
    auto valid_bitmap = MakeBitmap(80, {4, 5, 6, 7, 8, 9, 10, 11, 14, 16, 17, 18, 22, 23, 25, 26, 27});
    knowhere::BitsetView bitset(bits.data(), 80);

    bitset.count_filtered_bits(5, 21, valid_bitmap.data());

    REQUIRE(bitset.size() == 14);
    REQUIRE(bitset.count() == 9);
    REQUIRE(bitset.filter_ratio() == Catch::Approx(9.0f / 14.0f));
    REQUIRE_FALSE(bitset.empty());
}

namespace {

struct SortedListTestFixture {
    size_t universe = 0;
    std::vector<int32_t> valid_ids;
    std::vector<uint8_t> dense_bytes;

    static std::shared_ptr<SortedListTestFixture>
    Create(size_t universe, const std::vector<int32_t>& valid_ids) {
        auto fixture = std::make_shared<SortedListTestFixture>();
        fixture->universe = universe;
        fixture->valid_ids = valid_ids;
        fixture->dense_bytes.assign((universe + 7) / 8, 0xFF);
        for (int32_t id : valid_ids) {
            const auto pos = static_cast<size_t>(id);
            fixture->dense_bytes[pos >> 3] &= static_cast<uint8_t>(~(1U << (pos & 7)));
        }
        if ((universe & 7) != 0 && !fixture->dense_bytes.empty()) {
            const uint8_t tail_mask = static_cast<uint8_t>((1U << (universe & 7)) - 1);
            fixture->dense_bytes.back() &= tail_mask;
        }
        return fixture;
    }

    knowhere::BitsetView
    MakeView(const std::shared_ptr<SortedListTestFixture>& owner) const {
        return knowhere::BitsetView::FromSortedValidIds(owner, valid_ids.empty() ? nullptr : valid_ids.data(),
                                                        valid_ids.size(), universe);
    }

    knowhere::BitsetView
    MakeDenseReferenceView() const {
        return knowhere::BitsetView(dense_bytes.data(), universe, universe - valid_ids.size());
    }
};

class EnumerableFakeIndexNode : public knowhere::IndexNode {
 public:
    bool supports_enumerable = false;
    bool exact_filter_count = true;
    int64_t payload_count = 0;

    knowhere::Status
    Train(const knowhere::DataSetPtr, std::shared_ptr<knowhere::Config>, bool) override {
        return knowhere::Status::success;
    }

    knowhere::Status
    Add(const knowhere::DataSetPtr, std::shared_ptr<knowhere::Config>, bool) override {
        return knowhere::Status::success;
    }

    knowhere::expected<knowhere::DataSetPtr>
    Search(const knowhere::DataSetPtr, std::unique_ptr<knowhere::Config>, const knowhere::BitsetView&,
           milvus::OpContext*) const override {
        return knowhere::expected<knowhere::DataSetPtr>::Err(knowhere::Status::not_implemented, "not implemented");
    }

    knowhere::expected<knowhere::DataSetPtr>
    GetVectorByIds(const knowhere::DataSetPtr, milvus::OpContext*) const override {
        return knowhere::expected<knowhere::DataSetPtr>::Err(knowhere::Status::not_implemented, "not implemented");
    }

    bool
    HasRawData(const std::string&) const override {
        return false;
    }

    knowhere::expected<knowhere::DataSetPtr>
    GetIndexMeta(std::unique_ptr<knowhere::Config>) const override {
        return knowhere::expected<knowhere::DataSetPtr>::Err(knowhere::Status::not_implemented, "not implemented");
    }

    knowhere::Status
    Serialize(knowhere::BinarySet&) const override {
        return knowhere::Status::success;
    }

    knowhere::Status
    Deserialize(const knowhere::BinarySet&, std::shared_ptr<knowhere::Config>, milvus::OpContext*) override {
        return knowhere::Status::success;
    }

    knowhere::Status
    DeserializeFromFile(const std::string&, std::shared_ptr<knowhere::Config>, milvus::OpContext*) override {
        return knowhere::Status::success;
    }

    std::unique_ptr<knowhere::BaseConfig>
    CreateConfig() const override {
        return std::make_unique<knowhere::BaseConfig>();
    }

    int64_t
    Dim() const override {
        return 2;
    }

    int64_t
    Size() const override {
        return 0;
    }

    int64_t
    Count() const override {
        return payload_count;
    }

    std::string
    Type() const override {
        return "ENUMERABLE_FAKE_INDEX";
    }

    bool
    NeedBitsetExactCount() const override {
        return exact_filter_count;
    }

    bool
    SupportsEnumerableFilter() const override {
        return supports_enumerable;
    }
};

}  // namespace

TEST_CASE("BitsetView FromSortedValidIds validates factory arguments and universe bounds", "[bitset][enumerable]") {
    auto fixture = SortedListTestFixture::Create(16, {1, 9, 15});
    constexpr size_t kMaxUniverse = knowhere::BitsetView::kMaxEnumerableUniverse;
    const int32_t single_zero = 0;

    // Invalid universe / count / null combinations.
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, nullptr, 1, 16), std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, &single_zero, 0, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, nullptr, 0, kMaxUniverse + 1),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, fixture->valid_ids.data(), 17, 16),
                      std::invalid_argument);

    // Out-of-range or non-ascending endpoint checks.
    const std::vector<int32_t> negative_ids = {-1, 2};
    const std::vector<int32_t> oob_ids = {1, 16};
    const std::vector<int32_t> desc_ids = {9, 3};
    const std::vector<int32_t> eq_endpoints = {5, 5};
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, negative_ids.data(), 2, 16),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, oob_ids.data(), 2, 16), std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, desc_ids.data(), 2, 16), std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromSortedValidIds(fixture, eq_endpoints.data(), 2, 16),
                      std::invalid_argument);

    // Empty valid set allows nullptr valid_ids and reports all rows filtered.
    auto empty_valid = knowhere::BitsetView::FromSortedValidIds(nullptr, nullptr, 0, 16);
    REQUIRE(empty_valid.is_sorted_list());
    REQUIRE(empty_valid.enumerable());
    REQUIRE(empty_valid.sorted_valid_count() == 0);
    REQUIRE(empty_valid.sorted_valid_ids() == nullptr);
    REQUIRE(empty_valid.count() == 16);
    REQUIRE_FALSE(empty_valid.empty());

    auto max_view = knowhere::BitsetView::FromSortedValidIds(nullptr, &single_zero, 1, kMaxUniverse);
    REQUIRE(max_view.is_sorted_list());
    REQUIRE(max_view.enumerable());
    REQUIRE(max_view.num_bits() == kMaxUniverse);
    REQUIRE(max_view.count() == kMaxUniverse - 1);

    auto view = fixture->MakeView(fixture);
    REQUIRE(view.is_sorted_list());
    REQUIRE(view.enumerable());
    REQUIRE(view.is_bitmap());
    REQUIRE_FALSE(view.supports_direct_test(16));
    REQUIRE(view.sorted_valid_count() == 3);
    REQUIRE(view.sorted_valid_ids()[0] == 1);
    REQUIRE(view.sorted_valid_ids()[1] == 9);
    REQUIRE(view.sorted_valid_ids()[2] == 15);
}

TEST_CASE("BitsetView sorted-list enforces explicit EnsureDense and forbids implicit const bitmap access",
          "[bitset][enumerable]") {
    SECTION("unconverted const BitsetView throws logic_error on raw bitmap and test methods") {
        auto fixture = SortedListTestFixture::Create(70, {2, 33, 68});
        const knowhere::BitsetView const_view = fixture->MakeView(fixture);

        REQUIRE(const_view.is_sorted_list());
        REQUIRE(const_view.enumerable());
        REQUIRE_THROWS_AS(const_view.data(), std::logic_error);
        REQUIRE_THROWS_AS(const_view.test(2), std::logic_error);
        REQUIRE_THROWS_AS(const_view.DenseSubview(0, 64), std::logic_error);
        REQUIRE_THROWS_AS(const_view.get_first_valid_index(), std::logic_error);
        REQUIRE_THROWS_AS(const_view.next_valid_index(0), std::logic_error);
        REQUIRE_THROWS_AS(const_view.previous_valid_index(70), std::logic_error);
        REQUIRE_THROWS_AS(const_view.range_all_filtered(0, 10), std::logic_error);
        REQUIRE_THROWS_AS(const_view.to_string(0, 4), std::logic_error);
    }

    SECTION("explicit EnsureDense materializes Knowhere-owned Dense bitmap once with masked tail bits") {
        auto fixture = SortedListTestFixture::Create(70, {2, 33, 68});
        knowhere::BitsetView view = fixture->MakeView(fixture);

        view.EnsureDense();
        const uint8_t* ptr_after_first = view.data();
        REQUIRE(ptr_after_first != nullptr);
        REQUIRE_FALSE(view.is_sorted_list());
        REQUIRE_FALSE(view.enumerable());
        REQUIRE(view.supports_direct_test(70));
        REQUIRE_THROWS_AS(view.sorted_valid_ids(), std::logic_error);
        REQUIRE_THROWS_AS(view.sorted_valid_count(), std::logic_error);

        // Idempotent second call retains the same owned buffer.
        view.EnsureDense();
        REQUIRE(view.data() == ptr_after_first);

        // Verify exact bit-by-bit match including tail bits [70, 72) masked to 0.
        REQUIRE(std::vector<uint8_t>(view.data(), view.data() + view.byte_size()) == fixture->dense_bytes);
        REQUIRE_FALSE(view.test(2));
        REQUIRE(view.test(0));
        REQUIRE_FALSE(view.test_direct(33));
        REQUIRE(view.test_direct(34));
        REQUIRE(view.get_first_valid_index() == 2);
        REQUIRE(view.next_valid_index(3) == 33);
        REQUIRE(view.next_valid_index(34) == 68);
        REQUIRE(view.next_valid_index(69) == 70);
        REQUIRE(view.previous_valid_index(68).value() == 33);
        REQUIRE(view.range_all_filtered(3, 33));
        REQUIRE_FALSE(view.range_all_filtered(2, 33));
        REQUIRE(view.to_string(0, 4) == "1101");

        // Multi-block (> 512 bits) forward/backward scan after EnsureDense().
        auto block_fixture = SortedListTestFixture::Create(1300, {700});
        knowhere::BitsetView block_view = block_fixture->MakeView(block_fixture);
        block_view.EnsureDense();
        REQUIRE(block_view.next_valid_index(0) == 700);
        REQUIRE(block_view.previous_valid_index(1300).value() == 700);
        REQUIRE_FALSE(block_view.previous_valid_index(700).has_value());

        // Mid-array unsorted/duplicate violation caught during EnsureDense().
        const std::vector<int32_t> bad_interior = {1, 8, 8, 12};
        auto bad_view = knowhere::BitsetView::FromSortedValidIds(nullptr, bad_interior.data(), 4, 16);
        REQUIRE_THROWS_AS(bad_view.EnsureDense(), std::invalid_argument);
    }

    SECTION("set_id_offset, set_out_ids, and set_candidate_evaluator enforce representation invariants") {
        auto fixture = SortedListTestFixture::Create(16, {3, 10});

        auto offset_view = fixture->MakeView(fixture);
        offset_view.set_id_offset(2);
        REQUIRE_FALSE(offset_view.is_sorted_list());
        REQUIRE_FALSE(offset_view.enumerable());
        REQUIRE_FALSE(offset_view.test(1));

        auto mapped_view = fixture->MakeView(fixture);
        auto out_ids = MakeIdArray({10, 4});
        mapped_view.set_out_ids(out_ids, 2);
        REQUIRE_FALSE(mapped_view.is_sorted_list());
        REQUIRE_FALSE(mapped_view.enumerable());
        REQUIRE_FALSE(mapped_view.test(0));
        REQUIRE(mapped_view.test(1));

        auto eval_view = fixture->MakeView(fixture);
        int dummy_ctx = 1;
        knowhere::CandidateEvaluatorView ev;
        ev.row_count = 16;
        ev.estimated_filter_ratio = 0.5F;
        ev.context = &dummy_ctx;
        ev.create_worker = [](const void*, void** out) noexcept {
            *out = reinterpret_cast<void*>(1);
            return knowhere::CandidateEvalStatus::Success;
        };
        ev.destroy_worker = [](void*) noexcept {};
        ev.eval_batch = [](void*, const int32_t*, size_t, const uint64_t*, uint64_t*) noexcept {
            return knowhere::CandidateEvalStatus::Success;
        };
        REQUIRE_THROWS_AS(eval_view.set_candidate_evaluator(&ev, knowhere::FilterStrategy::In), std::invalid_argument);
    }
}

TEST_CASE("BitsetView DenseSubview validates bounds, retains EnsureDense owner, and propagates require_id_boundary",
          "[bitset][enumerable]") {
    knowhere::BitsetView null_backed(nullptr, 16);
    REQUIRE_THROWS_AS(null_backed.DenseSubview(8, 8), std::invalid_argument);
    REQUIRE(null_backed.DenseSubview(8, 0).empty());

    auto fixture = SortedListTestFixture::Create(16, {8, 9, 10, 11, 12, 13, 14, 15});
    std::weak_ptr<SortedListTestFixture> weak_fixture = fixture;
    auto view = fixture->MakeView(fixture);
    view.set_require_id_boundary(true);

    // PrefixView slices sorted-list prefix [0, 10) in O(log V) zero-copy while keeping require_id_boundary_.
    {
        auto prefix_view = view.PrefixView(10);
        REQUIRE(prefix_view.is_sorted_list());
        REQUIRE(prefix_view.enumerable());
        REQUIRE(prefix_view.num_bits() == 10);
        REQUIRE(prefix_view.sorted_valid_count() == 2);
        REQUIRE(prefix_view.sorted_valid_ids()[0] == 8);
        REQUIRE(prefix_view.sorted_valid_ids()[1] == 9);
    }

    // Must call EnsureDense() explicitly before DenseSubview().
    REQUIRE_THROWS_AS(view.DenseSubview(8, 8), std::logic_error);
    view.EnsureDense();
    // EnsureDense() replaces external sorted-list owner with internal Dense vector owner.
    fixture.reset();
    REQUIRE(weak_fixture.expired());

    REQUIRE_THROWS_AS(view.DenseSubview(3, 8), std::invalid_argument);
    REQUIRE_THROWS_AS(view.DenseSubview(16, 1), std::invalid_argument);

    // Slice [8, 16) has zero filtered bits, so require_id_boundary_ must keep empty() false.
    knowhere::BitsetView subview = view.DenseSubview(8, 8);
    view = {};

    subview.count_filtered_bits(0, 8);
    REQUIRE(subview.count() == 0);
    REQUIRE(subview.size() == 8);
    REQUIRE_FALSE(subview.empty());
    REQUIRE_FALSE(subview.test(7));
    REQUIRE(subview.test(8));
}

TEST_CASE("BitsetView sorted-list count_filtered_bits, PrepareBitset, BruteForce, and FlatIndexNode integration",
          "[bitset][enumerable][count]") {
    SECTION("count_filtered_bits fast path handles prefix bit_offset == 0 and falls back on offset > 0/valid_bitmap") {
        auto fixture = SortedListTestFixture::Create(16, {2, 7, 14});
        auto view = fixture->MakeView(fixture);

        view.set_vector_count(8);
        view.set_filter_count(0);
        view.count_filtered_bits(0, 16);
        REQUIRE(view.is_sorted_list());
        REQUIRE(view.enumerable());
        REQUIRE(view.size() == 16);
        REQUIRE(view.count() == 13);
        REQUIRE_FALSE(view.empty());

        view.count_filtered_bits(0, 24);
        REQUIRE(view.is_sorted_list());
        REQUIRE(view.enumerable());
        REQUIRE(view.size() == 16);
        REQUIRE(view.count() == 13);

        auto prefix_count_view = view;
        prefix_count_view.count_filtered_bits(0, 8);
        REQUIRE(prefix_count_view.is_sorted_list());
        REQUIRE(prefix_count_view.enumerable());
        REQUIRE(prefix_count_view.size() == 8);
        REQUIRE(prefix_count_view.count() == 6);

        auto offset_subrange_view = view;
        offset_subrange_view.count_filtered_bits(2, 8);
        REQUIRE_FALSE(offset_subrange_view.is_sorted_list());
        REQUIRE_FALSE(offset_subrange_view.enumerable());
        REQUIRE(offset_subrange_view.size() == 8);
        REQUIRE(offset_subrange_view.count() == 6);

        auto valid_bm = MakeBitmap(16, {0, 2, 7, 10});
        auto valid_view = view;
        valid_view.count_filtered_bits(0, 16, valid_bm.data());
        REQUIRE_FALSE(valid_view.is_sorted_list());
        REQUIRE_FALSE(valid_view.enumerable());
        REQUIRE(valid_view.size() == 4);
        REQUIRE(valid_view.count() == 2);
    }

    SECTION("IndexNode::PrepareBitset and wrappers gate sorted-list views") {
        auto fixture = SortedListTestFixture::Create(16, {1, 5, 12});

        EnumerableFakeIndexNode capable_node;
        capable_node.supports_enumerable = true;
        capable_node.payload_count = 20;  // Count() > num_bits_ stays sorted-list
        auto prepared_capable = capable_node.PrepareBitset(fixture->MakeView(fixture));
        REQUIRE(prepared_capable.has_value());
        REQUIRE(prepared_capable.value().bitset.is_sorted_list());
        REQUIRE(prepared_capable.value().bitset.enumerable());
        REQUIRE(prepared_capable.value().bitset.size() == 20);
        REQUIRE(prepared_capable.value().bitset.count() == 17);

        auto mock_node = std::make_unique<EnumerableFakeIndexNode>();
        mock_node->supports_enumerable = true;
        knowhere::IndexNodeDataMockWrapper<knowhere::fp16> mock_wrapper(std::move(mock_node));
        REQUIRE(mock_wrapper.SupportsEnumerableFilter());

        auto pool_node = std::make_unique<EnumerableFakeIndexNode>();
        pool_node->supports_enumerable = true;
        knowhere::IndexNodeThreadPoolWrapper pool_wrapper(std::move(pool_node), 1);
        REQUIRE(pool_wrapper.SupportsEnumerableFilter());

        EnumerableFakeIndexNode fallback_node;
        fallback_node.supports_enumerable = false;
        fallback_node.payload_count = 16;
        auto prepared_fallback = fallback_node.PrepareBitset(fixture->MakeView(fixture));
        REQUIRE(prepared_fallback.has_value());
        REQUIRE_FALSE(prepared_fallback.value().bitset.is_sorted_list());
        REQUIRE_FALSE(prepared_fallback.value().bitset.enumerable());
        REQUIRE(prepared_fallback.value().bitset.count() == 13);
    }

    SECTION("BruteForce::Search / SearchOnChunkWithBuf / SearchSparse enumerate sorted-list identically to Dense") {
        constexpr int64_t nb = 12;
        constexpr int64_t nq = 2;
        constexpr int64_t dim = 4;
        std::vector<float> base(nb * dim);
        for (int64_t i = 0; i < nb; ++i) {
            base[i * dim + 0] = static_cast<float>(i + 1);
            base[i * dim + 1] = static_cast<float>((i % 3) + 1);
            base[i * dim + 2] = static_cast<float>((i % 5) + 1);
            base[i * dim + 3] = 1.0F;
        }
        const std::vector<float> queries = {
            2.0F, 2.0F, 2.0F, 1.0F, 10.0F, 2.0F, 1.0F, 1.0F,
        };
        auto base_ds = knowhere::GenDataSet(nb, dim, base.data());
        auto query_ds = knowhere::GenDataSet(nq, dim, queries.data());

        auto fixture = SortedListTestFixture::Create(nb, {1, 3, 4, 7, 9, 10});
        const auto sorted_view = fixture->MakeView(fixture);
        const auto dense_view = fixture->MakeDenseReferenceView();

        for (const auto& metric : {knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE}) {
            CAPTURE(metric);
            const knowhere::Json conf = {
                {knowhere::meta::DIM, dim},
                {knowhere::meta::METRIC_TYPE, metric},
                {knowhere::meta::TOPK, 4},
            };
            auto res_sorted =
                knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, conf, sorted_view, nullptr);
            auto res_dense = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, conf, dense_view, nullptr);
            REQUIRE(res_sorted.has_value());
            REQUIRE(res_dense.has_value());
            // Sorted-list view remained unconverted!
            REQUIRE(sorted_view.is_sorted_list());
            for (int i = 0; i < nq * 4; ++i) {
                REQUIRE(res_sorted.value()->GetIds()[i] == res_dense.value()->GetIds()[i]);
                REQUIRE(res_sorted.value()->GetDistance()[i] ==
                        Catch::Approx(res_dense.value()->GetDistance()[i]).margin(1e-5F));
            }

            // Also verify fp16, bf16, and int8 BruteForce IDSelectorArray enumeration paths.
            auto check_typed_bf = [&]<typename T>() {
                auto t_base = knowhere::ConvertToDataTypeIfNeeded<T>(base_ds);
                auto t_query = knowhere::ConvertToDataTypeIfNeeded<T>(query_ds);
                auto ts = knowhere::BruteForce::Search<T>(t_base, t_query, conf, sorted_view, nullptr);
                auto td = knowhere::BruteForce::Search<T>(t_base, t_query, conf, dense_view, nullptr);
                REQUIRE(ts.has_value());
                REQUIRE(td.has_value());
                REQUIRE(sorted_view.is_sorted_list());
                for (int i = 0; i < nq * 4; ++i) {
                    REQUIRE(ts.value()->GetIds()[i] == td.value()->GetIds()[i]);
                    REQUIRE(ts.value()->GetDistance()[i] == Catch::Approx(td.value()->GetDistance()[i]).margin(1e-3F));
                }
            };
            check_typed_bf.template operator()<knowhere::fp16>();
            check_typed_bf.template operator()<knowhere::bf16>();
            check_typed_bf.template operator()<knowhere::int8>();
        }

        // Chunked offset window (xb_id_offset > 0) and empty valid set (valid_count == 0).
        auto chunk_ds = knowhere::GenDataSet(6, dim, base.data() + 6 * dim);
        chunk_ds->SetTensorBeginId(6);
        const knowhere::Json l2_conf = {
            {knowhere::meta::DIM, dim},
            {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
            {knowhere::meta::TOPK, 4},
        };
        auto chunk_sorted =
            knowhere::BruteForce::Search<knowhere::fp32>(chunk_ds, query_ds, l2_conf, sorted_view, nullptr);
        auto chunk_dense =
            knowhere::BruteForce::Search<knowhere::fp32>(chunk_ds, query_ds, l2_conf, dense_view, nullptr);
        REQUIRE(chunk_sorted.has_value());
        REQUIRE(chunk_dense.has_value());
        REQUIRE(std::vector<int64_t>(chunk_sorted.value()->GetIds(), chunk_sorted.value()->GetIds() + nq * 4) ==
                std::vector<int64_t>(chunk_dense.value()->GetIds(), chunk_dense.value()->GetIds() + nq * 4));

        auto empty_valid_view = knowhere::BitsetView::FromSortedValidIds(nullptr, nullptr, 0, nb);
        auto empty_res =
            knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, l2_conf, empty_valid_view, nullptr);
        REQUIRE(empty_res.has_value());
        for (int i = 0; i < nq * 4; ++i) {
            REQUIRE(empty_res.value()->GetIds()[i] == -1);
        }

        // Multi-chunk SearchOnChunkWithBuf with an empty middle chunk [4, 8) skipped.
        auto multi_fixture = SortedListTestFixture::Create(12, {1, 2, 9, 11});
        const float* chunk_ptrs[3] = {base.data(), base.data() + 4 * dim, base.data() + 8 * dim};
        const size_t chunk_lims[4] = {0, 4, 8, 12};
        auto multi_ds = knowhere::GenDataSet(12, dim, chunk_ptrs);
        multi_ds->SetIsChunk(true);
        multi_ds->SetNumChunk(3);
        multi_ds->Set(knowhere::meta::EMB_LIST_OFFSET, static_cast<const size_t*>(chunk_lims));
        for (const auto& metric : {knowhere::metric::L2, knowhere::metric::COSINE}) {
            const knowhere::Json mconf = {
                {knowhere::meta::DIM, dim},
                {knowhere::meta::METRIC_TYPE, metric},
                {knowhere::meta::TOPK, 3},
            };
            std::vector<int64_t> ids_s(nq * 3, -1), ids_d(nq * 3, -1);
            std::vector<float> dis_s(nq * 3, 0.0F), dis_d(nq * 3, 0.0F);
            REQUIRE(knowhere::BruteForce::SearchOnChunkWithBuf<knowhere::fp32>(
                        multi_ds, query_ds, ids_s.data(), dis_s.data(), mconf, multi_fixture->MakeView(multi_fixture),
                        nullptr) == knowhere::Status::success);
            REQUIRE(knowhere::BruteForce::SearchOnChunkWithBuf<knowhere::fp32>(
                        multi_ds, query_ds, ids_d.data(), dis_d.data(), mconf, multi_fixture->MakeDenseReferenceView(),
                        nullptr) == knowhere::Status::success);
            REQUIRE(ids_s == ids_d);
            for (size_t i = 0; i < dis_s.size(); ++i) {
                REQUIRE(dis_s[i] == Catch::Approx(dis_d[i]).margin(1e-5F));
            }
        }

        // Binary BruteForce (HAMMING & JACCARD) + Substructure fallback.
        constexpr int64_t bin_dim = 16;
        const std::vector<uint8_t> bin_base = {
            0x0F, 0x00, 0x3F, 0x00, 0xFF, 0x0F, 0xAA, 0x55, 0x01, 0x80, 0xFF, 0xFF,
        };
        const std::vector<uint8_t> bin_q = {0x3F, 0x00};
        auto bin_base_ds = knowhere::GenDataSet(6, bin_dim, bin_base.data());
        auto bin_q_ds = knowhere::GenDataSet(1, bin_dim, bin_q.data());
        auto bin_fixture = SortedListTestFixture::Create(6, {0, 1, 2, 4, 5});
        for (const auto& bmetric :
             {knowhere::metric::HAMMING, knowhere::metric::JACCARD, knowhere::metric::SUBSTRUCTURE}) {
            const knowhere::Json bconf = {
                {knowhere::meta::DIM, bin_dim},
                {knowhere::meta::METRIC_TYPE, bmetric},
                {knowhere::meta::TOPK, 3},
            };
            auto bs = knowhere::BruteForce::Search<knowhere::bin1>(bin_base_ds, bin_q_ds, bconf,
                                                                   bin_fixture->MakeView(bin_fixture), nullptr);
            auto bd = knowhere::BruteForce::Search<knowhere::bin1>(bin_base_ds, bin_q_ds, bconf,
                                                                   bin_fixture->MakeDenseReferenceView(), nullptr);
            REQUIRE(bs.has_value());
            REQUIRE(bd.has_value());
            REQUIRE(std::vector<int64_t>(bs.value()->GetIds(), bs.value()->GetIds() + 3) ==
                    std::vector<int64_t>(bd.value()->GetIds(), bd.value()->GetIds() + 3));
        }

        // BruteForce RangeSearch and AnnIterator edge-case Dense fallback.
        const knowhere::Json rconf = {
            {knowhere::meta::DIM, dim},
            {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
            {knowhere::meta::RADIUS, 100.0F},
        };
        auto rs_sorted =
            knowhere::BruteForce::RangeSearch<knowhere::fp32>(base_ds, query_ds, rconf, sorted_view, nullptr);
        auto rs_dense =
            knowhere::BruteForce::RangeSearch<knowhere::fp32>(base_ds, query_ds, rconf, dense_view, nullptr);
        REQUIRE(rs_sorted.has_value());
        REQUIRE(rs_dense.has_value());
        const size_t total_hits = rs_dense.value()->GetLims()[nq];
        REQUIRE(rs_sorted.value()->GetLims()[nq] == total_hits);

        auto it_sorted =
            knowhere::BruteForce::AnnIterator<knowhere::fp32>(base_ds, query_ds, l2_conf, sorted_view, false);
        auto it_dense =
            knowhere::BruteForce::AnnIterator<knowhere::fp32>(base_ds, query_ds, l2_conf, dense_view, false);
        REQUIRE(it_sorted.has_value());
        REQUIRE(it_dense.has_value());
        while (it_dense.value()[0]->HasNext().value()) {
            REQUIRE(it_sorted.value()[0]->HasNext().value());
            REQUIRE(it_sorted.value()[0]->Next().value().first == it_dense.value()[0]->Next().value().first);
        }

        // SparseRow BruteForce enumeration.
        std::vector<knowhere::sparse::SparseRow<float>> sp_rows(4);
        sp_rows[0] = knowhere::sparse::SparseRow<float>(2);
        sp_rows[0].set_at(0, 0, 1.0F);
        sp_rows[0].set_at(1, 2, 2.0F);
        sp_rows[1] = knowhere::sparse::SparseRow<float>(2);
        sp_rows[1].set_at(0, 0, 3.0F);
        sp_rows[1].set_at(1, 1, 1.0F);
        sp_rows[2] = knowhere::sparse::SparseRow<float>(1);
        sp_rows[2].set_at(0, 1, 5.0F);
        sp_rows[3] = knowhere::sparse::SparseRow<float>(2);
        sp_rows[3].set_at(0, 0, 2.0F);
        sp_rows[3].set_at(1, 2, 4.0F);
        std::vector<knowhere::sparse::SparseRow<float>> sp_q(1);
        sp_q[0] = knowhere::sparse::SparseRow<float>(2);
        sp_q[0].set_at(0, 0, 1.0F);
        sp_q[0].set_at(1, 2, 1.0F);
        auto sp_base_ds = knowhere::GenDataSet(4, 3, sp_rows.data());
        sp_base_ds->SetIsSparse(true);
        auto sp_q_ds = knowhere::GenDataSet(1, 3, sp_q.data());
        sp_q_ds->SetIsSparse(true);
        auto sp_fix = SortedListTestFixture::Create(4, {1, 3});
        const knowhere::Json sp_conf = {
            {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
            {knowhere::meta::TOPK, 2},
        };
        auto sp_s = knowhere::BruteForce::SearchSparse(sp_base_ds, sp_q_ds, sp_conf, sp_fix->MakeView(sp_fix), nullptr);
        auto sp_d =
            knowhere::BruteForce::SearchSparse(sp_base_ds, sp_q_ds, sp_conf, sp_fix->MakeDenseReferenceView(), nullptr);
        REQUIRE(sp_s.has_value());
        REQUIRE(sp_d.has_value());
        REQUIRE(std::vector<int64_t>(sp_s.value()->GetIds(), sp_s.value()->GetIds() + 2) ==
                std::vector<int64_t>(sp_d.value()->GetIds(), sp_d.value()->GetIds() + 2));

        // FlatIndexNode (FLAT L2/IP/COSINE + RangeSearch fallback, BIN_FLAT HAMMING/JACCARD).
        const auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
        for (const auto& fmetric : {knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE}) {
            auto flat_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>("FLAT", version);
            REQUIRE(flat_idx.has_value());
            REQUIRE(flat_idx.value().Node()->SupportsEnumerableFilter());
            const knowhere::Json fconf = {
                {knowhere::meta::DIM, dim},
                {knowhere::meta::METRIC_TYPE, fmetric},
                {knowhere::meta::TOPK, 4},
            };
            REQUIRE(flat_idx.value().Build(base_ds, fconf) == knowhere::Status::success);
            auto fs = flat_idx.value().Search(query_ds, fconf, sorted_view);
            auto fd = flat_idx.value().Search(query_ds, fconf, dense_view);
            REQUIRE(fs.has_value());
            REQUIRE(fd.has_value());
            for (int i = 0; i < nq * 4; ++i) {
                REQUIRE(fs.value()->GetIds()[i] == fd.value()->GetIds()[i]);
                REQUIRE(fs.value()->GetDistance()[i] == Catch::Approx(fd.value()->GetDistance()[i]).margin(1e-5F));
            }
            if (fmetric == knowhere::metric::L2) {
                auto frs = flat_idx.value().RangeSearch(query_ds, rconf, sorted_view);
                auto frd = flat_idx.value().RangeSearch(query_ds, rconf, dense_view);
                REQUIRE(frs.has_value());
                REQUIRE(frd.has_value());
                REQUIRE(frs.value()->GetLims()[nq] == frd.value()->GetLims()[nq]);
            }
        }

        for (const auto& bmetric : {knowhere::metric::HAMMING, knowhere::metric::JACCARD}) {
            auto bflat = knowhere::IndexFactory::Instance().Create<knowhere::bin1>("BIN_FLAT", version);
            REQUIRE(bflat.has_value());
            REQUIRE(bflat.value().Node()->SupportsEnumerableFilter());
            const knowhere::Json bconf = {
                {knowhere::meta::DIM, bin_dim},
                {knowhere::meta::METRIC_TYPE, bmetric},
                {knowhere::meta::TOPK, 3},
            };
            REQUIRE(bflat.value().Build(bin_base_ds, bconf) == knowhere::Status::success);
            auto bfs = bflat.value().Search(bin_q_ds, bconf, bin_fixture->MakeView(bin_fixture));
            auto bfd = bflat.value().Search(bin_q_ds, bconf, bin_fixture->MakeDenseReferenceView());
            REQUIRE(bfs.has_value());
            REQUIRE(bfd.has_value());
            REQUIRE(std::vector<int64_t>(bfs.value()->GetIds(), bfs.value()->GetIds() + 3) ==
                    std::vector<int64_t>(bfd.value()->GetIds(), bfd.value()->GetIds() + 3));
        }

        // Open-source FAISS HNSW family (HNSW Flat fp32/fp16/bin1, HNSW_SQ, HNSW_PQ, HNSW_PRQ, HNSW_RABITQ):
        // direct SortedList brute-force enumeration across Search, RangeSearch, and AnnIterator, plus MV / legacy
        // hnswlib / IVF_FLAT EnsureDense() fallback.
        {
#ifdef KNOWHERE_WITH_CARDINAL
            constexpr const char* kOssFaissHnswName = "HNSW_DEPRECATED";
#else
            const char* kOssFaissHnswName = knowhere::IndexEnum::INDEX_HNSW;
#endif
            constexpr int64_t h_nb = 256;
            constexpr int64_t h_nq = 2;
            constexpr int64_t h_dim = 32;
            std::vector<float> h_base(h_nb * h_dim);
            for (int64_t i = 0; i < h_nb; ++i) {
                for (int64_t d = 0; d < h_dim; ++d) {
                    h_base[i * h_dim + d] =
                        static_cast<float>(((i * 17 + d * 13) % 97) + 1) * 0.05F + static_cast<float>(d + 1) * 0.01F;
                }
            }
            std::vector<float> h_queries(h_nq * h_dim);
            for (int64_t d = 0; d < h_dim; ++d) {
                h_queries[d] = h_base[17 * h_dim + d] + 0.01F;
                h_queries[h_dim + d] = h_base[129 * h_dim + d] - 0.01F;
            }
            auto h_base_ds = knowhere::GenDataSet(h_nb, h_dim, h_base.data());
            auto h_q_ds = knowhere::GenDataSet(h_nq, h_dim, h_queries.data());

            // 5 valid IDs out of 256 (~98.05% filtered -> Dense reference also triggers HNSW's >=97% BF path so
            // Search, RangeSearch, and AnnIterator results are deterministic and identical).
            auto h_fix = SortedListTestFixture::Create(h_nb, {3, 17, 65, 129, 240});
            const auto h_sorted = h_fix->MakeView(h_fix);
            const auto h_dense = h_fix->MakeDenseReferenceView();

            // Oversized universe (universe > h_nb with trailing out-of-range valid ID 255 >= h_nb if tested on smaller
            // index, or 300 > 256): verifies PrepareBitset + count_filtered_bits prefix O(log V) path keeps
            // enumerable() == true without EnsureDense().
            auto h_over_fix = SortedListTestFixture::Create(h_nb + 64, {3, 17, 65, 129, 240, 280});
            const auto h_over_sorted = h_over_fix->MakeView(h_over_fix);

            auto verify_hnsw_enum_equivalence = [&](auto& idx, const auto& q_ds, const std::string& metric,
                                                    float radius, float range_filter, float dist_tol = 1e-4F) {
                REQUIRE(idx.Node()->SupportsEnumerableFilter());
                auto prep = idx.Node()->PrepareBitset(h_sorted);
                REQUIRE(prep.has_value());
                REQUIRE(prep.value().bitset.enumerable());

                auto prep_over = idx.Node()->PrepareBitset(h_over_sorted);
                REQUIRE(prep_over.has_value());
                REQUIRE(prep_over.value().bitset.enumerable());
                REQUIRE(prep_over.value().bitset.size() == static_cast<size_t>(h_nb));
                REQUIRE(prep_over.value().bitset.count() == static_cast<size_t>(h_nb - 5));

                const knowhere::Json sconf = {
                    {knowhere::meta::DIM, q_ds->GetDim()},
                    {knowhere::meta::METRIC_TYPE, metric},
                    {knowhere::meta::TOPK, 4},
                    {"ef", 32},
                };
                auto res_s = idx.Search(q_ds, sconf, h_sorted);
                auto res_d = idx.Search(q_ds, sconf, h_dense);
                auto res_over = idx.Search(q_ds, sconf, h_over_sorted);
                REQUIRE(res_s.has_value());
                REQUIRE(res_d.has_value());
                REQUIRE(res_over.has_value());
                for (int64_t i = 0; i < q_ds->GetRows() * 4; ++i) {
                    REQUIRE(res_s.value()->GetIds()[i] == res_d.value()->GetIds()[i]);
                    REQUIRE(res_over.value()->GetIds()[i] == res_d.value()->GetIds()[i]);
                    REQUIRE(res_s.value()->GetDistance()[i] ==
                            Catch::Approx(res_d.value()->GetDistance()[i]).margin(dist_tol));
                }

                const knowhere::Json rconf_h = {
                    {knowhere::meta::DIM, q_ds->GetDim()},
                    {knowhere::meta::METRIC_TYPE, metric},
                    {knowhere::meta::RADIUS, radius},
                    {knowhere::meta::RANGE_FILTER, range_filter},
                    {"ef", 32},
                };
                auto rs_s = idx.RangeSearch(q_ds, rconf_h, h_sorted);
                auto rs_d = idx.RangeSearch(q_ds, rconf_h, h_dense);
                REQUIRE(rs_s.has_value());
                REQUIRE(rs_d.has_value());
                REQUIRE(rs_s.value()->GetLims()[q_ds->GetRows()] == rs_d.value()->GetLims()[q_ds->GetRows()]);
                for (int64_t q = 0; q < q_ds->GetRows(); ++q) {
                    const size_t s_beg = rs_s.value()->GetLims()[q];
                    const size_t s_end = rs_s.value()->GetLims()[q + 1];
                    const size_t d_beg = rs_d.value()->GetLims()[q];
                    const size_t d_end = rs_d.value()->GetLims()[q + 1];
                    std::vector<int64_t> s_ids(rs_s.value()->GetIds() + s_beg, rs_s.value()->GetIds() + s_end);
                    std::vector<int64_t> d_ids(rs_d.value()->GetIds() + d_beg, rs_d.value()->GetIds() + d_end);
                    std::sort(s_ids.begin(), s_ids.end());
                    std::sort(d_ids.begin(), d_ids.end());
                    REQUIRE(s_ids == d_ids);
                }

                auto it_s = idx.AnnIterator(q_ds, sconf, h_sorted, false);
                auto it_d = idx.AnnIterator(q_ds, sconf, h_dense, false);
                REQUIRE(it_s.has_value());
                REQUIRE(it_d.has_value());
                for (int64_t q = 0; q < q_ds->GetRows(); ++q) {
                    size_t yielded = 0;
                    while (it_d.value()[q]->HasNext().value()) {
                        REQUIRE(it_s.value()[q]->HasNext().value());
                        auto ps = it_s.value()[q]->Next().value();
                        auto pd = it_d.value()[q]->Next().value();
                        REQUIRE(ps.first == pd.first);
                        REQUIRE(ps.second == Catch::Approx(pd.second).margin(dist_tol));
                        ++yielded;
                    }
                    REQUIRE_FALSE(it_s.value()[q]->HasNext().value());
                    REQUIRE(yielded == 5);
                }
            };

            // 1. OSS FAISS HNSW Flat (fp32 L2/IP/COSINE, fp16 L2/COSINE, bin1 HAMMING/JACCARD + V=0 empty set).
            for (const auto& hmetric : {knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE}) {
                auto h_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(kOssFaissHnswName, version);
                REQUIRE(h_idx.has_value());
                const knowhere::Json bconf = {
                    {knowhere::meta::DIM, h_dim},
                    {knowhere::meta::METRIC_TYPE, hmetric},
                    {"M", 8},
                    {"efConstruction", 40},
                };
                REQUIRE(h_idx.value().Build(h_base_ds, bconf) == knowhere::Status::success);
                const bool sim = (hmetric != knowhere::metric::L2);
                verify_hnsw_enum_equivalence(h_idx.value(), h_q_ds, hmetric, sim ? 0.0F : 500.0F,
                                             sim ? 10000.0F : 0.0F);

                if (hmetric == knowhere::metric::L2) {
                    auto empty_sorted = knowhere::BitsetView::FromSortedValidIds(nullptr, nullptr, 0, h_nb);
                    const knowhere::Json sconf = {
                        {knowhere::meta::DIM, h_dim},
                        {knowhere::meta::METRIC_TYPE, hmetric},
                        {knowhere::meta::TOPK, 4},
                        {"ef", 32},
                    };
                    auto es = h_idx.value().Search(h_q_ds, sconf, empty_sorted);
                    REQUIRE(es.has_value());
                    for (int i = 0; i < h_nq * 4; ++i) {
                        REQUIRE(es.value()->GetIds()[i] == -1);
                    }
                    auto eit = h_idx.value().AnnIterator(h_q_ds, sconf, empty_sorted, false);
                    REQUIRE(eit.has_value());
                    REQUIRE_FALSE(eit.value()[0]->HasNext().value());
                }
            }

            // fp16 OSS FAISS HNSW Flat
            {
                auto fp16_base = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(h_base_ds);
                auto fp16_q = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(h_q_ds);
                auto h16 = knowhere::IndexFactory::Instance().Create<knowhere::fp16>(kOssFaissHnswName, version);
                REQUIRE(h16.has_value());
                const knowhere::Json bconf = {
                    {knowhere::meta::DIM, h_dim},
                    {knowhere::meta::METRIC_TYPE, knowhere::metric::COSINE},
                    {"M", 8},
                    {"efConstruction", 40},
                };
                REQUIRE(h16.value().Build(fp16_base, bconf) == knowhere::Status::success);
                verify_hnsw_enum_equivalence(h16.value(), fp16_q, knowhere::metric::COSINE, 0.0F, 10.0F, 1e-3F);
            }

            // bin1 OSS FAISS HNSW Flat (HAMMING & JACCARD)
            {
                constexpr int64_t hb_dim = 64;
                std::vector<uint8_t> hb_base(h_nb * (hb_dim / 8));
                for (size_t i = 0; i < hb_base.size(); ++i) {
                    hb_base[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
                }
                std::vector<uint8_t> hb_q(hb_base.begin() + 17 * 8, hb_base.begin() + 18 * 8);
                auto hb_base_ds = knowhere::GenDataSet(h_nb, hb_dim, hb_base.data());
                auto hb_q_ds = knowhere::GenDataSet(1, hb_dim, hb_q.data());
                for (const auto& bmetric : {knowhere::metric::HAMMING, knowhere::metric::JACCARD}) {
                    auto hbin = knowhere::IndexFactory::Instance().Create<knowhere::bin1>(kOssFaissHnswName, version);
                    REQUIRE(hbin.has_value());
                    const knowhere::Json bconf = {
                        {knowhere::meta::DIM, hb_dim},
                        {knowhere::meta::METRIC_TYPE, bmetric},
                        {"M", 8},
                        {"efConstruction", 40},
                    };
                    REQUIRE(hbin.value().Build(hb_base_ds, bconf) == knowhere::Status::success);
                    const float brad = (bmetric == knowhere::metric::HAMMING) ? 64.0F : 1.0F;
                    verify_hnsw_enum_equivalence(hbin.value(), hb_q_ds, bmetric, brad, 0.0F);
                }
            }

            // 2. Quantized OSS FAISS HNSW family: HNSW_SQ, HNSW_PQ, HNSW_PRQ, HNSW_RABITQ (with & without refine).
            struct QuantHnswCase {
                const char* name;
                knowhere::Json extra_build;
            };
            const std::vector<QuantHnswCase> quant_cases = {
                {knowhere::IndexEnum::INDEX_HNSW_SQ, {{"sq_type", "SQ8"}, {"refine", false}}},
                {knowhere::IndexEnum::INDEX_HNSW_SQ, {{"sq_type", "SQ8"}, {"refine", true}, {"refine_type", "FP32"}}},
                {knowhere::IndexEnum::INDEX_HNSW_PQ,
                 {{"m", 4}, {"nbits", 8}, {"refine", true}, {"refine_type", "FP32"}}},
                {knowhere::IndexEnum::INDEX_HNSW_PRQ,
                 {{"m", 4}, {"nrq", 2}, {"nbits", 8}, {"refine", true}, {"refine_type", "FP32"}}},
                {knowhere::IndexEnum::INDEX_HNSW_RABITQ, {{"rbq_bits", 1}, {"refine", false}}},
                {knowhere::IndexEnum::INDEX_HNSW_RABITQ,
                 {{"rbq_bits", 1}, {"refine", true}, {"refine_type", "FP32"}}},
            };
            for (const auto& qcase : quant_cases) {
                for (const auto& qmetric : {knowhere::metric::L2, knowhere::metric::COSINE}) {
                    auto qidx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(qcase.name, version);
                    REQUIRE(qidx.has_value());
                    knowhere::Json bconf = {
                        {knowhere::meta::DIM, h_dim},
                        {knowhere::meta::METRIC_TYPE, qmetric},
                        {"M", 8},
                        {"efConstruction", 40},
                    };
                    bconf.update(qcase.extra_build);
                    REQUIRE(qidx.value().Build(h_base_ds, bconf) == knowhere::Status::success);
                    const bool sim = (qmetric != knowhere::metric::L2);
                    verify_hnsw_enum_equivalence(qidx.value(), h_q_ds, qmetric, sim ? -1.0F : 500.0F,
                                                 sim ? 10.0F : 0.0F, 1e-3F);
                }
            }

            // 3. Fallback coverage: OSS FAISS HNSW Partition-Key MV (multi-subindex SCALAR_INFO), legacy hnswlib
            // (version 5 < faiss_hnsw_support_version=6), and IVF_FLAT convert via EnsureDense() once.
            {
                std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>> scalar_info;
                std::vector<uint32_t> part0, part1;
                for (uint32_t i = 0; i < static_cast<uint32_t>(h_nb); ++i) {
                    (i < 128 ? part0 : part1).push_back(i);
                }
                scalar_info[100] = {part0, part1};
                auto mv_base_ds = knowhere::GenDataSet(h_nb, h_dim, h_base.data());
                mv_base_ds->Set(knowhere::meta::SCALAR_INFO, scalar_info);
                auto mv_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(kOssFaissHnswName, version);
                REQUIRE(mv_idx.has_value());
                const knowhere::Json mv_bconf = {
                    {knowhere::meta::DIM, h_dim},
                    {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                    {"M", 8},
                    {"efConstruction", 40},
                    {"partition_key_isolation_min_rows", 64},
                };
                REQUIRE(mv_idx.value().Build(mv_base_ds, mv_bconf) == knowhere::Status::success);
                REQUIRE_FALSE(mv_idx.value().Node()->SupportsEnumerableFilter());

                auto mv_fix = SortedListTestFixture::Create(h_nb, {3, 17, 65});
                const knowhere::Json mv_sconf = {
                    {knowhere::meta::DIM, h_dim},
                    {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                    {knowhere::meta::TOPK, 3},
                    {"ef", 32},
                };
                auto mvs = mv_idx.value().Search(h_q_ds, mv_sconf, mv_fix->MakeView(mv_fix));
                auto mvd = mv_idx.value().Search(h_q_ds, mv_sconf, mv_fix->MakeDenseReferenceView());
                REQUIRE(mvs.has_value());
                REQUIRE(mvd.has_value());
                REQUIRE(std::vector<int64_t>(mvs.value()->GetIds(), mvs.value()->GetIds() + 6) ==
                        std::vector<int64_t>(mvd.value()->GetIds(), mvd.value()->GetIds() + 6));
            }

            {
                constexpr int32_t kLegacyHnswlibVersion = 5;
                auto hnswlib_idx =
                    knowhere::IndexFactory::Instance().Create<knowhere::fp32>(kOssFaissHnswName, kLegacyHnswlibVersion);
                REQUIRE(hnswlib_idx.has_value());
                REQUIRE_FALSE(hnswlib_idx.value().Node()->SupportsEnumerableFilter());
                const knowhere::Json lconf = {
                    {knowhere::meta::DIM, h_dim},
                    {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                    {"M", 8},
                    {"efConstruction", 40},
                    {knowhere::meta::TOPK, 4},
                    {"ef", 32},
                };
                REQUIRE(hnswlib_idx.value().Build(h_base_ds, lconf) == knowhere::Status::success);
                auto ls = hnswlib_idx.value().Search(h_q_ds, lconf, h_sorted);
                auto ld = hnswlib_idx.value().Search(h_q_ds, lconf, h_dense);
                REQUIRE(ls.has_value());
                REQUIRE(ld.has_value());
                REQUIRE(std::vector<int64_t>(ls.value()->GetIds(), ls.value()->GetIds() + 8) ==
                        std::vector<int64_t>(ld.value()->GetIds(), ld.value()->GetIds() + 8));
            }
        }

#ifdef KNOWHERE_WITH_CARDINAL
        // Cardinal v2 HNSW: direct SortedList enumeration for Search, RangeSearch, and AnnIterator,
        // plus explicit EnsureDense() fallback for SearchHints, MultiTenant, EmbList, and legacy HNSW_DEPRECATED.
        {
            constexpr int64_t c_nb = 64;
            constexpr int64_t c_dim = 8;
            std::vector<float> c_base(c_nb * c_dim);
            std::vector<int64_t> cluster_ids(c_nb);
            std::vector<float> cluster_dists(c_nb, 0.1F);
            for (int64_t i = 0; i < c_nb; ++i) {
                cluster_ids[i] = i / 16;
                for (int64_t d = 0; d < c_dim; ++d) {
                    c_base[i * c_dim + d] = static_cast<float>((i + 1) * (d + 1)) * 0.1F;
                }
            }
            const std::vector<float> c_queries = {
                0.5F, 1.0F, 1.5F, 2.0F, 2.5F, 3.0F, 3.5F, 4.0F, 3.0F, 6.0F, 9.0F, 12.0F, 15.0F, 18.0F, 21.0F, 24.0F,
            };
            auto c_base_ds = knowhere::GenDataSet(c_nb, c_dim, c_base.data());
            c_base_ds->SetClusterData(knowhere::ClusterData{cluster_ids, cluster_dists});
            auto c_q_ds = knowhere::GenDataSet(2, c_dim, c_queries.data());

            auto c_fix = SortedListTestFixture::Create(c_nb, {2, 5, 11, 19, 27, 35, 48, 61});
            const auto c_sorted = c_fix->MakeView(c_fix);
            const auto c_dense = c_fix->MakeDenseReferenceView();

            const auto v2_version = knowhere::Version::GetMaximumVersion().VersionNumber();
            for (const auto& cmetric : {knowhere::metric::L2, knowhere::metric::COSINE}) {
                auto c_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_HNSW,
                                                                                       v2_version);
                REQUIRE(c_idx.has_value());
                const knowhere::Json c_build_conf = {
                    {knowhere::meta::DIM, c_dim},
                    {knowhere::meta::METRIC_TYPE, cmetric},
                    {"M", 8},
                    {"efConstruction", 40},
                };
                REQUIRE(c_idx.value().Build(c_base_ds, c_build_conf) == knowhere::Status::success);

                const knowhere::Json c_sconf = {
                    {knowhere::meta::DIM, c_dim},
                    {knowhere::meta::METRIC_TYPE, cmetric},
                    {knowhere::meta::TOPK, 5},
                    {"ef", 32},
                };
                auto cs = c_idx.value().Search(c_q_ds, c_sconf, c_sorted);
                auto cd = c_idx.value().Search(c_q_ds, c_sconf, c_dense);
                REQUIRE(cs.has_value());
                REQUIRE(cd.has_value());
                REQUIRE(c_sorted.is_sorted_list());
                for (int i = 0; i < 2 * 5; ++i) {
                    REQUIRE(cs.value()->GetIds()[i] == cd.value()->GetIds()[i]);
                    REQUIRE(cs.value()->GetDistance()[i] == Catch::Approx(cd.value()->GetDistance()[i]).margin(1e-3F));
                }

                if (cmetric == knowhere::metric::L2) {
                    // Cardinal RangeSearch via AnnIterator + BruteForceSearcher::NextWithWorkspaceImpl enumeration.
                    const knowhere::Json c_rconf = {
                        {knowhere::meta::DIM, c_dim},
                        {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                        {knowhere::meta::RADIUS, 5000.0F},
                        {"ef", 32},
                    };
                    auto crs = c_idx.value().RangeSearch(c_q_ds, c_rconf, c_sorted);
                    auto crd = c_idx.value().RangeSearch(c_q_ds, c_rconf, c_dense);
                    REQUIRE(crs.has_value());
                    REQUIRE(crd.has_value());
                    REQUIRE(crs.value()->GetLims()[2] == crd.value()->GetLims()[2]);

                    // Cardinal AnnIterator direct SortedList enumeration.
                    auto cit_s = c_idx.value().AnnIterator(c_q_ds, c_sconf, c_sorted, false);
                    auto cit_d = c_idx.value().AnnIterator(c_q_ds, c_sconf, c_dense, false);
                    REQUIRE(cit_s.has_value());
                    REQUIRE(cit_d.has_value());
                    for (int q = 0; q < 2; ++q) {
                        while (cit_d.value()[q]->HasNext().value()) {
                            REQUIRE(cit_s.value()[q]->HasNext().value());
                            REQUIRE(cit_s.value()[q]->Next().value().first == cit_d.value()[q]->Next().value().first);
                        }
                    }

                    // Edge case 1: SearchHints attached -> PrepareFilterChecker triggers EnsureDense() fallback
                    // cleanly.
                    auto hinted_q = knowhere::GenDataSet(2, c_dim, c_queries.data());
                    hinted_q->SetSearchHints({knowhere::SearchHint{{0, 1}}, knowhere::SearchHint{{2, 3}}});
                    auto chs = c_idx.value().Search(hinted_q, c_sconf, c_sorted);
                    auto chd = c_idx.value().Search(hinted_q, c_sconf, c_dense);
                    REQUIRE(chs.has_value());
                    REQUIRE(chd.has_value());
                    REQUIRE(std::vector<int64_t>(chs.value()->GetIds(), chs.value()->GetIds() + 10) ==
                            std::vector<int64_t>(chd.value()->GetIds(), chd.value()->GetIds() + 10));
                }
            }

            // Edge case 2: Routed Cardinal v1 (version 8 -> HNSW_V1) & legacy hnswlib (HNSW_DEPRECATED version 5) ->
            // EnsureDense() once.
            constexpr int32_t kRoutedV1Version = 8;
            constexpr int32_t kLegacyHnswlibVersion = 5;
            for (const auto& [fb_name, fb_ver] :
                 {std::pair<const char*, int32_t>{knowhere::IndexEnum::INDEX_HNSW, kRoutedV1Version},
                  std::pair<const char*, int32_t>{"HNSW_DEPRECATED", kLegacyHnswlibVersion}}) {
                auto legacy_idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(fb_name, fb_ver);
                REQUIRE(legacy_idx.has_value());
                REQUIRE_FALSE(legacy_idx.value().Node()->SupportsEnumerableFilter());
                const knowhere::Json leg_conf = {
                    {knowhere::meta::DIM, c_dim},
                    {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                    {"M", 8},
                    {"efConstruction", 40},
                    {knowhere::meta::TOPK, 5},
                    {"ef", 32},
                };
                auto plain_base_ds = knowhere::GenDataSet(c_nb, c_dim, c_base.data());
                REQUIRE(legacy_idx.value().Build(plain_base_ds, leg_conf) == knowhere::Status::success);
                auto ls = legacy_idx.value().Search(c_q_ds, leg_conf, c_sorted);
                auto ld = legacy_idx.value().Search(c_q_ds, leg_conf, c_dense);
                REQUIRE(ls.has_value());
                REQUIRE(ld.has_value());
                REQUIRE(std::vector<int64_t>(ls.value()->GetIds(), ls.value()->GetIds() + 10) ==
                        std::vector<int64_t>(ld.value()->GetIds(), ld.value()->GetIds() + 10));
            }

            // Edge case 3: EmbList (MAX_SIM_L2) on Cardinal HNSW -> Index<T>::Search triggers EnsureDense().
            std::vector<size_t> el_offsets = {0};
            for (size_t list_i = 0; list_i < 16; ++list_i) {
                el_offsets.push_back((list_i + 1) * 4);
            }
            auto el_base_ds = knowhere::GenDataSet(c_nb, c_dim, c_base.data());
            el_base_ds->Set(knowhere::meta::EMB_LIST_OFFSET, static_cast<const size_t*>(el_offsets.data()));
            el_base_ds->Set(knowhere::meta::EMB_LIST_COUNT, int64_t{16});
            const std::vector<size_t> q_el_offsets = {0, 1, 2};
            auto el_q_ds = knowhere::GenDataSet(2, c_dim, c_queries.data());
            el_q_ds->Set(knowhere::meta::EMB_LIST_OFFSET, static_cast<const size_t*>(q_el_offsets.data()));
            el_q_ds->Set(knowhere::meta::EMB_LIST_COUNT, int64_t{2});
            el_q_ds->Set(knowhere::meta::NQ, int64_t{2});

            auto el_idx =
                knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_HNSW, v2_version);
            REQUIRE(el_idx.has_value());
            const knowhere::Json el_conf = {
                {knowhere::meta::DIM, c_dim},
                {knowhere::meta::METRIC_TYPE, "MAX_SIM_L2"},
                {"M", 8},
                {"efConstruction", 40},
                {knowhere::meta::TOPK, 3},
                {"ef", 32},
            };
            REQUIRE(el_idx.value().Build(el_base_ds, el_conf) == knowhere::Status::success);
            REQUIRE_FALSE(el_idx.value().Node()->SupportsEnumerableFilter());
            auto el_fix = SortedListTestFixture::Create(16, {1, 4, 9, 14});
            auto els = el_idx.value().Search(el_q_ds, el_conf, el_fix->MakeView(el_fix));
            auto eld = el_idx.value().Search(el_q_ds, el_conf, el_fix->MakeDenseReferenceView());
            REQUIRE(els.has_value());
            REQUIRE(eld.has_value());
            REQUIRE(std::vector<int64_t>(els.value()->GetIds(), els.value()->GetIds() + 6) ==
                    std::vector<int64_t>(eld.value()->GetIds(), eld.value()->GetIds() + 6));
        }
#endif
    }
}
