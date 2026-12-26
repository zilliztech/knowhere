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
#include "knowhere/index/index_node.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/index/index_node_thread_pool_wrapper.h"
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

struct EnumerableTestFixture {
    size_t universe = 0;
    std::vector<int32_t> unset_ids;
    std::vector<uint8_t> dense_bytes;
    bool return_null_dense = false;
    mutable size_t read_calls = 0;
    mutable size_t dense_calls = 0;

    static std::shared_ptr<EnumerableTestFixture>
    Create(size_t universe, const std::vector<int32_t>& unset_ids) {
        auto fixture = std::make_shared<EnumerableTestFixture>();
        fixture->universe = universe;
        fixture->unset_ids = unset_ids;
        fixture->dense_bytes.assign((universe + 7) / 8, 0xFF);
        for (int32_t id : unset_ids) {
            const auto pos = static_cast<size_t>(id);
            fixture->dense_bytes[pos >> 3] &= static_cast<uint8_t>(~(1U << (pos & 7)));
        }
        if ((universe & 7) != 0 && !fixture->dense_bytes.empty()) {
            const uint8_t tail_mask = static_cast<uint8_t>((1U << (universe & 7)) - 1);
            fixture->dense_bytes.back() &= tail_mask;
        }
        return fixture;
    }

    static size_t
    ReadUnset(const void* ctx, size_t& cursor, int32_t* out, size_t capacity) {
        const auto* self = static_cast<const EnumerableTestFixture*>(ctx);
        ++self->read_calls;
        if (cursor >= self->unset_ids.size() || capacity == 0) {
            return 0;
        }
        const size_t n = std::min(capacity, self->unset_ids.size() - cursor);
        std::copy_n(self->unset_ids.data() + cursor, n, out);
        cursor += n;
        return n;
    }

    static const uint8_t*
    EnsureDense(const void* ctx) {
        const auto* self = static_cast<const EnumerableTestFixture*>(ctx);
        ++self->dense_calls;
        return self->return_null_dense ? nullptr : self->dense_bytes.data();
    }

    knowhere::BitsetView
    MakeView(const std::shared_ptr<EnumerableTestFixture>& owner) const {
        return knowhere::BitsetView::FromEnumerable(owner, this, universe, universe - unset_ids.size(), &ReadUnset,
                                                    &EnsureDense);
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

TEST_CASE("BitsetView FromEnumerable validates factory arguments and universe bounds", "[bitset][enumerable]") {
    auto fixture = EnumerableTestFixture::Create(16, {1, 9, 15});
    constexpr size_t kMaxUniverse = static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1;

    REQUIRE_THROWS_AS(
        knowhere::BitsetView::FromEnumerable(nullptr, fixture.get(), 16, 13, &EnumerableTestFixture::ReadUnset,
                                             &EnumerableTestFixture::EnsureDense),
        std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromEnumerable(fixture, nullptr, 16, 13, &EnumerableTestFixture::ReadUnset,
                                                           &EnumerableTestFixture::EnsureDense),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromEnumerable(fixture, fixture.get(), 16, 13, nullptr,
                                                           &EnumerableTestFixture::EnsureDense),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(knowhere::BitsetView::FromEnumerable(fixture, fixture.get(), 16, 13,
                                                           &EnumerableTestFixture::ReadUnset, nullptr),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        knowhere::BitsetView::FromEnumerable(fixture, fixture.get(), 0, 0, &EnumerableTestFixture::ReadUnset,
                                             &EnumerableTestFixture::EnsureDense),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        knowhere::BitsetView::FromEnumerable(fixture, fixture.get(), kMaxUniverse + 1, 0,
                                             &EnumerableTestFixture::ReadUnset, &EnumerableTestFixture::EnsureDense),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        knowhere::BitsetView::FromEnumerable(fixture, fixture.get(), 16, 17, &EnumerableTestFixture::ReadUnset,
                                             &EnumerableTestFixture::EnsureDense),
        std::invalid_argument);

    auto max_view =
        knowhere::BitsetView::FromEnumerable(fixture, fixture.get(), kMaxUniverse, kMaxUniverse - 1,
                                             &EnumerableTestFixture::ReadUnset, &EnumerableTestFixture::EnsureDense);
    REQUIRE(max_view.enumerable());
    REQUIRE(max_view.num_bits() == kMaxUniverse);

    auto view = fixture->MakeView(fixture);
    REQUIRE(view.enumerable());
    REQUIRE(view.is_bitmap());
    REQUIRE_FALSE(view.supports_direct_test(16));

    size_t cursor_a = 0;
    size_t cursor_b = 0;
    int32_t out[2] = {-1, -1};
    REQUIRE(view.read_unset(cursor_a, out, 2) == 2);
    REQUIRE(out[0] == 1);
    REQUIRE(out[1] == 9);
    REQUIRE(view.read_unset(cursor_b, out, 1) == 1);
    REQUIRE(out[0] == 1);
    REQUIRE(view.read_unset(cursor_a, out, 2) == 1);
    REQUIRE(out[0] == 15);
    REQUIRE(view.read_unset(cursor_a, out, 2) == 0);
    REQUIRE(fixture->dense_calls == 0);
}

TEST_CASE("BitsetView enumerable one-way fallback caches dense pointer and validates null return",
          "[bitset][enumerable]") {
    SECTION("const data() and EnsureDense() share a single one-way transition") {
        auto fixture = EnumerableTestFixture::Create(70, {2, 33, 68});
        const knowhere::BitsetView const_view = fixture->MakeView(fixture);

        REQUIRE(const_view.enumerable());
        REQUIRE_FALSE(const_view.supports_direct_test(70));

        // First const bitmap access materializes once and caches bits_.
        REQUIRE_FALSE(const_view.test(2));
        REQUIRE(const_view.test(0));
        REQUIRE_FALSE(const_view.enumerable());
        REQUIRE(const_view.supports_direct_test(70));
        REQUIRE_FALSE(const_view.test_direct(33));
        REQUIRE(const_view.test_direct(34));
        REQUIRE(const_view.get_first_valid_index() == 2);
        REQUIRE(const_view.next_valid_index(3) == 33);
        REQUIRE(const_view.next_valid_index(34) == 68);
        REQUIRE(const_view.next_valid_index(69) == 70);
        REQUIRE(const_view.previous_valid_index(68).value() == 33);
        REQUIRE(const_view.range_all_filtered(3, 33));
        REQUIRE_FALSE(const_view.range_all_filtered(2, 33));
        REQUIRE(const_view.to_string(0, 4) == "1101");
        REQUIRE(fixture->dense_calls == 1);

        size_t cursor = 0;
        int32_t id = -1;
        REQUIRE_THROWS_AS(const_view.read_unset(cursor, &id, 1), std::logic_error);

        // Multi-block (> 512 bits) forward/backward scan as the first const access
        // materializes once and skips 8-word blocks cleanly.
        auto block_fixture = EnumerableTestFixture::Create(1300, {700});
        const knowhere::BitsetView block_view = block_fixture->MakeView(block_fixture);
        REQUIRE(block_view.next_valid_index(0) == 700);
        REQUIRE(block_view.previous_valid_index(1300).value() == 700);
        REQUIRE_FALSE(block_view.previous_valid_index(700).has_value());
        REQUIRE(block_fixture->dense_calls == 1);
    }

    SECTION("set_id_offset, set_out_ids, and set_candidate_evaluator enforce representation invariants") {
        auto fixture = EnumerableTestFixture::Create(16, {3, 10});

        auto offset_view = fixture->MakeView(fixture);
        offset_view.set_id_offset(2);
        REQUIRE_FALSE(offset_view.enumerable());
        REQUIRE(fixture->dense_calls == 1);
        REQUIRE_FALSE(offset_view.test(1));

        auto mapped_view = fixture->MakeView(fixture);
        auto out_ids = MakeIdArray({10, 4});
        mapped_view.set_out_ids(out_ids, 2);
        REQUIRE_FALSE(mapped_view.enumerable());
        REQUIRE(fixture->dense_calls == 2);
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

    SECTION("null return from EnsureDense callback is rejected") {
        auto fixture = EnumerableTestFixture::Create(16, {1});
        fixture->return_null_dense = true;
        auto view = fixture->MakeView(fixture);

        REQUIRE_THROWS_AS(view.EnsureDense(), std::logic_error);
        REQUIRE_THROWS_AS(view.data(), std::logic_error);
    }
}

TEST_CASE("BitsetView DenseSubview validates bounds, retains owner, and propagates require_id_boundary",
          "[bitset][enumerable]") {
    knowhere::BitsetView null_backed(nullptr, 16);
    REQUIRE_THROWS_AS(null_backed.DenseSubview(8, 8), std::invalid_argument);
    REQUIRE(null_backed.DenseSubview(8, 0).empty());

    auto fixture = EnumerableTestFixture::Create(16, {8, 9, 10, 11, 12, 13, 14, 15});
    std::weak_ptr<EnumerableTestFixture> weak_fixture = fixture;
    auto view = fixture->MakeView(fixture);
    view.set_require_id_boundary(true);

    REQUIRE_THROWS_AS(view.DenseSubview(3, 8), std::invalid_argument);
    REQUIRE_THROWS_AS(view.DenseSubview(16, 1), std::invalid_argument);

    // Slice [8, 16) has zero filtered bits, so require_id_boundary_ must keep empty() false.
    knowhere::BitsetView subview = view.DenseSubview(8, 8);
    REQUIRE(fixture->dense_calls == 1);
    view = {};
    fixture.reset();
    REQUIRE_FALSE(weak_fixture.expired());

    subview.count_filtered_bits(0, 8);
    REQUIRE(subview.count() == 0);
    REQUIRE(subview.size() == 8);
    REQUIRE_FALSE(subview.empty());
    REQUIRE_FALSE(subview.test(7));
    REQUIRE(subview.test(8));

    subview = {};
    REQUIRE(weak_fixture.expired());
}

TEST_CASE("BitsetView enumerable count_filtered_bits fast path and PrepareBitset / BruteForce integration",
          "[bitset][enumerable][count]") {
    SECTION("count_filtered_bits fast path handles bit_count >= num_bits and restores overridden counters") {
        auto fixture = EnumerableTestFixture::Create(16, {2, 7, 14});
        auto view = fixture->MakeView(fixture);

        // Temporarily override counters, then recount full range (and > num_bits_ for growing segment).
        view.set_vector_count(8);
        view.set_filter_count(0);
        view.count_filtered_bits(0, 16);
        REQUIRE(view.enumerable());
        REQUIRE(view.size() == 16);
        REQUIRE(view.count() == 13);
        REQUIRE_FALSE(view.empty());
        REQUIRE(fixture->dense_calls == 0);

        view.count_filtered_bits(0, 24);
        REQUIRE(view.enumerable());
        REQUIRE(view.size() == 16);
        REQUIRE(view.count() == 13);
        REQUIRE(fixture->dense_calls == 0);

        // Subrange or valid_bitmap triggers one-way Dense fallback.
        auto subrange_view = view;
        subrange_view.count_filtered_bits(0, 8);
        REQUIRE_FALSE(subrange_view.enumerable());
        REQUIRE(subrange_view.size() == 8);
        REQUIRE(subrange_view.count() == 6);
        REQUIRE(fixture->dense_calls == 1);

        auto valid_bm = MakeBitmap(16, {0, 2, 7, 10});
        auto valid_view = view;
        valid_view.count_filtered_bits(0, 16, valid_bm.data());
        REQUIRE_FALSE(valid_view.enumerable());
        REQUIRE(valid_view.size() == 4);
        REQUIRE(valid_view.count() == 2);
        REQUIRE(fixture->dense_calls == 2);
    }

    SECTION("IndexNode::PrepareBitset and wrappers gate enumerable views and reject null materialization") {
        auto fixture = EnumerableTestFixture::Create(16, {1, 5, 12});

        EnumerableFakeIndexNode capable_node;
        capable_node.supports_enumerable = true;
        capable_node.payload_count = 20;  // Count() > num_bits_ stays enumerable
        auto prepared_capable = capable_node.PrepareBitset(fixture->MakeView(fixture));
        REQUIRE(prepared_capable.has_value());
        REQUIRE(prepared_capable.value().bitset.enumerable());
        REQUIRE(prepared_capable.value().bitset.size() == 20);
        REQUIRE(prepared_capable.value().bitset.count() == 17);
        REQUIRE(fixture->dense_calls == 0);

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
        REQUIRE_FALSE(prepared_fallback.value().bitset.enumerable());
        REQUIRE(prepared_fallback.value().bitset.count() == 13);
        REQUIRE(fixture->dense_calls == 1);

        fixture->return_null_dense = true;
        auto prepared_bad = fallback_node.PrepareBitset(fixture->MakeView(fixture));
        REQUIRE_FALSE(prepared_bad.has_value());
        REQUIRE(prepared_bad.error() == knowhere::Status::invalid_args);
    }

    SECTION("BruteForce::Search materializes enumerable view once across vectors and queries") {
        constexpr int64_t nb = 6;
        constexpr int64_t nq = 2;
        constexpr int64_t dim = 2;
        const std::vector<float> base = {
            0.0F, 0.0F,  // 0: filtered
            1.0F, 0.0F,  // 1: valid
            2.0F, 0.0F,  // 2: filtered
            3.0F, 0.0F,  // 3: filtered
            4.0F, 0.0F,  // 4: valid
            5.0F, 0.0F,  // 5: filtered
        };
        const std::vector<float> queries = {
            0.0F,
            0.0F,
            5.0F,
            0.0F,
        };
        auto base_ds = knowhere::GenDataSet(nb, dim, base.data());
        auto query_ds = knowhere::GenDataSet(nq, dim, queries.data());
        const knowhere::Json conf = {
            {knowhere::meta::DIM, dim},
            {knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
            {knowhere::meta::TOPK, 2},
        };

        auto fixture = EnumerableTestFixture::Create(nb, {1, 4});
        const auto view = fixture->MakeView(fixture);
        auto res = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, conf, view, nullptr);
        REQUIRE(res.has_value());
        REQUIRE(fixture->dense_calls == 1);

        const auto* ids = res.value()->GetIds();
        REQUIRE(std::vector<int64_t>(ids, ids + 4) == std::vector<int64_t>{1, 4, 4, 1});
    }
}
