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

#ifndef BITSET_H
#define BITSET_H

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "knowhere/array_store.h"
#include "knowhere/candidate_evaluator.h"

namespace knowhere {

// Filter view representing a tagged union of either:
//   1. Dense bitmap: `bits_` addressed by public IDs (`1` = filtered, `0` = valid), or
//   2. Sorted valid-ID list: ascending unique `int32_t` public row IDs in `[0, num_bits_)`.
//
// When in sorted-list mode (`is_sorted_list() == true`), backends must either
// consume `sorted_valid_ids()` directly via brute-force enumeration, or
// explicitly convert to Dense at preparation entry via `EnsureDense()`. Calling
// raw bitmap / per-ID test methods (`data()`, `test()`, etc.) on an unconverted
// `const BitsetView` throws `std::logic_error` to surface unadapted paths.
//
// When a deferred candidate evaluator is attached, `bits_` carries mandatory
// exclusions only (for example MVCC visibility) and `is_bitmap()` is false.
class BitsetView {
 public:
    static constexpr size_t kMaxEnumerableUniverse = static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1;

    // Constructs a sorted-list filter view over ascending unique valid public row IDs.
    // `owner` optionally retains backing memory; when `valid_count == 0`, `valid_ids`
    // may be nullptr (representing an all-filtered segment).
    static BitsetView
    FromSortedValidIds(std::shared_ptr<const void> owner, const int32_t* valid_ids, size_t valid_count,
                       size_t universe) {
        if (universe == 0 || universe > kMaxEnumerableUniverse || valid_count > universe ||
            (valid_count > 0 && valid_ids == nullptr)) {
            throw std::invalid_argument("Invalid sorted-list filter view");
        }
        if (valid_count > 0 && (valid_ids[0] < 0 || static_cast<size_t>(valid_ids[valid_count - 1]) >= universe ||
                                (valid_count > 1 && valid_ids[0] >= valid_ids[valid_count - 1]))) {
            throw std::invalid_argument("Sorted valid IDs out of universe bounds or not strictly ascending");
        }
        BitsetView view(nullptr, universe, universe - valid_count);
        view.owner_ = std::move(owner);
        view.sorted_valid_ids_ = valid_ids;
        view.sorted_valid_count_ = valid_count;
        view.is_sorted_list_ = true;
        return view;
    }

    bool
    is_sorted_list() const noexcept {
        return is_sorted_list_;
    }

    bool
    enumerable() const noexcept {
        return is_sorted_list_ && candidate_evaluator_ == nullptr && !has_out_ids() && id_offset_ == 0;
    }

    const int32_t*
    sorted_valid_ids() const {
        if (!enumerable()) {
            throw std::logic_error("Filter is not in sorted-list mode");
        }
        return sorted_valid_ids_;
    }

    size_t
    sorted_valid_count() const {
        if (!enumerable()) {
            throw std::logic_error("Filter is not in sorted-list mode");
        }
        return sorted_valid_count_;
    }

    // Explicitly materializes a Knowhere-owned Dense bitmap from the sorted valid
    // ID list (one-way transition; no Milvus callback required). No-op if already Dense.
    void
    EnsureDense() {
        if (!is_sorted_list_) {
            return;
        }
        const size_t bytes = byte_size();
        auto dense = std::make_shared<std::vector<uint8_t>>(bytes, uint8_t{0xFF});
        uint8_t* __restrict raw = dense->data();
        int32_t prev = -1;
        for (size_t i = 0; i < sorted_valid_count_; ++i) {
            const int32_t id = sorted_valid_ids_[i];
            if (id <= prev || static_cast<size_t>(id) >= num_bits_) {
                throw std::invalid_argument("Sorted valid IDs must be strictly ascending within universe");
            }
            prev = id;
            const size_t pos = static_cast<size_t>(id);
            raw[pos >> 3] &= static_cast<uint8_t>(~(uint8_t{1} << (pos & 7)));
        }
        if ((num_bits_ & 7) != 0 && bytes > 0) {
            raw[bytes - 1] &= static_cast<uint8_t>((1U << (num_bits_ & 7)) - 1);
        }
        bits_ = dense->data();
        owner_ = std::move(dense);
        sorted_valid_ids_ = nullptr;
        sorted_valid_count_ = 0;
        is_sorted_list_ = false;
    }

    // A byte-aligned compatibility slice retains `owner_` lifetime. Requires an
    // already-materialized Dense bitmap (`EnsureDense()` must be called explicitly first).
    BitsetView
    DenseSubview(size_t offset, size_t length) const {
        if (is_sorted_list_) {
            throw std::logic_error("Sorted-list filter requires explicit EnsureDense() before DenseSubview()");
        }
        if (candidate_evaluator_ != nullptr || has_out_ids() || id_offset_ != 0 || (offset & 7) != 0 ||
            offset > num_bits_ || length > num_bits_ - offset) {
            throw std::invalid_argument("Invalid raw bitmap subview");
        }
        if (length == 0) {
            return {};
        }
        const auto* raw = data();
        if (raw == nullptr) {
            throw std::invalid_argument("Invalid raw bitmap subview");
        }
        BitsetView view(raw + (offset >> 3), length);
        view.owner_ = owner_;
        view.require_id_boundary_ = require_id_boundary_;
        return view;
    }

    // Zero-copy prefix slice `[0, length)` for sorted-list views (O(log V)).
    // Preserves `owner_` and `require_id_boundary_`.
    BitsetView
    PrefixView(size_t length) const {
        if (!enumerable() || length > num_bits_) {
            throw std::invalid_argument("PrefixView requires an enumerable sorted-list filter and length <= num_bits");
        }
        if (length == 0) {
            return {};
        }
        const size_t prefix_cnt =
            (sorted_valid_count_ == 0 || sorted_valid_ids_ == nullptr)
                ? 0
                : static_cast<size_t>(std::lower_bound(sorted_valid_ids_, sorted_valid_ids_ + sorted_valid_count_,
                                                       length > static_cast<size_t>(std::numeric_limits<int32_t>::max())
                                                           ? std::numeric_limits<int32_t>::max()
                                                           : static_cast<int32_t>(length)) -
                                      sorted_valid_ids_);
        BitsetView view = FromSortedValidIds(owner_, prefix_cnt == 0 ? nullptr : sorted_valid_ids_, prefix_cnt, length);
        view.require_id_boundary_ = require_id_boundary_;
        return view;
    }

    BitsetView() = default;
    ~BitsetView() = default;

    BitsetView(const uint8_t* data, size_t num_bits, std::optional<size_t> filtered_count = std::nullopt)
        : bits_(data), num_bits_(num_bits), vector_count_(num_bits), filtered_count_(filtered_count) {
    }

    BitsetView(const std::nullptr_t) : BitsetView() {
    }

    // Attaches or clears a non-owning deferred predicate descriptor and strategy.
    // Bitmap counts remain mandatory-only; the descriptor and its backing context
    // must outlive synchronous search execution.
    void
    set_candidate_evaluator(const CandidateEvaluatorView* evaluator, FilterStrategy strategy = FilterStrategy::In) {
        if (evaluator == nullptr) {
            candidate_evaluator_ = nullptr;
            filter_strategy_ = FilterStrategy::Pre;
            if (num_bits_ == 0) {
                vector_count_ = 0;
            }
            return;
        }
        if (!evaluator->valid() || strategy == FilterStrategy::Pre) {
            throw std::invalid_argument("invalid candidate evaluator descriptor or strategy");
        }
        if (is_sorted_list_) {
            throw std::invalid_argument("cannot attach candidate evaluator to sorted-list filter");
        }
        if (num_bits_ != 0 && num_bits_ != evaluator->row_count) {
            throw std::invalid_argument("candidate evaluator requires a consistent public row domain");
        }
        candidate_evaluator_ = evaluator;
        filter_strategy_ = strategy;
        if (num_bits_ == 0) {
            vector_count_ = evaluator->row_count;
        }
    }

    bool
    is_bitmap() const noexcept {
        return candidate_evaluator_ == nullptr;
    }

    const CandidateEvaluatorView*
    candidate_evaluator() const noexcept {
        return candidate_evaluator_;
    }

    FilterStrategy
    filter_strategy() const noexcept {
        return filter_strategy_;
    }

    bool
    empty() const {
        if (candidate_evaluator_ != nullptr) {
            return false;
        }
        if (num_bits_ == 0) {
            return true;
        }
        if (!filtered_count_.has_value() || filtered_count_.value() != 0) {
            return false;
        }
        return !has_id_boundary_filter_();
    }

    size_t
    size() const {
        return vector_count_;
    }

    bool
    has_known_count() const {
        return num_bits_ == 0 || filtered_count_.has_value();
    }

    size_t
    count() const {
        if (num_bits_ == 0) {
            return 0;
        }
        if (!filtered_count_.has_value()) {
            throw std::logic_error("BitsetView filtered count is unknown");
        }
        return filtered_count_.value();
    }

    size_t
    byte_size() const {
        return (num_bits_ + 8 - 1) >> 3;
    }

    size_t
    num_bits() const {
        return num_bits_;
    }

    const uint8_t*
    data() const {
        if (candidate_evaluator_ != nullptr) {
            throw std::logic_error("deferred filter cannot be consumed as a complete raw bitmap");
        }
        if (is_sorted_list_) {
            throw std::logic_error("sorted-list filter cannot be consumed as a raw bitmap without EnsureDense()");
        }
        return bits_;
    }

    // Mandatory-only bitmap data for backends that also consume candidate_evaluator().
    const uint8_t*
    mandatory_data() const noexcept {
        return bits_;
    }

    // Recomputes filter counters for a backend id range.
    void
    count_filtered_bits(size_t bit_offset, size_t bit_count, const uint8_t* valid_bitmap = nullptr) {
        count_filtered_bits_impl_(
            bit_offset, bit_count, valid_bitmap != nullptr,
            [valid_bitmap](size_t byte_idx) { return valid_bitmap[byte_idx]; },
            [valid_bitmap](size_t byte_idx) { return load_u64_unaligned_(valid_bitmap + byte_idx); });
    }

    void
    count_filtered_bits(size_t bit_offset, size_t bit_count, const BitmapArray& valid_bitmap) {
        count_filtered_bits_impl_(
            bit_offset, bit_count, !valid_bitmap.empty(),
            [&valid_bitmap](size_t byte_idx) { return valid_bitmap[byte_idx]; },
            [&valid_bitmap](size_t byte_idx) {
                uint64_t value = 0;
                for (size_t i = 0; i < sizeof(uint64_t); ++i) {
                    value |= static_cast<uint64_t>(valid_bitmap[byte_idx + i]) << (i * 8);
                }
                return value;
            });
    }

    void
    set_vector_count(size_t vector_count) {
        vector_count_ = vector_count;
    }

    void
    set_filter_count(size_t filter_count) {
        filtered_count_ = filter_count;
    }

    // Keep test()'s ID bounds even when the current filter count is zero.
    // Callers whose search can observe later appends must retain this check.
    void
    set_require_id_boundary(bool require_id_boundary) {
        require_id_boundary_ = require_id_boundary;
    }

    bool
    has_out_ids() const {
        return out_ids_count_ != 0;
    }

    void
    set_out_ids(const IdArray& out_ids, size_t out_ids_count) {
        if (out_ids_count > out_ids.size()) {
            throw std::invalid_argument("out ids count exceeds out ids size");
        }
        if (out_ids_count != 0) {
            EnsureDense();
        }
        out_ids_ = out_ids;
        out_ids_count_ = out_ids_count;
    }

    const IdArray&
    get_out_ids() const {
        return out_ids_;
    }

    size_t
    out_ids_count() const {
        return out_ids_count_;
    }

    void
    set_id_offset(size_t id_offset) {
        if (id_offset != 0) {
            EnsureDense();
        }
        id_offset_ = id_offset;
    }

    size_t
    id_offset() const {
        return id_offset_;
    }

    // Returns whether backend IDs in [0, required_bits) map directly to the
    // corresponding bits. Callers can use test_direct() after checking this
    // once outside a hot loop.
    bool
    supports_direct_test(size_t required_bits) const {
        return is_bitmap() && !is_sorted_list_ && bits_ != nullptr && !has_out_ids() && id_offset_ == 0 &&
               num_bits_ >= required_bits;
    }

    // Fast path for identity-mapped, in-range backend IDs. Keep bitmap access
    // encapsulated in BitsetView while avoiding the mapping and bounds checks
    // in test() after supports_direct_test() has established the invariants.
    bool
    test_direct(size_t index) const {
        assert(is_bitmap());
        assert(!is_sorted_list_);
        assert(!has_out_ids());
        assert(id_offset_ == 0);
        assert(index < num_bits_);
        assert(bits_ != nullptr);
        return (bits_[index >> 3] & (uint8_t{1} << (index & 0x7))) != 0;
    }

    // Returns true when a backend id should be skipped.
    bool
    test(int64_t index) const {
        assert(is_bitmap());
        if (is_sorted_list_) {
            throw std::logic_error("sorted-list filter does not allow test() without explicit EnsureDense()");
        }
        if (index < 0) {
            return true;
        }
        const auto internal_id = static_cast<size_t>(index);
        auto out_id = internal_id + id_offset_;
        if (has_out_ids()) {
            if (out_id >= out_ids_count_) {
                return true;
            }
            const auto mapped_id = out_ids_[out_id];
            if (mapped_id < 0) {
                return true;
            }
            out_id = static_cast<size_t>(mapped_id);
        }
        return out_id >= num_bits_ || (data()[out_id >> 3] & (0x1 << (out_id & 0x7)));
    }

    float
    filter_ratio() const {
        auto current_size = size();
        return current_size == 0 ? 0.0f : ((float)count() / current_size);
    }

    // Return whether every backend id in [begin, end) is filtered.
    bool
    range_all_filtered(size_t begin, size_t end) const {
        assert(is_bitmap());
        if (is_sorted_list_) {
            throw std::logic_error(
                "sorted-list filter does not allow range_all_filtered() without explicit EnsureDense()");
        }
        assert(begin <= end);
        assert(end <= size());
        if (begin == end) {
            return true;
        }

        // Mapped ids require per-id tests.
        if (has_out_ids()) {
            for (size_t index = begin; index < end; ++index) {
                if (!test(index)) {
                    return false;
                }
            }
            return true;
        }

        // Contiguous ids can scan the translated public-bit range.
        const auto offset = static_cast<size_t>(id_offset_);
        const size_t lo = begin + offset;
        const size_t hi = std::min(end + offset, num_bits_);
        if (hi <= lo) {
            return true;
        }
        return all_bits_set(lo, hi);
    }

    // Return the last unfiltered backend id below upper_bound.
    std::optional<size_t>
    previous_valid_index(size_t upper_bound) const {
        assert(is_bitmap());
        if (is_sorted_list_) {
            throw std::logic_error(
                "sorted-list filter does not allow previous_valid_index() without explicit EnsureDense()");
        }
        if (upper_bound == 0) {
            return std::nullopt;
        }
        if (empty()) {
            return upper_bound - 1;
        }

        // Mapped ids require per-id tests.
        if (has_out_ids()) {
            size_t index = std::min(upper_bound, size());
            while (index > 0) {
                --index;
                if (!test(index)) {
                    return index;
                }
            }
            return std::nullopt;
        }

        // Contiguous ids can scan the translated public-bit range.
        const auto offset = static_cast<size_t>(id_offset_);
        const size_t low_bit = offset;
        const size_t hi_bit = std::min(offset + upper_bound, num_bits_);
        if (hi_bit <= low_bit) {
            return std::nullopt;
        }
        const auto* raw = data();
        const size_t low_word = low_bit >> 6;
        size_t word_index = (hi_bit - 1) >> 6;
        uint64_t valid = ~load_word_from_(raw, word_index) & lower_bits_mask(((hi_bit - 1) & 63) + 1);
        // Check nearby words before reading a whole block. Only the initial word
        // can extend past the end of the backing buffer.
        for (size_t i = 0; i < 2 && valid == 0 && word_index > low_word; ++i) {
            --word_index;
            valid = ~load_u64_unaligned_(raw + (word_index << 3));
        }
        if (valid == 0 && word_index > low_word) {
            // Leave the potentially partial low word for the offset mask below.
            while (word_index - low_word > kScanWords && all_words_filtered(raw, word_index - kScanWords)) {
                word_index -= kScanWords;
            }
            do {
                --word_index;
                valid = ~load_u64_unaligned_(raw + (word_index << 3));
            } while (valid == 0 && word_index > low_word);
        }
        if (word_index == low_word) {
            valid &= ~lower_bits_mask(low_bit & 63);
        }
        if (valid == 0) {
            return std::nullopt;
        }
        return (word_index << 6) + 63 - __builtin_clzll(valid) - offset;
    }

    // Return the first unfiltered backend id.
    size_t
    get_first_valid_index() const {
        return next_valid_index(0);
    }

    // Return the first unfiltered backend ID >= from, or size() if none remains.
    size_t
    next_valid_index(size_t from) const {
        assert(is_bitmap());
        if (is_sorted_list_) {
            throw std::logic_error(
                "sorted-list filter does not allow next_valid_index() without explicit EnsureDense()");
        }
        if (from >= size()) {
            return size();
        }
        if (has_out_ids()) {
            (void)data();
            for (size_t i = from; i < size(); ++i) {
                if (!test(i)) {
                    return i;
                }
            }
            return size();
        }

        const size_t offset = std::min(id_offset_, num_bits_);
        const size_t count = std::min(size(), num_bits_ - offset);
        if (from >= count) {
            return size();
        }

        const auto* raw = data();
        const size_t begin = offset + from;
        const size_t end = offset + count;
        const size_t last = (end - 1) >> 6;
        size_t word = begin >> 6;
        uint64_t valid = ~load_word_from_(raw, word) & ~lower_bits_mask(begin & 63);
        if (valid == 0 && word < last) {
            ++word;
            // Leave the potentially partial last word to load_word_from_.
            while (last - word >= kScanWords && all_words_filtered(raw, word)) {
                word += kScanWords;
            }
            while (word < last && load_u64_unaligned_(raw + (word << 3)) == ~uint64_t{0}) {
                ++word;
            }
            valid = ~load_word_from_(raw, word);
        }
        if (word == last) {
            valid &= lower_bits_mask(((end - 1) & 63) + 1);
        }
        return valid == 0 ? size() : (word << 6) + __builtin_ctzll(valid) - offset;
    }

    std::string
    to_string(size_t from, size_t to) const {
        assert(is_bitmap());
        if (is_sorted_list_) {
            throw std::logic_error("sorted-list filter does not allow to_string() without explicit EnsureDense()");
        }
        if (empty()) {
            return "";
        }
        (void)data();
        std::stringbuf buf;
        to = std::min<size_t>(to, num_bits_);
        for (size_t i = from; i < to; i++) {
            buf.sputc(test(i) ? '1' : '0');
        }
        return buf.str();
    }

 private:
    template <typename ValidByteAt, typename ValidWordAt>
    void
    count_filtered_bits_impl_(size_t bit_offset, size_t bit_count, bool has_valid_bitmap, ValidByteAt valid_byte_at,
                              ValidWordAt valid_word_at) {
        if (enumerable() && bit_offset == 0 && !has_valid_bitmap) {
            if (num_bits_ == 0 || bit_count == 0) {
                set_vector_count(0);
                set_filter_count(0);
                return;
            }
            const size_t count_bits = std::min(bit_count, num_bits_);
            const size_t valid_in_prefix =
                (count_bits >= num_bits_ || sorted_valid_count_ == 0 || sorted_valid_ids_ == nullptr)
                    ? (count_bits >= num_bits_ ? sorted_valid_count_ : 0)
                    : static_cast<size_t>(
                          std::lower_bound(sorted_valid_ids_, sorted_valid_ids_ + sorted_valid_count_,
                                           count_bits > static_cast<size_t>(std::numeric_limits<int32_t>::max())
                                               ? std::numeric_limits<int32_t>::max()
                                               : static_cast<int32_t>(count_bits)) -
                          sorted_valid_ids_);
            set_vector_count(count_bits);
            set_filter_count(count_bits - valid_in_prefix);
            return;
        }
        EnsureDense();
        const auto* raw = bits_;
        if (raw == nullptr || num_bits_ == 0 || bit_count == 0 || bit_offset >= num_bits_) {
            set_vector_count(0);
            set_filter_count(0);
            return;
        }

        const auto count_bits = std::min(bit_count, num_bits_ - bit_offset);
        const auto end_bit = bit_offset + count_bits;
        size_t bit_pos = bit_offset;
        size_t filtered_count = 0;
        size_t vector_count = 0;

        if ((bit_pos & 0x7) != 0) {
            const auto byte_idx = bit_pos >> 3;
            const auto bits_in_byte = std::min<size_t>(8 - (bit_pos & 0x7), end_bit - bit_pos);
            const auto mask = static_cast<uint8_t>(((1U << bits_in_byte) - 1) << (bit_pos & 0x7));
            auto bits = raw[byte_idx];
            auto valid_bits = mask;
            if (has_valid_bitmap) {
                valid_bits &= valid_byte_at(byte_idx);
                bits &= valid_bits;
            } else {
                bits &= valid_bits;
            }
            vector_count += __builtin_popcount(static_cast<unsigned>(valid_bits));
            filtered_count += __builtin_popcount(static_cast<unsigned>(bits));
            bit_pos += bits_in_byte;
        }

        const auto full_bytes = (end_bit - bit_pos) >> 3;
        const auto byte_begin = bit_pos >> 3;
        const auto len_uint64 = full_bytes >> 3;
        for (size_t i = 0; i < len_uint64; ++i) {
            auto bits = load_u64_unaligned_(raw + byte_begin + i * sizeof(uint64_t));
            if (has_valid_bitmap) {
                auto valid_bits = valid_word_at(byte_begin + i * sizeof(uint64_t));
                vector_count += __builtin_popcountll(valid_bits);
                bits &= valid_bits;
            } else {
                vector_count += sizeof(uint64_t) * 8;
            }
            filtered_count += __builtin_popcountll(bits);
        }

        auto byte_pos = byte_begin + (len_uint64 << 3);
        const auto byte_end = byte_begin + full_bytes;
        while (byte_pos < byte_end) {
            auto bits = raw[byte_pos];
            if (has_valid_bitmap) {
                auto valid_bits = valid_byte_at(byte_pos);
                vector_count += __builtin_popcount(static_cast<unsigned>(valid_bits));
                bits &= valid_bits;
            } else {
                vector_count += 8;
            }
            filtered_count += __builtin_popcount(static_cast<unsigned>(bits));
            ++byte_pos;
        }
        bit_pos += full_bytes << 3;

        if (bit_pos < end_bit) {
            const auto byte_idx = bit_pos >> 3;
            const auto tail_bits = end_bit - bit_pos;
            const auto mask = static_cast<uint8_t>((1U << tail_bits) - 1);
            auto bits = raw[byte_idx];
            auto valid_bits = mask;
            if (has_valid_bitmap) {
                valid_bits &= valid_byte_at(byte_idx);
                bits &= valid_bits;
            } else {
                bits &= valid_bits;
            }
            vector_count += __builtin_popcount(static_cast<unsigned>(valid_bits));
            filtered_count += __builtin_popcount(static_cast<unsigned>(bits));
        }

        set_vector_count(vector_count);
        set_filter_count(filtered_count);
    }

    static uint64_t
    lower_bits_mask(size_t bits) {
        assert(bits <= 64);
        return bits == 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;
    }

    static uint64_t
    load_u64_unaligned_(const uint8_t* data) {
        uint64_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return value;
    }

    static constexpr size_t kScanWords = 8;

    // Only scan complete words inside the view. A zero bit is an unfiltered row.
    static bool
    all_words_filtered(const uint8_t* raw, size_t first_word) {
        uint64_t all = ~uint64_t{0};
        for (size_t i = 0; i < kScanWords; ++i) {
            all &= load_u64_unaligned_(raw + ((first_word + i) << 3));
        }
        return all == ~uint64_t{0};
    }

    uint64_t
    load_word_from_(const uint8_t* raw, size_t word_index) const {
        const size_t bytes = byte_size();
        if (raw == nullptr || bytes == 0 || word_index > (bytes - 1) / sizeof(uint64_t)) {
            return 0;
        }

        const size_t byte_offset = word_index * sizeof(uint64_t);
        const auto* ptr = raw + byte_offset;
        const size_t remaining_bytes = bytes - byte_offset;
        if (remaining_bytes >= sizeof(uint64_t)) {
            return load_u64_unaligned_(ptr);
        }

        uint64_t word = 0;
        for (size_t byte = 0; byte < remaining_bytes; ++byte) {
            word |= static_cast<uint64_t>(ptr[byte]) << (byte * 8);
        }
        return word;
    }

    uint64_t
    load_word(size_t word_index) const {
        return load_word_from_(data(), word_index);
    }

    bool
    all_bits_set(size_t bit_begin, size_t bit_end) const {
        const auto* raw = data();
        const size_t first_word = bit_begin >> 6;
        const size_t last_word = (bit_end - 1) >> 6;
        const uint64_t first_mask = ~lower_bits_mask(bit_begin & 63);
        const uint64_t last_mask = lower_bits_mask(((bit_end - 1) & 63) + 1);

        if (first_word == last_word) {
            const uint64_t mask = first_mask & last_mask;
            return (load_word_from_(raw, first_word) & mask) == mask;
        }

        if ((load_word_from_(raw, first_word) & first_mask) != first_mask) {
            return false;
        }
        for (size_t word_index = first_word + 1; word_index < last_word; ++word_index) {
            if (load_u64_unaligned_(raw + (word_index << 3)) != ~uint64_t{0}) {
                return false;
            }
        }
        return (load_word_from_(raw, last_word) & last_mask) == last_mask;
    }

    bool
    has_id_boundary_filter_() const {
        if (require_id_boundary_) {
            return true;
        }
        if (vector_count_ == 0) {
            return false;
        }
        if (has_out_ids()) {
            return out_ids_count_ < vector_count_;
        }
        return id_offset_ >= num_bits_ || vector_count_ > num_bits_ - id_offset_;
    }

    const uint8_t* bits_ = nullptr;
    std::shared_ptr<const void> owner_;
    const int32_t* sorted_valid_ids_ = nullptr;
    size_t sorted_valid_count_ = 0;
    bool is_sorted_list_ = false;
    size_t num_bits_ = 0;
    // Backend-vector count used as the filter-ratio denominator.
    size_t vector_count_ = 0;
    // Backend-vector count filtered out by bits_.
    // std::nullopt means unknown; 0 means known empty filtering.
    std::optional<size_t> filtered_count_ = std::nullopt;
    bool require_id_boundary_ = false;

    // Contiguous backend id window into the public bitset.
    size_t id_offset_ = 0;

    // Backend/local id -> public id map. Owning index maps and BF-local
    // pointer windows are both represented by IdArray without copying data.
    IdArray out_ids_;
    size_t out_ids_count_ = 0;

    const CandidateEvaluatorView* candidate_evaluator_ = nullptr;
    FilterStrategy filter_strategy_ = FilterStrategy::Pre;
};

}  // namespace knowhere

#endif /* BITSET_H */
