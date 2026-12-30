// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License
// for the specific language governing permissions and limitations under the License.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "io/memory_io.h"
#include "knowhere/expected.h"
#include "knowhere/log.h"

namespace knowhere::sparse::inverted {

/**
 * Lossless compressed storage for BM25 document lengths (row sums).
 *
 * Inspired by SereneDB / IResearch (Norm2 adaptive 1B/2B/4B + row-group bit-packing):
 *   - Float32        : raw float[N] (fallback for non-integer or huge values)
 *   - U8             : uint8_t[N] (exact integers in [0, 255], 1B/doc)
 *   - U16            : uint16_t[N] (exact integers in [0, 65535], 2B/doc)
 *   - RowGroupPacked : 256-doc row groups for >16-bit exact integers, each storing an 8-byte header
 *                      (byte_offset, min_val << 5 | bit_width) + tightly bit-packed deltas
 *                      with 8-byte zero guard for branchless O(1) random access.
 *
 * Supports both owning buffers (build path) and zero-copy views (mmap / deserialize path).
 */
class RowSumsStorage {
 public:
    static constexpr uint32_t kRowGroupSize = 256;
    static constexpr uint32_t kRowGroupShift = 8;
    static constexpr uint32_t kRowGroupMask = kRowGroupSize - 1;
    static constexpr uint32_t kMaxRowGroupBits = 24;
    static constexpr uint32_t kMaxRowGroupExactInt = (uint32_t{1} << 24) - 1;  // Exact in IEEE-754 float32
    static constexpr size_t kPackedGuardBytes = sizeof(uint64_t);
    static constexpr uint32_t kSectionFormatVersion = 1;

    enum class Mode : uint8_t {
        Float32 = 0,
        U8 = 1,
        U16 = 2,
        RowGroupPacked = 3,
    };

    struct RowGroupMeta {
        uint32_t byte_offset{0};
        // Low 5 bits: bit_width in [0..24] (0 means all values in the group equal min_val).
        // High 27 bits: min_val in [0..2^24-1].
        uint32_t min_and_bits{0};
    };
    static_assert(sizeof(RowGroupMeta) == 8);

    RowSumsStorage() = default;
    RowSumsStorage(const RowSumsStorage&) = delete;
    RowSumsStorage&
    operator=(const RowSumsStorage&) = delete;

    RowSumsStorage(RowSumsStorage&& other) noexcept
        : mode_(other.mode_),
          count_(other.count_),
          owned_floats_(std::move(other.owned_floats_)),
          owned_bytes_(std::move(other.owned_bytes_)),
          float_view_(other.float_view_),
          byte_view_(other.byte_view_),
          group_meta_view_(other.group_meta_view_),
          packed_data_view_(other.packed_data_view_) {
        refresh_views();
        other.mode_ = Mode::Float32;
        other.count_ = 0;
        other.clear_non_owning();
    }

    RowSumsStorage&
    operator=(RowSumsStorage&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        mode_ = other.mode_;
        count_ = other.count_;
        owned_floats_ = std::move(other.owned_floats_);
        owned_bytes_ = std::move(other.owned_bytes_);
        float_view_ = other.float_view_;
        byte_view_ = other.byte_view_;
        group_meta_view_ = other.group_meta_view_;
        packed_data_view_ = other.packed_data_view_;
        refresh_views();
        other.mode_ = Mode::Float32;
        other.count_ = 0;
        other.clear_non_owning();
        return *this;
    }

    [[nodiscard]] size_t
    size() const noexcept {
        return count_;
    }

    [[nodiscard]] bool
    empty() const noexcept {
        return count_ == 0;
    }

    [[nodiscard]] Mode
    mode() const noexcept {
        return mode_;
    }

    [[nodiscard]] bool
    is_compressed() const noexcept {
        return mode_ != Mode::Float32;
    }

    [[nodiscard]] size_t
    byte_size() const noexcept {
        switch (mode_) {
            case Mode::Float32:
                return count_ * sizeof(float);
            case Mode::U8:
                return count_;
            case Mode::U16:
                return count_ * sizeof(uint16_t);
            case Mode::RowGroupPacked:
                return group_meta_view_.size() * sizeof(RowGroupMeta) + packed_data_view_.size();
        }
        return 0;
    }

    [[nodiscard]] std::span<const float>
    raw_float_view() const noexcept {
        assert(mode_ == Mode::Float32);
        return float_view_;
    }

    [[nodiscard]] const float*
    raw_float_data() const noexcept {
        return float_view_.data();
    }

    [[nodiscard]] const uint8_t*
    raw_bytes_data() const noexcept {
        return byte_view_.data();
    }

    // Mutable raw float access for incremental/build-time population before compression.
    // Preserves existing values when already in Mode::Float32 (required by GrowableInvertedIndex incremental add()).
    void
    resize_raw(size_t n) {
        if (mode_ != Mode::Float32) {
            clear();
            mode_ = Mode::Float32;
        } else if (owned_floats_.empty() && !float_view_.empty()) {
            owned_floats_.assign(float_view_.begin(), float_view_.end());
        }
        owned_floats_.resize(n, 0.0f);
        count_ = n;
        float_view_ = owned_floats_;
    }

    void
    reserve_raw(size_t n) {
        assert(mode_ == Mode::Float32);
        if (owned_floats_.empty() && !float_view_.empty()) {
            owned_floats_.assign(float_view_.begin(), float_view_.end());
        }
        owned_floats_.reserve(n);
        float_view_ = owned_floats_;
    }

    void
    push_back_raw(float v) {
        assert(mode_ == Mode::Float32);
        if (owned_floats_.empty() && !float_view_.empty()) {
            owned_floats_.assign(float_view_.begin(), float_view_.end());
        }
        owned_floats_.push_back(v);
        count_ = owned_floats_.size();
        float_view_ = owned_floats_;
    }

    [[nodiscard]] std::vector<float>&
    mutable_raw_vector() {
        assert(mode_ == Mode::Float32);
        return owned_floats_;
    }

    void
    sync_raw_view() noexcept {
        assert(mode_ == Mode::Float32);
        count_ = owned_floats_.size();
        float_view_ = owned_floats_;
    }

    void
    set_raw(std::vector<float> values) {
        clear();
        mode_ = Mode::Float32;
        count_ = values.size();
        owned_floats_ = std::move(values);
        float_view_ = owned_floats_;
    }

    void
    set_raw_view(std::span<const float> view) {
        clear();
        mode_ = Mode::Float32;
        count_ = view.size();
        float_view_ = view;
    }

    // Compress the currently stored Float32 values in place.
    // Lossless flat modes (U8 for <=255, U16 for <=65535) are preferred so random-access DAAT
    // prefetch_document() stays a single flat cache-line load; RowGroupPacked is used automatically
    // for >16-bit exact integers.
    void
    compress_in_place() {
        if (mode_ != Mode::Float32 || count_ == 0) {
            return;
        }
        std::vector<float> source;
        std::span<const float> values = float_view_;
        if (!owned_floats_.empty()) {
            source = std::move(owned_floats_);
            values = source;
        }
        compress_from(values);
    }

    void
    compress_from(std::span<const float> values) {
        clear();
        count_ = values.size();
        if (count_ == 0) {
            mode_ = Mode::Float32;
            return;
        }

        // Check whether all values are exact non-negative integers representable in [0, 2^24 - 1].
        bool all_exact_int = true;
        uint32_t global_max = 0;
        for (float v : values) {
            if (!std::isfinite(v) || v < 0.0f || v > static_cast<float>(kMaxRowGroupExactInt)) {
                all_exact_int = false;
                break;
            }
            const auto iv = static_cast<uint32_t>(v);
            if (static_cast<float>(iv) != v) {
                all_exact_int = false;
                break;
            }
            global_max = std::max(global_max, iv);
        }

        if (!all_exact_int) {
            mode_ = Mode::Float32;
            owned_floats_.assign(values.begin(), values.end());
            float_view_ = owned_floats_;
            return;
        }

        // Compute candidate sizes for lossless modes: U8, U16, RowGroupPacked, Float32.
        const size_t float_bytes = count_ * sizeof(float);
        size_t best_bytes = float_bytes;
        Mode best_mode = Mode::Float32;

        if (global_max <= UINT8_MAX && count_ < best_bytes) {
            best_bytes = count_;
            best_mode = Mode::U8;
        } else if (global_max <= UINT16_MAX && count_ * sizeof(uint16_t) < best_bytes) {
            best_bytes = count_ * sizeof(uint16_t);
            best_mode = Mode::U16;
        }

        // Flat U8 / U16 give single-load O(1) prefetchable lookups for DAAT scoring.
        // Evaluate RowGroupPacked when values exceed 16 bits (where the alternative is Float32).
        size_t nr_groups = 0;
        size_t rg_packed_payload_bytes = 0;
        if (best_mode == Mode::Float32) {
            nr_groups = (count_ + kRowGroupSize - 1) / kRowGroupSize;
            for (size_t g = 0; g < nr_groups; ++g) {
                const size_t begin = g * kRowGroupSize;
                const size_t end = std::min(begin + kRowGroupSize, count_);
                uint32_t min_v = kMaxRowGroupExactInt;
                uint32_t max_v = 0;
                for (size_t i = begin; i < end; ++i) {
                    const auto iv = static_cast<uint32_t>(values[i]);
                    min_v = std::min(min_v, iv);
                    max_v = std::max(max_v, iv);
                }
                const uint32_t span = max_v - min_v;
                const uint32_t bits = span == 0 ? 0 : static_cast<uint32_t>(std::bit_width(span));
                const size_t n = end - begin;
                rg_packed_payload_bytes += (n * bits + 7) / 8;
            }
            const size_t rg_total_bytes =
                nr_groups * sizeof(RowGroupMeta) + rg_packed_payload_bytes + kPackedGuardBytes;
            if (rg_packed_payload_bytes <= UINT32_MAX && rg_total_bytes < best_bytes) {
                best_bytes = rg_total_bytes;
                best_mode = Mode::RowGroupPacked;
            }
        }

        switch (best_mode) {
            case Mode::U8:
                encode_u8(values);
                break;
            case Mode::U16:
                encode_u16(values);
                break;
            case Mode::RowGroupPacked:
                encode_row_group_packed(values, nr_groups, rg_packed_payload_bytes);
                break;
            case Mode::Float32:
            default:
                mode_ = Mode::Float32;
                owned_floats_.assign(values.begin(), values.end());
                float_view_ = owned_floats_;
                break;
        }
    }

    [[nodiscard]] inline float
    get(uint32_t doc_id) const noexcept {
        assert(doc_id < count_);
        switch (mode_) {
            case Mode::Float32:
                return float_view_[doc_id];
            case Mode::U8:
                return static_cast<float>(byte_view_[doc_id]);
            case Mode::U16: {
                uint16_t v = 0;
                std::memcpy(&v, byte_view_.data() + static_cast<size_t>(doc_id) * sizeof(uint16_t), sizeof(v));
                return static_cast<float>(v);
            }
            case Mode::RowGroupPacked: {
                const uint32_t g = doc_id >> kRowGroupShift;
                const auto& meta = group_meta_view_[g];
                const uint32_t bits = meta.min_and_bits & 0x1FU;
                const uint32_t min_val = meta.min_and_bits >> 5;
                if (bits == 0) {
                    return static_cast<float>(min_val);
                }
                const uint32_t bit_pos = (doc_id & kRowGroupMask) * bits;
                uint64_t word = 0;
                std::memcpy(&word, packed_data_view_.data() + meta.byte_offset + (bit_pos >> 3), sizeof(word));
                const uint32_t mask = (uint32_t{1} << bits) - 1U;
                const uint32_t delta = static_cast<uint32_t>(word >> (bit_pos & 7U)) & mask;
                return static_cast<float>(min_val + delta);
            }
        }
        return 0.0f;
    }

    [[nodiscard]] inline float
    operator[](uint32_t doc_id) const noexcept {
        return get(doc_id);
    }

    inline void
    prefetch(uint32_t doc_id) const noexcept {
        switch (mode_) {
            case Mode::Float32:
                __builtin_prefetch(&float_view_[doc_id], 0, 3);
                break;
            case Mode::U8:
                __builtin_prefetch(byte_view_.data() + doc_id, 0, 3);
                break;
            case Mode::U16:
                __builtin_prefetch(byte_view_.data() + static_cast<size_t>(doc_id) * sizeof(uint16_t), 0, 3);
                break;
            case Mode::RowGroupPacked: {
                const uint32_t g = doc_id >> kRowGroupShift;
                __builtin_prefetch(&group_meta_view_[g], 0, 3);
                break;
            }
        }
    }

    // Serialized section layout for ROW_SUMS_COMPRESSED:
    //   [0..3]  uint32_t header: (format_version << 8) | static_cast<uint8_t>(mode)
    //   [4..]   payload:
    //     - Float32       : float[count]
    //     - U8            : uint8_t[count]
    //     - U16           : uint16_t[count]
    //     - RowGroupPacked: RowGroupMeta[nr_groups] + packed_bytes (including 8B zero guard)
    [[nodiscard]] size_t
    compressed_section_size() const noexcept {
        return sizeof(uint32_t) + byte_size();
    }

    void
    write_compressed_section(MemoryIOWriter& writer) const {
        const uint32_t header = (kSectionFormatVersion << 8) | static_cast<uint32_t>(mode_);
        writer.write(&header, sizeof(header));
        if (count_ == 0) {
            return;
        }
        switch (mode_) {
            case Mode::Float32:
                writer.write(float_view_.data(), sizeof(float), count_);
                break;
            case Mode::U8:
                writer.write(byte_view_.data(), sizeof(uint8_t), count_);
                break;
            case Mode::U16:
                writer.write(byte_view_.data(), sizeof(uint16_t), count_);
                break;
            case Mode::RowGroupPacked:
                writer.write(group_meta_view_.data(), sizeof(RowGroupMeta), group_meta_view_.size());
                writer.write(packed_data_view_.data(), sizeof(uint8_t), packed_data_view_.size());
                break;
        }
    }

    // Zero-copy load from reader memory for ROW_SUMS_COMPRESSED section.
    Status
    load_compressed_section(const uint8_t* data, size_t section_size, uint32_t expected_rows) {
        clear();
        if (section_size < sizeof(uint32_t)) {
            LOG_KNOWHERE_ERROR_ << "ROW_SUMS_COMPRESSED section too small: " << section_size;
            return Status::invalid_serialized_index_type;
        }
        uint32_t header = 0;
        std::memcpy(&header, data, sizeof(header));
        const uint32_t version = header >> 8;
        const uint32_t raw_mode = header & 0xFFU;
        if (version != kSectionFormatVersion) {
            LOG_KNOWHERE_ERROR_ << "Unsupported ROW_SUMS_COMPRESSED format version: " << version;
            return Status::invalid_serialized_index_type;
        }
        if (raw_mode > static_cast<uint32_t>(Mode::RowGroupPacked)) {
            LOG_KNOWHERE_ERROR_ << "Unsupported ROW_SUMS_COMPRESSED mode: " << raw_mode;
            return Status::invalid_serialized_index_type;
        }
        const auto mode = static_cast<Mode>(raw_mode);

        const uint8_t* payload = data + sizeof(uint32_t);
        const size_t payload_size = section_size - sizeof(uint32_t);
        count_ = expected_rows;
        mode_ = mode;

        if (expected_rows == 0) {
            return Status::success;
        }

        switch (mode) {
            case Mode::Float32: {
                const size_t need = static_cast<size_t>(expected_rows) * sizeof(float);
                if (payload_size < need) {
                    clear();
                    return Status::invalid_serialized_index_type;
                }
                if (reinterpret_cast<uintptr_t>(payload) % alignof(float) == 0) {
                    float_view_ = std::span<const float>(reinterpret_cast<const float*>(payload), expected_rows);
                } else {
                    owned_floats_.resize(expected_rows);
                    std::memcpy(owned_floats_.data(), payload, need);
                    float_view_ = owned_floats_;
                }
                return Status::success;
            }
            case Mode::U8: {
                if (payload_size < expected_rows) {
                    clear();
                    return Status::invalid_serialized_index_type;
                }
                byte_view_ = std::span<const uint8_t>(payload, expected_rows);
                return Status::success;
            }
            case Mode::U16: {
                const size_t need = static_cast<size_t>(expected_rows) * sizeof(uint16_t);
                if (payload_size < need) {
                    clear();
                    return Status::invalid_serialized_index_type;
                }
                byte_view_ = std::span<const uint8_t>(payload, need);
                return Status::success;
            }
            case Mode::RowGroupPacked: {
                const size_t nr_groups = (static_cast<size_t>(expected_rows) + kRowGroupSize - 1) / kRowGroupSize;
                const size_t meta_bytes = nr_groups * sizeof(RowGroupMeta);
                if (payload_size < meta_bytes + kPackedGuardBytes) {
                    clear();
                    return Status::invalid_serialized_index_type;
                }
                if (reinterpret_cast<uintptr_t>(payload) % alignof(RowGroupMeta) == 0) {
                    group_meta_view_ =
                        std::span<const RowGroupMeta>(reinterpret_cast<const RowGroupMeta*>(payload), nr_groups);
                    packed_data_view_ = std::span<const uint8_t>(payload + meta_bytes, payload_size - meta_bytes);
                } else {
                    owned_bytes_.assign(payload, payload + payload_size);
                    group_meta_view_ = std::span<const RowGroupMeta>(
                        reinterpret_cast<const RowGroupMeta*>(owned_bytes_.data()), nr_groups);
                    packed_data_view_ =
                        std::span<const uint8_t>(owned_bytes_.data() + meta_bytes, payload_size - meta_bytes);
                }
                const size_t usable_packed_bytes = packed_data_view_.size() - kPackedGuardBytes;
                for (size_t g = 0; g < nr_groups; ++g) {
                    const uint32_t bits = group_meta_view_[g].min_and_bits & 0x1FU;
                    if (bits > kMaxRowGroupBits) {
                        clear();
                        return Status::invalid_serialized_index_type;
                    }
                    const size_t group_n =
                        std::min<size_t>(kRowGroupSize, static_cast<size_t>(expected_rows) - g * kRowGroupSize);
                    const size_t need_bytes = (group_n * bits + 7) / 8;
                    if (static_cast<size_t>(group_meta_view_[g].byte_offset) > usable_packed_bytes ||
                        need_bytes > usable_packed_bytes - static_cast<size_t>(group_meta_view_[g].byte_offset)) {
                        clear();
                        return Status::invalid_serialized_index_type;
                    }
                }
                return Status::success;
            }
        }
        clear();
        return Status::invalid_serialized_index_type;
    }

    // Legacy uncompressed ROW_SUMS section loader (raw float[expected_rows]).
    Status
    load_legacy_float_section(const uint8_t* data, size_t section_size, uint32_t expected_rows) {
        clear();
        const size_t need = static_cast<size_t>(expected_rows) * sizeof(float);
        if (section_size < need) {
            return Status::invalid_serialized_index_type;
        }
        mode_ = Mode::Float32;
        count_ = expected_rows;
        if (expected_rows == 0) {
            return Status::success;
        }
        if (reinterpret_cast<uintptr_t>(data) % alignof(float) == 0) {
            float_view_ = std::span<const float>(reinterpret_cast<const float*>(data), expected_rows);
        } else {
            owned_floats_.resize(expected_rows);
            std::memcpy(owned_floats_.data(), data, need);
            float_view_ = owned_floats_;
        }
        return Status::success;
    }

 private:
    void
    clear() noexcept {
        mode_ = Mode::Float32;
        count_ = 0;
        owned_floats_.clear();
        owned_bytes_.clear();
        clear_non_owning();
    }

    void
    clear_non_owning() noexcept {
        float_view_ = {};
        byte_view_ = {};
        group_meta_view_ = {};
        packed_data_view_ = {};
    }

    void
    refresh_views() noexcept {
        if (!owned_floats_.empty()) {
            float_view_ = owned_floats_;
        } else if (!owned_bytes_.empty()) {
            if (mode_ == Mode::RowGroupPacked) {
                const size_t nr_groups = (count_ + kRowGroupSize - 1) / kRowGroupSize;
                const size_t meta_bytes = nr_groups * sizeof(RowGroupMeta);
                group_meta_view_ = std::span<const RowGroupMeta>(
                    reinterpret_cast<const RowGroupMeta*>(owned_bytes_.data()), nr_groups);
                packed_data_view_ =
                    std::span<const uint8_t>(owned_bytes_.data() + meta_bytes, owned_bytes_.size() - meta_bytes);
            } else {
                byte_view_ = owned_bytes_;
            }
        }
    }

    void
    encode_u8(std::span<const float> values) {
        mode_ = Mode::U8;
        owned_bytes_.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            owned_bytes_[i] = static_cast<uint8_t>(static_cast<uint32_t>(values[i]));
        }
        byte_view_ = owned_bytes_;
    }

    void
    encode_u16(std::span<const float> values) {
        mode_ = Mode::U16;
        owned_bytes_.resize(values.size() * sizeof(uint16_t));
        for (size_t i = 0; i < values.size(); ++i) {
            const auto v = static_cast<uint16_t>(static_cast<uint32_t>(values[i]));
            std::memcpy(owned_bytes_.data() + i * sizeof(uint16_t), &v, sizeof(v));
        }
        byte_view_ = owned_bytes_;
    }

    void
    encode_row_group_packed(std::span<const float> values, size_t nr_groups, size_t packed_payload_bytes) {
        mode_ = Mode::RowGroupPacked;
        const size_t meta_bytes = nr_groups * sizeof(RowGroupMeta);
        owned_bytes_.assign(meta_bytes + packed_payload_bytes + kPackedGuardBytes, 0);

        auto* metas = reinterpret_cast<RowGroupMeta*>(owned_bytes_.data());
        uint8_t* payload = owned_bytes_.data() + meta_bytes;
        uint32_t cur_byte_offset = 0;

        for (size_t g = 0; g < nr_groups; ++g) {
            const size_t begin = g * kRowGroupSize;
            const size_t end = std::min(begin + kRowGroupSize, values.size());
            uint32_t min_v = kMaxRowGroupExactInt;
            uint32_t max_v = 0;
            for (size_t i = begin; i < end; ++i) {
                const auto iv = static_cast<uint32_t>(values[i]);
                min_v = std::min(min_v, iv);
                max_v = std::max(max_v, iv);
            }
            const uint32_t span = max_v - min_v;
            const uint32_t bits = span == 0 ? 0 : static_cast<uint32_t>(std::bit_width(span));
            assert(bits <= kMaxRowGroupBits);

            metas[g].byte_offset = cur_byte_offset;
            metas[g].min_and_bits = (min_v << 5) | bits;

            if (bits == 0) {
                continue;
            }

            uint8_t* dst = payload + cur_byte_offset;
            uint64_t acc = 0;
            uint32_t acc_bits = 0;
            uint8_t* out = dst;
            for (size_t i = begin; i < end; ++i) {
                const uint32_t delta = static_cast<uint32_t>(values[i]) - min_v;
                acc |= static_cast<uint64_t>(delta) << acc_bits;
                acc_bits += bits;
                while (acc_bits >= 8) {
                    *out++ = static_cast<uint8_t>(acc & 0xFFU);
                    acc >>= 8;
                    acc_bits -= 8;
                }
            }
            if (acc_bits > 0) {
                *out++ = static_cast<uint8_t>(acc & 0xFFU);
            }
            cur_byte_offset += static_cast<uint32_t>(out - dst);
        }
        assert(cur_byte_offset == packed_payload_bytes);

        group_meta_view_ = std::span<const RowGroupMeta>(metas, nr_groups);
        packed_data_view_ = std::span<const uint8_t>(payload, packed_payload_bytes + kPackedGuardBytes);
    }

    Mode mode_{Mode::Float32};
    size_t count_{0};
    std::vector<float> owned_floats_;
    std::vector<uint8_t> owned_bytes_;
    std::span<const float> float_view_;
    std::span<const uint8_t> byte_view_;
    std::span<const RowGroupMeta> group_meta_view_;
    std::span<const uint8_t> packed_data_view_;
};

}  // namespace knowhere::sparse::inverted
