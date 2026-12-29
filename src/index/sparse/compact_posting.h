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
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include "index/sparse/codec/block_codec.h"
#include "index/sparse/inverted_index_format.h"
#include "index/sparse/scorer.h"
#include "knowhere/operands.h"

namespace knowhere::sparse::inverted {

// Little-endian VByte (MSB=1 terminator-bit variant, matching PISA TightVariableByte / FastPFor VariableByte).
// Unlike unsigned LEB128 or Lucene VInt (where bit 7 is a continuation bit), bit 7 marks the final byte: it is
// clear on continuation bytes and set on the terminator (for example, 0 -> 0x80 and 128 -> 0x00 0x81).
// Reused from block_inverted_index.h (introduced in #1476) to preserve wire compatibility.
inline void
varint_encode(uint32_t val, std::vector<uint8_t>& out) {
    while (val >= 128) {
        out.push_back(static_cast<uint8_t>(val & 0x7FU));
        val >>= 7;
    }
    out.push_back(static_cast<uint8_t>(val | 0x80U));
}

[[nodiscard]] inline constexpr size_t
varint_encoded_size(uint32_t val) noexcept {
    size_t n = 1;
    while (val >= 128) {
        val >>= 7;
        ++n;
    }
    return n;
}

inline const uint8_t*
varint_decode_one(const uint8_t* in, uint32_t& out) noexcept {
    uint32_t v = 0;
    unsigned int shift = 0;
    for (;;) {
        const uint8_t c = *in++;
        v += (static_cast<uint32_t>(c & 0x7FU) << shift);
        if (c & 0x80U) {
            out = v;
            return in;
        }
        shift += 7;
    }
}

inline const uint8_t*
varint_decode(const uint8_t* in, uint32_t* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = 0;
        in = varint_decode_one(in, v);
        *out++ = v;
    }
    return in;
}

// Two-stream split + simplified PISA Elias-Fano dim_offsets storage:
//   - Optional 1-bit is_singleton bitmap + uint32_t rank1 checkpoint every 512 dims
//     (omitted when nr_singletons == 0 or nr_offsets == 0).
//   - Inline singleton stream: nr_singletons bit-packed entries of (doc_bits + singleton_val_bits) bits.
//   - Non-singleton offset stream: nr_offsets monotonic byte offsets in [0, ef_universe) encoded with
//     Elias-Fano (pointers1 every 2^ef_log_sampling1 ones, optional sparse-block overflow table,
//     higher_bits unary array, lower_bits packed array).
//     Unlike PISA's general compact_elias_fano, pointers0 is omitted because endpoints only need random access.
//     Following Vigna's darray scheme, any 64-one block whose higher_bits span exceeds kEfSparseBlockSpanBits
//     (caused by skewed long posting lists) stores all exact 1-bit positions in ef_overflow_positions,
//     guaranteeing strict worst-case O(1) lookup (<= 33 words for dense blocks, 1 direct read for sparse blocks).
inline constexpr uint8_t kEfLogSampling1 = 6;             // Sample every 64 ones.
inline constexpr uint64_t kEfSparseBlockSpanBits = 2048;  // Dense block scan <= 33 u64 words; wider blocks overflow.
inline constexpr uint8_t kMaxPackedFieldBits = 57;        // Guarantees (bit_pos & 7) + bits <= 64 for single u64 load.
inline constexpr uint8_t kMaxEfLowerBits = 56;
inline constexpr size_t kBitReadGuardBytes = sizeof(uint64_t);
inline constexpr size_t kRankBlockBits = 512;  // 8 x uint64_t = 1 cache line per uint32_t rank checkpoint.

struct SplitEfDimOffsetsHeader {
    uint32_t nr_singletons{0};       // Inline singletons in [0, nr_dims]
    uint32_t nr_offsets{0};          // Non-singleton offsets = nr_dims - nr_singletons
    uint64_t ef_universe{0};         // Strict upper bound on offsets (>= max_offset + 1 when nr_offsets > 0)
    uint8_t doc_bits{0};             // Bit width of doc_id in [1, 32] (when nr_singletons > 0)
    uint8_t singleton_val_bits{0};   // Bit width of inline singleton value payload in [0, 31]
    uint8_t ef_lower_bits{0};        // Elias-Fano lower bit width in [0, 56]
    uint8_t ef_log_sampling1{0};     // Elias-Fano pointers1 log2 sampling stride (when nr_offsets > 0)
    uint32_t ef_overflow_blocks{0};  // Sparse EF blocks whose exact 1-bit positions are stored in ef_overflow_positions
};
static_assert(sizeof(SplitEfDimOffsetsHeader) == 24);
static_assert(std::endian::native == std::endian::little, "SplitEfDimOffsets requires little-endian byte order");

struct SplitEfDimOffsetsLayout {
    bool has_split{false};
    uint8_t singleton_entry_bits{0};
    uint8_t ef_pointer_bits{0};
    uint8_t ef_pointer_entry_bits{0};  // ef_pointer_bits + 1 MSB overflow flag bit
    uint32_t num_pointers1{0};
    uint64_t higher_bits_length{0};

    // Byte offsets relative to start of payload (immediately after SplitEfDimOffsetsHeader).
    size_t rank_samples_offset{0};
    size_t bitmap_offset{0};
    size_t singletons_offset{0};
    size_t ef_pointers1_offset{0};
    size_t ef_overflow_offset{0};
    size_t ef_higher_offset{0};
    size_t ef_lower_offset{0};
    size_t payload_bytes{0};
    size_t section_bytes{0};

    [[nodiscard]] static std::optional<SplitEfDimOffsetsLayout>
    Compute(const SplitEfDimOffsetsHeader& hdr, size_t nr_dims) noexcept {
        if (static_cast<uint64_t>(hdr.nr_singletons) + static_cast<uint64_t>(hdr.nr_offsets) !=
            static_cast<uint64_t>(nr_dims)) {
            return std::nullopt;
        }
        SplitEfDimOffsetsLayout layout{};
        layout.has_split = (hdr.nr_singletons > 0 && hdr.nr_offsets > 0);

        if (hdr.nr_singletons > 0) {
            if (hdr.doc_bits < 1 || hdr.doc_bits > 32 || hdr.singleton_val_bits > 31) {
                return std::nullopt;
            }
            const uint32_t entry_bits =
                static_cast<uint32_t>(hdr.doc_bits) + static_cast<uint32_t>(hdr.singleton_val_bits);
            if (entry_bits > kMaxPackedFieldBits) {
                return std::nullopt;
            }
            layout.singleton_entry_bits = static_cast<uint8_t>(entry_bits);
        }

        if (hdr.nr_offsets > 0) {
            if (hdr.ef_universe == 0 || hdr.ef_lower_bits > kMaxEfLowerBits || hdr.ef_log_sampling1 < 1 ||
                hdr.ef_log_sampling1 > 16) {
                return std::nullopt;
            }
            const uint64_t max_high = (hdr.ef_universe - 1ULL) >> hdr.ef_lower_bits;
            if (max_high > (uint64_t{1} << 40)) {
                return std::nullopt;
            }
            layout.higher_bits_length = max_high + static_cast<uint64_t>(hdr.nr_offsets);
            layout.ef_pointer_bits = (layout.higher_bits_length <= 1)
                                         ? 1
                                         : static_cast<uint8_t>(std::bit_width(layout.higher_bits_length - 1ULL));
            layout.ef_pointer_entry_bits = static_cast<uint8_t>(layout.ef_pointer_bits + 1U);
            if (layout.ef_pointer_entry_bits > kMaxPackedFieldBits) {
                return std::nullopt;
            }
            layout.num_pointers1 = ((hdr.nr_offsets - 1U) >> hdr.ef_log_sampling1) + 1U;
            if (hdr.ef_overflow_blocks > layout.num_pointers1) {
                return std::nullopt;
            }
        } else if (hdr.ef_overflow_blocks != 0) {
            return std::nullopt;
        }

        uint64_t cur = 0;
        layout.rank_samples_offset = static_cast<size_t>(cur);
        if (layout.has_split) {
            const uint64_t num_rank_blocks = (static_cast<uint64_t>(nr_dims) + kRankBlockBits - 1ULL) / kRankBlockBits;
            cur += num_rank_blocks * sizeof(uint32_t);
        }
        layout.bitmap_offset = static_cast<size_t>(cur);
        if (layout.has_split) {
            const uint64_t num_bitmap_words = (static_cast<uint64_t>(nr_dims) + 63ULL) >> 6;
            cur += num_bitmap_words * sizeof(uint64_t);
        }
        layout.singletons_offset = static_cast<size_t>(cur);
        if (hdr.nr_singletons > 0) {
            const uint64_t total_bits =
                static_cast<uint64_t>(hdr.nr_singletons) * static_cast<uint64_t>(layout.singleton_entry_bits);
            cur += (total_bits + 7ULL) >> 3;
        }
        layout.ef_pointers1_offset = static_cast<size_t>(cur);
        if (hdr.nr_offsets > 0) {
            const uint64_t total_bits =
                static_cast<uint64_t>(layout.num_pointers1) * static_cast<uint64_t>(layout.ef_pointer_entry_bits);
            cur += (total_bits + 7ULL) >> 3;
        }
        layout.ef_overflow_offset = static_cast<size_t>(cur);
        if (hdr.nr_offsets > 0 && hdr.ef_overflow_blocks > 0) {
            const uint64_t slots =
                static_cast<uint64_t>(hdr.ef_overflow_blocks) * (uint64_t{1} << hdr.ef_log_sampling1);
            const uint64_t total_bits = slots * static_cast<uint64_t>(layout.ef_pointer_bits);
            cur += (total_bits + 7ULL) >> 3;
        }
        layout.ef_higher_offset = static_cast<size_t>(cur);
        if (hdr.nr_offsets > 0) {
            const uint64_t num_higher_words = (layout.higher_bits_length + 63ULL) >> 6;
            cur += num_higher_words * sizeof(uint64_t);
        }
        layout.ef_lower_offset = static_cast<size_t>(cur);
        if (hdr.nr_offsets > 0 && hdr.ef_lower_bits > 0) {
            const uint64_t total_bits =
                static_cast<uint64_t>(hdr.nr_offsets) * static_cast<uint64_t>(hdr.ef_lower_bits);
            cur += (total_bits + 7ULL) >> 3;
        }
        cur += kBitReadGuardBytes;
        layout.payload_bytes = static_cast<size_t>(cur);
        layout.section_bytes = sizeof(SplitEfDimOffsetsHeader) + layout.payload_bytes;
        return layout;
    }
};

[[nodiscard]] inline SplitEfDimOffsetsHeader
make_split_ef_dim_offsets_header(uint32_t nr_singletons, uint32_t nr_offsets, uint64_t ef_universe, uint8_t doc_bits,
                                 uint8_t singleton_val_bits, uint32_t ef_overflow_blocks = 0) noexcept {
    SplitEfDimOffsetsHeader hdr{};
    hdr.nr_singletons = nr_singletons;
    hdr.nr_offsets = nr_offsets;
    if (nr_singletons > 0) {
        hdr.doc_bits = doc_bits;
        hdr.singleton_val_bits = singleton_val_bits;
    }
    if (nr_offsets > 0) {
        const uint64_t safe_universe = std::max<uint64_t>(ef_universe, 1ULL);
        hdr.ef_universe = safe_universe;
        if (safe_universe > nr_offsets) {
            const uint64_t ratio = safe_universe / static_cast<uint64_t>(nr_offsets);
            hdr.ef_lower_bits = static_cast<uint8_t>(
                std::min<uint64_t>(kMaxEfLowerBits, static_cast<uint64_t>(std::bit_width(ratio) - 1)));
        } else {
            hdr.ef_lower_bits = 0;
        }
        hdr.ef_log_sampling1 = kEfLogSampling1;
        hdr.ef_overflow_blocks = ef_overflow_blocks;
    }
    return hdr;
}

class EfOverflowBlockCounter {
 public:
    EfOverflowBlockCounter(uint8_t ef_lower_bits, uint8_t ef_log_sampling1) noexcept
        : ef_lower_bits_(ef_lower_bits), ef_sampling1_mask_((1U << ef_log_sampling1) - 1U) {
    }

    inline void
    observe_offset(uint64_t byte_offset) noexcept {
        const uint64_t pos = (byte_offset >> ef_lower_bits_) + static_cast<uint64_t>(off_idx_);
        if ((off_idx_ & ef_sampling1_mask_) == 0) {
            block_first_pos_ = pos;
        }
        block_last_pos_ = pos;
        ++off_idx_;
        if ((off_idx_ & ef_sampling1_mask_) == 0) {
            if (block_last_pos_ - block_first_pos_ > kEfSparseBlockSpanBits) {
                ++overflow_blocks_;
            }
        }
    }

    [[nodiscard]] inline uint32_t
    finish() const noexcept {
        uint32_t res = overflow_blocks_;
        if ((off_idx_ & ef_sampling1_mask_) != 0 && block_last_pos_ - block_first_pos_ > kEfSparseBlockSpanBits) {
            ++res;
        }
        return res;
    }

 private:
    uint8_t ef_lower_bits_{0};
    uint32_t ef_sampling1_mask_{0};
    uint32_t off_idx_{0};
    uint32_t overflow_blocks_{0};
    uint64_t block_first_pos_{0};
    uint64_t block_last_pos_{0};
};

template <IndexScorerType MetricType, typename QType>
[[nodiscard]] inline uint8_t
singleton_needed_val_bits(QType val) noexcept {
    if constexpr (MetricType == IndexScorerType::IP) {
        if constexpr (std::is_same_v<QType, knowhere::fp16>) {
            return 16;
        } else {
            static_assert(std::is_same_v<QType, float>);
            const uint32_t bits = std::bit_cast<uint32_t>(val);
            if ((bits & 0x80000000U) != 0) {
                return 64;  // Negative float (or -0.0f) uses out-of-line posting list.
            }
            return 31;
        }
    } else {
        const uint32_t tf_m1 = static_cast<uint32_t>(get_quant_val<decltype(val - 1), QType>(val - 1));
        if (tf_m1 == 0) {
            return 0;
        }
        return static_cast<uint8_t>(std::bit_width(tf_m1));
    }
}

template <IndexScorerType MetricType, typename QType>
[[nodiscard]] inline uint32_t
singleton_val_payload(QType val) noexcept {
    if constexpr (MetricType == IndexScorerType::IP) {
        if constexpr (std::is_same_v<QType, knowhere::fp16>) {
            return static_cast<uint32_t>(std::bit_cast<uint16_t>(val));
        } else {
            static_assert(std::is_same_v<QType, float>);
            return std::bit_cast<uint32_t>(val);
        }
    } else {
        return static_cast<uint32_t>(get_quant_val<decltype(val - 1), QType>(val - 1));
    }
}

template <typename VType>
[[nodiscard]] inline VType
unpack_singleton_payload(uint32_t payload) noexcept {
    if constexpr (std::is_same_v<VType, uint32_t>) {
        return payload + 1U;
    } else if constexpr (std::is_same_v<VType, knowhere::fp16>) {
        return std::bit_cast<knowhere::fp16>(static_cast<uint16_t>(payload & 0xFFFFU));
    } else {
        static_assert(std::is_same_v<VType, float>);
        return std::bit_cast<float>(payload);
    }
}

inline void
write_packed_bits(uint8_t* dst, uint64_t bit_pos, uint8_t width, uint64_t value) noexcept {
    if (width == 0) {
        return;
    }
    assert(width <= kMaxPackedFieldBits);
    const size_t byte_pos = static_cast<size_t>(bit_pos >> 3);
    const unsigned int bit_shift = static_cast<unsigned int>(bit_pos & 7ULL);
    uint64_t shifted = value << bit_shift;
    const size_t num_bytes = static_cast<size_t>((bit_shift + width + 7U) >> 3);
    for (size_t b = 0; b < num_bytes; ++b) {
        dst[byte_pos + b] |= static_cast<uint8_t>(shifted & 0xFFU);
        shifted >>= 8;
    }
}

[[nodiscard]] inline uint64_t
read_packed_bits(const uint8_t* src, uint64_t bit_pos, uint64_t mask) noexcept {
    uint64_t word = 0;
    std::memcpy(&word, src + (bit_pos >> 3), sizeof(word));
    return (word >> (bit_pos & 7ULL)) & mask;
}

// Branchless 6-step popcount bisect: returns the 0-based bit position of the k-th (0-indexed) set bit in x.
[[nodiscard]] inline uint32_t
select_in_word(uint64_t x, uint32_t k) noexcept {
    assert(k < static_cast<uint32_t>(std::popcount(x)));
    uint32_t pos = 0;
    uint32_t c = static_cast<uint32_t>(std::popcount(x & 0x00000000FFFFFFFFULL));
    if (k >= c) {
        k -= c;
        x >>= 32;
        pos += 32;
    }
    c = static_cast<uint32_t>(std::popcount(x & 0x0000FFFFULL));
    if (k >= c) {
        k -= c;
        x >>= 16;
        pos += 16;
    }
    c = static_cast<uint32_t>(std::popcount(x & 0x00FFULL));
    if (k >= c) {
        k -= c;
        x >>= 8;
        pos += 8;
    }
    c = static_cast<uint32_t>(std::popcount(x & 0x0FULL));
    if (k >= c) {
        k -= c;
        x >>= 4;
        pos += 4;
    }
    c = static_cast<uint32_t>(std::popcount(x & 0x03ULL));
    if (k >= c) {
        k -= c;
        x >>= 2;
        pos += 2;
    }
    if (k >= static_cast<uint32_t>(x & 1ULL)) {
        pos += 1;
    }
    return pos;
}

[[nodiscard]] inline uint64_t
select_kth_one_from(const uint8_t* higher_bits, uint64_t start_bit, uint32_t k) noexcept {
    uint64_t word_idx = start_bit >> 6;
    uint64_t word = 0;
    std::memcpy(&word, higher_bits + word_idx * sizeof(uint64_t), sizeof(uint64_t));
    word &= (~uint64_t{0} << (start_bit & 63U));
    while (true) {
        const uint32_t pc = static_cast<uint32_t>(std::popcount(word));
        if (k < pc) {
            break;
        }
        k -= pc;
        ++word_idx;
        std::memcpy(&word, higher_bits + word_idx * sizeof(uint64_t), sizeof(uint64_t));
    }
    return (word_idx << 6) + static_cast<uint64_t>(select_in_word(word, k));
}

class SplitEfDimOffsetsWriter {
 public:
    static constexpr size_t kEfMaxSampling1BlockSize = size_t{1} << kEfLogSampling1;

    SplitEfDimOffsetsWriter(uint8_t* section_dst, const SplitEfDimOffsetsHeader& hdr,
                            const SplitEfDimOffsetsLayout& layout) noexcept
        : hdr_(hdr),
          layout_(layout),
          payload_dst_(section_dst + sizeof(SplitEfDimOffsetsHeader)),
          rank_samples_dst_(payload_dst_ + layout.rank_samples_offset),
          bitmap_dst_(payload_dst_ + layout.bitmap_offset),
          singletons_dst_(payload_dst_ + layout.singletons_offset),
          ef_pointers1_dst_(payload_dst_ + layout.ef_pointers1_offset),
          ef_overflow_dst_(payload_dst_ + layout.ef_overflow_offset),
          ef_higher_dst_(payload_dst_ + layout.ef_higher_offset),
          ef_lower_dst_(payload_dst_ + layout.ef_lower_offset),
          ef_lower_mask_(hdr.ef_lower_bits == 0 ? 0ULL : ((uint64_t{1} << hdr.ef_lower_bits) - 1ULL)),
          ef_overflow_flag_(layout.ef_pointer_bits == 0 ? 0ULL : (uint64_t{1} << layout.ef_pointer_bits)),
          ef_sampling1_mask_(hdr.ef_log_sampling1 == 0 ? 0U : ((1U << hdr.ef_log_sampling1) - 1U)) {
        assert(hdr_.nr_offsets == 0 || hdr_.ef_log_sampling1 <= kEfLogSampling1);
        std::memcpy(section_dst, &hdr_, sizeof(hdr_));
        std::memset(payload_dst_, 0, layout_.payload_bytes);
    }

    inline void
    append_singleton(uint32_t dim_id, uint32_t doc_id, uint32_t val_payload) noexcept {
        assert(sing_idx_ < hdr_.nr_singletons);
        if (layout_.has_split) {
            if ((dim_id & (kRankBlockBits - 1U)) == 0) {
                std::memcpy(rank_samples_dst_ + (static_cast<size_t>(dim_id) >> 9) * sizeof(uint32_t), &sing_idx_,
                            sizeof(uint32_t));
            }
            bitmap_dst_[dim_id >> 3] |= static_cast<uint8_t>(1U << (dim_id & 7U));
        }
        const uint64_t entry = (static_cast<uint64_t>(val_payload) << hdr_.doc_bits) | static_cast<uint64_t>(doc_id);
        write_packed_bits(singletons_dst_,
                          static_cast<uint64_t>(sing_idx_) * static_cast<uint64_t>(layout_.singleton_entry_bits),
                          layout_.singleton_entry_bits, entry);
        ++sing_idx_;
    }

    inline void
    append_offset(uint32_t dim_id, uint64_t byte_offset) noexcept {
        assert(off_idx_ < hdr_.nr_offsets);
        assert(byte_offset < hdr_.ef_universe);
        assert(off_idx_ == 0 || byte_offset >= last_offset_);
        last_offset_ = byte_offset;
        if (layout_.has_split && (dim_id & (kRankBlockBits - 1U)) == 0) {
            std::memcpy(rank_samples_dst_ + (static_cast<size_t>(dim_id) >> 9) * sizeof(uint32_t), &sing_idx_,
                        sizeof(uint32_t));
        }
        const uint64_t pos = (byte_offset >> hdr_.ef_lower_bits) + static_cast<uint64_t>(off_idx_);
        assert(pos < layout_.higher_bits_length);
        ef_higher_dst_[pos >> 3] |= static_cast<uint8_t>(1U << (pos & 7ULL));
        const uint32_t pos_in_block = off_idx_ & ef_sampling1_mask_;
        ef_block_positions_[pos_in_block] = pos;
        if (hdr_.ef_lower_bits > 0) {
            write_packed_bits(ef_lower_dst_,
                              static_cast<uint64_t>(off_idx_) * static_cast<uint64_t>(hdr_.ef_lower_bits),
                              hdr_.ef_lower_bits, byte_offset & ef_lower_mask_);
        }
        const uint32_t block_idx = off_idx_ >> hdr_.ef_log_sampling1;
        ++off_idx_;
        if ((off_idx_ & ef_sampling1_mask_) == 0 || off_idx_ == hdr_.nr_offsets) {
            flush_ef_block(block_idx, pos_in_block + 1U);
        }
    }

    inline void
    finish() const noexcept {
        assert(sing_idx_ == hdr_.nr_singletons);
        assert(off_idx_ == hdr_.nr_offsets);
        assert(overflow_idx_ == hdr_.ef_overflow_blocks);
    }

 private:
    inline void
    flush_ef_block(uint32_t block_idx, uint32_t count) noexcept {
        assert(block_idx < layout_.num_pointers1);
        assert(count >= 1U && count <= (1U << hdr_.ef_log_sampling1));
        const uint64_t first_pos = ef_block_positions_[0];
        const uint64_t last_pos = ef_block_positions_[count - 1U];
        const uint64_t ptr_bit_pos =
            static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(layout_.ef_pointer_entry_bits);
        if (last_pos - first_pos > kEfSparseBlockSpanBits) {
            assert(overflow_idx_ < hdr_.ef_overflow_blocks);
            write_packed_bits(ef_pointers1_dst_, ptr_bit_pos, layout_.ef_pointer_entry_bits,
                              ef_overflow_flag_ | static_cast<uint64_t>(overflow_idx_));
            const uint64_t base_slot = static_cast<uint64_t>(overflow_idx_) << hdr_.ef_log_sampling1;
            for (uint32_t j = 0; j < count; ++j) {
                write_packed_bits(
                    ef_overflow_dst_,
                    (base_slot + static_cast<uint64_t>(j)) * static_cast<uint64_t>(layout_.ef_pointer_bits),
                    layout_.ef_pointer_bits, ef_block_positions_[j]);
            }
            ++overflow_idx_;
        } else {
            write_packed_bits(ef_pointers1_dst_, ptr_bit_pos, layout_.ef_pointer_entry_bits, first_pos);
        }
    }

    SplitEfDimOffsetsHeader hdr_;
    SplitEfDimOffsetsLayout layout_;
    uint8_t* payload_dst_{nullptr};
    uint8_t* rank_samples_dst_{nullptr};
    uint8_t* bitmap_dst_{nullptr};
    uint8_t* singletons_dst_{nullptr};
    uint8_t* ef_pointers1_dst_{nullptr};
    uint8_t* ef_overflow_dst_{nullptr};
    uint8_t* ef_higher_dst_{nullptr};
    uint8_t* ef_lower_dst_{nullptr};
    uint64_t ef_lower_mask_{0};
    uint64_t ef_overflow_flag_{0};
    uint32_t ef_sampling1_mask_{0};
    uint32_t sing_idx_{0};
    uint32_t off_idx_{0};
    uint32_t overflow_idx_{0};
    uint64_t last_offset_{0};
    std::array<uint64_t, kEfMaxSampling1BlockSize> ef_block_positions_{};
};

class SplitEfDimOffsetsView {
 public:
    struct LookupResult {
        bool is_singleton{false};
        uint32_t doc_id{0};
        uint32_t val_payload{0};
        uint64_t byte_offset{0};
    };

    SplitEfDimOffsetsView() = default;

    SplitEfDimOffsetsView(const uint8_t* payload_data, size_t nr_dims, const SplitEfDimOffsetsHeader& hdr,
                          const SplitEfDimOffsetsLayout& layout) noexcept
        : valid_(true),
          nr_dims_(nr_dims),
          nr_singletons_(hdr.nr_singletons),
          nr_offsets_(hdr.nr_offsets),
          ef_overflow_blocks_(hdr.ef_overflow_blocks),
          section_bytes_(layout.section_bytes),
          doc_bits_(hdr.doc_bits),
          singleton_entry_bits_(layout.singleton_entry_bits),
          ef_lower_bits_(hdr.ef_lower_bits),
          ef_log_sampling1_(hdr.ef_log_sampling1),
          ef_pointer_bits_(layout.ef_pointer_bits),
          ef_pointer_entry_bits_(layout.ef_pointer_entry_bits),
          ef_sampling1_mask_(hdr.ef_log_sampling1 == 0 ? 0U : ((1U << hdr.ef_log_sampling1) - 1U)),
          doc_mask_(hdr.doc_bits == 0 ? 0ULL : ((uint64_t{1} << hdr.doc_bits) - 1ULL)),
          singleton_val_mask_(hdr.singleton_val_bits == 0 ? 0ULL : ((uint64_t{1} << hdr.singleton_val_bits) - 1ULL)),
          singleton_entry_mask_(
              layout.singleton_entry_bits == 0 ? 0ULL : ((uint64_t{1} << layout.singleton_entry_bits) - 1ULL)),
          ef_lower_mask_(hdr.ef_lower_bits == 0 ? 0ULL : ((uint64_t{1} << hdr.ef_lower_bits) - 1ULL)),
          ef_pointer_mask_(layout.ef_pointer_bits == 0 ? 0ULL : ((uint64_t{1} << layout.ef_pointer_bits) - 1ULL)),
          ef_pointer_entry_mask_(
              layout.ef_pointer_entry_bits == 0 ? 0ULL : ((uint64_t{1} << layout.ef_pointer_entry_bits) - 1ULL)),
          ef_overflow_flag_(layout.ef_pointer_bits == 0 ? 0ULL : (uint64_t{1} << layout.ef_pointer_bits)),
          rank_samples_(payload_data + layout.rank_samples_offset),
          bitmap_(payload_data + layout.bitmap_offset),
          singletons_(payload_data + layout.singletons_offset),
          ef_pointers1_(payload_data + layout.ef_pointers1_offset),
          ef_overflow_positions_(payload_data + layout.ef_overflow_offset),
          ef_higher_bits_(payload_data + layout.ef_higher_offset),
          ef_lower_bits_ptr_(payload_data + layout.ef_lower_offset) {
    }

    [[nodiscard]] bool
    valid() const noexcept {
        return valid_;
    }

    [[nodiscard]] size_t
    nr_dims() const noexcept {
        return nr_dims_;
    }

    [[nodiscard]] uint32_t
    nr_singletons() const noexcept {
        return nr_singletons_;
    }

    [[nodiscard]] uint32_t
    nr_offsets() const noexcept {
        return nr_offsets_;
    }

    [[nodiscard]] uint32_t
    ef_overflow_blocks() const noexcept {
        return ef_overflow_blocks_;
    }

    [[nodiscard]] size_t
    byte_size() const noexcept {
        return valid_ ? section_bytes_ : 0;
    }

    [[nodiscard]] inline LookupResult
    lookup(uint32_t dim_id) const noexcept {
        assert(valid_ && dim_id < nr_dims_);
        if (nr_singletons_ == 0) {
            return {false, 0, 0, ef_get(dim_id)};
        }
        if (nr_offsets_ == 0) {
            return read_singleton(dim_id);
        }
        const uint32_t block = dim_id >> 9;
        const uint32_t word_idx = dim_id >> 6;
        const uint32_t block_word_begin = block << 3;
        uint32_t rank1 = 0;
        std::memcpy(&rank1, rank_samples_ + static_cast<size_t>(block) * sizeof(uint32_t), sizeof(uint32_t));
        for (uint32_t w = block_word_begin; w < word_idx; ++w) {
            uint64_t word = 0;
            std::memcpy(&word, bitmap_ + static_cast<size_t>(w) * sizeof(uint64_t), sizeof(uint64_t));
            rank1 += static_cast<uint32_t>(std::popcount(word));
        }
        uint64_t cur_word = 0;
        std::memcpy(&cur_word, bitmap_ + static_cast<size_t>(word_idx) * sizeof(uint64_t), sizeof(uint64_t));
        const uint32_t bit_in_word = dim_id & 63U;
        const uint64_t mask = (uint64_t{1} << bit_in_word) - 1ULL;
        rank1 += static_cast<uint32_t>(std::popcount(cur_word & mask));
        if (((cur_word >> bit_in_word) & 1ULL) != 0) {
            return read_singleton(rank1);
        }
        return {false, 0, 0, ef_get(dim_id - rank1)};
    }

 private:
    [[nodiscard]] inline LookupResult
    read_singleton(uint32_t sing_idx) const noexcept {
        assert(sing_idx < nr_singletons_);
        const uint64_t raw = read_packed_bits(
            singletons_, static_cast<uint64_t>(sing_idx) * static_cast<uint64_t>(singleton_entry_bits_),
            singleton_entry_mask_);
        const uint32_t doc_id = static_cast<uint32_t>(raw & doc_mask_);
        const uint32_t payload = static_cast<uint32_t>((raw >> doc_bits_) & singleton_val_mask_);
        return {true, doc_id, payload, 0};
    }

    [[nodiscard]] inline uint64_t
    ef_get(uint32_t idx) const noexcept {
        assert(idx < nr_offsets_);
        const uint32_t block_idx = idx >> ef_log_sampling1_;
        const uint32_t rem_ones = idx & ef_sampling1_mask_;
        const uint64_t entry = read_packed_bits(
            ef_pointers1_, static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(ef_pointer_entry_bits_),
            ef_pointer_entry_mask_);
        uint64_t pos = 0;
        if ((entry & ef_overflow_flag_) != 0) [[unlikely]] {
            const uint64_t overflow_idx = entry & ef_pointer_mask_;
            assert(overflow_idx < ef_overflow_blocks_);
            const uint64_t slot = (overflow_idx << ef_log_sampling1_) | static_cast<uint64_t>(rem_ones);
            pos = read_packed_bits(ef_overflow_positions_, slot * static_cast<uint64_t>(ef_pointer_bits_),
                                   ef_pointer_mask_);
        } else {
            pos = (rem_ones == 0) ? entry : select_kth_one_from(ef_higher_bits_, entry, rem_ones);
        }
        const uint64_t high = pos - static_cast<uint64_t>(idx);
        if (ef_lower_bits_ == 0) {
            return high;
        }
        const uint64_t low = read_packed_bits(
            ef_lower_bits_ptr_, static_cast<uint64_t>(idx) * static_cast<uint64_t>(ef_lower_bits_), ef_lower_mask_);
        return (high << ef_lower_bits_) | low;
    }

    bool valid_{false};
    size_t nr_dims_{0};
    uint32_t nr_singletons_{0};
    uint32_t nr_offsets_{0};
    uint32_t ef_overflow_blocks_{0};
    size_t section_bytes_{0};
    uint8_t doc_bits_{0};
    uint8_t singleton_entry_bits_{0};
    uint8_t ef_lower_bits_{0};
    uint8_t ef_log_sampling1_{0};
    uint8_t ef_pointer_bits_{0};
    uint8_t ef_pointer_entry_bits_{0};
    uint32_t ef_sampling1_mask_{0};
    uint64_t doc_mask_{0};
    uint64_t singleton_val_mask_{0};
    uint64_t singleton_entry_mask_{0};
    uint64_t ef_lower_mask_{0};
    uint64_t ef_pointer_mask_{0};
    uint64_t ef_pointer_entry_mask_{0};
    uint64_t ef_overflow_flag_{0};
    const uint8_t* rank_samples_{nullptr};
    const uint8_t* bitmap_{nullptr};
    const uint8_t* singletons_{nullptr};
    const uint8_t* ef_pointers1_{nullptr};
    const uint8_t* ef_overflow_positions_{nullptr};
    const uint8_t* ef_higher_bits_{nullptr};
    const uint8_t* ef_lower_bits_ptr_{nullptr};
};

// Short-list / tail-block BM25 interleaved encoding (gap << 1 | (tf == 1)).
// Inspired by IResearch / Lucene: when tf == 1 (tf_m1 == 0), sets the low bit of the gap code
// and omits the frequency varint altogether; otherwise encodes varint(tf_m1 - 1) immediately after.
[[nodiscard]] inline bool
measure_interleaved_bm25(const uint32_t* gaps, const uint32_t* tf_m1, size_t n, size_t& out_bytes) noexcept {
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (gaps[i] > (UINT32_MAX >> 1)) {
            return false;
        }
        const uint32_t code = (gaps[i] << 1) | (tf_m1[i] == 0 ? 1U : 0U);
        total += varint_encoded_size(code);
        if (tf_m1[i] != 0) {
            total += varint_encoded_size(tf_m1[i] - 1U);
        }
    }
    out_bytes = total;
    return true;
}

inline void
encode_interleaved_bm25(const uint32_t* gaps, const uint32_t* tf_m1, size_t n, std::vector<uint8_t>& out) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t code = (gaps[i] << 1) | (tf_m1[i] == 0 ? 1U : 0U);
        varint_encode(code, out);
        if (tf_m1[i] != 0) {
            varint_encode(tf_m1[i] - 1U, out);
        }
    }
}

inline const uint8_t*
decode_interleaved_bm25(const uint8_t* in, uint32_t* out_gaps, uint32_t* out_tf_m1, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint32_t code = 0;
        in = varint_decode_one(in, code);
        out_gaps[i] = code >> 1;
        if ((code & 1U) != 0) {
            out_tf_m1[i] = 0;
        } else {
            uint32_t v = 0;
            in = varint_decode_one(in, v);
            out_tf_m1[i] = v + 1U;
        }
    }
    return in;
}

struct CompactPostingHeader {
    uint32_t count{0};
    uint32_t nr_blocks{0};
    bool tail_interleaved{false};
    bool has_block_max{false};

    // Flat uint32_t[nr_blocks] block max doc IDs (also valid for nr_blocks == 1).
    const uint8_t* block_max_ids{nullptr};
    // Flat uint32_t[nr_blocks - 1] cumulative byte end offsets (nullptr when nr_blocks == 1).
    const uint8_t* block_offsets{nullptr};
    // Flat uint16_t[nr_blocks] rounded-up fp16 block-max upper bounds (non-null iff has_block_max && nr_blocks > 1).
    const uint8_t* fp16_block_max_scores{nullptr};
    const uint8_t* blocks_data{nullptr};
};

[[nodiscard]] inline uint32_t
load_compact_u32(const uint8_t* base, uint32_t idx) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, base + static_cast<size_t>(idx) * sizeof(uint32_t), sizeof(v));
    return v;
}

[[nodiscard]] inline CompactPostingHeader
parse_compact_posting_header(const uint8_t* data, size_t block_size, bool has_block_max) noexcept {
    CompactPostingHeader h{};
    uint32_t header_word = 0;
    const uint8_t* p = varint_decode_one(data, header_word);
    h.count = header_word >> 1;
    h.tail_interleaved = (header_word & 1U) != 0;
    h.nr_blocks = (h.count + static_cast<uint32_t>(block_size) - 1U) / static_cast<uint32_t>(block_size);
    h.has_block_max = has_block_max && h.nr_blocks > 1;

    if (h.nr_blocks == 1) {
        h.block_max_ids = nullptr;
        h.blocks_data = p;
        return h;
    }

    h.block_max_ids = p;
    p += static_cast<size_t>(h.nr_blocks) * sizeof(uint32_t);
    h.block_offsets = p;
    p += static_cast<size_t>(h.nr_blocks - 1U) * sizeof(uint32_t);
    if (h.has_block_max) {
        h.fp16_block_max_scores = p;
        p += static_cast<size_t>(h.nr_blocks) * sizeof(uint16_t);
    }
    h.blocks_data = p;
    return h;
}

// Reusable per-worker buffers for compact posting encoding.
struct CompactPostingEncodeWorkspace {
    std::vector<uint8_t> encoded;
    std::vector<uint32_t> ids;
    std::vector<uint32_t> bm25_vals;
    std::vector<uint8_t> blocks_buf;
    std::vector<uint8_t> scratch_block;
    std::vector<uint32_t> block_max_ids;
    std::vector<uint32_t> block_offsets;
    std::vector<uint16_t> block_max_scores_fp16;
};

// Encode a posting list in the unified compact format:
//   - Single-block list (nr_blocks == 1): varint header + block payload
//     (with automatic BM25 interleaved gap/tf==1 fusion when strictly smaller; 0 block_max_id, 0 block_offsets,
//      0 fp16 scores).
//   - Multi-block list (nr_blocks > 1): varint header + flat uint32_t block_max_ids[nr_blocks] +
//     flat uint32_t block_offsets[nr_blocks - 1] + optional flat uint16_t fp16 block-max upper bounds +
//     encoded blocks (with automatic BM25 tail-block fusion).
// Flat uint32_t skip arrays preserve O(1) random-access / binary-search performance on par with baseline while
// eliminating the duplicate BLOCK_MAX_SCORES section and sharing block_max_ids between posting and BlockMax cursors.
template <IndexScorerType MetricType, typename QType>
void
EncodeCompactPostingList(const BlockCodecPtr& block_codec, std::span<const uint32_t> vec_ids,
                         std::span<const QType> vals, const IndexScorer* block_max_scorer,
                         CompactPostingEncodeWorkspace& ws) {
    constexpr bool kIsIPMetric = MetricType == IndexScorerType::IP;
    const uint32_t block_sz = static_cast<uint32_t>(block_codec->block_size());
    const size_t list_sz = vec_ids.size();
    assert(list_sz > 0 && list_sz == vals.size());
    assert(list_sz <= (UINT32_MAX >> 1));

    const uint32_t nr_blocks = static_cast<uint32_t>((list_sz + block_sz - 1) / block_sz);
    const bool emit_block_max = (block_max_scorer != nullptr) && (nr_blocks > 1);

    ws.encoded.clear();
    ws.ids.resize(block_sz);
    if constexpr (!kIsIPMetric) {
        ws.bm25_vals.resize(block_sz);
    }

    auto encode_standard_block = [&](uint32_t cur_block_size, const QType* vals_ptr, std::vector<uint8_t>& out) {
        block_codec->encode_doc_ids(ws.ids.data(), cur_block_size, out);
        if constexpr (kIsIPMetric) {
            const auto* raw = reinterpret_cast<const uint8_t*>(vals_ptr);
            out.insert(out.end(), raw, raw + static_cast<size_t>(cur_block_size) * sizeof(QType));
        } else {
            block_codec->encode(ws.bm25_vals.data(), cur_block_size, out);
        }
    };

    if (nr_blocks == 1) {
        const uint32_t n = static_cast<uint32_t>(list_sz);
        uint32_t last_vecid = UINT32_MAX;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t vecid = vec_ids[i];
            ws.ids[i] = vecid - last_vecid - 1U;
            last_vecid = vecid;
        }
        if constexpr (!kIsIPMetric) {
            for (uint32_t i = 0; i < n; ++i) {
                ws.bm25_vals[i] = static_cast<uint32_t>(get_quant_val<decltype(vals[i] - 1), QType>(vals[i] - 1));
            }
        }

        ws.scratch_block.clear();
        encode_standard_block(n, vals.data(), ws.scratch_block);

        bool use_interleaved = false;
        if constexpr (!kIsIPMetric) {
            size_t interleaved_bytes = 0;
            if (measure_interleaved_bm25(ws.ids.data(), ws.bm25_vals.data(), n, interleaved_bytes) &&
                interleaved_bytes < ws.scratch_block.size()) {
                use_interleaved = true;
            }
        }

        varint_encode((n << 1) | (use_interleaved ? 1U : 0U), ws.encoded);
        if (use_interleaved) {
            encode_interleaved_bm25(ws.ids.data(), ws.bm25_vals.data(), n, ws.encoded);
        } else {
            ws.encoded.insert(ws.encoded.end(), ws.scratch_block.begin(), ws.scratch_block.end());
        }
        return;
    }

    // Multi-block encoding path.
    ws.blocks_buf.clear();
    ws.block_max_ids.clear();
    ws.block_max_ids.reserve(nr_blocks);
    ws.block_offsets.clear();
    ws.block_offsets.reserve(nr_blocks - 1);
    ws.block_max_scores_fp16.clear();
    if (emit_block_max) {
        ws.block_max_scores_fp16.reserve(nr_blocks);
    }

    const uint32_t* ids_it = vec_ids.data();
    const QType* vals_it = vals.data();
    uint32_t prev_block_maxid = UINT32_MAX;
    bool tail_interleaved = false;

    for (uint32_t b = 0; b < nr_blocks; ++b) {
        const uint32_t cur_block_size =
            ((static_cast<size_t>(b) + 1) * block_sz <= list_sz) ? block_sz : static_cast<uint32_t>(list_sz % block_sz);

        float block_max_score = 0.0f;
        uint32_t last_vecid = prev_block_maxid;
        for (uint32_t i = 0; i < cur_block_size; ++i) {
            const uint32_t vecid = ids_it[i];
            ws.ids[i] = vecid - last_vecid - 1U;
            last_vecid = vecid;
            if (emit_block_max) {
                block_max_score =
                    std::max(block_max_score, block_max_scorer->vec_score(vecid, static_cast<float>(vals_it[i])));
            }
        }
        if constexpr (!kIsIPMetric) {
            for (uint32_t i = 0; i < cur_block_size; ++i) {
                ws.bm25_vals[i] = static_cast<uint32_t>(get_quant_val<decltype(vals_it[i] - 1), QType>(vals_it[i] - 1));
            }
        }

        ws.block_max_ids.push_back(last_vecid);
        prev_block_maxid = last_vecid;

        if (emit_block_max) {
            ws.block_max_scores_fp16.push_back(encode_upper_bound_fp16(block_max_score));
        }

        const bool is_partial_tail = (b + 1 == nr_blocks) && (cur_block_size < block_sz);
        if constexpr (!kIsIPMetric) {
            if (is_partial_tail) {
                ws.scratch_block.clear();
                encode_standard_block(cur_block_size, vals_it, ws.scratch_block);
                size_t interleaved_bytes = 0;
                if (measure_interleaved_bm25(ws.ids.data(), ws.bm25_vals.data(), cur_block_size, interleaved_bytes) &&
                    interleaved_bytes < ws.scratch_block.size()) {
                    tail_interleaved = true;
                    encode_interleaved_bm25(ws.ids.data(), ws.bm25_vals.data(), cur_block_size, ws.blocks_buf);
                } else {
                    ws.blocks_buf.insert(ws.blocks_buf.end(), ws.scratch_block.begin(), ws.scratch_block.end());
                }
            } else {
                encode_standard_block(cur_block_size, vals_it, ws.blocks_buf);
            }
        } else {
            encode_standard_block(cur_block_size, vals_it, ws.blocks_buf);
        }

        if (b + 1 < nr_blocks) {
            ws.block_offsets.push_back(static_cast<uint32_t>(ws.blocks_buf.size()));
        }

        ids_it += cur_block_size;
        vals_it += cur_block_size;
    }

    const size_t maxids_bytes = ws.block_max_ids.size() * sizeof(uint32_t);
    const size_t offsets_bytes = ws.block_offsets.size() * sizeof(uint32_t);
    const size_t fp16_bytes = ws.block_max_scores_fp16.size() * sizeof(uint16_t);
    ws.encoded.reserve(8 + maxids_bytes + offsets_bytes + fp16_bytes + ws.blocks_buf.size());

    varint_encode((static_cast<uint32_t>(list_sz) << 1) | (tail_interleaved ? 1U : 0U), ws.encoded);
    const auto* raw_maxids = reinterpret_cast<const uint8_t*>(ws.block_max_ids.data());
    ws.encoded.insert(ws.encoded.end(), raw_maxids, raw_maxids + maxids_bytes);
    const auto* raw_offsets = reinterpret_cast<const uint8_t*>(ws.block_offsets.data());
    ws.encoded.insert(ws.encoded.end(), raw_offsets, raw_offsets + offsets_bytes);
    if (!ws.block_max_scores_fp16.empty()) {
        const auto* raw_fp16 = reinterpret_cast<const uint8_t*>(ws.block_max_scores_fp16.data());
        ws.encoded.insert(ws.encoded.end(), raw_fp16, raw_fp16 + fp16_bytes);
    }
    ws.encoded.insert(ws.encoded.end(), ws.blocks_buf.begin(), ws.blocks_buf.end());
}

}  // namespace knowhere::sparse::inverted
