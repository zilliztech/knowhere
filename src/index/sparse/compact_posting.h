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

// Internal little-endian base-128 varint. Unlike unsigned LEB128 or Lucene VInt, bit 7 marks the final byte: it is
// clear on continuation bytes and set on the terminator (for example, 0 -> 0x80 and 128 -> 0x00 0x81).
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

// Minimum bit-width bit-packed dim_offsets storage (entry_bits in [2, 57]).
// Each entry uses:
//   - top bit (bit entry_bits - 1) == 0 : byte offset into posting_blocks_data_
//   - top bit (bit entry_bits - 1) == 1 : inline singleton (0 bytes in posting_blocks_data_):
//       bits [0 .. doc_bits - 1]              : uint32_t doc_id
//       bits [doc_bits .. entry_bits - 2]     : payload_bits = (entry_bits - 1) - doc_bits:
//         - BM25       : tf - 1 when tf - 1 < (1ULL << payload_bits) (0 bits needed for tf == 1)
//         - IP fp16    : raw uint16_t fp16 bits when payload_bits >= 16
//         - IP float32 : raw 31-bit non-negative float bits when payload_bits >= 31
inline constexpr uint8_t kMinPackedDimOffsetBits = 2;
inline constexpr uint8_t kMaxPackedDimOffsetBits = 57;  // Guarantees 7 + 57 <= 64 for single unaligned u64 load.
inline constexpr size_t kPackedDimOffsetsGuardBytes = sizeof(uint64_t);

struct PackedDimOffsetsHeader {
    uint8_t entry_bits{0};
    uint8_t doc_bits{0};
    uint8_t reserved[6]{};
};
static_assert(sizeof(PackedDimOffsetsHeader) == 8);

[[nodiscard]] inline size_t
packed_dim_offsets_payload_bytes(size_t nr_dims, uint8_t entry_bits) noexcept {
    const uint64_t total_bits = static_cast<uint64_t>(nr_dims) * static_cast<uint64_t>(entry_bits);
    return static_cast<size_t>((total_bits + 7ULL) >> 3);
}

[[nodiscard]] inline size_t
packed_dim_offsets_section_bytes(size_t nr_dims, uint8_t entry_bits) noexcept {
    return sizeof(PackedDimOffsetsHeader) + packed_dim_offsets_payload_bytes(nr_dims, entry_bits) +
           kPackedDimOffsetsGuardBytes;
}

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
[[nodiscard]] inline uint64_t
pack_bitpacked_singleton(uint32_t doc_id, QType val, uint8_t entry_bits, uint8_t doc_bits) noexcept {
    assert(entry_bits >= kMinPackedDimOffsetBits && entry_bits <= kMaxPackedDimOffsetBits);
    assert(doc_bits >= 1 && doc_bits <= 32 && doc_bits <= entry_bits - 1);
    const uint64_t tag = uint64_t{1} << (entry_bits - 1U);
    uint64_t payload = 0;
    if constexpr (MetricType == IndexScorerType::IP) {
        if constexpr (std::is_same_v<QType, knowhere::fp16>) {
            payload = static_cast<uint64_t>(std::bit_cast<uint16_t>(val));
        } else {
            static_assert(std::is_same_v<QType, float>);
            payload = static_cast<uint64_t>(std::bit_cast<uint32_t>(val));
        }
    } else {
        payload = static_cast<uint64_t>(get_quant_val<decltype(val - 1), QType>(val - 1));
    }
    return tag | (payload << doc_bits) | static_cast<uint64_t>(doc_id);
}

inline void
write_bitpacked_entry(uint8_t* dst, size_t idx, uint8_t entry_bits, uint64_t value) noexcept {
    const uint64_t bit_pos = static_cast<uint64_t>(idx) * static_cast<uint64_t>(entry_bits);
    const size_t byte_pos = static_cast<size_t>(bit_pos >> 3);
    const unsigned int bit_shift = static_cast<unsigned int>(bit_pos & 7ULL);
    uint64_t word = 0;
    std::memcpy(&word, dst + byte_pos, sizeof(word));
    word |= (value << bit_shift);
    std::memcpy(dst + byte_pos, &word, sizeof(word));
}

class BitPackedDimOffsetsView {
 public:
    BitPackedDimOffsetsView() = default;

    BitPackedDimOffsetsView(const uint8_t* data, size_t nr_dims, uint8_t entry_bits, uint8_t doc_bits) noexcept
        : data_(data),
          nr_dims_(nr_dims),
          entry_bits_(entry_bits),
          doc_bits_(doc_bits),
          entry_mask_((uint64_t{1} << entry_bits) - 1ULL),
          tag_bit_(uint64_t{1} << (entry_bits - 1U)),
          doc_mask_(doc_bits == 32 ? 0xFFFFFFFFULL : ((uint64_t{1} << doc_bits) - 1ULL)),
          payload_mask_(((entry_bits - 1U - doc_bits) == 0) ? 0ULL
                                                            : ((uint64_t{1} << (entry_bits - 1U - doc_bits)) - 1ULL)) {
        assert(entry_bits >= kMinPackedDimOffsetBits && entry_bits <= kMaxPackedDimOffsetBits);
        assert(doc_bits >= 1 && doc_bits <= 32 && doc_bits <= entry_bits - 1);
    }

    [[nodiscard]] bool
    valid() const noexcept {
        return data_ != nullptr && entry_bits_ >= kMinPackedDimOffsetBits;
    }

    [[nodiscard]] size_t
    nr_dims() const noexcept {
        return nr_dims_;
    }

    [[nodiscard]] uint8_t
    entry_bits() const noexcept {
        return entry_bits_;
    }

    [[nodiscard]] uint8_t
    doc_bits() const noexcept {
        return doc_bits_;
    }

    [[nodiscard]] size_t
    byte_size() const noexcept {
        return valid() ? packed_dim_offsets_section_bytes(nr_dims_, entry_bits_) : 0;
    }

    [[nodiscard]] inline uint64_t
    get(uint32_t dim_id) const noexcept {
        assert(dim_id < nr_dims_);
        const uint64_t bit_pos = static_cast<uint64_t>(dim_id) * static_cast<uint64_t>(entry_bits_);
        uint64_t word = 0;
        std::memcpy(&word, data_ + (bit_pos >> 3), sizeof(word));
        return (word >> (bit_pos & 7ULL)) & entry_mask_;
    }

    [[nodiscard]] inline bool
    is_singleton(uint64_t entry) const noexcept {
        return (entry & tag_bit_) != 0;
    }

    [[nodiscard]] inline uint32_t
    singleton_doc_id(uint64_t entry) const noexcept {
        return static_cast<uint32_t>(entry & doc_mask_);
    }

    template <typename VType>
    [[nodiscard]] inline VType
    unpack_singleton_val(uint64_t entry) const noexcept {
        const uint32_t payload = static_cast<uint32_t>((entry >> doc_bits_) & payload_mask_);
        if constexpr (std::is_same_v<VType, uint32_t>) {
            return payload + 1U;
        } else if constexpr (std::is_same_v<VType, knowhere::fp16>) {
            return std::bit_cast<knowhere::fp16>(static_cast<uint16_t>(payload & 0xFFFFU));
        } else {
            static_assert(std::is_same_v<VType, float>);
            return std::bit_cast<float>(payload);
        }
    }

 private:
    const uint8_t* data_{nullptr};
    size_t nr_dims_{0};
    uint8_t entry_bits_{0};
    uint8_t doc_bits_{0};
    uint64_t entry_mask_{0};
    uint64_t tag_bit_{0};
    uint64_t doc_mask_{0};
    uint64_t payload_mask_{0};
};

// 64-bit tagged inline singleton helpers (fallback when entry_bits > 57 or legacy v3 compact format).
// Bit 63 == 1 marks an inlined singleton (0 bytes stored in posting_blocks_data_):
//   bits  0..31 : uint32_t doc_id
//   bits 32..62 : 31-bit value payload:
//     - BM25       : TF - 1 (when <= 2^31 - 1)
//     - IP fp16    : raw uint16_t fp16 bits in bits 32..47
//     - IP float32 : raw uint32_t bits when non-negative (sign bit 31 == 0)
inline constexpr uint64_t kInlineSingletonTag = uint64_t{1} << 63;

[[nodiscard]] inline constexpr bool
is_inline_singleton_entry(uint64_t entry) noexcept {
    return (entry & kInlineSingletonTag) != 0;
}

[[nodiscard]] inline constexpr uint32_t
inline_singleton_doc_id(uint64_t entry) noexcept {
    return static_cast<uint32_t>(entry & 0xFFFFFFFFULL);
}

[[nodiscard]] inline constexpr uint32_t
inline_singleton_payload(uint64_t entry) noexcept {
    return static_cast<uint32_t>((entry >> 32) & 0x7FFFFFFFULL);
}

template <IndexScorerType MetricType, typename QType>
[[nodiscard]] inline std::optional<uint64_t>
try_pack_inline_singleton(uint32_t doc_id, QType val) noexcept {
    if constexpr (MetricType == IndexScorerType::IP) {
        if constexpr (std::is_same_v<QType, knowhere::fp16>) {
            const uint64_t bits = static_cast<uint64_t>(std::bit_cast<uint16_t>(val));
            return kInlineSingletonTag | (bits << 32) | static_cast<uint64_t>(doc_id);
        } else {
            static_assert(std::is_same_v<QType, float>);
            const uint32_t bits = std::bit_cast<uint32_t>(val);
            if ((bits & 0x80000000U) != 0) {
                return std::nullopt;  // Negative float (or -0.0f) uses out-of-line posting list.
            }
            return kInlineSingletonTag | (static_cast<uint64_t>(bits) << 32) | static_cast<uint64_t>(doc_id);
        }
    } else {
        const uint32_t tf_m1 = static_cast<uint32_t>(get_quant_val<decltype(val - 1), QType>(val - 1));
        if (tf_m1 > 0x7FFFFFFFU) {
            return std::nullopt;
        }
        return kInlineSingletonTag | (static_cast<uint64_t>(tf_m1) << 32) | static_cast<uint64_t>(doc_id);
    }
}

template <typename VType>
[[nodiscard]] inline VType
unpack_inline_singleton_val(uint64_t entry) noexcept {
    const uint32_t payload = inline_singleton_payload(entry);
    if constexpr (std::is_same_v<VType, uint32_t>) {
        // Stored as TF - 1; return logical TF directly.
        return payload + 1U;
    } else if constexpr (std::is_same_v<VType, knowhere::fp16>) {
        return std::bit_cast<knowhere::fp16>(static_cast<uint16_t>(payload & 0xFFFFU));
    } else {
        static_assert(std::is_same_v<VType, float>);
        return std::bit_cast<float>(payload);
    }
}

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
parse_compact_posting_header(const uint8_t* data, size_t block_size, bool has_block_max,
                             bool single_block_has_max_id = false) noexcept {
    CompactPostingHeader h{};
    uint32_t header_word = 0;
    const uint8_t* p = varint_decode_one(data, header_word);
    h.count = header_word >> 1;
    h.tail_interleaved = (header_word & 1U) != 0;
    h.nr_blocks = (h.count + static_cast<uint32_t>(block_size) - 1U) / static_cast<uint32_t>(block_size);
    h.has_block_max = has_block_max && h.nr_blocks > 1;

    if (h.nr_blocks == 1) {
        if (single_block_has_max_id) {
            h.block_max_ids = p;
            p += sizeof(uint32_t);
        } else {
            h.block_max_ids = nullptr;
        }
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
