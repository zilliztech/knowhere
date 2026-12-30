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
#include <type_traits>
#include <vector>

#include "io/memory_io.h"
#include "knowhere/log.h"
#include "knowhere/operands.h"

namespace knowhere::sparse::inverted {

inline constexpr uint32_t kInvertedIndexFileFormatVersion = 1;
inline constexpr size_t kInvertedIndexHeaderReservedBytes = 12;
inline constexpr size_t kInvertedIndexFileHeaderSize = sizeof(uint32_t) * 5 + kInvertedIndexHeaderReservedBytes;
inline constexpr size_t kInvertedIndexSectionCountSize = sizeof(uint32_t);

static_assert(kInvertedIndexFileHeaderSize == 32);

// The posting type consumes the first four bytes of the original reserved header.
// Zero identifies legacy files that need build parameters or version defaults.
inline constexpr size_t kInvertedIndexQuantTypeOffset = sizeof(uint32_t) * 4;
// Optional format flags stored in the first 4 bytes of the 12-byte reserved header.
// Zero in all legacy files.
inline constexpr size_t kInvertedIndexHeaderFlagsOffset = sizeof(uint32_t) * 5;
inline constexpr uint32_t kInvertedIndexHeaderFlagCompactBlockPosting = 1U << 0;
inline constexpr uint32_t kInvertedIndexHeaderFlagHasMergedBlockMax = 1U << 1;
inline constexpr uint32_t kInvertedIndexHeaderFlagsKnownMask =
    kInvertedIndexHeaderFlagCompactBlockPosting | kInvertedIndexHeaderFlagHasMergedBlockMax;
enum class InvertedIndexQuantType : uint32_t {
    UNSPECIFIED = 0,
    IP_FP16 = 1,
    IP_FP32 = 2,
    BM25_U8 = 3,
    BM25_U16 = 4,
    BM25_U32 = 5,
    IP_E5M7 = 6,
    BM25_U4_LUT_U12 = 7,  // Renamed symbol; preserve existing U12 on-disk identity.
    BM25_U4_LUT_U16 = 8,
};

static_assert(sizeof(InvertedIndexQuantType) == sizeof(uint32_t));

// The final eight bytes follow the v1 format flags. Files without BM25
// length statistics leave these bytes zero, even when compact flags are set.
inline constexpr size_t kBm25LengthStatsOffset = kInvertedIndexHeaderFlagsOffset + sizeof(uint32_t);
struct Bm25LengthStats {
    float segment_avgdl = 0;
    float bound_avgdl = 0;
};
static_assert(kBm25LengthStatsOffset + sizeof(Bm25LengthStats) == kInvertedIndexFileHeaderSize);

template <typename QType>
constexpr InvertedIndexQuantType
posting_quant_type() {
    if constexpr (std::is_same_v<QType, knowhere::fp16>) {
        return InvertedIndexQuantType::IP_FP16;
    } else if constexpr (std::is_same_v<QType, float>) {
        return InvertedIndexQuantType::IP_FP32;
    } else if constexpr (std::is_same_v<QType, uint8_t>) {
        return InvertedIndexQuantType::BM25_U8;
    } else if constexpr (std::is_same_v<QType, uint16_t>) {
        return InvertedIndexQuantType::BM25_U16;
    } else {
        static_assert(std::is_same_v<QType, uint32_t>);
        return InvertedIndexQuantType::BM25_U32;
    }
}

template <typename QType>
bool
validate_posting_quant_type(InvertedIndexQuantType quant_type) {
    return quant_type == InvertedIndexQuantType::UNSPECIFIED || quant_type == posting_quant_type<QType>();
}

inline std::optional<InvertedIndexQuantType>
peek_quant_type_from_index_data(const uint8_t* data, size_t size) {
    if (data == nullptr || size < kInvertedIndexFileHeaderSize) {
        return std::nullopt;
    }
    InvertedIndexQuantType quant_type{};
    std::memcpy(&quant_type, data + kInvertedIndexQuantTypeOffset, sizeof(quant_type));
    return quant_type;
}

enum class InvertedIndexSectionType : uint32_t {
    POSTING_LISTS = 0,
    METRIC_PARAMS = 1,
    DIM_MAP_REVERSE = 2,
    ROW_SUMS = 3,
    MAX_SCORES_PER_DIM = 4,
    BLOCK_MAX_SCORES = 5,
    PROMETHEUS_BUILD_STATS = 6,
    DIM_MAP_MPHF = 7,
    BM25_U8_OVERFLOWS = 8,
    SINDI_REFINEMENT = 9,
    SINDI_DOC_ORDER = 10,
    SINDI_H2 = 11,
    ROW_SUMS_COMPRESSED = 12,
    MAX_SCORES_PER_DIM_FP16 = 13,
};

struct InvertedIndexSectionHeader {
    InvertedIndexSectionType type;
    uint64_t offset;
    uint64_t size;
};

inline uint64_t
first_section_offset(uint32_t nr_sections) {
    return kInvertedIndexFileHeaderSize + kInvertedIndexSectionCountSize +
           sizeof(InvertedIndexSectionHeader) * nr_sections;
}

inline uint64_t
align_offset(uint64_t offset, size_t alignment) {
    if (alignment <= 1) {
        return offset;
    }
    const auto mask = static_cast<uint64_t>(alignment - 1);
    return (offset + mask) & ~mask;
}

inline uint64_t
align_section_offset(uint64_t offset, InvertedIndexSectionType type) {
    switch (type) {
        case InvertedIndexSectionType::POSTING_LISTS:
            return align_offset(offset + sizeof(uint32_t), alignof(size_t)) - sizeof(uint32_t);
        case InvertedIndexSectionType::DIM_MAP_REVERSE:
        case InvertedIndexSectionType::BM25_U8_OVERFLOWS:
        case InvertedIndexSectionType::SINDI_DOC_ORDER:
        case InvertedIndexSectionType::ROW_SUMS_COMPRESSED:
        case InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16:
            return align_offset(offset, alignof(uint32_t));
        case InvertedIndexSectionType::SINDI_H2:
            return align_offset(offset, alignof(uint64_t));
        case InvertedIndexSectionType::ROW_SUMS:
        case InvertedIndexSectionType::MAX_SCORES_PER_DIM:
            return align_offset(offset, alignof(float));
        case InvertedIndexSectionType::BLOCK_MAX_SCORES:
            return align_offset(offset + sizeof(size_t) + sizeof(uint32_t), alignof(size_t)) - sizeof(size_t) -
                   sizeof(uint32_t);
        default:
            return offset;
    }
}

inline void
assign_section_offset(InvertedIndexSectionHeader& section_header, uint64_t& used_offset) {
    used_offset = align_section_offset(used_offset, section_header.type);
    section_header.offset = used_offset;
    used_offset += section_header.size;
}

inline void
write_padding_until(MemoryIOWriter& writer, uint64_t target_offset) {
    auto current_offset = static_cast<uint64_t>(writer.tellg());
    assert(current_offset <= target_offset);
    if (current_offset >= target_offset) {
        return;
    }

    std::array<uint8_t, 64> padding{};
    while (current_offset < target_offset) {
        const auto bytes = static_cast<size_t>(std::min<uint64_t>(padding.size(), target_offset - current_offset));
        writer.write(padding.data(), bytes);
        current_offset += bytes;
    }
}

inline std::vector<InvertedIndexSectionHeader>
read_section_headers(MemoryIOReader& reader, uint32_t nr_sections) {
    std::vector<InvertedIndexSectionHeader> section_headers(nr_sections);
    for (auto& section_header : section_headers) {
        reader.read(&section_header, sizeof(InvertedIndexSectionHeader));
    }
    return section_headers;
}

[[nodiscard]] inline bool
validate_section_headers(const std::vector<InvertedIndexSectionHeader>& section_headers, size_t total_size) noexcept {
    for (const auto& header : section_headers) {
        if (header.offset > total_size || header.size > total_size - header.offset) {
            return false;
        }
    }
    return true;
}

inline const InvertedIndexSectionHeader*
find_section_header(const std::vector<InvertedIndexSectionHeader>& section_headers, InvertedIndexSectionType type) {
    auto it = std::find_if(section_headers.cbegin(), section_headers.cend(),
                           [type](const auto& section_header) { return section_header.type == type; });
    return it == section_headers.cend() ? nullptr : &*it;
}

inline void
log_uint32_stats(const char* index_name, const char* stat_name, const std::vector<uint32_t>& values) {
    if (values.empty()) {
        LOG_KNOWHERE_INFO_ << index_name << "::deserialize " << stat_name << " stats: count=0";
        return;
    }

    uint64_t sum = 0;
    uint32_t min_value = std::numeric_limits<uint32_t>::max();
    uint32_t max_value = 0;
    for (uint32_t value : values) {
        sum += value;
        min_value = std::min(min_value, value);
        max_value = std::max(max_value, value);
    }

    LOG_KNOWHERE_INFO_ << index_name << "::deserialize " << stat_name << " stats: count=" << values.size()
                       << " min=" << min_value << " max=" << max_value
                       << " avg=" << (static_cast<double>(sum) / static_cast<double>(values.size())) << " sum=" << sum;
}

/**
 * @brief Convert a value to its quantized representation
 *
 * @param val The value to quantize
 * @return QType The quantized value
 *
 * If QType and DType are different, performs quantization by clamping to QType range.
 * If QType and DType are the same, returns val unchanged.
 */
template <typename DType, typename QType>
QType
get_quant_val(DType val) {
    if constexpr (!std::is_same_v<QType, DType>) {
        if (std::is_same_v<QType, fp16> && std::is_same_v<DType, float>) {
            return static_cast<QType>(val);
        }
        const DType max_val = static_cast<DType>(std::numeric_limits<QType>::max());
        if (val >= max_val) {
            return std::numeric_limits<QType>::max();
        } else if (val <= std::numeric_limits<QType>::min()) {
            return std::numeric_limits<QType>::min();
        } else {
            return static_cast<QType>(val);
        }
    } else {
        return val;
    }
}

// Conservative rounded-up IEEE-754 fp16 upper bound encoding for block-max and per-dim max scores.
// Guarantees decode_upper_bound_fp16(encode_upper_bound_fp16(v)) >= v for every finite v >= 0.
inline constexpr float kMinSafeUpperBoundFp16 = 6.103515625e-5f;  // 2^-14 (smallest positive normal binary16)
inline constexpr float kMaxSafeUpperBoundFp16 = 65504.0f;         // largest finite binary16

[[nodiscard]] inline bool
is_safe_upper_bound_fp16(float v) noexcept {
    if (!std::isfinite(v)) {
        return false;
    }
    return v == 0.0f || (v >= kMinSafeUpperBoundFp16 && v <= kMaxSafeUpperBoundFp16);
}

[[nodiscard]] inline uint16_t
encode_upper_bound_fp16(float v) noexcept {
    if (!std::isfinite(v)) {
        return (std::isnan(v) || v < 0.0f) ? uint16_t{0} : uint16_t{0x7C00U};
    }
    if (v <= 0.0f) {
        return 0;
    }
    if (v > kMaxSafeUpperBoundFp16) {
        return 0x7C00U;  // +infinity: safe conservative upper bound.
    }
    const knowhere::fp16 h(v);
    uint16_t bits = std::bit_cast<uint16_t>(h);
    if ((bits & 0x8000U) != 0) {
        bits = 0;
    }
    if (static_cast<float>(std::bit_cast<knowhere::fp16>(bits)) < v) {
        ++bits;
    }
    return bits;
}

[[nodiscard]] inline float
decode_upper_bound_fp16(uint16_t bits) noexcept {
    return static_cast<float>(std::bit_cast<knowhere::fp16>(bits));
}

}  // namespace knowhere::sparse::inverted
