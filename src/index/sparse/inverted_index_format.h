#pragma once

#include <algorithm>
#include <array>
#include <cassert>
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
};

struct InvertedIndexSectionHeader {
    InvertedIndexSectionType type;
    uint64_t offset;
    uint64_t size;
};

enum class InvertedIndexEncoding : uint32_t {
    FLAT = 0,
    BLOCK_STREAMVBYTE = 1,
    BLOCK_MASKEDVBYTE = 2,
    FIXED_DOCID_WINDOWS = 3,
    BLOCK_ADAPTIVE = 4,
    FIXED_DOCID_WINDOWS_U12_E5M7 = 5,
    FIXED_DOCID_WINDOWS_U12_U4_LUT = 6,
    FIXED_DOCID_WINDOWS_U16_U4_LUT = 7,
};

// Reordered postings require a reader that maps storage IDs through SINDI_DOC_ORDER.
// Older readers check the whole posting encoding, so they reject either marked layout.
enum class SindiDocOrder : uint32_t { None = 0, CompactIds = 1u << 30, PublicIds = 1u << 31 };
inline constexpr uint32_t kSindiDocOrderMask =
    static_cast<uint32_t>(SindiDocOrder::CompactIds) | static_cast<uint32_t>(SindiDocOrder::PublicIds);

struct InvertedIndexPostingLayout {
    InvertedIndexEncoding encoding;
    SindiDocOrder doc_order;
};

inline std::optional<InvertedIndexPostingLayout>
peek_posting_layout(const uint8_t* data, size_t size) {
    constexpr size_t directory = kInvertedIndexFileHeaderSize + kInvertedIndexSectionCountSize;
    if (data == nullptr || size < directory) {
        return std::nullopt;
    }
    uint32_t version, count;
    std::memcpy(&version, data, sizeof(version));
    std::memcpy(&count, data + kInvertedIndexFileHeaderSize, sizeof(count));
    if (version != kInvertedIndexFileFormatVersion || count > (size - directory) / sizeof(InvertedIndexSectionHeader)) {
        return std::nullopt;
    }
    for (size_t i = 0; i < count; ++i) {
        InvertedIndexSectionHeader section;
        std::memcpy(&section, data + directory + i * sizeof(section), sizeof(section));
        if (section.type != InvertedIndexSectionType::POSTING_LISTS) {
            continue;
        }
        uint32_t word;
        if (section.offset < directory + count * sizeof(section) || section.offset > size ||
            section.size < sizeof(word) || section.size > size - section.offset) {
            return std::nullopt;
        }
        std::memcpy(&word, data + section.offset, sizeof(word));
        const auto flags = word & kSindiDocOrderMask;
        if (flags == kSindiDocOrderMask) {
            return std::nullopt;
        }
        const auto order = static_cast<SindiDocOrder>(flags);
        const auto encoding = static_cast<InvertedIndexEncoding>(word & ~kSindiDocOrderMask);
        if (order != SindiDocOrder::None && encoding != InvertedIndexEncoding::FIXED_DOCID_WINDOWS &&
            encoding != InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_E5M7 &&
            encoding != InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_U4_LUT &&
            encoding != InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U16_U4_LUT) {
            return std::nullopt;
        }
        return InvertedIndexPostingLayout{encoding, order};
    }
    return std::nullopt;
}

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

}  // namespace knowhere::sparse::inverted
