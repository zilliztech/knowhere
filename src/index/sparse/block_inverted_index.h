#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <span>
#include <unordered_set>

#include "index/sparse/codec/block_codec.h"
#include "index/sparse/compact_posting.h"
#include "index/sparse/inverted_index.h"
#include "index/sparse/inverted_index_build.h"
#include "index/sparse/inverted_index_format.h"
#include "index/sparse/parallel_build.h"
#include "index/sparse/scorer.h"
#include "knowhere/bitsetview.h"
#include "knowhere/log.h"
#include "knowhere/sparse_utils.h"
#include "knowhere/utils.h"

namespace knowhere::sparse::inverted {

// Empty posting lists are never materialized. Encoded count value 0 (wire byte 0x80) therefore marks the singleton
// short form whose logical count is one. Its sole document ID occupies the posting block max-ID slot. BM25 stores
// TF - 1 after that slot as an untagged internal varint, including an explicit zero for TF == 1; IP keeps its regular
// raw value payload.
inline constexpr uint32_t kSingletonShortFormSizeMarker = 0;

struct PostingListSizeInfo {
    uint32_t size;
    bool is_singleton_short_form;
};

[[nodiscard]] inline PostingListSizeInfo
posting_list_size_info(uint32_t encoded_size) noexcept {
    const bool is_singleton_short_form = encoded_size == kSingletonShortFormSizeMarker;
    return {is_singleton_short_form ? 1U : encoded_size, is_singleton_short_form};
}

struct PostingEncodeWorkspace {
    std::vector<uint8_t> encoded;
    std::vector<uint32_t> ids;
    std::vector<uint32_t> bm25_vals;
};

// Encode a posting list or self-contained fragment using reusable per-worker buffers.
// Inputs are sorted document IDs and already quantized values of equal, nonzero length.
template <IndexScorerType MetricType, typename QType>
void
EncodePostingList(const BlockCodecPtr& block_codec, std::span<const uint32_t> vec_ids, std::span<const QType> vals,
                  PostingEncodeWorkspace& workspace) {
    // Posting list layout:
    // +----------------+------------------------------------------+
    // | encoded_count | internal varint; 0 marks a singleton     |
    // +----------------+------------------------------------------+
    // | block_maxids  | uint32_t[nr_blocks]: max vector ID/block |
    // +----------------+------------------------------------------+
    // | block_ends    | uint32_t[nr_blocks-1]: block end offsets |
    // +----------------+------------------------------------------+
    // | blocks        | uint8_t[]: encoded posting data          |
    // +----------------+------------------------------------------+
    // block_ends[i] is the end of block i and therefore the start of block i + 1; block 0 starts implicitly at 0.
    // A codec with the singleton short form stores no doc-ID payload and reuses block_maxids[0] as the sole document
    // ID.
    // BM25 follows it with an untagged internal varint containing TF - 1, including zero for TF == 1. IP follows it
    // with its regular raw value payload.
    constexpr bool kIsIPMetric = MetricType == IndexScorerType::IP;
    const uint32_t block_sz = block_codec->block_size();
    auto& out_buf = workspace.encoded;
    out_buf.clear();

    const size_t list_sz = vec_ids.size();
    const bool use_singleton_short_form = list_sz == 1 && block_codec->supports_singleton_short_form();
    uint32_t singleton_stored_value = 0;
    uint32_t encoded_list_size = static_cast<uint32_t>(list_sz);
    if (use_singleton_short_form) {
        encoded_list_size = kSingletonShortFormSizeMarker;
        if constexpr (!kIsIPMetric) {
            singleton_stored_value =
                static_cast<uint32_t>(get_quant_val<decltype(vals.front() - 1), QType>(vals.front() - 1));
        }
    }

    size_t nr_blocks = (list_sz + block_sz - 1) / block_sz;
    out_buf.reserve(sizeof(size_t) + sizeof(int32_t) * nr_blocks + sizeof(uint32_t) * (nr_blocks - 1) + 64);

    varint_encode(encoded_list_size, out_buf);

    size_t begin_block_maxids = out_buf.size();
    size_t begin_block_endpoints = begin_block_maxids + sizeof(uint32_t) * nr_blocks;
    size_t begin_blocks = begin_block_endpoints + sizeof(uint32_t) * (nr_blocks - 1);
    out_buf.resize(begin_blocks);

    auto* ids_it = vec_ids.data();
    auto* vals_it = vals.data();

    workspace.ids.resize(block_sz);
    if constexpr (!kIsIPMetric) {
        workspace.bm25_vals.resize(block_sz);
    }
    uint32_t last_vecid = UINT32_MAX;

    for (size_t b = 0; b < nr_blocks; ++b) {
        uint32_t cur_block_size = ((b + 1) * block_sz <= list_sz) ? block_sz : (list_sz % block_sz);

        for (size_t i = 0; i < cur_block_size; ++i) {
            uint32_t vecid(*ids_it++);
            workspace.ids[i] = vecid - last_vecid - 1;
            last_vecid = vecid;
        }
        std::memcpy(out_buf.data() + begin_block_maxids + sizeof(uint32_t) * b, &last_vecid, sizeof(last_vecid));

        if (!use_singleton_short_form) {
            block_codec->encode_doc_ids(workspace.ids.data(), cur_block_size, out_buf);
        }

        if constexpr (kIsIPMetric) {
            const auto* values_begin = reinterpret_cast<const uint8_t*>(vals_it);
            out_buf.insert(out_buf.end(), values_begin, values_begin + cur_block_size * sizeof(QType));
            vals_it += cur_block_size;
        } else if (use_singleton_short_form) {
            assert(cur_block_size == 1 && b == 0);
            varint_encode(singleton_stored_value, out_buf);
            ++vals_it;
        } else {
            for (size_t i = 0; i < cur_block_size; ++i) {
                workspace.bm25_vals[i] = get_quant_val<decltype(*vals_it - 1), QType>(*vals_it++ - 1);
            }
            block_codec->encode(workspace.bm25_vals.data(), cur_block_size, out_buf);
        }

        if (b != nr_blocks - 1) {
            const uint32_t endpoint = static_cast<uint32_t>(out_buf.size() - begin_blocks);
            std::memcpy(out_buf.data() + begin_block_endpoints + sizeof(uint32_t) * b, &endpoint, sizeof(endpoint));
        }
    }
}

template <typename VType>
class BlockInvertedIndexCursor {
 public:
    enum class BlockFilterState : uint8_t { AllValid, AllFiltered, Mixed };

    BlockInvertedIndexCursor(const BlockCodecPtr& block_codec, std::uint8_t const* data, std::uint32_t universe,
                             BitsetView bitset, uint32_t initial_lower_bound = 0,
                             uint32_t valid_upper_bound = std::numeric_limits<uint32_t>::max())
        : universe_(universe),
          block_codec_(block_codec),
          block_size_(block_codec->block_size()),
          bitset_(bitset),
          valid_upper_bound_(std::min(universe, valid_upper_bound)) {
        uint32_t encoded_size = 0;
        base_ = varint_decode(data, &encoded_size, 1);
        const auto size_info = posting_list_size_info(encoded_size);
        n_ = size_info.size;
        is_singleton_short_form_ = size_info.is_singleton_short_form;
        assert(!is_singleton_short_form_ || block_codec_->supports_singleton_short_form());
        assert(n_ > 0 && n_ <= universe_);
        nr_blocks_ = (n_ + block_size_ - 1) / block_size_;

        const size_t block_maxids_size = sizeof(uint32_t) * nr_blocks_;
        const size_t block_offsets_size = sizeof(uint32_t) * (nr_blocks_ - 1);
        block_maxids_ = base_;
        block_offsets_ = block_maxids_ + block_maxids_size;
        blocks_data_ = block_offsets_ + block_offsets_size;

        ids_buf_.resize(block_size_);
        vals_buf_.resize(block_size_);
        reset(initial_lower_bound);
    }

    // Inline singleton cursor: zero posting-buffer access and zero heap allocations for ids/vals buffers.
    static BlockInvertedIndexCursor
    MakeInlineSingleton(uint32_t doc_id, VType value, uint32_t universe, BitsetView bitset,
                        uint32_t initial_lower_bound = 0,
                        uint32_t valid_upper_bound = std::numeric_limits<uint32_t>::max()) {
        BlockInvertedIndexCursor cursor(InlineSingletonTag{}, doc_id, value, universe, bitset, initial_lower_bound,
                                        valid_upper_bound);
        return cursor;
    }

    // Compact posting list cursor: unified flat skip + merged fp16 block-max + BM25 short-list tf==1 fusion.
    static BlockInvertedIndexCursor
    MakeCompact(const BlockCodecPtr& block_codec, const uint8_t* data, bool has_block_max, uint32_t universe,
                BitsetView bitset, uint32_t initial_lower_bound = 0,
                uint32_t valid_upper_bound = std::numeric_limits<uint32_t>::max()) {
        BlockInvertedIndexCursor cursor(CompactTag{}, block_codec, data, has_block_max, universe, bitset,
                                        initial_lower_bound, valid_upper_bound);
        return cursor;
    }

    void
    reset(uint32_t lower_bound = 0) {
        if (is_inline_singleton_) [[unlikely]] {
            if (inline_doc_id_ < lower_bound || inline_doc_id_ >= valid_upper_bound_ ||
                (!bitset_.empty() && bitset_.test(inline_doc_id_))) {
                set_invalid();
                return;
            }
            cur_block_ = 0;
            pos_in_block_ = 0;
            cur_block_maxid_ = inline_doc_id_;
            cur_block_size_ = 1;
            cur_vec_id_ = inline_doc_id_;
            vals_decoded_ = true;
            cur_block_filter_state_ = BlockFilterState::AllValid;
            return;
        }
        if (lower_bound >= valid_upper_bound_) {
            set_invalid();
            return;
        }
        if (block_maxids_ == nullptr) {
            decode_vecids_block(0);
            if (!valid() || lower_bound > cur_block_maxid_) {
                set_invalid();
                return;
            }
            advance_to(lower_bound);
            if (cur_vec_id_ >= valid_upper_bound_) {
                set_invalid();
                return;
            }
            skip_filtered_ids();
            return;
        }
        if (lower_bound > block_maxid(nr_blocks_ - 1)) {
            set_invalid();
            return;
        }
        decode_vecids_block(lower_bound_block(0, lower_bound));
        advance_to(lower_bound);
        if (cur_vec_id_ >= valid_upper_bound_) {
            set_invalid();
            return;
        }
        skip_filtered_ids();
    }

    inline void
    next_raw() {
        ++pos_in_block_;
        if (pos_in_block_ == cur_block_size_) [[unlikely]] {
            if (cur_block_ + 1 == nr_blocks_) {
                cur_vec_id_ = universe_;
                return;
            }
            decode_vecids_block(cur_block_ + 1);
        } else {
            cur_vec_id_ += ids_buf_[pos_in_block_] + 1;
        }
        if (cur_vec_id_ >= valid_upper_bound_) {
            set_invalid();
        }
    }

    void
    next() {
        next_raw();
        skip_filtered_ids();
    }

    // The shared filter enforces the upper bound within a block. Block decoding
    // still skips blocks that start beyond the last candidate.
    void
    next_unfiltered() {
        assert(bitset_.empty());
        ++pos_in_block_;
        if (pos_in_block_ == cur_block_size_) [[unlikely]] {
            if (cur_block_ + 1 == nr_blocks_) {
                cur_vec_id_ = universe_;
                return;
            }
            decode_vecids_block(cur_block_ + 1);
        } else {
            cur_vec_id_ += ids_buf_[pos_in_block_] + 1;
        }
    }

    // The searcher establishes supports_direct_test() once per query. Keep
    // the bitmap access inside BitsetView while bypassing its generic ID
    // mapping and bounds logic for each posting.
    inline void
    next_direct_filtered() {
        next_raw();
        skip_direct_filtered_ids();
    }

    /**
     * Moves to the next vector, counting from the current position,
     * with the ID equal to or greater than `lower_bound`.
     *
     * In particular, if called with a value that is less than or equal
     * to the current vector ID, the position will not change.
     */
    void
    next_geq(uint32_t lower_bound) {
        if (lower_bound <= cur_vec_id_) {
            return;
        }
        if (lower_bound >= valid_upper_bound_) {
            set_invalid();
            return;
        }
        if (lower_bound > cur_block_maxid_) [[unlikely]] {
            if (nr_blocks_ == 1 || lower_bound > block_maxid(nr_blocks_ - 1)) {
                set_invalid();
                return;
            }
            decode_vecids_block(lower_bound_block(cur_block_ + 1, lower_bound));
            if (!valid()) {
                return;
            }
        }

        advance_to(lower_bound);
        if (cur_vec_id_ >= valid_upper_bound_) {
            set_invalid();
            return;
        }

        skip_filtered_ids();
    }

    void
    next_geq_unfiltered(uint32_t lower_bound) {
        assert(bitset_.empty());
        if (lower_bound <= cur_vec_id_) {
            return;
        }
        if (lower_bound > cur_block_maxid_) [[unlikely]] {
            if (nr_blocks_ == 1 || lower_bound > block_maxid(nr_blocks_ - 1)) {
                cur_vec_id_ = universe_;
                return;
            }
            // Adjacent filter hits often only cross one block. Avoid a binary
            // search of the whole remaining posting list for these short seeks.
            const auto next = cur_block_ + 1;
            decode_vecids_block(block_maxid(next) >= lower_bound ? next : lower_bound_block(next + 1, lower_bound));
        }
        advance_to(lower_bound);
    }

    void
    next_geq_direct_filtered(uint32_t lower_bound) {
        if (lower_bound <= cur_vec_id_) {
            return;
        }
        if (lower_bound >= valid_upper_bound_) {
            set_invalid();
            return;
        }
        if (lower_bound > cur_block_maxid_) [[unlikely]] {
            if (nr_blocks_ == 1 || lower_bound > block_maxid(nr_blocks_ - 1)) {
                set_invalid();
                return;
            }
            decode_vecids_block(lower_bound_block(cur_block_ + 1, lower_bound));
            if (!valid()) {
                return;
            }
        }
        advance_to(lower_bound);
        if (cur_vec_id_ >= valid_upper_bound_) {
            set_invalid();
            return;
        }
        skip_direct_filtered_ids();
    }

    // Only for probing a candidate that already passed the query's filter.
    // A non-essential list need not seek past excluded IDs: only equality with
    // the accepted candidate matters. The resulting cursor may be filtered and
    // must not be used to generate candidates without restoring filtering.
    void
    seek_accepted_candidate(uint32_t lower_bound) {
        if (lower_bound <= cur_vec_id_) {
            return;
        }
        if (lower_bound >= valid_upper_bound_) {
            set_invalid();
            return;
        }
        if (lower_bound > cur_block_maxid_) [[unlikely]] {
            if (nr_blocks_ == 1 || lower_bound > block_maxid(nr_blocks_ - 1)) {
                set_invalid();
                return;
            }
            decode_vecids_block(lower_bound_block(cur_block_ + 1, lower_bound));
            if (!valid()) {
                return;
            }
        }
        advance_to(lower_bound);
    }

    [[nodiscard]] uint32_t
    vec_id() const {
        return cur_vec_id_;
    }

    VType
    val() {
        if (is_inline_singleton_) [[unlikely]] {
            return inline_val_;
        }
        if (!vals_decoded_) {
            decode_vals_block();
        }

        // Only the uint32_t/BM25 value path stores TF - 1 through the block codec; IP values remain verbatim.
        if constexpr (std::is_same_v<VType, uint32_t>) {
            return vals_buf_[pos_in_block_] + 1;
        } else {
            return vals_buf_[pos_in_block_];
        }
    }

    // Consume essential postings with local block state, decoding values once
    // per block. The visitor returns false to stop after the current posting.
    // A two-argument visitor receives accepted (id, value) pairs only. A
    // three-argument visitor receives (id, value, accepted) for every posting,
    // allowing branchless compaction before a separate batch-scoring stage.
    // On return the cursor points at the next unfiltered posting, as with next().
    template <PostingFilterMode FilterMode, typename Visitor>
    void
    for_each_bulk(uint32_t window_max, Visitor&& visit) {
        const uint32_t limit = std::min(window_max, valid_upper_bound_);
        if (is_inline_singleton_) [[unlikely]] {
            if (cur_vec_id_ < limit) {
                const float v = static_cast<float>(inline_val_);
                if constexpr (requires { visit(cur_vec_id_, float{}, true); }) {
                    visit(cur_vec_id_, v, true);
                } else {
                    visit(cur_vec_id_, v);
                }
                set_invalid();
            }
            return;
        }
        while (cur_vec_id_ < limit) {
            if (!vals_decoded_) {
                decode_vals_block();
            }
            uint32_t position = pos_in_block_;
            uint32_t id = cur_vec_id_;
            while (true) {
                bool filtered = false;
                if constexpr (FilterMode == PostingFilterMode::Direct) {
                    filtered = bitset_.test_direct(id);
                } else if constexpr (FilterMode == PostingFilterMode::Generic) {
                    filtered = bitset_.test(id);
                }
                bool keep_going = true;
                if constexpr (requires { visit(id, float{}, !filtered); }) {
                    // Batch collectors can compact accepted postings without
                    // an unpredictable branch for each random-filter bit.
                    float tf;
                    if constexpr (std::is_same_v<VType, uint32_t>) {
                        tf = static_cast<float>(vals_buf_[position] + 1);
                    } else {
                        tf = static_cast<float>(vals_buf_[position]);
                    }
                    keep_going = visit(id, tf, !filtered);
                } else if (!filtered) {
                    if constexpr (std::is_same_v<VType, uint32_t>) {
                        keep_going = visit(id, static_cast<float>(vals_buf_[position] + 1));
                    } else {
                        keep_going = visit(id, static_cast<float>(vals_buf_[position]));
                    }
                }
                if (++position == cur_block_size_) {
                    pos_in_block_ = position - 1;
                    cur_vec_id_ = id;
                    NextPosting<FilterMode>(*this);
                    if (!keep_going) {
                        return;
                    }
                    break;
                }
                id += ids_buf_[position] + 1;
                if (id >= limit || !keep_going) {
                    pos_in_block_ = position;
                    cur_vec_id_ = id;
                    if (id >= valid_upper_bound_) {
                        set_invalid();
                    } else if constexpr (FilterMode == PostingFilterMode::Direct) {
                        skip_direct_filtered_ids();
                    } else if constexpr (FilterMode == PostingFilterMode::Generic) {
                        skip_filtered_ids();
                    }
                    return;
                }
            }
        }
    }

    [[nodiscard]] uint32_t
    position() const {
        return cur_block_ * block_size_ + pos_in_block_;
    }

    [[nodiscard]] uint32_t
    posting_count() const {
        return n_;
    }

    [[nodiscard]] uint32_t
    block_maxid(uint32_t blk_idx) const {
        return load_u32(block_maxids_ + sizeof(uint32_t) * blk_idx);
    }

    void
    skip_filtered_ids() {
        while (cur_block_filter_state_ == BlockFilterState::Mixed && cur_vec_id_ < universe_ &&
               bitset_.test(cur_vec_id_)) {
            next_raw();
        }
    }

    void
    skip_direct_filtered_ids() {
        while (cur_block_filter_state_ == BlockFilterState::Mixed && cur_vec_id_ < valid_upper_bound_ &&
               bitset_.test_direct(cur_vec_id_)) {
            next_raw();
        }
    }

    [[nodiscard]] BlockFilterState
    classify_filter_range_bounds(size_t begin, uint32_t max_id) const {
        if (bitset_.empty()) {
            return BlockFilterState::AllValid;
        }

        const size_t end = std::min<size_t>(valid_upper_bound_, static_cast<size_t>(max_id) + 1);
        constexpr size_t kMaxRangeScanBits = 1U << 16;
        if (end <= begin || end > bitset_.size() || end - begin > kMaxRangeScanBits) {
            return BlockFilterState::Mixed;
        }

        return bitset_.range_all_filtered(begin, end) ? BlockFilterState::AllFiltered : BlockFilterState::Mixed;
    }

    [[nodiscard]] BlockFilterState
    classify_filter_range(uint32_t blkid) const {
        if (bitset_.empty()) {
            return BlockFilterState::AllValid;
        }

        const size_t begin = blkid == 0 ? 0 : static_cast<size_t>(block_maxid(blkid - 1)) + 1;
        return classify_filter_range_bounds(begin, block_maxid(blkid));
    }

    void
    set_invalid() {
        cur_block_ = nr_blocks_;
        pos_in_block_ = 0;
        cur_block_maxid_ = universe_;
        cur_block_size_ = 0;
        cur_vec_id_ = universe_;
        vals_block_data_ = nullptr;
        vals_decoded_ = false;
    }

    [[nodiscard]] static uint32_t
    load_u32(const uint8_t* data) {
        uint32_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return value;
    }

    [[nodiscard]] uint32_t
    block_offset(uint32_t blk_idx) const {
        return load_u32(block_offsets_ + sizeof(uint32_t) * blk_idx);
    }

    [[nodiscard]] uint32_t
    lower_bound_block(uint32_t first, uint32_t lower_bound) const {
        uint32_t last = nr_blocks_;
        while (first < last) {
            const uint32_t middle = first + (last - first) / 2;
            if (block_maxid(middle) < lower_bound) {
                first = middle + 1;
            } else {
                last = middle;
            }
        }
        return first;
    }

    void
    advance_to(uint32_t lower_bound) {
        while (cur_vec_id_ < lower_bound) {
            cur_vec_id_ += ids_buf_[++pos_in_block_] + 1;
        }
    }

    void
    decode_vecids_block(uint32_t blkid) {
        if (block_maxids_ == nullptr) {
            assert(blkid == 0 && nr_blocks_ == 1);
            if (valid_upper_bound_ == 0) {
                set_invalid();
                return;
            }
            cur_block_size_ = n_;
            if constexpr (std::is_same_v<VType, uint32_t>) {
                if (tail_interleaved_) {
                    decode_interleaved_bm25(blocks_data_, ids_buf_.data(), vals_buf_.data(), cur_block_size_);
                    vals_block_data_ = nullptr;
                    vals_decoded_ = true;
                } else {
                    vals_block_data_ = block_codec_->decode(blocks_data_, ids_buf_.data(), cur_block_size_);
                    vals_decoded_ = false;
                }
            } else {
                vals_block_data_ = block_codec_->decode(blocks_data_, ids_buf_.data(), cur_block_size_);
                vals_decoded_ = false;
            }

            uint32_t max_id = ids_buf_[0];
            for (uint32_t i = 1; i < cur_block_size_; ++i) {
                max_id += ids_buf_[i] + 1;
            }
            cur_block_maxid_ = max_id;
            if (ids_buf_[0] >= valid_upper_bound_) {
                set_invalid();
                return;
            }
            cur_block_filter_state_ = classify_filter_range_bounds(ids_buf_[0], cur_block_maxid_);
            if (cur_block_filter_state_ == BlockFilterState::AllFiltered) {
                set_invalid();
                return;
            }
            if (!vals_decoded_) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(vals_block_data_, 0, 3);
#endif
            }
            cur_block_ = 0;
            pos_in_block_ = 0;
            cur_vec_id_ = ids_buf_[0];
            return;
        }
        while (blkid < nr_blocks_) {
            const size_t block_begin = blkid == 0 ? 0 : static_cast<size_t>(block_maxid(blkid - 1)) + 1;
            if (block_begin >= valid_upper_bound_) {
                set_invalid();
                return;
            }
            cur_block_filter_state_ = classify_filter_range(blkid);
            if (cur_block_filter_state_ != BlockFilterState::AllFiltered) {
                break;
            }
            ++blkid;
        }
        if (blkid == nr_blocks_) {
            set_invalid();
            return;
        }

        const uint32_t endpoint = blkid != 0U ? block_offset(blkid - 1) : 0;
        uint8_t const* block_data = blocks_data_ + endpoint;
        cur_block_size_ = ((blkid + 1) * block_size_ <= n_) ? block_size_ : (n_ % block_size_);
        cur_block_maxid_ = block_maxid(blkid);

        if constexpr (std::is_same_v<VType, uint32_t>) {
            if (tail_interleaved_ && blkid + 1 == nr_blocks_) [[unlikely]] {
                decode_interleaved_bm25(block_data, ids_buf_.data(), vals_buf_.data(), cur_block_size_);
                const uint32_t block_base = blkid == 0 ? 0 : block_maxid(blkid - 1) + 1;
                ids_buf_[0] += block_base;
                cur_block_ = blkid;
                pos_in_block_ = 0;
                cur_vec_id_ = ids_buf_[0];
                vals_block_data_ = nullptr;
                vals_decoded_ = true;
                return;
            }
        }

        if (is_singleton_short_form_) [[unlikely]] {
            assert(n_ == 1 && nr_blocks_ == 1 && blkid == 0 && cur_block_size_ == 1);
            assert(cur_block_maxid_ < universe_);
            ids_buf_[0] = cur_block_maxid_;
            vals_block_data_ = block_data;
        } else {
            vals_block_data_ = block_codec_->decode(block_data, ids_buf_.data(), cur_block_size_);

            // Materialize only the first document ID. The remaining decoded values stay as gaps and are integrated
            // lazily as the cursor advances, avoiding a full-block prefix sum.
            const uint32_t block_base = blkid == 0 ? 0 : block_maxid(blkid - 1) + 1;
            ids_buf_[0] += block_base;
        }
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(vals_block_data_, 0, 3);
#endif

        cur_block_ = blkid;
        pos_in_block_ = 0;
        cur_vec_id_ = ids_buf_[0];
        vals_decoded_ = false;
    }

    void
    decode_vals_block() {
        if constexpr (std::is_same_v<VType, uint32_t>) {
            uint8_t const* next_block = vals_block_data_;
            if (is_singleton_short_form_) [[unlikely]] {
                next_block = varint_decode(vals_block_data_, vals_buf_.data(), 1);
            } else {
                next_block = block_codec_->decode(vals_block_data_, vals_buf_.data(), cur_block_size_);
            }
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(next_block, 0, 3);
#endif
        } else {
            std::memcpy(vals_buf_.data(), vals_block_data_, cur_block_size_ * sizeof(VType));
        }
        vals_decoded_ = true;
    }

    [[nodiscard]] bool
    valid() const {
        return cur_vec_id_ != universe_;
    }

 private:
    struct InlineSingletonTag {};
    struct CompactTag {};

    BlockInvertedIndexCursor(InlineSingletonTag, uint32_t doc_id, VType value, uint32_t universe, BitsetView bitset,
                             uint32_t initial_lower_bound, uint32_t valid_upper_bound)
        : n_(1),
          nr_blocks_(1),
          universe_(universe),
          block_size_(1),
          is_inline_singleton_(true),
          inline_doc_id_(doc_id),
          inline_val_(value),
          bitset_(bitset),
          valid_upper_bound_(std::min(universe, valid_upper_bound)) {
        reset(initial_lower_bound);
    }

    BlockInvertedIndexCursor(CompactTag, const BlockCodecPtr& block_codec, const uint8_t* data, bool has_block_max,
                             uint32_t universe, BitsetView bitset, uint32_t initial_lower_bound,
                             uint32_t valid_upper_bound)
        : universe_(universe),
          block_codec_(block_codec),
          block_size_(block_codec->block_size()),
          bitset_(bitset),
          valid_upper_bound_(std::min(universe, valid_upper_bound)) {
        const auto h = parse_compact_posting_header(data, block_size_, has_block_max);
        n_ = h.count;
        nr_blocks_ = h.nr_blocks;
        tail_interleaved_ = h.tail_interleaved;
        block_maxids_ = h.block_max_ids;
        block_offsets_ = h.block_offsets;
        blocks_data_ = h.blocks_data;
        assert(n_ > 0 && n_ <= universe_);

        const size_t buf_size = (nr_blocks_ == 1) ? static_cast<size_t>(n_) : block_size_;
        ids_buf_.resize(buf_size);
        vals_buf_.resize(buf_size);
        reset(initial_lower_bound);
    }

 public:
    uint32_t n_{0};
    uint8_t const* base_{nullptr};
    uint32_t nr_blocks_{0};
    uint8_t const* block_maxids_{nullptr};
    uint8_t const* block_offsets_{nullptr};
    uint8_t const* blocks_data_{nullptr};
    uint32_t universe_{0};

    uint32_t cur_block_{0};
    uint32_t pos_in_block_{0};
    uint32_t cur_block_maxid_{0};
    uint32_t cur_block_size_{0};
    uint32_t cur_vec_id_{0};

    uint8_t const* vals_block_data_{nullptr};
    bool vals_decoded_{false};

    std::vector<uint32_t> ids_buf_;
    std::vector<VType> vals_buf_;
    BlockCodecPtr block_codec_;
    std::size_t block_size_{0};
    bool is_singleton_short_form_{false};
    bool is_inline_singleton_{false};
    bool tail_interleaved_{false};
    uint32_t inline_doc_id_{0};
    VType inline_val_{};

    BitsetView bitset_;
    uint32_t valid_upper_bound_{0};
    BlockFilterState cur_block_filter_state_{BlockFilterState::AllValid};
};

template <typename DType, typename QType, IndexScorerType MetricType>
class BlockInvertedIndex : public CRTPInvertedIndex<BlockInvertedIndex<DType, QType, MetricType>, DType> {
 public:
    // IP metric: values stored as raw bytes in blocks.
    // BM25 metric: values stored with block codec compression as uint32_t.
    static constexpr bool kIsIPMetric = MetricType == IndexScorerType::IP;
    using posting_list_iterator = BlockInvertedIndexCursor<std::conditional_t<kIsIPMetric, QType, uint32_t>>;

    explicit BlockInvertedIndex(BlockCodecPtr block_codec)
        : CRTPInvertedIndex<BlockInvertedIndex<DType, QType, MetricType>, DType>("blockinverted"),
          block_codec_(block_codec) {
    }

    BlockInvertedIndex(const BlockInvertedIndex& rhs) = delete;
    BlockInvertedIndex(BlockInvertedIndex&& rhs) noexcept = default;
    BlockInvertedIndex&
    operator=(const BlockInvertedIndex& rhs) = delete;
    BlockInvertedIndex&
    operator=(BlockInvertedIndex&& rhs) noexcept = default;

    [[nodiscard]] size_t
    size() const override {
        size_t res = sizeof(*this);

        res += this->dim_map_.byte_size();

        if (use_compact_posting_format_) {
            res += split_ef_dim_offsets_.byte_size();
        } else {
            res += posting_blocks_dim_offsets_.size() * sizeof(size_t);
        }
        res += posting_blocks_data_.size();

        const auto& flags = this->meta_data_.flags_;

        if (flags & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) {
            res += this->meta_data_.row_sums_.byte_size();
        }

        if (flags & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) {
            res += this->meta_data_.max_score_per_dim_byte_size();
        }

        if ((flags & InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES) && !has_merged_block_max_) {
            res += this->meta_data_.block_max_data_.block_max_ids_.size() * sizeof(uint32_t);
            res += this->meta_data_.block_max_data_.block_max_scores_.size() * sizeof(float);
            res += this->meta_data_.block_max_data_.block_offsets_.size() * sizeof(size_t);
        }

        return res;
    }

    Status
    add(const SparseRow<DType>* data, size_t rows, int64_t dim) override;

    Status
    build_from_raw_data(MemoryIOReader& reader, bool enable_mmap, const std::string& backed_filename) override;

    Status
    serialize(MemoryIOWriter& writer) const override;

    Status
    deserialize(MemoryIOReader& reader) override;

    [[nodiscard]] posting_list_iterator
    get_dim_plist_cursor(uint32_t dim_id, const BitsetView& bitset) const {
        if (use_compact_posting_format_) {
            const auto looked = lookup_compact_dim_entry(dim_id);
            if (looked.is_singleton) {
                return posting_list_iterator::MakeInlineSingleton(looked.doc_id, looked.val, this->nr_rows_, bitset);
            }
            const auto* data = this->posting_blocks_data_.data() + looked.byte_offset;
            return posting_list_iterator::MakeCompact(this->block_codec_, data, has_merged_block_max_, this->nr_rows_,
                                                      bitset);
        }
        const auto begin = this->posting_blocks_dim_offsets_[dim_id];
        auto* data = this->posting_blocks_data_.data() + begin;
        return posting_list_iterator(this->block_codec_, data, this->nr_rows_, bitset);
    }

    [[nodiscard]] posting_list_iterator
    get_dim_plist_cursor(uint32_t dim_id, const BitsetView& bitset, uint32_t initial_lower_bound,
                         uint32_t valid_upper_bound) const {
        if (use_compact_posting_format_) {
            const auto looked = lookup_compact_dim_entry(dim_id);
            if (looked.is_singleton) {
                return posting_list_iterator::MakeInlineSingleton(looked.doc_id, looked.val, this->nr_rows_, bitset,
                                                                  initial_lower_bound, valid_upper_bound);
            }
            const auto* data = this->posting_blocks_data_.data() + looked.byte_offset;
            return posting_list_iterator::MakeCompact(this->block_codec_, data, has_merged_block_max_, this->nr_rows_,
                                                      bitset, initial_lower_bound, valid_upper_bound);
        }
        const auto begin = this->posting_blocks_dim_offsets_[dim_id];
        auto* data = this->posting_blocks_data_.data() + begin;
        return posting_list_iterator(this->block_codec_, data, this->nr_rows_, bitset, initial_lower_bound,
                                     valid_upper_bound);
    }

    [[nodiscard]] BlockMaxDataCursor
    get_block_max_data_cursor(uint32_t dim_id) const {
        if (has_merged_block_max_) {
            const auto looked = lookup_compact_dim_entry(dim_id);
            if (looked.is_singleton) {
                return BlockMaxDataCursor(looked.doc_id, this->meta_data_.get_max_score_per_dim(dim_id));
            }
            const auto* data = this->posting_blocks_data_.data() + looked.byte_offset;
            const auto header = parse_compact_posting_header(data, this->block_codec_->block_size(), true);
            if (header.nr_blocks == 1) {
                const uint32_t max_id = this->nr_rows_ > 0 ? static_cast<uint32_t>(this->nr_rows_ - 1) : 0U;
                return BlockMaxDataCursor(max_id, this->meta_data_.get_max_score_per_dim(dim_id));
            }
            return BlockMaxDataCursor(header);
        }
        return InvertedIndex<DType>::get_block_max_data_cursor(dim_id);
    }

 private:
    struct CompactDimEntryLookup {
        using VType = std::conditional_t<kIsIPMetric, QType, uint32_t>;
        bool is_singleton{false};
        uint32_t doc_id{0};
        VType val{};
        uint64_t byte_offset{0};
    };

    [[nodiscard]] inline CompactDimEntryLookup
    lookup_compact_dim_entry(uint32_t dim_id) const noexcept {
        using VType = typename CompactDimEntryLookup::VType;
        const auto res = split_ef_dim_offsets_.lookup(dim_id);
        if (res.is_singleton) {
            return {true, res.doc_id, unpack_singleton_payload<VType>(res.val_payload), 0};
        }
        return {false, 0, VType{}, res.byte_offset};
    }
    /**
     * @brief Add a single sparse vector to the index
     *
     * @param raw_row The sparse vector to add
     * @param vec_id ID to assign to this vector
     * @param raw_index_ids Inverted lists storing vector IDs
     * @param raw_index_vals Inverted lists storing quantized values
     * @param curr_offsets Current offsets into each dimension's inverted list,
     *                     used to track where to insert the next value for each dimension.
     *                     The offsets are updated as values are added.
     *
     * This function takes a sparse vector and adds its non-zero elements to the inverted index.
     * For each non-zero element:
     * 1. Looks up the dimension mapping
     * 2. Adds the row_id to the inverted list for that dimension
     * 3. Adds the quantized value to the corresponding values list
     *
     * Zero values are skipped since they don't contribute to similarity scores.
     * Throws if a dimension is encountered that wasn't seen during index construction.
     */
    void
    add_row_to_index(const SparseRow<DType>& raw_row, uint32_t vec_id, std::span<uint32_t>& raw_index_ids,
                     std::span<QType>& raw_index_vals, std::vector<size_t>& curr_offsets) {
        float row_sum = 0.0f;

        for (size_t j = 0; j < raw_row.size(); ++j) {
            auto [dim, val] = raw_row[j];
            // Skip values equals to or close enough to zero (which is little to the total IP score).
            if (std::abs(val) < std::numeric_limits<DType>::epsilon()) {
                continue;
            }

            row_sum += val;

            auto inner_dim = this->dim_map_.lookup(dim);
            if (!inner_dim.has_value()) {
                throw std::runtime_error("unexpected vector dimension in BlockInvertedIndex");
            }

            auto offset = curr_offsets[inner_dim.value()]++;
            raw_index_ids[offset] = vec_id;
            raw_index_vals[offset] = get_quant_val<DType, QType>(val);
        }

        if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) {
            this->meta_data_.row_sums_.push_back_raw(row_sum);
        }
    }

    /**
     * @brief Build the raw index from the serialized data
     *
     * @param reader Reader containing serialized index data to analyze
     * @param raw_index_container Container to store the raw index
     * @param raw_index_ids Inverted lists storing vector IDs
     * @param raw_index_vals Inverted lists storing quantized values
     * @param raw_index_offsets Inverted lists storing offsets into each dimension's inverted list
     * @param enable_mmap Whether to use file backed memory mapping
     * @param backed_filename File to use for memory mapping if enabled
     *
     * This function starts at the serialized row payload after the caller has read the row and dimension headers. It
     * first scans the rows to count postings per external dimension, then allocates and fills the flattened raw
     * arrays.
     * If memory mapping is enabled, it creates a memory mapped file to store the data.
     * Otherwise, it uses heap memory.
     *
     * The memory is allocated for the flattened raw_index_ids/raw_index_vals arrays and raw_index_offsets table.
     */
    void
    build_raw_index(MemoryIOReader& reader, std::unique_ptr<BinaryContainer>& raw_index_container,
                    std::span<uint32_t>& raw_index_ids, std::span<QType>& raw_index_vals,
                    std::span<size_t>& raw_index_offsets, bool enable_mmap, const std::string& backed_filename);

    /**
     * @brief Build the block max data from the raw index
     *
     * @param raw_index_ids Inverted lists storing vector IDs
     * @param raw_index_vals Inverted lists storing quantized values
     * @param raw_index_offsets Inverted lists storing offsets into each dimension's inverted list
     * @param enable_mmap Whether to use file backed memory mapping
     * @param backed_filename File to use for memory mapping if enabled
     */
    void
    build_block_max_data(std::span<uint32_t> raw_index_ids, std::span<QType> raw_index_vals,
                         std::span<size_t> raw_index_offsets, bool enable_mmap, const std::string& backed_filename);

    /**
     * @brief Build the block compressed index from the raw index
     *
     * @param raw_index_ids Inverted lists storing vector IDs
     * @param raw_index_vals Inverted lists storing quantized values
     * @param raw_index_offsets Inverted lists storing offsets into each dimension's inverted list
     * @param enable_mmap Whether to use file backed memory mapping
     * @param backed_filename File to use for memory mapping if enabled
     *
     * This function builds the block compressed index from the raw index.
     * It first creates a postings container to store the block compressed index.
     * Then it writes the endpoints of each dimension's inverted list to the postings container.
     * Finally, it writes the block compressed index to the postings container.
     *
     * The postings container is a memory mapped file if memory mapping is enabled,
     * otherwise it is a heap allocated container.
     */
    [[nodiscard]] bool
    should_use_compact_format() const noexcept {
        return this->compact_format_enabled_ && this->nr_rows_ <= (UINT32_MAX >> 1);
    }

    // Merge rounded-up fp16 block-max into multi-block postings only when compact format is enabled,
    // requested block_max_block_size matches the codec block size, and all upper bounds fit in finite fp16.
    [[nodiscard]] bool
    can_merge_block_max() const noexcept {
        return should_use_compact_format() &&
               (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) != 0 &&
               this->meta_data_.block_max_data_.block_size_ == this->block_codec_->block_size() &&
               this->meta_data_.can_encode_finite_fp16_upper_bounds();
    }

    void
    build_block_index(std::span<uint32_t>& raw_index_ids, std::span<QType>& raw_index_vals,
                      std::span<size_t>& raw_index_offsets, bool enable_mmap, const std::string& backed_filename,
                      bool merge_block_max);

    void
    build_legacy_block_index(std::span<uint32_t>& raw_index_ids, std::span<QType>& raw_index_vals,
                             std::span<size_t>& raw_index_offsets);

    void
    build_compact_block_index(std::span<uint32_t>& raw_index_ids, std::span<QType>& raw_index_vals,
                              std::span<size_t>& raw_index_offsets, bool merge_block_max);

    std::unique_ptr<BinaryContainer> index_container_;

    // Inverted lists start offsets
    // Each dimension's inverted list is stored contiguously in a flattened array.
    // Either stored as two-stream split + Elias-Fano entries (split_ef_dim_offsets_) or legacy 64-bit size_t[].
    std::span<size_t> posting_blocks_dim_offsets_;
    SplitEfDimOffsetsView split_ef_dim_offsets_;

    // Posting headers and encoded document-ID/value blocks for all dimensions, followed by a decoder guard.
    std::span<uint8_t> posting_blocks_data_;

    // Block codec
    BlockCodecPtr block_codec_;

    // Compact posting list format (two-stream split + Elias-Fano dim_offsets with inline singletons, single-block
    // no-maxid short lists, BM25 short-list/tail-block tf==1 fusion, and optional merged fp16 block-max).
    bool use_compact_posting_format_{false};
    bool has_merged_block_max_{false};
};

template <typename DType, typename QType, IndexScorerType MetricType>
void
BlockInvertedIndex<DType, QType, MetricType>::build_raw_index(MemoryIOReader& reader,
                                                              std::unique_ptr<BinaryContainer>& raw_index_container,
                                                              std::span<uint32_t>& raw_index_ids,
                                                              std::span<QType>& raw_index_vals,
                                                              std::span<size_t>& raw_index_offsets, bool enable_mmap,
                                                              const std::string& backed_filename) {
    const auto saved_reader_loc = reader.tellg();
    const auto nnz = (reader.remaining() - (this->nr_rows_ * sizeof(size_t))) / SparseRow<DType>::element_size();

    std::unordered_set<uint32_t> external_dims;
    for (uint32_t i = 0; i < this->nr_rows_; ++i) {
        size_t count = 0;
        readBinaryPOD(reader, count);
        if (count == 0) {
            continue;
        }
        for (size_t j = 0; j < count; ++j) {
            uint32_t dim = 0;
            readBinaryPOD(reader, dim);
            external_dims.insert(dim);
            reader.advance(sizeof(DType));
        }
    }

    this->dim_map_.build_from_external_dims(external_dims);
    this->nr_inner_dims_ = this->dim_map_.size();

    // reset reader to the saved beginning
    reader.seekg(saved_reader_loc);

    std::vector<size_t> plist_cnts(this->nr_inner_dims_, 0);
    for (uint32_t i = 0; i < this->nr_rows_; ++i) {
        size_t count = 0;
        readBinaryPOD(reader, count);
        if (count == 0) {
            continue;
        }
        for (size_t j = 0; j < count; ++j) {
            uint32_t dim = 0;
            readBinaryPOD(reader, dim);
            auto inner_dim = this->dim_map_.lookup(dim);
            if (!inner_dim.has_value()) {
                throw std::runtime_error("unexpected vector dimension in BlockInvertedIndex raw data");
            }
            plist_cnts[inner_dim.value()]++;
            reader.advance(sizeof(DType));
        }
    }

    // reset reader to the saved beginning
    reader.seekg(saved_reader_loc);

    // calculate raw index byte size
    auto raw_index_ids_byte_sz = nnz * sizeof(uint32_t);
    auto raw_index_vals_byte_sz = nnz * sizeof(QType);
    auto raw_index_offsets_byte_sz = (this->nr_inner_dims_ + 1) * sizeof(size_t);
    auto raw_index_byte_sz = raw_index_ids_byte_sz + raw_index_vals_byte_sz + raw_index_offsets_byte_sz;

    if (enable_mmap) {
        raw_index_container = std::make_unique<FileBinaryContainer>(backed_filename + ".raw_index");
    } else {
        raw_index_container = std::make_unique<MemBinaryContainer>();
    }

    raw_index_container->resize(raw_index_byte_sz);
    raw_index_container->seal();

    auto* data = raw_index_container->data();
    raw_index_ids = std::span<uint32_t>(reinterpret_cast<uint32_t*>(data), nnz);
    raw_index_vals = std::span<QType>(reinterpret_cast<QType*>(data + raw_index_ids_byte_sz), nnz);
    raw_index_offsets = std::span<size_t>(
        reinterpret_cast<size_t*>(data + raw_index_ids_byte_sz + raw_index_vals_byte_sz), this->nr_inner_dims_ + 1);

    std::size_t offset = 0;
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        raw_index_offsets[i] = offset;
        offset += plist_cnts[i];
    }
    raw_index_offsets[this->nr_inner_dims_] = offset;

    std::vector<size_t> curr_offsets(this->nr_inner_dims_);
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        curr_offsets[i] = raw_index_offsets[i];
    }

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) {
        this->meta_data_.row_sums_.reserve_raw(this->nr_rows_);
    }

    for (size_t i = 0; i < this->nr_rows_; ++i) {
        size_t count = 0;
        readBinaryPOD(reader, count);
        SparseRow<DType> raw_row = SparseRow<DType>(count);
        if (count > 0) {
            reader.read(raw_row.data(), count * SparseRow<DType>::element_size());
        }
        add_row_to_index(raw_row, i, raw_index_ids, raw_index_vals, curr_offsets);
    }

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) {
        this->meta_data_.resize_max_score_per_dim(this->nr_inner_dims_, 0.0f);

        for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
            auto offset = raw_index_offsets[i];
            size_t count = raw_index_offsets[i + 1] - offset;
            auto ids = raw_index_ids.subspan(offset, count);
            auto vals = raw_index_vals.subspan(offset, count);
            for (size_t j = 0; j < count; ++j) {
                auto score = this->build_scorer_->vec_score(ids[j], vals[j]);
                this->meta_data_.max_score_per_dim_[i] = std::max(this->meta_data_.max_score_per_dim_[i], score);
            }
        }
        if (should_use_compact_format()) {
            this->meta_data_.compress_max_score_per_dim_fp16_if_safe();
        }
    }
}

template <typename DType, typename QType, IndexScorerType MetricType>
void
BlockInvertedIndex<DType, QType, MetricType>::build_block_max_data(std::span<uint32_t> raw_index_ids,
                                                                   std::span<QType> raw_index_vals,
                                                                   std::span<size_t> raw_index_offsets,
                                                                   bool enable_mmap,
                                                                   const std::string& backed_filename) {
    if (enable_mmap) {
        this->meta_data_.block_max_data_.container_ =
            std::make_unique<FileBinaryContainer>(backed_filename + ".block_max_data");
    } else {
        this->meta_data_.block_max_data_.container_ = std::make_unique<MemBinaryContainer>();
    }

    const auto block_size = this->meta_data_.block_max_data_.block_size_;
    size_t total_blocks = 0;
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        const auto posting_count = raw_index_offsets[i + 1] - raw_index_offsets[i];
        total_blocks += (posting_count + block_size - 1) / block_size;
    }

    this->meta_data_.block_max_data_.container_->resize(this->nr_inner_dims_ * sizeof(size_t) +
                                                        total_blocks * (sizeof(uint32_t) + sizeof(float)));
    this->meta_data_.block_max_data_.container_->seal();

    uint8_t* data = this->meta_data_.block_max_data_.container_->data();

    size_t container_offset = 0;
    this->meta_data_.block_max_data_.block_offsets_ =
        std::span<size_t>(reinterpret_cast<size_t*>(data + container_offset), this->nr_inner_dims_);
    container_offset += this->nr_inner_dims_ * sizeof(size_t);
    this->meta_data_.block_max_data_.block_max_ids_ =
        std::span<uint32_t>(reinterpret_cast<uint32_t*>(data + container_offset), total_blocks);
    container_offset += total_blocks * sizeof(uint32_t);
    this->meta_data_.block_max_data_.block_max_scores_ =
        std::span<float>(reinterpret_cast<float*>(data + container_offset), total_blocks);
    container_offset += total_blocks * sizeof(float);
    assert(container_offset == this->meta_data_.block_max_data_.container_->size());

    size_t next_block_offset = 0;
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        const auto posting_count = raw_index_offsets[i + 1] - raw_index_offsets[i];
        next_block_offset += (posting_count + block_size - 1) / block_size;
        this->meta_data_.block_max_data_.block_offsets_[i] = next_block_offset;
    }
    assert(next_block_offset == total_blocks);

    parallel_for(this->nr_inner_dims_, [&](size_t i) {
        const auto posting_offset = raw_index_offsets[i];
        const auto posting_count = raw_index_offsets[i + 1] - posting_offset;
        const auto ids = raw_index_ids.subspan(posting_offset, posting_count);
        const auto vals = raw_index_vals.subspan(posting_offset, posting_count);

        size_t block_index = i == 0 ? 0 : this->meta_data_.block_max_data_.block_offsets_[i - 1];
        float block_max_score = 0.0f;
        for (size_t j = 0; j < posting_count; ++j) {
            if (j != 0 && (j % block_size) == 0) {
                this->meta_data_.block_max_data_.block_max_ids_[block_index] = ids[j] - 1;
                this->meta_data_.block_max_data_.block_max_scores_[block_index] = block_max_score;
                ++block_index;
                block_max_score = 0.0f;
            }
            block_max_score = std::max(block_max_score, this->build_scorer_->vec_score(ids[j], vals[j]));
        }
        this->meta_data_.block_max_data_.block_max_ids_[block_index] = ids.back();
        this->meta_data_.block_max_data_.block_max_scores_[block_index] = block_max_score;
        assert(block_index + 1 == this->meta_data_.block_max_data_.block_offsets_[i]);
    });
}

template <typename DType, typename QType, IndexScorerType MetricType>
void
BlockInvertedIndex<DType, QType, MetricType>::build_block_index(std::span<uint32_t>& raw_index_ids,
                                                                std::span<QType>& raw_index_vals,
                                                                std::span<size_t>& raw_index_offsets, bool enable_mmap,
                                                                const std::string& backed_filename,
                                                                bool merge_block_max) {
    // fill the postings container
    if (enable_mmap) {
        index_container_ = std::make_unique<FileBinaryContainer>(backed_filename + ".block_index");
    } else {
        index_container_ = std::make_unique<MemBinaryContainer>();
    }

    if (!should_use_compact_format()) {
        build_legacy_block_index(raw_index_ids, raw_index_vals, raw_index_offsets);
        return;
    }

    build_compact_block_index(raw_index_ids, raw_index_vals, raw_index_offsets, merge_block_max);
}

template <typename DType, typename QType, IndexScorerType MetricType>
void
BlockInvertedIndex<DType, QType, MetricType>::build_legacy_block_index(std::span<uint32_t>& raw_index_ids,
                                                                       std::span<QType>& raw_index_vals,
                                                                       std::span<size_t>& raw_index_offsets) {
    use_compact_posting_format_ = false;
    has_merged_block_max_ = false;
    split_ef_dim_offsets_ = {};

    const size_t concurrency = GetParallelBuildConcurrency(this->nr_inner_dims_);
    std::vector<PostingEncodeWorkspace> workspaces(concurrency);
    std::vector<size_t> posting_offsets(this->nr_inner_dims_ + 1, 0);

    constexpr size_t posting_encode_batch_size = 8192;
    auto encode_all_posting_lists = [&](auto&& consume_encoded) {
        std::atomic<size_t> next_dim{0};
        parallel_for_workers(concurrency, [&](size_t worker_id) {
            auto& workspace = workspaces[worker_id];
            for (;;) {
                const size_t begin = next_dim.fetch_add(posting_encode_batch_size, std::memory_order_relaxed);
                if (begin >= this->nr_inner_dims_) {
                    break;
                }
                const size_t end = begin + std::min(posting_encode_batch_size, this->nr_inner_dims_ - begin);
                for (size_t i = begin; i < end; ++i) {
                    const auto offset = raw_index_offsets[i];
                    const size_t count = raw_index_offsets[i + 1] - offset;
                    EncodePostingList<MetricType, QType>(block_codec_, raw_index_ids.subspan(offset, count),
                                                         raw_index_vals.subspan(offset, count), workspace);
                    consume_encoded(i, workspace.encoded);
                }
            }
        });
    };

    encode_all_posting_lists(
        [&](size_t i, const std::vector<uint8_t>& encoded) { posting_offsets[i + 1] = encoded.size(); });

    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        posting_offsets[i + 1] += posting_offsets[i];
    }

    constexpr size_t padding_size = 16;
    const auto offsets_byte_size = posting_offsets.size() * sizeof(size_t);
    index_container_->resize(offsets_byte_size + posting_offsets.back() + padding_size);
    index_container_->seal();

    auto* data_ptr = index_container_->data();
    std::memcpy(data_ptr, posting_offsets.data(), offsets_byte_size);

    encode_all_posting_lists([&](size_t i, const std::vector<uint8_t>& encoded) {
        const size_t encoded_size = posting_offsets[i + 1] - posting_offsets[i];
        assert(encoded.size() == encoded_size);
        std::memcpy(data_ptr + offsets_byte_size + posting_offsets[i], encoded.data(), encoded_size);
    });
    std::memset(data_ptr + offsets_byte_size + posting_offsets.back(), 0, padding_size);

    posting_blocks_dim_offsets_ = std::span<size_t>(reinterpret_cast<size_t*>(data_ptr), this->nr_inner_dims_ + 1);
    posting_blocks_data_ =
        std::span<uint8_t>(data_ptr + offsets_byte_size, index_container_->size() - offsets_byte_size);
}

template <typename DType, typename QType, IndexScorerType MetricType>
void
BlockInvertedIndex<DType, QType, MetricType>::build_compact_block_index(std::span<uint32_t>& raw_index_ids,
                                                                        std::span<QType>& raw_index_vals,
                                                                        std::span<size_t>& raw_index_offsets,
                                                                        bool merge_block_max) {
    use_compact_posting_format_ = true;
    has_merged_block_max_ = merge_block_max;
    const IndexScorer* block_max_scorer = has_merged_block_max_ ? this->build_scorer_.get() : nullptr;

    const uint8_t doc_bits =
        (this->nr_rows_ <= 1) ? 1 : static_cast<uint8_t>(std::bit_width(static_cast<uint32_t>(this->nr_rows_ - 1)));

    const size_t concurrency = GetParallelBuildConcurrency(this->nr_inner_dims_);
    std::vector<CompactPostingEncodeWorkspace> workspaces(concurrency);
    std::vector<size_t> byte_offsets(this->nr_inner_dims_ + 1, 0);

    struct NonZeroSingleton {
        uint32_t dim_idx;
        uint8_t needed_val_bits;
        uint32_t fallback_size;
    };
    std::vector<std::vector<NonZeroSingleton>> worker_nz_singletons(concurrency);

    constexpr size_t posting_encode_batch_size = 8192;

    // Pass 1: encode all multi-posting lists and measure fallback sizes for singletons with non-zero val bits.
    {
        std::atomic<size_t> next_dim{0};
        parallel_for_workers(concurrency, [&](size_t worker_id) {
            auto& workspace = workspaces[worker_id];
            auto& nz_singletons = worker_nz_singletons[worker_id];
            for (;;) {
                const size_t begin = next_dim.fetch_add(posting_encode_batch_size, std::memory_order_relaxed);
                if (begin >= this->nr_inner_dims_) {
                    break;
                }
                const size_t end = begin + std::min(posting_encode_batch_size, this->nr_inner_dims_ - begin);
                for (size_t i = begin; i < end; ++i) {
                    const auto offset = raw_index_offsets[i];
                    const size_t count = raw_index_offsets[i + 1] - offset;
                    const auto ids = raw_index_ids.subspan(offset, count);
                    const auto vals = raw_index_vals.subspan(offset, count);
                    if (count == 1) {
                        const uint8_t needed = singleton_needed_val_bits<MetricType, QType>(vals[0]);
                        if (needed == 0) {
                            byte_offsets[i + 1] = 0;
                            continue;
                        }
                        EncodeCompactPostingList<MetricType, QType>(block_codec_, ids, vals, block_max_scorer,
                                                                    workspace);
                        nz_singletons.push_back(
                            {static_cast<uint32_t>(i), needed, static_cast<uint32_t>(workspace.encoded.size())});
                        byte_offsets[i + 1] = 0;
                        continue;
                    }
                    EncodeCompactPostingList<MetricType, QType>(block_codec_, ids, vals, block_max_scorer, workspace);
                    byte_offsets[i + 1] = workspace.encoded.size();
                }
            }
        });
    }

    uint64_t non_singleton_bytes = 0;
    uint32_t multi_dim_count = 0;
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        if (byte_offsets[i + 1] > 0) {
            non_singleton_bytes += byte_offsets[i + 1];
            ++multi_dim_count;
        }
    }

    std::array<uint32_t, 65> nz_count_by_bits{};
    std::array<uint64_t, 65> nz_bytes_by_bits{};
    uint32_t total_nz_singletons = 0;
    for (const auto& vec : worker_nz_singletons) {
        for (const auto& s : vec) {
            const size_t b = std::min<size_t>(s.needed_val_bits, 64);
            ++nz_count_by_bits[b];
            nz_bytes_by_bits[b] += s.fallback_size;
            ++total_nz_singletons;
        }
    }
    const uint32_t zero_val_singleton_count =
        static_cast<uint32_t>(this->nr_inner_dims_) - multi_dim_count - total_nz_singletons;

    // Pick singleton_val_bits minimizing exact (SplitEfDimOffsets section bytes + posting payload bytes).
    // Score each candidate with ef_overflow_blocks = 0 as a strict lower bound, then refine in ascending
    // lower-bound order and stop once no remaining candidate can beat the best exact total size.
    const uint8_t max_singleton_val_bits =
        (doc_bits < kMaxPackedFieldBits) ? static_cast<uint8_t>(std::min<uint32_t>(31U, kMaxPackedFieldBits - doc_bits))
                                         : 0;
    struct SingletonBitCandidate {
        uint8_t val_bits{0};
        uint64_t payload_bytes{0};
        uint64_t lower_bound_bytes{0};
        SplitEfDimOffsetsHeader hdr{};
        SplitEfDimOffsetsLayout layout{};
    };
    std::vector<SingletonBitCandidate> candidates;
    candidates.reserve(static_cast<size_t>(max_singleton_val_bits) + 1);

    auto add_candidate = [&](uint8_t cand_val_bits) {
        uint32_t nr_sing = zero_val_singleton_count;
        uint64_t fallback_bytes = 0;
        for (size_t b = 1; b <= 64; ++b) {
            if (b <= cand_val_bits) {
                nr_sing += nz_count_by_bits[b];
            } else {
                fallback_bytes += nz_bytes_by_bits[b];
            }
        }
        const uint32_t nr_off = static_cast<uint32_t>(this->nr_inner_dims_) - nr_sing;
        const uint64_t payload_bytes = non_singleton_bytes + fallback_bytes;
        const auto hdr = make_split_ef_dim_offsets_header(nr_sing, nr_off, payload_bytes, doc_bits, cand_val_bits);
        const auto layout = SplitEfDimOffsetsLayout::Compute(hdr, this->nr_inner_dims_);
        if (!layout.has_value()) {
            return;
        }
        candidates.push_back(
            {cand_val_bits, payload_bytes, static_cast<uint64_t>(layout->section_bytes) + payload_bytes, hdr, *layout});
    };

    add_candidate(0);
    for (uint8_t b = 1; b <= max_singleton_val_bits; ++b) {
        if (nz_count_by_bits[b] > 0) {
            add_candidate(b);
        }
    }
    assert(!candidates.empty());

    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const SingletonBitCandidate& a, const SingletonBitCandidate& b) {
                         return a.lower_bound_bytes < b.lower_bound_bytes;
                     });

    auto apply_singleton_fallbacks = [&](uint8_t cand_val_bits) {
        for (const auto& vec : worker_nz_singletons) {
            for (const auto& s : vec) {
                byte_offsets[s.dim_idx + 1] = (s.needed_val_bits > cand_val_bits) ? s.fallback_size : 0;
            }
        }
    };

    uint8_t best_val_bits = candidates[0].val_bits;
    uint64_t best_total_bytes = std::numeric_limits<uint64_t>::max();
    SplitEfDimOffsetsHeader best_hdr = candidates[0].hdr;
    SplitEfDimOffsetsLayout best_layout = candidates[0].layout;
    std::optional<uint8_t> applied_val_bits;

    for (const auto& cand : candidates) {
        if (cand.lower_bound_bytes >= best_total_bytes) {
            break;
        }
        SplitEfDimOffsetsHeader exact_hdr = cand.hdr;
        SplitEfDimOffsetsLayout exact_layout = cand.layout;
        if (exact_hdr.nr_offsets > 0) {
            apply_singleton_fallbacks(cand.val_bits);
            applied_val_bits = cand.val_bits;
            EfOverflowBlockCounter overflow_counter(exact_hdr.ef_lower_bits, exact_hdr.ef_log_sampling1);
            uint64_t running_off = 0;
            for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
                const uint64_t sz = byte_offsets[i + 1];
                if (sz > 0) {
                    overflow_counter.observe_offset(running_off);
                    running_off += sz;
                }
            }
            exact_hdr.ef_overflow_blocks = overflow_counter.finish();
            if (exact_hdr.ef_overflow_blocks > 0) {
                const auto updated_layout = SplitEfDimOffsetsLayout::Compute(exact_hdr, this->nr_inner_dims_);
                assert(updated_layout.has_value());
                exact_layout = *updated_layout;
            }
        }
        const uint64_t exact_total_bytes = static_cast<uint64_t>(exact_layout.section_bytes) + cand.payload_bytes;
        if (exact_total_bytes < best_total_bytes) {
            best_total_bytes = exact_total_bytes;
            best_val_bits = cand.val_bits;
            best_hdr = exact_hdr;
            best_layout = exact_layout;
        }
    }

    if (!applied_val_bits.has_value() || *applied_val_bits != best_val_bits) {
        apply_singleton_fallbacks(best_val_bits);
    }
    worker_nz_singletons.clear();
    worker_nz_singletons.shrink_to_fit();

    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        byte_offsets[i + 1] += byte_offsets[i];
    }
    assert(best_hdr.nr_offsets == 0 || byte_offsets.back() == best_hdr.ef_universe);

    // Trailing guard for StreamVByte/SIMD tail loads.
    constexpr size_t padding_size = 16;
    const size_t offsets_byte_size = best_layout.section_bytes;
    index_container_->resize(offsets_byte_size + byte_offsets.back() + padding_size);
    index_container_->seal();

    auto* data_ptr = index_container_->data();
    {
        SplitEfDimOffsetsWriter writer(data_ptr, best_hdr, best_layout);
        for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
            if (byte_offsets[i + 1] == byte_offsets[i]) {
                const auto raw_off = raw_index_offsets[i];
                const uint32_t val_payload = singleton_val_payload<MetricType, QType>(raw_index_vals[raw_off]);
                writer.append_singleton(static_cast<uint32_t>(i), raw_index_ids[raw_off], val_payload);
            } else {
                writer.append_offset(static_cast<uint32_t>(i), static_cast<uint64_t>(byte_offsets[i]));
            }
        }
        writer.finish();
    }
    split_ef_dim_offsets_ =
        SplitEfDimOffsetsView(data_ptr + sizeof(SplitEfDimOffsetsHeader), this->nr_inner_dims_, best_hdr, best_layout);
    posting_blocks_dim_offsets_ = {};

    // Pass 2: re-encode non-inlined posting lists directly into their final disjoint byte ranges.
    {
        std::atomic<size_t> next_dim{0};
        parallel_for_workers(concurrency, [&](size_t worker_id) {
            auto& workspace = workspaces[worker_id];
            for (;;) {
                const size_t begin = next_dim.fetch_add(posting_encode_batch_size, std::memory_order_relaxed);
                if (begin >= this->nr_inner_dims_) {
                    break;
                }
                const size_t end = begin + std::min(posting_encode_batch_size, this->nr_inner_dims_ - begin);
                for (size_t i = begin; i < end; ++i) {
                    const size_t encoded_size = byte_offsets[i + 1] - byte_offsets[i];
                    if (encoded_size == 0) {
                        continue;
                    }
                    const auto offset = raw_index_offsets[i];
                    const size_t count = raw_index_offsets[i + 1] - offset;
                    const auto ids = raw_index_ids.subspan(offset, count);
                    const auto vals = raw_index_vals.subspan(offset, count);
                    EncodeCompactPostingList<MetricType, QType>(block_codec_, ids, vals, block_max_scorer, workspace);
                    assert(workspace.encoded.size() == encoded_size);
                    std::memcpy(data_ptr + offsets_byte_size + byte_offsets[i], workspace.encoded.data(), encoded_size);
                }
            }
        });
    }
    std::memset(data_ptr + offsets_byte_size + byte_offsets.back(), 0, padding_size);

    posting_blocks_data_ =
        std::span<uint8_t>(data_ptr + offsets_byte_size, index_container_->size() - offsets_byte_size);

    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex compact postings built: dims=" << this->nr_inner_dims_
                       << ", inline_singletons=" << best_hdr.nr_singletons << ", ef_offsets=" << best_hdr.nr_offsets
                       << ", doc_bits=" << static_cast<uint32_t>(best_hdr.doc_bits)
                       << ", singleton_val_bits=" << static_cast<uint32_t>(best_hdr.singleton_val_bits)
                       << ", ef_lower_bits=" << static_cast<uint32_t>(best_hdr.ef_lower_bits)
                       << ", offsets_bytes=" << offsets_byte_size << ", merged_block_max=" << has_merged_block_max_
                       << ", payload_bytes=" << byte_offsets.back();
}

template <typename DType, typename QType, IndexScorerType MetricType>
Status
BlockInvertedIndex<DType, QType, MetricType>::add(const SparseRow<DType>* data, size_t rows, int64_t dim) {
    if (this->nr_rows_ != 0) {
        LOG_KNOWHERE_ERROR_ << "BlockInvertedIndex is already built, and cannot be added to again.";
        return Status::invalid_index_error;
    }

    this->nr_rows_ = rows;
    this->max_dim_ = dim;

    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex build started: rows=" << rows << ", max_dim=" << dim
                       << ", metric=" << (kIsIPMetric ? "IP" : "BM25") << ", codec=" << block_codec_->get_name()
                       << ", codec_block_size=" << block_codec_->block_size();

    std::vector<float>* row_sums = nullptr;
    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) {
        this->meta_data_.row_sums_.resize_raw(this->nr_rows_);
        row_sums = &this->meta_data_.row_sums_.mutable_raw_vector();
    }

    std::vector<uint32_t>* dataset_nnz_stats = nullptr;
#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    this->build_stats_.dataset_nnz_stats_.resize(rows);
    dataset_nnz_stats = &this->build_stats_.dataset_nnz_stats_;
#endif

    auto row_scan = scan_rows_for_build(data, rows, dataset_nnz_stats, row_sums);
    if (row_sums != nullptr) {
        this->meta_data_.row_sums_.sync_raw_view();
    }
    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex row scan completed: external_dims=" << row_scan.external_dims.size();

    this->dim_map_.build_from_external_dims(row_scan.external_dims);
    this->nr_inner_dims_ = this->dim_map_.size();
    auto posting_plan =
        prepare_posting_build_plan(std::move(row_scan.posting_counts_by_worker), this->dim_map_, this->nr_inner_dims_);
    row_scan = {};
    const auto total_nnz = posting_plan.total_postings();

    size_t min_posting_count = total_nnz == 0 ? 0 : std::numeric_limits<size_t>::max();
    size_t max_posting_count = 0;
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        const auto posting_count = posting_plan.posting_count(i);
        min_posting_count = std::min(min_posting_count, posting_count);
        max_posting_count = std::max(max_posting_count, posting_count);
    }
    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex posting plan completed: inner_dims=" << this->nr_inner_dims_
                       << ", total_postings=" << total_nnz << ", min_posting_length=" << min_posting_count
                       << ", max_posting_length=" << max_posting_count;

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    this->build_stats_.posting_list_length_stats_.resize(this->nr_inner_dims_);
    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
        this->build_stats_.posting_list_length_stats_[i] = posting_plan.posting_count(i);
    }
#endif

    // calculate raw index byte size
    auto raw_index_ids_byte_sz = total_nnz * sizeof(uint32_t);
    auto raw_index_vals_byte_sz = total_nnz * sizeof(QType);
    auto raw_index_offsets_byte_sz = (this->nr_inner_dims_ + 1) * sizeof(size_t);
    auto raw_index_byte_sz = raw_index_ids_byte_sz + raw_index_vals_byte_sz + raw_index_offsets_byte_sz;

    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex allocating raw postings: bytes=" << raw_index_byte_sz
                       << ", ids_bytes=" << raw_index_ids_byte_sz << ", values_bytes=" << raw_index_vals_byte_sz
                       << ", offsets_bytes=" << raw_index_offsets_byte_sz;

    auto raw_index_container = std::make_unique<MemBinaryContainer>();

    raw_index_container->resize(raw_index_byte_sz);
    raw_index_container->seal();

    auto* buffer = raw_index_container->data();
    auto raw_index_ids = std::span<uint32_t>(reinterpret_cast<uint32_t*>(buffer), total_nnz);
    auto raw_index_vals = std::span<QType>(reinterpret_cast<QType*>(buffer + raw_index_ids_byte_sz), total_nnz);
    auto raw_index_offsets = std::span<size_t>(
        reinterpret_cast<size_t*>(buffer + raw_index_ids_byte_sz + raw_index_vals_byte_sz), this->nr_inner_dims_ + 1);

    std::copy(posting_plan.posting_offsets.begin(), posting_plan.posting_offsets.end(), raw_index_offsets.begin());
    fill_postings_by_worker(data, rows, this->dim_map_, raw_index_ids, raw_index_vals, posting_plan,
                            [](DType val) { return get_quant_val<DType, QType>(val); });
    posting_plan = {};
    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex raw postings filled: total_postings=" << total_nnz;

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) {
        this->meta_data_.resize_max_score_per_dim(this->nr_inner_dims_, 0.0f);

        parallel_for(this->nr_inner_dims_, [&](size_t i) {
            const auto posting_offset = raw_index_offsets[i];
            const auto posting_count = raw_index_offsets[i + 1] - posting_offset;
            const auto ids = raw_index_ids.subspan(posting_offset, posting_count);
            const auto vals = raw_index_vals.subspan(posting_offset, posting_count);
            float max_score = 0.0f;
            for (size_t j = 0; j < posting_count; ++j) {
                max_score = std::max(max_score, this->build_scorer_->vec_score(ids[j], vals[j]));
            }
            this->meta_data_.max_score_per_dim_[i] = max_score;
        });
        const bool fp16_max_scores =
            should_use_compact_format() && this->meta_data_.compress_max_score_per_dim_fp16_if_safe();
        LOG_KNOWHERE_INFO_ << "BlockInvertedIndex max scores per dimension built: count=" << this->nr_inner_dims_
                           << ", fp16=" << fp16_max_scores
                           << ", bytes=" << this->meta_data_.max_score_per_dim_byte_size();
    }

    bool merge_block_max = false;
    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES) {
        merge_block_max = can_merge_block_max();
        if (!merge_block_max) {
            build_block_max_data(raw_index_ids, raw_index_vals, raw_index_offsets, false, "");
            LOG_KNOWHERE_INFO_ << "BlockInvertedIndex building separate float32 block max data: block_size="
                               << this->meta_data_.block_max_data_.block_size_
                               << ", blocks=" << this->meta_data_.block_max_data_.block_max_ids_.size()
                               << ", bytes=" << this->meta_data_.block_max_data_.container_->size();
        }
    }
    build_block_index(raw_index_ids, raw_index_vals, raw_index_offsets, false, "", merge_block_max);

    if (should_use_compact_format() && (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS)) {
        this->meta_data_.row_sums_.compress_in_place();
        LOG_KNOWHERE_INFO_ << "BlockInvertedIndex row_sums compressed: mode="
                           << static_cast<int>(this->meta_data_.row_sums_.mode())
                           << ", bytes=" << this->meta_data_.row_sums_.byte_size()
                           << ", raw_bytes=" << (this->nr_rows_ * sizeof(float));
    }

    const auto compressed_bytes = index_container_->size();
    const double compression_ratio =
        raw_index_byte_sz == 0 ? 0.0 : static_cast<double>(compressed_bytes) / static_cast<double>(raw_index_byte_sz);
    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex block postings encoded: bytes=" << compressed_bytes
                       << ", compressed_to_raw_ratio=" << compression_ratio;
    LOG_KNOWHERE_INFO_ << "BlockInvertedIndex build completed: rows=" << rows << ", inner_dims=" << this->nr_inner_dims_
                       << ", total_postings=" << total_nnz << ", index_bytes=" << size();
    return Status::success;
}

template <typename DType, typename QType, IndexScorerType MetricType>
Status
BlockInvertedIndex<DType, QType, MetricType>::build_from_raw_data(MemoryIOReader& reader, bool enable_mmap,
                                                                  const std::string& backed_filename) {
    float deprecated_value_threshold = 0.0f;
    int64_t rows = 0;
    size_t cols = 0;

    // Previous versions used the sign of rows to indicate whether WAND metadata was present. The current format
    // records that in metadata, so ignore the legacy sign and use the absolute row count.
    readBinaryPOD(reader, rows);
    this->nr_rows_ = std::abs(rows);
    readBinaryPOD(reader, cols);
    this->max_dim_ = cols;
    readBinaryPOD(reader, deprecated_value_threshold);

    std::unique_ptr<BinaryContainer> raw_index_container;
    std::span<uint32_t> raw_index_ids;
    std::span<QType> raw_index_vals;
    std::span<size_t> raw_index_offsets;

    LOG_KNOWHERE_INFO_ << "Building raw index from raw data";
    // build raw index to raw_index_ids, raw_index_vals, raw_index_offsets and dim_map_
    build_raw_index(reader, raw_index_container, raw_index_ids, raw_index_vals, raw_index_offsets, enable_mmap,
                    backed_filename);

    LOG_KNOWHERE_INFO_ << (should_use_compact_format() ? "Building compact block compressed index"
                                                       : "Building legacy block compressed index");
    bool merge_block_max = false;
    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES) {
        merge_block_max = can_merge_block_max();
        if (!merge_block_max) {
            build_block_max_data(raw_index_ids, raw_index_vals, raw_index_offsets, enable_mmap, backed_filename);
        }
    }
    build_block_index(raw_index_ids, raw_index_vals, raw_index_offsets, enable_mmap, backed_filename, merge_block_max);

    if (should_use_compact_format() && (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS)) {
        this->meta_data_.row_sums_.compress_in_place();
    }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    this->index_size_gauge_->Set((double)size() / 1024.0 / 1024.0);
#endif

    return Status::success;
}

template <typename DType, typename QType, IndexScorerType MetricType>
Status
BlockInvertedIndex<DType, QType, MetricType>::serialize(MemoryIOWriter& writer) const {
    const uint32_t index_format_version = kInvertedIndexFileFormatVersion;
    auto index_encoding_type = [&]() -> uint32_t {
        if (this->block_codec_->get_name() == "block_streamvbyte") {
            return static_cast<uint32_t>(InvertedIndexEncoding::BLOCK_STREAMVBYTE);
        } else if (this->block_codec_->get_name() == "block_maskedvbyte") {
            return static_cast<uint32_t>(InvertedIndexEncoding::BLOCK_MASKEDVBYTE);
        } else if (this->block_codec_->get_name() == "block_adaptive") {
            return static_cast<uint32_t>(InvertedIndexEncoding::BLOCK_ADAPTIVE);
        } else {
            throw std::runtime_error("Unsupported index encoding type for BlockInvertedIndex");
        }
    }();

    writer.write(&index_format_version, sizeof(uint32_t));
    writer.write(&this->nr_rows_, sizeof(uint32_t));
    writer.write(&this->max_dim_, sizeof(uint32_t));
    writer.write(&this->nr_inner_dims_, sizeof(uint32_t));
    const auto quant_type = posting_quant_type<QType>();
    writer.write(&quant_type, sizeof(quant_type));

    uint32_t header_flags = 0;
    if (use_compact_posting_format_) {
        header_flags |= kInvertedIndexHeaderFlagCompactBlockPosting;
    }
    if (has_merged_block_max_) {
        header_flags |= kInvertedIndexHeaderFlagHasMergedBlockMax;
    }
    std::array<uint8_t, kInvertedIndexHeaderReservedBytes> reserved{};
    std::memcpy(reserved.data(), &header_flags, sizeof(header_flags));
    writer.write(reserved.data(), reserved.size());

    const bool write_separate_block_max =
        ((this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES) != 0) && !has_merged_block_max_;

    uint32_t nr_sections = 2;  // base sections: posting lists and dim map reverse
    constexpr auto dim_map_storage = DimMapMphfStorage::SeparateSection;
    nr_sections += ((this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) != 0) +
                   ((this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) != 0) +
                   write_separate_block_max + this->dim_map_.has_mphf_section(dim_map_storage);
    writer.write(&nr_sections, sizeof(uint32_t));

    std::vector<InvertedIndexSectionHeader> section_headers(nr_sections);

    uint64_t used_offset = first_section_offset(nr_sections);
    section_headers[0].type = InvertedIndexSectionType::POSTING_LISTS;
    section_headers[0].size = sizeof(InvertedIndexEncoding) + index_container_->size();
    assign_section_offset(section_headers[0], used_offset);

    section_headers[1].type = InvertedIndexSectionType::DIM_MAP_REVERSE;
    section_headers[1].size = this->dim_map_.reverse_section_size(dim_map_storage);
    assign_section_offset(section_headers[1], used_offset);

    auto curr_section_idx = 2;
    if (this->dim_map_.has_mphf_section(dim_map_storage)) {
        section_headers[curr_section_idx].type = InvertedIndexSectionType::DIM_MAP_MPHF;
        section_headers[curr_section_idx].size = this->dim_map_.mphf_section_size(dim_map_storage);
        assign_section_offset(section_headers[curr_section_idx], used_offset);
        curr_section_idx++;
    }

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) {
        if (this->meta_data_.row_sums_.is_compressed()) {
            section_headers[curr_section_idx].type = InvertedIndexSectionType::ROW_SUMS_COMPRESSED;
            section_headers[curr_section_idx].size = this->meta_data_.row_sums_.compressed_section_size();
        } else {
            section_headers[curr_section_idx].type = InvertedIndexSectionType::ROW_SUMS;
            section_headers[curr_section_idx].size = sizeof(float) * this->nr_rows_;
        }
        assign_section_offset(section_headers[curr_section_idx], used_offset);
        curr_section_idx++;
    }

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) {
        if (this->meta_data_.has_fp16_max_scores_per_dim()) {
            section_headers[curr_section_idx].type = InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16;
            section_headers[curr_section_idx].size = sizeof(uint16_t) * this->nr_inner_dims_;
        } else {
            section_headers[curr_section_idx].type = InvertedIndexSectionType::MAX_SCORES_PER_DIM;
            section_headers[curr_section_idx].size = sizeof(float) * this->nr_inner_dims_;
        }
        assign_section_offset(section_headers[curr_section_idx], used_offset);
        curr_section_idx++;
    }

    if (write_separate_block_max) {
        section_headers[curr_section_idx].type = InvertedIndexSectionType::BLOCK_MAX_SCORES;
        section_headers[curr_section_idx].size =
            sizeof(size_t) + sizeof(uint32_t) + this->meta_data_.block_max_data_.container_->size();
        assign_section_offset(section_headers[curr_section_idx], used_offset);
        curr_section_idx++;
    }

    writer.write(section_headers.data(), sizeof(InvertedIndexSectionHeader), nr_sections);

    write_padding_until(writer, section_headers[0].offset);
    writer.write(&index_encoding_type, sizeof(uint32_t));
    writer.write(index_container_->data(), index_container_->size());

    write_padding_until(writer, section_headers[1].offset);
    this->dim_map_.write_reverse_section(writer, dim_map_storage);

    curr_section_idx = 2;
    if (this->dim_map_.has_mphf_section(dim_map_storage)) {
        write_padding_until(writer, section_headers[curr_section_idx].offset);
        this->dim_map_.write_mphf_section(writer, dim_map_storage);
        curr_section_idx++;
    }

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_ROW_SUMS) {
        write_padding_until(writer, section_headers[curr_section_idx].offset);
        if (this->meta_data_.row_sums_.is_compressed()) {
            this->meta_data_.row_sums_.write_compressed_section(writer);
        } else {
            writer.write(this->meta_data_.row_sums_.raw_float_view().data(), sizeof(float), this->nr_rows_);
        }
        curr_section_idx++;
    }

    if (this->meta_data_.flags_ & InvertedIndexMetaData::FLAG_HAS_MAX_SCORES_PER_DIM) {
        write_padding_until(writer, section_headers[curr_section_idx].offset);
        if (this->meta_data_.has_fp16_max_scores_per_dim()) {
            writer.write(this->meta_data_.max_score_per_dim_fp16_.data(), sizeof(uint16_t), this->nr_inner_dims_);
        } else {
            writer.write(this->meta_data_.max_score_per_dim_.data(), sizeof(float), this->nr_inner_dims_);
        }
        curr_section_idx++;
    }

    if (write_separate_block_max) {
        write_padding_until(writer, section_headers[curr_section_idx].offset);
        size_t total_blocks = this->meta_data_.block_max_data_.block_max_ids_.size();
        writer.write(&total_blocks, sizeof(size_t));
        writer.write(&this->meta_data_.block_max_data_.block_size_, sizeof(uint32_t));
        writer.write(this->meta_data_.block_max_data_.container_->data(),
                     this->meta_data_.block_max_data_.container_->size());
        curr_section_idx++;
    }

    return Status::success;
}

template <typename DType, typename QType, IndexScorerType MetricType>
Status
BlockInvertedIndex<DType, QType, MetricType>::deserialize(MemoryIOReader& reader) {
    auto file_header_handler = [&]() {
        if (reader.total_ < kInvertedIndexFileHeaderSize + kInvertedIndexSectionCountSize) {
            return Status::invalid_serialized_index_type;
        }
        uint32_t index_format_version = 0;
        reader.read(&index_format_version, sizeof(uint32_t));
        // for now we only support version 1
        if (index_format_version != kInvertedIndexFileFormatVersion) {
            return Status::invalid_serialized_index_type;
        }

        reader.read(&this->nr_rows_, sizeof(uint32_t));
        reader.read(&this->max_dim_, sizeof(uint32_t));
        reader.read(&this->nr_inner_dims_, sizeof(uint32_t));
        InvertedIndexQuantType quant_type{};
        reader.read(&quant_type, sizeof(quant_type));
        if (!validate_posting_quant_type<QType>(quant_type)) {
            return Status::invalid_serialized_index_type;
        }
        std::array<uint8_t, kInvertedIndexHeaderReservedBytes> reserved{};
        reader.read(reserved.data(), reserved.size());
        uint32_t header_flags = 0;
        std::memcpy(&header_flags, reserved.data(), sizeof(header_flags));
        if ((header_flags & ~kInvertedIndexHeaderFlagsKnownMask) != 0) {
            LOG_KNOWHERE_ERROR_ << "Unsupported BlockInvertedIndex header_flags: 0x" << std::hex << header_flags
                                << std::dec;
            return Status::invalid_serialized_index_type;
        }
        use_compact_posting_format_ = (header_flags & kInvertedIndexHeaderFlagCompactBlockPosting) != 0;
        has_merged_block_max_ = (header_flags & kInvertedIndexHeaderFlagHasMergedBlockMax) != 0;
        if (has_merged_block_max_ && !use_compact_posting_format_) {
            LOG_KNOWHERE_ERROR_ << "Invalid BlockInvertedIndex header_flags: merged block-max requires compact format";
            return Status::invalid_serialized_index_type;
        }
        if (has_merged_block_max_) {
            this->meta_data_.flags_ |= InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES;
        } else if (use_compact_posting_format_) {
            this->meta_data_.flags_ &= ~InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES;
        }

        return Status::success;
    };

    auto sections_handler = [&]() {
        uint32_t nr_sections = 0;
        reader.read(&nr_sections, sizeof(uint32_t));
        if (static_cast<uint64_t>(nr_sections) * sizeof(InvertedIndexSectionHeader) > reader.remaining()) {
            LOG_KNOWHERE_ERROR_ << "BlockInvertedIndex section table exceeds buffer size: nr_sections=" << nr_sections
                                << ", remaining=" << reader.remaining();
            return Status::invalid_serialized_index_type;
        }
        const auto section_headers = read_section_headers(reader, nr_sections);
        if (!validate_section_headers(section_headers, reader.total_)) {
            LOG_KNOWHERE_ERROR_ << "BlockInvertedIndex section header exceeds buffer bounds";
            return Status::invalid_serialized_index_type;
        }
        if (auto status = this->dim_map_.load_sections(reader, section_headers, this->nr_inner_dims_,
                                                       DimMapMphfStorage::SeparateSection);
            status != Status::success) {
            return status;
        }

        bool saw_posting_lists = false;
        bool saw_max_scores_per_dim = false;
        for (const auto& section_header : section_headers) {
            switch (section_header.type) {
                case InvertedIndexSectionType::POSTING_LISTS: {
                    if (section_header.size < sizeof(uint32_t)) {
                        return Status::invalid_serialized_index_type;
                    }
                    reader.seekg(section_header.offset);
                    // check index encoding type
                    uint32_t index_encoding_type = 0;
                    reader.read(&index_encoding_type, sizeof(uint32_t));
                    if (index_encoding_type == static_cast<uint32_t>(InvertedIndexEncoding::FLAT)) {
                        LOG_KNOWHERE_ERROR_
                            << "BlockInvertedIndex cannot deserialize FLAT-encoded data. "
                            << "The index file was built with FLAT encoding but is being loaded as block-compressed.";
                        return Status::invalid_serialized_index_type;
                    }
                    if (index_encoding_type == static_cast<uint32_t>(InvertedIndexEncoding::BLOCK_STREAMVBYTE) &&
                        this->block_codec_->get_name() != "block_streamvbyte") {
                        return Status::invalid_serialized_index_type;
                    }
                    if (index_encoding_type == static_cast<uint32_t>(InvertedIndexEncoding::BLOCK_MASKEDVBYTE) &&
                        this->block_codec_->get_name() != "block_maskedvbyte") {
                        return Status::invalid_serialized_index_type;
                    }
                    if (index_encoding_type == static_cast<uint32_t>(InvertedIndexEncoding::BLOCK_ADAPTIVE) &&
                        this->block_codec_->get_name() != "block_adaptive") {
                        return Status::invalid_serialized_index_type;
                    }
                    if (use_compact_posting_format_) {
                        if (section_header.size < sizeof(uint32_t) + sizeof(SplitEfDimOffsetsHeader)) {
                            return Status::invalid_serialized_index_type;
                        }
                        SplitEfDimOffsetsHeader hdr{};
                        reader.read(&hdr, sizeof(hdr));
                        const auto layout = SplitEfDimOffsetsLayout::Compute(hdr, this->nr_inner_dims_);
                        if (!layout.has_value() || section_header.size < sizeof(uint32_t) + layout->section_bytes) {
                            LOG_KNOWHERE_ERROR_
                                << "Invalid SplitEfDimOffsetsHeader: nr_singletons=" << hdr.nr_singletons
                                << ", nr_offsets=" << hdr.nr_offsets << ", ef_universe=" << hdr.ef_universe
                                << ", doc_bits=" << static_cast<uint32_t>(hdr.doc_bits)
                                << ", singleton_val_bits=" << static_cast<uint32_t>(hdr.singleton_val_bits)
                                << ", ef_lower_bits=" << static_cast<uint32_t>(hdr.ef_lower_bits)
                                << ", ef_overflow_blocks=" << hdr.ef_overflow_blocks;
                            return Status::invalid_serialized_index_type;
                        }
                        const size_t posting_blocks_data_size =
                            section_header.size - sizeof(uint32_t) - layout->section_bytes;
                        if (hdr.nr_offsets > 0 && hdr.ef_universe > posting_blocks_data_size) {
                            LOG_KNOWHERE_ERROR_ << "Invalid SplitEfDimOffsetsHeader: ef_universe=" << hdr.ef_universe
                                                << " exceeds posting_blocks_data_size=" << posting_blocks_data_size;
                            return Status::invalid_serialized_index_type;
                        }
                        this->split_ef_dim_offsets_ =
                            SplitEfDimOffsetsView(reader.data() + reader.tellg(), this->nr_inner_dims_, hdr, *layout);
                        this->posting_blocks_dim_offsets_ = {};
                        reader.advance(layout->payload_bytes);
                        this->posting_blocks_data_ =
                            std::span<uint8_t>(reader.data() + reader.tellg(), posting_blocks_data_size);
                    } else {
                        // Legacy 64-bit posting blocks dim offsets
                        const uint64_t offsets_bytes = static_cast<uint64_t>(this->nr_inner_dims_ + 1) * sizeof(size_t);
                        if (section_header.size < sizeof(uint32_t) + offsets_bytes) {
                            return Status::invalid_serialized_index_type;
                        }
                        this->split_ef_dim_offsets_ = {};
                        this->posting_blocks_dim_offsets_ = std::span<size_t>(
                            reinterpret_cast<size_t*>(reader.data() + reader.tellg()), this->nr_inner_dims_ + 1);
                        reader.advance(static_cast<size_t>(offsets_bytes));
                        size_t posting_blocks_data_size =
                            section_header.size - sizeof(uint32_t) - static_cast<size_t>(offsets_bytes);
                        this->posting_blocks_data_ =
                            std::span<uint8_t>(reader.data() + reader.tellg(), posting_blocks_data_size);
                    }
                    // deserialize will use the memory from reader, so containers are not needed
                    // explicitly assign nullptr to them
                    this->index_container_ = nullptr;
                    saw_posting_lists = true;
                    break;
                }
                case InvertedIndexSectionType::DIM_MAP_REVERSE:
                case InvertedIndexSectionType::DIM_MAP_MPHF: {
                    break;
                }
                case InvertedIndexSectionType::ROW_SUMS: {
                    if (auto status = this->meta_data_.row_sums_.load_legacy_float_section(
                            reader.data() + section_header.offset, section_header.size, this->nr_rows_);
                        status != Status::success) {
                        return status;
                    }
                    break;
                }
                case InvertedIndexSectionType::ROW_SUMS_COMPRESSED: {
                    if (auto status = this->meta_data_.row_sums_.load_compressed_section(
                            reader.data() + section_header.offset, section_header.size, this->nr_rows_);
                        status != Status::success) {
                        return status;
                    }
                    break;
                }
                case InvertedIndexSectionType::MAX_SCORES_PER_DIM: {
                    reader.seekg(section_header.offset);
                    const auto max_score_bytes = static_cast<uint64_t>(this->nr_inner_dims_) * sizeof(float);
                    if (section_header.size < max_score_bytes) {
                        LOG_KNOWHERE_ERROR_ << "Sparse inverted index MAX_SCORES_PER_DIM section is truncated, "
                                               "section_size="
                                            << section_header.size << ", expected_bytes=" << max_score_bytes;
                        return Status::invalid_serialized_index_type;
                    }
                    this->meta_data_.set_max_score_per_dim_view(
                        reinterpret_cast<float*>(reader.data() + reader.tellg()), this->nr_inner_dims_);
                    reader.advance(static_cast<size_t>(max_score_bytes));
                    saw_max_scores_per_dim = true;
                    break;
                }
                case InvertedIndexSectionType::MAX_SCORES_PER_DIM_FP16: {
                    reader.seekg(section_header.offset);
                    const auto max_score_bytes = static_cast<uint64_t>(this->nr_inner_dims_) * sizeof(uint16_t);
                    if (section_header.size < max_score_bytes) {
                        LOG_KNOWHERE_ERROR_ << "Sparse inverted index MAX_SCORES_PER_DIM_FP16 section is truncated, "
                                               "section_size="
                                            << section_header.size << ", expected_bytes=" << max_score_bytes;
                        return Status::invalid_serialized_index_type;
                    }
                    this->meta_data_.set_max_score_per_dim_fp16_view(reader.data() + reader.tellg(),
                                                                     this->nr_inner_dims_);
                    reader.advance(static_cast<size_t>(max_score_bytes));
                    saw_max_scores_per_dim = true;
                    break;
                }
                case InvertedIndexSectionType::BLOCK_MAX_SCORES: {
                    reader.seekg(section_header.offset);
                    size_t total_blocks = 0;
                    reader.read(&total_blocks, sizeof(size_t));
                    reader.read(&this->meta_data_.block_max_data_.block_size_, sizeof(uint32_t));
                    this->meta_data_.block_max_data_.block_offsets_ = std::span<size_t>(
                        reinterpret_cast<size_t*>(reader.data() + reader.tellg()), this->nr_inner_dims_);
                    reader.advance(this->nr_inner_dims_ * sizeof(size_t));
                    this->meta_data_.block_max_data_.block_max_ids_ =
                        std::span<uint32_t>(reinterpret_cast<uint32_t*>(reader.data() + reader.tellg()), total_blocks);
                    reader.advance(total_blocks * sizeof(uint32_t));
                    this->meta_data_.block_max_data_.block_max_scores_ =
                        std::span<float>(reinterpret_cast<float*>(reader.data() + reader.tellg()), total_blocks);
                    this->meta_data_.block_max_data_.container_ = nullptr;
                    reader.advance(total_blocks * sizeof(float));
                    this->meta_data_.flags_ |= InvertedIndexMetaData::FLAG_HAS_BLOCK_MAX_SCORES;
                    break;
                }
                case InvertedIndexSectionType::PROMETHEUS_BUILD_STATS: {
#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
                    reader.seekg(section_header.offset);
                    auto dataset_nnz_stats = std::vector<uint32_t>(this->nr_rows_);
                    reader.read(dataset_nnz_stats.data(), sizeof(uint32_t), this->nr_rows_);
                    auto posting_list_length_stats = std::vector<uint32_t>(this->nr_inner_dims_);
                    reader.read(posting_list_length_stats.data(), sizeof(uint32_t), this->nr_inner_dims_);
                    for (size_t i = 0; i < this->nr_rows_; ++i) {
                        this->index_dataset_nnz_len_histogram_->Observe(dataset_nnz_stats[i]);
                    }
                    for (size_t i = 0; i < this->nr_inner_dims_; ++i) {
                        this->index_posting_list_len_histogram_->Observe(posting_list_length_stats[i]);
                    }
                    log_uint32_stats("BlockInvertedIndex", "dataset_nnz", dataset_nnz_stats);
                    log_uint32_stats("BlockInvertedIndex", "posting_list_length", posting_list_length_stats);
#endif
                    break;
                }
                default:
                    // skip unknown sections
                    break;
            }
        }

        if (!saw_posting_lists) {
            LOG_KNOWHERE_ERROR_ << "BlockInvertedIndex missing POSTING_LISTS section";
            return Status::invalid_serialized_index_type;
        }
        if (has_merged_block_max_ && this->nr_inner_dims_ > 0 && !saw_max_scores_per_dim) {
            LOG_KNOWHERE_ERROR_ << "BlockInvertedIndex with merged block-max is missing MAX_SCORES_PER_DIM section";
            return Status::invalid_serialized_index_type;
        }

        return Status::success;
    };

    if (auto status = file_header_handler(); status != Status::success) {
        return status;
    }

    if (auto status = sections_handler(); status != Status::success) {
        return status;
    }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
    this->index_size_gauge_->Set((double)size() / 1024.0 / 1024.0);
#endif

    return Status::success;
}

}  // namespace knowhere::sparse::inverted
