// Based on the SINDI algorithm for sparse vector search.
// Reference: https://arxiv.org/abs/2509.08395

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "index/sparse/aligned_allocator.h"
#include "index/sparse/doc_reorder.h"
#include "index/sparse/inverted_index.h"
#include "index/sparse/inverted_index_build.h"
#include "index/sparse/inverted_index_format.h"
#include "index/sparse/parallel_build.h"
#include "index/sparse/scorer.h"
#include "index/sparse/sindi_filter.h"
#include "index/sparse/sindi_simd.h"
#include "knowhere/bitsetview.h"
#include "knowhere/operands.h"
#include "simd/hook.h"
#include "sindi_bm25_u4.h"
#include "sindi_packed12.h"
#include "sindi_refinement.h"

namespace knowhere::sparse::inverted {

/**
 * @brief Dynamic in-memory inverted index for sparse vectors that supports
 * incremental updates
 *
 * This index allows dynamically adding new vectors after construction. All data
 * is stored in memory.
 *
 * @tparam DType Type of the original vector values (e.g. float)
 */
template <typename DataType, typename QuantType, bool AllowIncremental = false>
class SindiInvertedIndex : public DimMapInvertedIndex<DataType, AllowIncremental> {
 public:
    static constexpr bool is_ip = std::is_same_v<QuantType, knowhere::fp16>;
    static constexpr bool is_bm25 = std::is_same_v<QuantType, uint16_t> || std::is_same_v<QuantType, uint8_t>;
    static constexpr bool is_bm25_u8 = std::is_same_v<QuantType, uint8_t>;
    static_assert(is_ip || is_bm25, "QuantType must be fp16 (for IP) or u8/u16 (for BM25)");
    static_assert(!(AllowIncremental && is_bm25_u8), "growable SINDI does not support BM25 u8");

    struct Bm25U8Overflow {
        uint32_t posting_offset = 0;
        uint16_t value = 0;
    };

    static constexpr uint32_t min_window_size = 1024;
    static constexpr size_t kDocOrderHeaderBytes = 2 * sizeof(uint32_t);
    static constexpr size_t kPublicIdHeaderBytes = kDocOrderHeaderBytes + sizeof(uint64_t);
    static constexpr uint32_t max_window_size = 65535;

    SindiInvertedIndex(uint32_t window_size, bool refine = false, bool packed = false, bool u16_ids = false,
                       bool h2 = false)
        : packed_(packed),
          packed_u16_ids_(u16_ids),
          h2_(h2),
          refine_(refine),
          window_size_(std::clamp(window_size, min_window_size, max_window_size)) {
        if (packed_u16_ids_ && (!packed_ || !is_bm25_u8))
            throw std::invalid_argument("U16/U4 storage requires packed BM25");
        if (packed_ && (is_ip ? window_size != 4096
                              : (!is_bm25_u8 || AllowIncremental || refine || window_size < min_window_size ||
                                 window_size > (packed_u16_ids_ ? max_window_size : 4096))))
            throw std::invalid_argument("Invalid packed SINDI representation/window/refinement");
        if (h2 && (AllowIncremental || packed_)) {
            throw std::invalid_argument("H2 requires sealed, unpacked SINDI postings");
        }
    }

    bool
    h2_enabled() const noexcept override {
        return h2_;
    }

    bool
    has_matching_h2_bounds(const IndexScorerConfig& scorer) const noexcept override {
        if (!h2_ready_ || scorer.scorer_type != h2_scorer_.scorer_type)
            return false;
        if constexpr (is_bm25) {
            const auto& a = scorer.scorer_params.bm25;
            const auto& b = h2_scorer_.scorer_params.bm25;
            return a.k1 == b.k1 && a.b == b.b && a.avgdl == b.avgdl;
        }
        return true;
    }

    size_t
    h2_summary_bytes() const noexcept {
        return h2_offsets_span_.size_bytes() + h2_maxima_span_.size_bytes();
    }

    size_t
    h2_summary_count() const noexcept {
        return h2_maxima_span_.size();
    }

    SindiInvertedIndex(const SindiInvertedIndex& rhs) = delete;
    SindiInvertedIndex(SindiInvertedIndex&& rhs) noexcept = default;
    SindiInvertedIndex&
    operator=(const SindiInvertedIndex& rhs) = delete;
    SindiInvertedIndex&
    operator=(SindiInvertedIndex&& rhs) noexcept = default;

    bool
    packed_storage_enabled() const noexcept {
        return packed_;
    }

    bool
    refinement_enabled() const noexcept override {
        return refine_;
    }

    // Opt-in document reordering of a sealed index; takes effect in the next add().
    void
    set_doc_reorder(bool enabled, const reorder::BpKmeansOptions& options = {}) {
        doc_reorder_ = enabled;
        doc_reorder_options_ = options;
    }

    // Internal id -> input row id, or public id after nullable-map composition.
    [[nodiscard]] std::span<const int32_t>
    doc_order() const noexcept {
        return doc_order_span_;
    }

    Status
    finalize_id_map(IdMap& map, const std::shared_ptr<const void>& payload) override {
        if constexpr (AllowIncremental) {
            return Status::success;
        }
        if (doc_order_span_.empty() || (!doc_order_public_ && map.ValidBitmap().empty())) {
            return Status::success;
        }
        if (map.type() == IdMap::Type::GROWING) {
            // An appendable IdMap keeps its input-row order. A compact-row
            // permutation can still project through it at search time.
            return doc_order_public_ ? Status::invalid_args : Status::success;
        }
        try {
            IdArray public_ids = doc_order_ids_;
            if (doc_order_public_) {
                const auto validity = map.ValidBitmap();
                if (doc_order_delegated_ && validity.data() == published_validity_.data() &&
                    map.InToOutIds().data() == doc_order_ids_.data()) {
                    return Status::success;
                }
                // A supplied sidecar must describe the same valid IDs. Either
                // source may include a longer all-NULL tail.
                if (!validity.empty() && (map.InCount() != doc_order_span_.size() ||
                                          !std::all_of(doc_order_span_.begin(), doc_order_span_.end(),
                                                       [&](int32_t id) { return validity.Test(id); }))) {
                    if (doc_order_delegated_) {
                        // ImportValidity has staged the new bitmap on the live index.
                        map.AddFromData(IdMapData::FromValidBitmap(published_validity_.data(), doc_order_out_count_));
                        published_validity_ = map.ValidBitmap();
                    }
                    return Status::invalid_args;
                }
                if (doc_order_delegated_ && map.InToOutIds().data() == doc_order_ids_.data() &&
                    map.OutCount() == doc_order_out_count_) {
                    published_validity_ = validity;
                    return Status::success;
                }
                if (!doc_order_delegated_) {
                    // Prepared filters and iterator ID maps can outlive the loaded node.
                    public_ids.SetView(doc_order_span_.data(), doc_order_span_.size(), payload);
                }
            } else {
                map.FinalizeVectorIds();
                const auto input_ids = map.InToOutIds();
                if (input_ids.size() != doc_order_span_.size()) {
                    return Status::invalid_args;
                }
                std::vector<int32_t> composed(doc_order_span_.size());
                for (size_t i = 0; i < composed.size(); ++i) {
                    composed[i] = input_ids[doc_order_span_[i]];
                }
                public_ids.Set(composed.data(), composed.size());
            }
            map.SetType(IdMap::Type::SEALED);
            const auto out_count = std::max(doc_order_out_count_, map.OutCount());
            map.SetSealedIds(std::move(public_ids), out_count);
            doc_order_ids_ = map.InToOutIds();
            doc_order_span_ = {doc_order_ids_.data(), doc_order_ids_.size()};
            doc_order_out_count_ = out_count;
            doc_order_public_ = true;
            doc_order_delegated_ = true;
            published_validity_ = map.ValidBitmap();
            return Status::success;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "Invalid SINDI public id map: " << e.what();
            return Status::invalid_args;
        }
    }

    void
    release_id_map(IdMap& map) override {
        if (doc_order_delegated_) {
            if (map.ValidBitmap().data() == published_validity_.data()) {
                // The next artifact has no external validity of its own.
                map = IdMap{};
            } else if (map.InToOutIds().data() == doc_order_ids_.data()) {
                // A new sidecar supplies compact-input validity. Its storage order
                // will come from the next payload.
                map.ClearIds();
            }
        }
    }

    [[nodiscard]] size_t
    size() const noexcept override {
        size_t res = sizeof(*this) + h2_summary_bytes();

        res += refinement_seek_.capacity() * sizeof(sindi::RefinementSeek);
        for (const auto& seek : refinement_seek_) {
            res += (seek.windows.capacity() + seek.offsets.capacity()) * sizeof(uint32_t);
        }

        // Global posting lists
        res += plists_dim_offsets_span_.size() *
               sizeof(typename std::decay_t<decltype(plists_dim_offsets_span_)>::value_type);
        res += growing_packed_lists_.capacity() * sizeof(GrowingPackedList);
        for (const auto& list : growing_packed_lists_) {
            res += list.ids.capacity() + list.vals.capacity();
        }
        if (packed_ready_) {
            res += packed_ids_.empty() ? packed_ids_span_.size() : packed_ids_.capacity();
            res += packed_vals_.empty() ? packed_vals_span_.size() : packed_vals_.capacity();
        } else if (!total_plists_ids_flat_span_.empty()) {
            res += total_plists_ids_flat_span_.size() * sizeof(uint16_t);
            res += total_plists_vals_flat_span_.size() * sizeof(QuantType);
        } else {
            for (size_t dim_id = 0; dim_id < total_plists_ids_spans_.size(); ++dim_id) {
                res += total_plists_ids_spans_[dim_id].size() * sizeof(uint16_t);
                res += total_plists_vals_spans_[dim_id].size() * sizeof(QuantType);
            }
        }

        // Window sizes encoding (per-dim window nnz) and bitset of formats
        res += plists_wnnzs_fmts_msk_span_.size() *
               sizeof(typename std::decay_t<decltype(plists_wnnzs_fmts_msk_span_)>::value_type);
        if (!plists_window_nnzs_offsets_.empty()) {
            res += plists_window_nnzs_offsets_.size() * sizeof(size_t);
            res += plists_window_nnzs_flat_.size() * sizeof(uint8_t);
        } else {
            res += plists_window_nnzs_spans_.size() *
                   sizeof(typename std::decay_t<decltype(plists_window_nnzs_spans_)>::value_type);
            for (const auto& wspan : plists_window_nnzs_spans_) {
                res += wspan.size() * sizeof(typename std::decay_t<decltype(wspan)>::value_type);
            }
        }

        res += this->dim_map_.byte_size();

        // Row sums for BM25 support
        res += row_sums_span_.size() * sizeof(float);
        res += bm25_u8_overflow_offsets_span_.size() * sizeof(uint32_t);
        res += bm25_u8_overflow_values_span_.size() * sizeof(uint16_t);

        // Global score bounds are retained by ordinary and packed indexes alike.
        res += (max_scores_per_dim_.empty() ? max_scores_per_dim_span_.size() : max_scores_per_dim_.capacity()) *
               sizeof(float);
        res += doc_order_span_.size() * sizeof(int32_t);
        return res;
    }

    void
    set_legacy_dim_map_mphf_trailer_workaround(bool enabled) {
        legacy_dim_map_mphf_trailer_workaround_ = enabled;
    }

    void
    append_encoded_window_nnz(uint32_t dim_id, uint32_t window_id) {
        // Growing postings arrive in document order, so the last encoded window
        // is the only count that can change. A new dimension needs no entries
        // for the windows that preceded its first posting.
        // Refinement uses the same sparse window order. Only its trailing
        // posting offset changes, so existing postings need no validation scan.
        if (refine_) {
            auto& seek = refinement_seek_[dim_id];
            if (seek.offsets.empty()) {
                seek.sparse = true;
                seek.offsets.push_back(0);
            }
            if (seek.windows.empty() || seek.windows.back() != window_id) {
                seek.windows.push_back(window_id);
                seek.offsets.push_back(seek.offsets.back());
            }
            ++seek.offsets.back();
        }
        auto& encoded = plists_window_nnzs_[dim_id];
        const uint32_t wnnz_bits = 32 - __builtin_clz(window_size_);
        if (!encoded.empty()) {
            uint32_t last;
            std::memcpy(&last, encoded.data() + encoded.size() - sizeof(last), sizeof(last));
            if ((last >> wnnz_bits) == window_id) {
                ++last;
                std::memcpy(encoded.data() + encoded.size() - sizeof(last), &last, sizeof(last));
                return;
            }
        }
        const uint32_t entry = (window_id << wnnz_bits) | 1u;
        const size_t offset = encoded.size();
        encoded.resize(offset + sizeof(entry));
        std::memcpy(encoded.data() + offset, &entry, sizeof(entry));
    }

    void
    encode_window_nnzs_flat(bool parallel) {
        const size_t dim_count = this->nr_inner_dims_;
        plists_window_nnzs_.clear();
        plists_window_nnzs_spans_.clear();
        plists_window_nnzs_offsets_.assign(dim_count + 1, 0);
        std::vector<uint8_t> sparse_formats(dim_count, 0);

        auto measure_dim_nnzs = [&](size_t dim_id) {
            size_t nonempty_windows = 0;
            for (size_t wid = 0; wid < nr_windows_; ++wid) {
                nonempty_windows += window_index_plists_sz_spans_[wid][dim_id] != 0;
            }
            const bool use_sparse = nonempty_windows * sizeof(uint32_t) < nr_windows_ * sizeof(uint16_t);
            sparse_formats[dim_id] = use_sparse;
            plists_window_nnzs_offsets_[dim_id + 1] =
                use_sparse ? nonempty_windows * sizeof(uint32_t) : nr_windows_ * sizeof(uint16_t);
        };
        if (parallel) {
            parallel_for(dim_count, measure_dim_nnzs);
        } else {
            for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
                measure_dim_nnzs(dim_id);
            }
        }

        for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
            const size_t encoded_size = plists_window_nnzs_offsets_[dim_id + 1];
            if (encoded_size > std::numeric_limits<size_t>::max() - plists_window_nnzs_offsets_[dim_id]) {
                throw std::overflow_error("SindiInvertedIndex window NNZ encoding exceeds size_t capacity");
            }
            plists_window_nnzs_offsets_[dim_id + 1] = plists_window_nnzs_offsets_[dim_id] + encoded_size;
        }
        plists_window_nnzs_flat_.assign(plists_window_nnzs_offsets_.back(), 0);

        const auto encode_dim_nnzs = [&](size_t dim_id) {
            auto* output = plists_window_nnzs_flat_.data() + plists_window_nnzs_offsets_[dim_id];
            if (sparse_formats[dim_id] != 0) {
                const auto wnnz_bits = 32 - __builtin_clz(window_size_);
                for (size_t wid = 0; wid < nr_windows_; ++wid) {
                    const auto wnnz = window_index_plists_sz_spans_[wid][dim_id];
                    if (wnnz != 0) {
                        const auto packed = (static_cast<uint32_t>(wid) << wnnz_bits) | wnnz;
                        std::memcpy(output, &packed, sizeof(uint32_t));
                        output += sizeof(uint32_t);
                    }
                }
            } else {
                for (size_t wid = 0; wid < nr_windows_; ++wid) {
                    const auto wnnz = window_index_plists_sz_spans_[wid][dim_id];
                    std::memcpy(output, &wnnz, sizeof(uint16_t));
                    output += sizeof(uint16_t);
                }
            }
        };
        if (parallel) {
            parallel_for(dim_count, encode_dim_nnzs);
        } else {
            for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
                encode_dim_nnzs(dim_id);
            }
        }

        plists_wnnzs_fmts_msk_.assign((dim_count + 7) / 8, 0);
        size_t sparse_dim_count = 0;
        for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
            if (sparse_formats[dim_id] != 0) {
                plists_wnnzs_fmts_msk_[dim_id >> 3] |= static_cast<uint8_t>(1u << (dim_id & 0x7));
                ++sparse_dim_count;
            }
        }
        plists_wnnzs_fmts_msk_span_ =
            std::span<const uint8_t>(plists_wnnzs_fmts_msk_.data(), plists_wnnzs_fmts_msk_.size());
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex window NNZ encoding completed: dims=" << dim_count
                           << ", windows=" << nr_windows_ << ", sparse_format_dims=" << sparse_dim_count
                           << ", dense_format_dims=" << (dim_count - sparse_dim_count)
                           << ", encoded_bytes=" << plists_window_nnzs_flat_.size() << ", parallel=" << parallel
                           << ", storage=flat";
    }

    template <typename WindowId>
    void
    encode_window_nnzs_from_postings(std::span<const WindowId> posting_window_ids, bool parallel) {
        static_assert(std::is_unsigned_v<WindowId>);

        const size_t dim_count = this->nr_inner_dims_;
        plists_window_nnzs_.clear();
        plists_window_nnzs_spans_.clear();
        plists_window_nnzs_offsets_.assign(dim_count + 1, 0);
        std::vector<uint8_t> sparse_formats(dim_count, 0);

        // Posting lists are ordered by global row id, so their window ids are non-decreasing. Build the final
        // per-dimension encoding directly from those runs instead of materializing the dense [window][dimension]
        // count matrix used by the incremental build path.
        auto measure_dim_nnzs = [&](size_t dim_id) {
            const size_t begin = plists_dim_offsets_[dim_id];
            const size_t end = plists_dim_offsets_[dim_id + 1];
            size_t nonempty_windows = 0;
            for (size_t offset = begin; offset < end;) {
                const WindowId window_id = posting_window_ids[offset];
                ++nonempty_windows;
                do {
                    ++offset;
                } while (offset < end && posting_window_ids[offset] == window_id);
            }

            const bool use_sparse = nonempty_windows * sizeof(uint32_t) < nr_windows_ * sizeof(uint16_t);
            sparse_formats[dim_id] = use_sparse;
            plists_window_nnzs_offsets_[dim_id + 1] =
                use_sparse ? nonempty_windows * sizeof(uint32_t) : nr_windows_ * sizeof(uint16_t);
        };
        if (parallel) {
            parallel_for(dim_count, measure_dim_nnzs);
        } else {
            for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
                measure_dim_nnzs(dim_id);
            }
        }

        for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
            const size_t encoded_size = plists_window_nnzs_offsets_[dim_id + 1];
            if (encoded_size > std::numeric_limits<size_t>::max() - plists_window_nnzs_offsets_[dim_id]) {
                throw std::overflow_error("SindiInvertedIndex window NNZ encoding exceeds size_t capacity");
            }
            plists_window_nnzs_offsets_[dim_id + 1] = plists_window_nnzs_offsets_[dim_id] + encoded_size;
        }
        plists_window_nnzs_flat_.assign(plists_window_nnzs_offsets_.back(), 0);

        auto encode_dim_nnzs = [&](size_t dim_id) {
            const size_t begin = plists_dim_offsets_[dim_id];
            const size_t end = plists_dim_offsets_[dim_id + 1];
            auto* output = plists_window_nnzs_flat_.data() + plists_window_nnzs_offsets_[dim_id];
            if (sparse_formats[dim_id] != 0) {
                // Sparse format: [wid | wnnz] packed into 32 bits.
                const auto wnnz_bits = 32 - __builtin_clz(window_size_);
                for (size_t offset = begin; offset < end;) {
                    const uint32_t window_id = posting_window_ids[offset];
                    const size_t run_begin = offset;
                    do {
                        ++offset;
                    } while (offset < end && posting_window_ids[offset] == window_id);
                    const auto window_nnz = static_cast<uint32_t>(offset - run_begin);
                    const auto packed = (window_id << wnnz_bits) | window_nnz;
                    std::memcpy(output, &packed, sizeof(uint32_t));
                    output += sizeof(uint32_t);
                }
            } else {
                // Dense format: one uint16_t per window.
                for (size_t offset = begin; offset < end;) {
                    const size_t window_id = posting_window_ids[offset];
                    const size_t run_begin = offset;
                    do {
                        ++offset;
                    } while (offset < end && posting_window_ids[offset] == window_id);
                    const auto window_nnz = static_cast<uint16_t>(offset - run_begin);
                    std::memcpy(output + window_id * sizeof(uint16_t), &window_nnz, sizeof(uint16_t));
                }
            }
        };

        if (parallel) {
            parallel_for(dim_count, encode_dim_nnzs);
        } else {
            for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
                encode_dim_nnzs(dim_id);
            }
        }

        plists_wnnzs_fmts_msk_.assign((dim_count + 7) / 8, 0);
        size_t sparse_dim_count = 0;
        for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
            if (sparse_formats[dim_id] != 0) {
                plists_wnnzs_fmts_msk_[dim_id >> 3] |= static_cast<uint8_t>(1u << (dim_id & 0x7));
                ++sparse_dim_count;
            }
        }
        plists_wnnzs_fmts_msk_span_ =
            std::span<const uint8_t>(plists_wnnzs_fmts_msk_.data(), plists_wnnzs_fmts_msk_.size());
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex window NNZ encoding completed: dims=" << dim_count
                           << ", windows=" << nr_windows_ << ", sparse_format_dims=" << sparse_dim_count
                           << ", dense_format_dims=" << (dim_count - sparse_dim_count)
                           << ", encoded_bytes=" << plists_window_nnzs_flat_.size() << ", parallel=" << parallel
                           << ", source=posting_window_ids, storage=flat";
    }

    void
    append_window_indexes(const SparseRow<DataType>* data, size_t rows) {
        const size_t dim_count = this->nr_inner_dims_;
        if (packed_) {
            growing_packed_lists_.resize(dim_count);
        } else {
            total_plists_ids_.resize(dim_count);
            total_plists_vals_.resize(dim_count);
            total_plists_ids_spans_.resize(dim_count);
            total_plists_vals_spans_.resize(dim_count);
        }

        plists_dim_offsets_.resize(dim_count + 1, 0);

        nr_windows_ = (this->nr_rows_ + rows + window_size_ - 1) / window_size_;
        const size_t old_dim_count = plists_window_nnzs_.size();
        plists_window_nnzs_.resize(dim_count);
        plists_window_nnzs_spans_.resize(dim_count);
        if (refine_) {
            refinement_seek_.resize(dim_count);
        }
        plists_wnnzs_fmts_msk_.resize((dim_count + 7) / 8, 0);
        for (size_t dim_id = old_dim_count; dim_id < dim_count; ++dim_id) {
            plists_wnnzs_fmts_msk_[dim_id >> 3] |= static_cast<uint8_t>(1u << (dim_id & 0x7));
        }
        std::vector<uint8_t> touched_dims(dim_count, 0);

        for (size_t vecid = 0; vecid < rows; ++vecid) {
            const uint32_t global_vecid = static_cast<uint32_t>(this->nr_rows_ + vecid);
            const uint32_t widx = global_vecid / window_size_;
            const uint16_t local_id = static_cast<uint16_t>(global_vecid % window_size_);
            for (size_t j = 0; j < data[vecid].size(); ++j) {
                auto [dim, val] = data[vecid][j];
                if (std::abs(val) < std::numeric_limits<DataType>::epsilon()) {
                    continue;
                }
                auto inner_dim = this->dim_map_.lookup(dim);
                if (!inner_dim.has_value()) {
                    throw std::runtime_error("unexpected vector dimension in SindiInvertedIndex");
                }
                auto dim_id = inner_dim.value();
                if (packed_) {
                    growing_packed_lists_[dim_id].append(local_id, sindi::encode_e5m7(knowhere::fp16(val)));
                } else {
                    total_plists_ids_[dim_id].push_back(local_id);
                    total_plists_vals_[dim_id].push_back(quantize_value(val));
                }
                append_encoded_window_nnz(dim_id, widx);
                touched_dims[dim_id] = 1;
            }
        }

        // Update global posting list spans, and record posting list offsets for each dim
        uint32_t total_postings = 0;
        for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
            plists_dim_offsets_[dim_id] = total_postings;
            if (packed_) {
                total_postings += growing_packed_lists_[dim_id].count;
            } else {
                total_plists_ids_spans_[dim_id] = total_plists_ids_[dim_id];
                total_plists_vals_spans_[dim_id] = total_plists_vals_[dim_id];
                total_postings += total_plists_ids_[dim_id].size();
            }
        }
        packed_ready_ = packed_;
        plists_dim_offsets_[dim_count] = total_postings;
        plists_dim_offsets_span_ = std::span<const uint32_t>(plists_dim_offsets_.data(), plists_dim_offsets_.size());

        for (size_t dim_id = 0; dim_id < dim_count; ++dim_id) {
            if (touched_dims[dim_id]) {
                const auto& encoded = plists_window_nnzs_[dim_id];
                plists_window_nnzs_spans_[dim_id] = std::span<const uint8_t>(encoded.data(), encoded.size());
            }
        }
        plists_wnnzs_fmts_msk_span_ =
            std::span<const uint8_t>(plists_wnnzs_fmts_msk_.data(), plists_wnnzs_fmts_msk_.size());
    }

    template <typename WindowId>
    void
    build_window_indexes_parallel_posting_window_ids(const SparseRow<DataType>* data, size_t rows,
                                                     PostingBuildPlan& posting_plan) {
        const size_t dim_count = this->nr_inner_dims_;
        const size_t total_postings = posting_plan.total_postings();
        std::vector<WindowId> posting_window_ids(total_postings);

        const size_t concurrency = posting_plan.cursors_by_worker.size();
        std::vector<std::vector<Bm25U8Overflow>> bm25_u8_overflows_by_worker;
        if constexpr (is_bm25_u8) {
            bm25_u8_overflows_by_worker.resize(concurrency);
        }
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex filling preallocated postings: total_postings=" << total_postings
                           << ", posting_bytes=" << (total_postings * (sizeof(uint16_t) + sizeof(QuantType)))
                           << ", posting_window_id_bytes=" << (total_postings * sizeof(WindowId))
                           << ", workers=" << concurrency;

        parallel_for_workers(concurrency, [&](size_t worker_id) {
            const auto [begin, end] = get_worker_row_range(rows, worker_id, concurrency);
            auto& worker_cursors = posting_plan.cursors_by_worker[worker_id];
            for (size_t row_id = begin; row_id < end; ++row_id) {
                const size_t window_id = row_id / window_size_;
                const auto local_id = static_cast<uint16_t>(row_id % window_size_);
                for (size_t j = 0; j < data[row_id].size(); ++j) {
                    const auto [dim, val] = data[row_id][j];
                    if (std::abs(val) < std::numeric_limits<DataType>::epsilon()) {
                        continue;
                    }
                    const auto inner_dim = this->dim_map_.lookup_trusted(dim);
                    const auto worker_offset = worker_cursors[inner_dim]++;
                    const size_t absolute_posting_offset =
                        posting_plan.cursor_mode == WorkerCursorMode::Absolute
                            ? worker_offset
                            : posting_plan.posting_offsets[inner_dim] + worker_offset;
                    total_plists_ids_flat_[absolute_posting_offset] = local_id;
                    store_sealed_value(absolute_posting_offset, val);
                    if constexpr (is_bm25_u8) {
                        const uint16_t overflow_value = bm25_u16_value(val);
                        if (overflow_value > 255) {
                            bm25_u8_overflows_by_worker[worker_id].push_back(
                                {static_cast<uint32_t>(absolute_posting_offset), overflow_value});
                        }
                    }
                    posting_window_ids[absolute_posting_offset] = static_cast<WindowId>(window_id);
                }
            }
        });
        finalize_sealed_bm25_u8_overflows(bm25_u8_overflows_by_worker);
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex preallocated postings filled: total_postings=" << total_postings;

        // The write cursors and size_t offsets are build-only. The compact uint32_t offsets retained by the index
        // are sufficient after all workers have filled their disjoint posting ranges.
        WorkerPostingCursors{}.swap(posting_plan.cursors_by_worker);
        std::vector<size_t>{}.swap(posting_plan.posting_offsets);

        max_scores_per_dim_.assign(dim_count, 0.0f);
        float bm25_p1 = 0.0f;
        float bm25_p2 = 0.0f;
        float bm25_p3 = 0.0f;
        if constexpr (is_bm25) {
            const auto& cfg = this->build_scorer_->config();
            bm25_p1 = cfg.scorer_params.bm25.k1 + 1.0f;
            bm25_p2 = cfg.scorer_params.bm25.k1 * (1.0f - cfg.scorer_params.bm25.b);
            bm25_p3 = cfg.scorer_params.bm25.k1 * cfg.scorer_params.bm25.b / cfg.scorer_params.bm25.avgdl;
        }

        parallel_for(dim_count, [&](size_t dim_id) {
            const size_t begin = plists_dim_offsets_[dim_id];
            const size_t end = plists_dim_offsets_[dim_id + 1];

            float max_score = 0.0f;
            if constexpr (is_ip) {
                for (size_t offset = begin; offset < end; ++offset) {
                    const float value = std::abs(static_cast<float>(total_plists_vals_flat_[offset]));
                    max_score = std::max(max_score, value);
                }
            } else {
                auto [overflow_cursor, overflow_end] = bm25_u8_overflow_range(begin, end);
                for (size_t offset = begin; offset < end; ++offset) {
                    const uint32_t global_id = static_cast<uint32_t>(posting_window_ids[offset]) * window_size_ +
                                               total_plists_ids_flat_[offset];
                    const float value =
                        bm25_posting_value(offset, total_plists_vals_flat_[offset], overflow_cursor, overflow_end);
                    const float dl = row_sums_[global_id];
                    max_score = std::max(max_score, bm25_p1 * value / (value + bm25_p2 + bm25_p3 * dl));
                }
            }
            max_scores_per_dim_[dim_id] = max_score;
        });
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex posting lists materialized: dims=" << dim_count
                           << ", total_postings=" << total_postings << ", windows=" << nr_windows_;

        plists_dim_offsets_span_ = std::span<const uint32_t>(plists_dim_offsets_.data(), plists_dim_offsets_.size());
        max_scores_per_dim_span_ = std::span<const float>(max_scores_per_dim_.data(), max_scores_per_dim_.size());

        encode_window_nnzs_from_postings<WindowId>(posting_window_ids, /*parallel=*/true);
    }

    void
    build_window_indexes_parallel_dense_window_counts(const SparseRow<DataType>* data, size_t rows,
                                                      PostingBuildPlan& posting_plan) {
        const size_t dim_count = this->nr_inner_dims_;
        const size_t total_postings = posting_plan.total_postings();
        window_index_plists_sz_.assign(nr_windows_, std::vector<uint16_t>(dim_count, 0));
        window_index_plists_sz_spans_.resize(nr_windows_);

        const size_t concurrency = posting_plan.cursors_by_worker.size();
        std::vector<std::vector<Bm25U8Overflow>> bm25_u8_overflows_by_worker;
        if constexpr (is_bm25_u8) {
            bm25_u8_overflows_by_worker.resize(concurrency);
        }
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex filling preallocated postings: total_postings=" << total_postings
                           << ", posting_bytes=" << (total_postings * (sizeof(uint16_t) + sizeof(QuantType)))
                           << ", dense_window_count_bytes="
                           << (static_cast<size_t>(nr_windows_) * dim_count * sizeof(uint16_t))
                           << ", workers=" << concurrency;

        parallel_for_workers(concurrency, [&](size_t worker_id) {
            const auto [begin, end] = get_worker_row_range(rows, worker_id, concurrency);
            auto& worker_cursors = posting_plan.cursors_by_worker[worker_id];
            for (size_t row_id = begin; row_id < end; ++row_id) {
                const size_t window_id = row_id / window_size_;
                const auto local_id = static_cast<uint16_t>(row_id % window_size_);
                for (size_t j = 0; j < data[row_id].size(); ++j) {
                    const auto [dim, val] = data[row_id][j];
                    if (std::abs(val) < std::numeric_limits<DataType>::epsilon()) {
                        continue;
                    }
                    const auto inner_dim = this->dim_map_.lookup_trusted(dim);
                    const auto worker_offset = worker_cursors[inner_dim]++;
                    const size_t absolute_posting_offset =
                        posting_plan.cursor_mode == WorkerCursorMode::Absolute
                            ? worker_offset
                            : posting_plan.posting_offsets[inner_dim] + worker_offset;
                    total_plists_ids_flat_[absolute_posting_offset] = local_id;
                    store_sealed_value(absolute_posting_offset, val);
                    if constexpr (is_bm25_u8) {
                        const uint16_t overflow_value = bm25_u16_value(val);
                        if (overflow_value > 255) {
                            bm25_u8_overflows_by_worker[worker_id].push_back(
                                {static_cast<uint32_t>(absolute_posting_offset), overflow_value});
                        }
                    }
                    std::atomic_ref<uint16_t>(window_index_plists_sz_[window_id][inner_dim])
                        .fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        finalize_sealed_bm25_u8_overflows(bm25_u8_overflows_by_worker);
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex preallocated postings filled: total_postings=" << total_postings;

        WorkerPostingCursors{}.swap(posting_plan.cursors_by_worker);
        std::vector<size_t>{}.swap(posting_plan.posting_offsets);

        max_scores_per_dim_.assign(dim_count, 0.0f);
        float bm25_p1 = 0.0f;
        float bm25_p2 = 0.0f;
        float bm25_p3 = 0.0f;
        if constexpr (is_bm25) {
            const auto& cfg = this->build_scorer_->config();
            bm25_p1 = cfg.scorer_params.bm25.k1 + 1.0f;
            bm25_p2 = cfg.scorer_params.bm25.k1 * (1.0f - cfg.scorer_params.bm25.b);
            bm25_p3 = cfg.scorer_params.bm25.k1 * cfg.scorer_params.bm25.b / cfg.scorer_params.bm25.avgdl;
        }

        parallel_for(dim_count, [&](size_t dim_id) {
            const size_t begin = plists_dim_offsets_[dim_id];
            const size_t end = plists_dim_offsets_[dim_id + 1];

            float max_score = 0.0f;
            if constexpr (is_ip) {
                for (size_t offset = begin; offset < end; ++offset) {
                    const float value = std::abs(static_cast<float>(total_plists_vals_flat_[offset]));
                    max_score = std::max(max_score, value);
                }
            } else {
                auto [overflow_cursor, overflow_end] = bm25_u8_overflow_range(begin, end);
                size_t posting_offset = 0;
                for (size_t window_id = 0; window_id < nr_windows_; ++window_id) {
                    const size_t window_nnz = window_index_plists_sz_[window_id][dim_id];
                    for (size_t i = 0; i < window_nnz; ++i, ++posting_offset) {
                        const size_t offset = begin + posting_offset;
                        const uint32_t global_id = window_id * window_size_ + total_plists_ids_flat_[offset];
                        const float value =
                            bm25_posting_value(offset, total_plists_vals_flat_[offset], overflow_cursor, overflow_end);
                        const float dl = row_sums_[global_id];
                        max_score = std::max(max_score, bm25_p1 * value / (value + bm25_p2 + bm25_p3 * dl));
                    }
                }
                assert(posting_offset == end - begin);
            }
            max_scores_per_dim_[dim_id] = max_score;
        });
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex posting lists materialized: dims=" << dim_count
                           << ", total_postings=" << total_postings << ", windows=" << nr_windows_;

        plists_dim_offsets_span_ = std::span<const uint32_t>(plists_dim_offsets_.data(), plists_dim_offsets_.size());
        max_scores_per_dim_span_ = std::span<const float>(max_scores_per_dim_.data(), max_scores_per_dim_.size());

        for (size_t wid = 0; wid < nr_windows_; ++wid) {
            window_index_plists_sz_spans_[wid] =
                std::span<const uint16_t>(window_index_plists_sz_[wid].data(), window_index_plists_sz_[wid].size());
        }
        encode_window_nnzs_flat(/*parallel=*/true);

        // The sealed query and serialization paths only use the encoded counts. Keep the dense matrix solely as a
        // build-time alternative when it is smaller than one window id per posting.
        window_index_plists_sz_spans_.clear();
        window_index_plists_sz_spans_.shrink_to_fit();
        window_index_plists_sz_.clear();
        window_index_plists_sz_.shrink_to_fit();
    }

    void
    build_window_indexes_parallel(const SparseRow<DataType>* data, size_t rows, PostingBuildPlan posting_plan) {
        const size_t dim_count = this->nr_inner_dims_;
        const size_t total_postings = posting_plan.total_postings();
        if (total_postings > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("SindiInvertedIndex posting count exceeds uint32_t offset capacity");
        }

        total_plists_ids_.clear();
        total_plists_vals_.clear();
        total_plists_ids_spans_.clear();
        total_plists_vals_spans_.clear();
        total_plists_ids_flat_.resize(total_postings);
        total_plists_vals_flat_.resize(total_postings);
        total_plists_ids_flat_span_ =
            std::span<const uint16_t>(total_plists_ids_flat_.data(), total_plists_ids_flat_.size());
        total_plists_vals_flat_span_ =
            std::span<const QuantType>(total_plists_vals_flat_.data(), total_plists_vals_flat_.size());
        plists_dim_offsets_.resize(dim_count + 1);
        std::transform(posting_plan.posting_offsets.begin(), posting_plan.posting_offsets.end(),
                       plists_dim_offsets_.begin(), [](size_t offset) { return static_cast<uint32_t>(offset); });

        nr_windows_ = (rows + window_size_ - 1) / window_size_;
        size_t window_id_bytes = sizeof(uint32_t);
        if (nr_windows_ <= static_cast<size_t>(std::numeric_limits<uint8_t>::max()) + 1) {
            window_id_bytes = sizeof(uint8_t);
        } else if (nr_windows_ <= static_cast<size_t>(std::numeric_limits<uint16_t>::max()) + 1) {
            window_id_bytes = sizeof(uint16_t);
        }
        const auto saturating_multiply = [](size_t lhs, size_t rhs) {
            return lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs ? std::numeric_limits<size_t>::max()
                                                                              : lhs * rhs;
        };
        const size_t dense_window_count_bytes =
            saturating_multiply(saturating_multiply(static_cast<size_t>(nr_windows_), dim_count), sizeof(uint16_t));
        const size_t posting_window_id_bytes = saturating_multiply(total_postings, window_id_bytes);
        const bool use_posting_window_ids = posting_window_id_bytes <= dense_window_count_bytes;
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex window count build strategy: strategy="
                           << (use_posting_window_ids ? "posting_window_ids" : "dense_window_counts")
                           << ", posting_window_id_bytes=" << posting_window_id_bytes
                           << ", dense_window_count_bytes=" << dense_window_count_bytes;

        if (!use_posting_window_ids) {
            build_window_indexes_parallel_dense_window_counts(data, rows, posting_plan);
        } else if (window_id_bytes == sizeof(uint8_t)) {
            build_window_indexes_parallel_posting_window_ids<uint8_t>(data, rows, posting_plan);
        } else if (window_id_bytes == sizeof(uint16_t)) {
            build_window_indexes_parallel_posting_window_ids<uint16_t>(data, rows, posting_plan);
        } else {
            build_window_indexes_parallel_posting_window_ids<uint32_t>(data, rows, posting_plan);
        }
    }

    Status
    add(const SparseRow<DataType>* data, size_t rows, int64_t dim) override {
        if constexpr (!AllowIncremental) {
            if (doc_reorder_ && this->nr_rows_ == 0 && rows > 0) {
                return add_reordered(data, rows, dim);
            }
        }
        return add_rows(data, rows, dim);
    }

    // Builds the sealed index over a document permutation. Postings, values and row sums are
    // those of the permuted rows; doc_order_ids_ maps internal ids back to the caller's row ids.
    Status
    add_reordered(const SparseRow<DataType>* data, size_t rows, int64_t dim) {
        if (rows > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return Status::invalid_args;
        }
        const auto start = std::chrono::steady_clock::now();
        reorder::BpKmeansStats stats;
        const auto order = reorder::bp_kmeans_order(data, rows, doc_reorder_options_, &stats);
        LOG_KNOWHERE_INFO_ << "SindiInvertedIndex BP_kmeans order: rows=" << rows << ", features=" << stats.features
                           << ", feature_postings=" << stats.feature_postings
                           << ", reordered_docs=" << stats.reordered_docs << ", swaps=" << stats.swaps << ", seconds="
                           << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        bool identity = true;
        for (size_t i = 0; i < rows && identity; ++i) {
            identity = order[i] == i;
        }
        if (identity) {
            return add_rows(data, rows, dim);
        }

        // Non-owning views of the caller's rows in the new order.
        std::vector<SparseRow<DataType>> views;
        views.reserve(rows);
        for (const auto old_id : order) {
            auto* row_data = static_cast<uint8_t*>(const_cast<void*>(data[old_id].data()));
            views.emplace_back(data[old_id].size(), row_data, false);
        }
        const auto status = add_rows(views.data(), rows, dim);
        if (status != Status::success) {
            return status;
        }
        const std::vector<int32_t> ids(order.begin(), order.end());
        doc_order_ids_.Set(ids.data(), ids.size());
        doc_order_span_ = {doc_order_ids_.data(), doc_order_ids_.size()};
        return status;
    }

    Status
    add_rows(const SparseRow<DataType>* data, size_t rows, int64_t dim) {
        if constexpr (!AllowIncremental) {
            if (this->nr_rows_ != 0) {
                return Status::not_implemented;
            }
        }

        if (packed_ && rows > uint64_t(std::numeric_limits<uint32_t>::max()) - this->nr_rows_) {
            return Status::invalid_args;
        }
        if constexpr (!is_ip) {
            if (refine_)
                return Status::invalid_args;
        }

        if (h2_) {
            clear_h2();
            if (!valid_h2_scorer()) {
                return Status::invalid_args;
            }
        }

        const auto validate_coordinate = [&](const SparseRow<DataType>& row, size_t j) {
            const auto [dimension, value] = row[j];
            if (!std::isfinite(value) || value < 0 || (j != 0 && row[j - 1].id >= dimension))
                return false;
            if constexpr (is_ip) {
                if (!std::isfinite(static_cast<float>(knowhere::fp16(value))))
                    return false;
            }
            if constexpr (is_bm25) {
                if (value > 65535 || std::floor(value) != value)
                    return false;
            }
            if (packed_ && std::signbit(value))
                return false;
            return true;
        };

        RowScanResult row_scan;
        if constexpr (!AllowIncremental) {
            // Validate even zero/tiny coordinates before skipping them. A failed
            // worker or an excessive total must not mutate the index's dimension map.
            if (refine_ || packed_ || h2_) {
                row_scan = scan_rows_for_build(
                    data, rows, nullptr, nullptr, validate_coordinate,
                    packed_ ? std::numeric_limits<uint32_t>::max() : std::numeric_limits<size_t>::max());
            } else {
                row_scan = scan_rows_for_build(data, rows);
            }
            if (!row_scan.valid)
                return Status::invalid_args;
        } else if (refine_ || packed_) {
            uint64_t postings = plists_dim_offsets_span_.empty() ? 0 : plists_dim_offsets_span_.back();
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < data[i].size(); ++j) {
                    if (!validate_coordinate(data[i], j))
                        return Status::invalid_args;
                    if (packed_ && std::abs(data[i][j].val) >= std::numeric_limits<DataType>::epsilon() &&
                        ++postings > std::numeric_limits<uint32_t>::max())
                        return Status::invalid_args;
                }
            }
        }

        const size_t old_nr_rows = this->nr_rows_;
        this->max_dim_ = std::max(this->max_dim_, static_cast<uint32_t>(dim));
        if (!AllowIncremental || old_nr_rows == 0) {
            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex build started: rows=" << rows << ", existing_rows=" << old_nr_rows
                               << ", max_dim=" << this->max_dim_ << ", window_size=" << window_size_
                               << ", metric=" << (is_ip ? "IP" : "BM25") << ", incremental=" << AllowIncremental;
        }

        if constexpr (AllowIncremental) {
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < data[i].size(); ++j) {
                    const auto [dim, val] = data[i][j];
                    if (std::abs(val) < std::numeric_limits<DataType>::epsilon()) {
                        continue;
                    }
                    this->dim_map_.append_legacy_entry(dim);
                }
            }
            this->nr_inner_dims_ = this->dim_map_.size();
        } else {
            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex row scan completed: external_dims="
                               << row_scan.external_dims.size();
            this->dim_map_.build_from_external_dims(row_scan.external_dims);
            this->nr_inner_dims_ = this->dim_map_.size();
            DimensionSet{}.swap(row_scan.external_dims);
            auto posting_plan = prepare_posting_build_plan(std::move(row_scan.posting_counts_by_worker), this->dim_map_,
                                                           this->nr_inner_dims_);
            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex posting plan completed: inner_dims=" << this->nr_inner_dims_
                               << ", total_postings=" << posting_plan.total_postings();

            if constexpr (is_bm25) {
                row_sums_.resize(rows);
                parallel_for(rows, [&](size_t i) {
                    float row_sum = 0.0f;
                    for (size_t j = 0; j < data[i].size(); ++j) {
                        const auto value = std::abs(data[i][j].val);
                        if (value >= std::numeric_limits<DataType>::epsilon()) {
                            row_sum += static_cast<float>(value);
                        }
                    }
                    row_sums_[i] = row_sum;
                });
                row_sums_span_ = std::span<const float>(row_sums_.data(), row_sums_.size());
            }

            build_window_indexes_parallel(data, rows, std::move(posting_plan));

            this->nr_rows_ = rows;
            if (packed_)
                pack_postings();

            if (h2_) {
                build_h2();
            } else if (refine_) {
                rebuild_refinement_seek();
            }
            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex build completed: rows=" << this->nr_rows_
                               << ", inner_dims=" << this->nr_inner_dims_ << ", windows=" << nr_windows_
                               << ", index_bytes=" << size();
            return Status::success;
        }

        // Incremental mode retains the append-oriented representation and update path.
        append_window_indexes(data, rows);
        this->nr_rows_ += rows;

        // Compute row sums for BM25 support.
        if constexpr (is_bm25) {
            row_sums_.reserve(row_sums_.size() + rows);
            for (size_t i = 0; i < rows; ++i) {
                float row_sum = 0.0f;
                for (size_t j = 0; j < data[i].size(); ++j) {
                    const auto [dim, val] = data[i][j];
                    const auto abs_val = std::abs(val);
                    if (abs_val < std::numeric_limits<DataType>::epsilon()) {
                        continue;
                    }
                    row_sum += static_cast<float>(abs_val);
                }
                row_sums_.push_back(row_sum);
            }
            row_sums_span_ = std::span<const float>(row_sums_.data(), row_sums_.size());
        }

        // Incrementally update max score per dimension for early termination optimization.
        // For IP: max_score = max(abs(val)) across quantized postings.
        // For BM25: max_score = max((k1+1)*tf / (tf + k1*(1-b+b*dl/avgdl))) across postings.
        max_scores_per_dim_.resize(this->nr_inner_dims_);
        if constexpr (is_ip) {
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < data[i].size(); ++j) {
                    const auto [dim, val] = data[i][j];
                    const auto abs_val = std::abs(val);
                    if (abs_val < std::numeric_limits<DataType>::epsilon()) {
                        continue;
                    }
                    auto inner_dim = this->dim_map_.lookup(dim);
                    if (!inner_dim.has_value()) {
                        continue;
                    }
                    const auto dim_id = inner_dim.value();
                    const float represented = packed_ ? static_cast<float>(quantize_value(val)) : abs_val;
                    max_scores_per_dim_[dim_id] = std::max(max_scores_per_dim_[dim_id], represented);
                }
            }
        } else {
            // BM25 scoring: compute exact max BM25 score per dimension
            // For each posting, compute: (k1+1)*tf / (tf + k1*(1-b+b*dl/avgdl))
            // using the actual document length (dl) from row_sums
            const auto& cfg = this->build_scorer_->config();
            const float k1 = cfg.scorer_params.bm25.k1;
            const float b = cfg.scorer_params.bm25.b;
            const float avgdl = cfg.scorer_params.bm25.avgdl;
            const float p1 = k1 + 1.0f;
            const float p2 = k1 * (1.0f - b);
            const float p3 = k1 * b / avgdl;

            for (size_t i = 0; i < rows; ++i) {
                const size_t global_docid = old_nr_rows + i;
                const float dl = row_sums_span_[global_docid];
                for (size_t j = 0; j < data[i].size(); ++j) {
                    const auto [dim, val] = data[i][j];
                    const auto abs_val = std::abs(val);
                    if (abs_val < std::numeric_limits<DataType>::epsilon()) {
                        continue;
                    }
                    auto inner_dim = this->dim_map_.lookup(dim);
                    if (!inner_dim.has_value()) {
                        continue;
                    }
                    const auto dim_id = inner_dim.value();
                    const float tf = static_cast<float>(bm25_u16_value(abs_val));
                    const float bm25_score = p1 * tf / (tf + p2 + p3 * dl);
                    if (bm25_score > max_scores_per_dim_[dim_id]) {
                        max_scores_per_dim_[dim_id] = bm25_score;
                    }
                }
            }
        }
        max_scores_per_dim_span_ = std::span<const float>(max_scores_per_dim_.data(), max_scores_per_dim_.size());

        // Growing refinement seeks were updated alongside the appended window counts.
        if (old_nr_rows == 0) {
            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex incremental build completed: rows=" << this->nr_rows_
                               << ", inner_dims=" << this->nr_inner_dims_ << ", windows=" << nr_windows_
                               << ", index_bytes=" << size();
        }

        return Status::success;
    }

    [[nodiscard]] Status
    build_from_raw_data(MemoryIOReader& reader, bool enable_mmap, const std::string& backed_filename) override {
        return Status::not_implemented;
    }

    [[nodiscard]] Status
    serialize(MemoryIOWriter& writer) const override {
        if constexpr (AllowIncremental) {
            LOG_KNOWHERE_ERROR_ << "SindiInvertedIndex incremental mode does not support serialize";
            return Status::not_implemented;
        }

        if constexpr (!AllowIncremental) {
            if (h2_ && !h2_ready_) {
                return Status::invalid_args;
            }
            writer.write(&kInvertedIndexFileFormatVersion, sizeof(uint32_t));
            writer.write(&this->nr_rows_, sizeof(uint32_t));
            writer.write(&this->max_dim_, sizeof(uint32_t));
            writer.write(&this->nr_inner_dims_, sizeof(uint32_t));
            const auto quant_type = packed_ ? packed_quant_type() : posting_quant_type<QuantType>();
            writer.write(&quant_type, sizeof(quant_type));
            const std::array<uint8_t, kInvertedIndexHeaderReservedBytes> reserved{};
            writer.write(reserved.data(), reserved.size());

            const bool has_row_sums = !row_sums_span_.empty();
            const bool has_bm25_u8_overflows = !bm25_u8_overflow_offsets_span_.empty();
            const auto dim_map_storage = legacy_dim_map_mphf_trailer_workaround_ ? DimMapMphfStorage::LegacyTrailer
                                                                                 : DimMapMphfStorage::SeparateSection;

            uint32_t nr_sections = 3;  // base sections: inverted index, dim map and max scores per dim
            if (this->dim_map_.has_mphf_section(dim_map_storage)) {
                nr_sections += 1;
            }
            if (has_row_sums) {
                nr_sections += 1;
            }
            if (has_bm25_u8_overflows) {
                nr_sections += 1;
            }
            if (refine_) {
                nr_sections += 1;
            }
            const bool has_doc_order = !doc_order_span_.empty();
            if (has_doc_order) {
                nr_sections += 1;
            }

            if (h2_) {
                ++nr_sections;
            }

            writer.write(&nr_sections, sizeof(uint32_t));

            const size_t nr_dims = this->nr_inner_dims_;

            std::vector<InvertedIndexSectionHeader> section_headers(nr_sections);
            uint64_t used_offset = first_section_offset(nr_sections);
            section_headers[0].type = InvertedIndexSectionType::POSTING_LISTS;
            section_headers[0].size = [&, this]() -> uint64_t {
                size_t res = posting_header_bytes();

                const size_t mask_sz = (nr_dims + 7) / 8;
                res += mask_sz * sizeof(uint8_t);

                for (size_t dimid = 0; dimid < nr_dims; ++dimid) {
                    const auto nnz_span = encoded_window_nnzs(dimid);
                    res += sizeof(uint32_t);
                    res += nnz_span.size();
                }

                res += sizeof(uint32_t) * (nr_dims + 1);

                if (nr_windows_ == 0) {
                    return res;
                }

                auto total_postings = plists_dim_offsets_span_[nr_dims];
                res += packed_ ? packed_payload_bytes(total_postings)
                               : total_postings * (sizeof(uint16_t) + sizeof(QuantType));

                return res;
            }();
            assign_section_offset(section_headers[0], used_offset);

            section_headers[1].type = InvertedIndexSectionType::DIM_MAP_REVERSE;
            section_headers[1].size = this->dim_map_.reverse_section_size(dim_map_storage);
            assign_section_offset(section_headers[1], used_offset);

            size_t curr_section_idx = 2;
            if (this->dim_map_.has_mphf_section(dim_map_storage)) {
                section_headers[curr_section_idx].type = InvertedIndexSectionType::DIM_MAP_MPHF;
                section_headers[curr_section_idx].size = this->dim_map_.mphf_section_size(dim_map_storage);
                assign_section_offset(section_headers[curr_section_idx], used_offset);
                curr_section_idx++;
            }

            section_headers[curr_section_idx].type = InvertedIndexSectionType::MAX_SCORES_PER_DIM;
            section_headers[curr_section_idx].size = sizeof(float) * this->nr_inner_dims_;
            assign_section_offset(section_headers[curr_section_idx], used_offset);
            curr_section_idx++;

            if (has_bm25_u8_overflows) {
                section_headers[curr_section_idx].type = InvertedIndexSectionType::BM25_U8_OVERFLOWS;
                section_headers[curr_section_idx].size =
                    sizeof(uint32_t) + bm25_u8_overflow_offsets_span_.size() * (sizeof(uint32_t) + sizeof(uint16_t));
                assign_section_offset(section_headers[curr_section_idx], used_offset);
                curr_section_idx++;
            }

            if (has_row_sums) {
                section_headers[curr_section_idx].type = InvertedIndexSectionType::ROW_SUMS;
                section_headers[curr_section_idx].size = sizeof(float) * this->nr_rows_;
                assign_section_offset(section_headers[curr_section_idx], used_offset);
                curr_section_idx++;
            }

            if (refine_) {
                auto& section = section_headers[curr_section_idx++];
                section.type = InvertedIndexSectionType::SINDI_REFINEMENT;
                section.size = 3 * sizeof(uint32_t);
                assign_section_offset(section, used_offset);
            }

            if (has_doc_order) {
                auto& section = section_headers[curr_section_idx++];
                section.type = InvertedIndexSectionType::SINDI_DOC_ORDER;
                section.size = (doc_order_public_ ? kPublicIdHeaderBytes : kDocOrderHeaderBytes) +
                               sizeof(int32_t) * doc_order_span_.size();
                assign_section_offset(section, used_offset);
            }

            if (h2_) {
                auto& section = section_headers[curr_section_idx++];
                section.type = InvertedIndexSectionType::SINDI_H2;
                section.size = kH2HeaderBytes + h2_summary_bytes();
                assign_section_offset(section, used_offset);
            }

            assert(curr_section_idx == nr_sections);

            writer.write(section_headers.data(), sizeof(InvertedIndexSectionHeader), nr_sections);

            const auto encoding = packed_ ? packed_encoding() : InvertedIndexEncoding::FIXED_DOCID_WINDOWS;
            uint32_t index_encoding_type = static_cast<uint32_t>(encoding);
            if (has_doc_order) {
                index_encoding_type |=
                    static_cast<uint32_t>(doc_order_public_ ? SindiDocOrder::PublicIds : SindiDocOrder::CompactIds);
            }
            write_padding_until(writer, section_headers[0].offset);
            writer.write(&index_encoding_type, sizeof(uint32_t));
            writer.write(&this->window_size_, sizeof(uint32_t));
            writer.write(&this->nr_windows_, sizeof(uint32_t));
            if (packed_) {
                // Version 1: explicit ID layout and independent quantization identity.
                const uint32_t descriptor[] = {1, packed_id_layout(), static_cast<uint32_t>(packed_quant_type())};
                writer.write(descriptor, sizeof(descriptor));
                if constexpr (is_bm25) {
                    const auto& cfg = this->build_scorer_->config().scorer_params.bm25;
                    writer.write(lut_.decode.data(), lut_.decode.size());
                    writer.write(lut_.ends.data(), lut_.ends.size());
                    const float params[] = {cfg.k1, cfg.b, cfg.avgdl};
                    writer.write(params, sizeof(params));
                }
            }

            // write plists_woffsets_formats_mask and plists_window_nnzs
            writer.write(plists_wnnzs_fmts_msk_span_.data(), sizeof(uint8_t), plists_wnnzs_fmts_msk_span_.size());
            for (size_t dimid = 0; dimid < nr_dims; ++dimid) {
                const auto span = encoded_window_nnzs(dimid);
                uint32_t span_sz = static_cast<uint32_t>(span.size());
                writer.write(&span_sz, sizeof(uint32_t));
                writer.write(span.data(), sizeof(uint8_t), span.size());
            }

            // write plists_dim_offsets
            writer.write(plists_dim_offsets_span_.data(), sizeof(uint32_t), plists_dim_offsets_span_.size());

            // write total_plists_ids / vals per dim, concatenated
            if (packed_) {
                writer.write(packed_ids_span_.data(), packed_ids_span_.size());
                writer.write(packed_vals_span_.data(), packed_vals_span_.size());
            } else if (nr_windows_ > 0 && nr_dims > 0) {
                // ids
                for (size_t dim_id = 0; dim_id < nr_dims; ++dim_id) {
                    const auto ids = posting_ids(dim_id);
                    writer.write(ids.data(), sizeof(uint16_t), ids.size());
                }
                // vals
                for (size_t dim_id = 0; dim_id < nr_dims; ++dim_id) {
                    const auto vals = posting_vals(dim_id);
                    writer.write(vals.data(), sizeof(QuantType), vals.size());
                }
            }

            write_padding_until(writer, section_headers[1].offset);
            this->dim_map_.write_reverse_section(writer, dim_map_storage);

            curr_section_idx = 2;
            if (this->dim_map_.has_mphf_section(dim_map_storage)) {
                write_padding_until(writer, section_headers[curr_section_idx].offset);
                this->dim_map_.write_mphf_section(writer, dim_map_storage);
                curr_section_idx++;
            }

            write_padding_until(writer, section_headers[curr_section_idx].offset);
            writer.write(max_scores_per_dim_span_.data(), sizeof(float), max_scores_per_dim_span_.size());
            curr_section_idx++;

            if (has_bm25_u8_overflows) {
                write_padding_until(writer, section_headers[curr_section_idx].offset);
                const auto overflow_count = static_cast<uint32_t>(bm25_u8_overflow_offsets_span_.size());
                writer.write(&overflow_count, sizeof(uint32_t));
                writer.write(bm25_u8_overflow_offsets_span_.data(), sizeof(uint32_t), overflow_count);
                writer.write(bm25_u8_overflow_values_span_.data(), sizeof(uint16_t), overflow_count);
                curr_section_idx++;
            }

            if (has_row_sums) {
                write_padding_until(writer, section_headers[curr_section_idx].offset);
                writer.write(row_sums_span_.data(), sizeof(float), row_sums_span_.size());
                curr_section_idx++;
            }

            if (refine_) {
                write_padding_until(writer, section_headers[curr_section_idx].offset);
                // Section version 1; independent ID layout (U16=1) and value codec.
                const uint32_t metadata[] = {
                    1, packed_ ? 2u : 1u,
                    static_cast<uint32_t>(packed_ ? InvertedIndexQuantType::IP_E5M7 : InvertedIndexQuantType::IP_FP16)};
                writer.write(metadata, sizeof(metadata));
                curr_section_idx++;
            }

            if (has_doc_order) {
                write_padding_until(writer, section_headers[curr_section_idx].offset);
                const uint32_t metadata[] = {1, 1};  // Section version and BP-kmeans method.
                writer.write(metadata, sizeof(metadata));
                if (doc_order_public_) {
                    const uint64_t out_count = doc_order_out_count_;
                    writer.write(&out_count, sizeof(out_count));
                }
                writer.write(doc_order_span_.data(), sizeof(int32_t), doc_order_span_.size());
                curr_section_idx++;
            }

            if (h2_) {
                write_padding_until(writer, section_headers[curr_section_idx].offset);
                const uint32_t format[] = {kH2Version, static_cast<uint32_t>(posting_quant_type<QuantType>())};

                std::array<float, 4> scorer{};
                if constexpr (is_bm25) {
                    const auto& bm = h2_scorer_.scorer_params.bm25;
                    scorer = {bm.k1, bm.b, bm.avgdl, 0};
                }

                writer(format, sizeof(format), 1);
                writer(scorer.data(), sizeof(float), scorer.size());
                writer(h2_offsets_span_.data(), sizeof(uint64_t), h2_offsets_span_.size());
                writer(h2_maxima_span_.data(), sizeof(H2Maximum), h2_maxima_span_.size());
            }

            return Status::success;
        }
    }

    [[nodiscard]] Status
    deserialize(MemoryIOReader& reader) override {
        if (h2_) {
            clear_h2();
            // Empty payloads omit ROW_SUMS; do not reuse a previous payload's lengths.
            row_sums_.clear();
            row_sums_span_ = {};
        }

        if constexpr (AllowIncremental) {
            LOG_KNOWHERE_ERROR_ << "SindiInvertedIndex incremental mode does not support deserialize";
            return Status::not_implemented;
        }

        if constexpr (!AllowIncremental) {
            refine_ = false;
            refinement_seek_.clear();
            doc_order_span_ = {};
            doc_order_ids_.Clear();
            published_validity_.Clear();
            doc_order_public_ = false;
            doc_order_delegated_ = false;
            doc_order_out_count_ = 0;
            const auto layout = peek_posting_layout(reader.data(), reader.total_);
            const auto encoding = packed_ ? packed_encoding() : InvertedIndexEncoding::FIXED_DOCID_WINDOWS;
            if (!layout || layout->encoding != encoding || (packed_ && !validate_packed_file(reader))) {
                return Status::invalid_serialized_index_type;
            }

            const bool expect_doc_order = layout->doc_order != SindiDocOrder::None;
            const bool expect_public_ids = layout->doc_order == SindiDocOrder::PublicIds;
            auto file_header_handler = [&, this]() {
                reader.advance(sizeof(uint32_t));  // File version checked by peek_posting_layout().
                reader.read(&this->nr_rows_, sizeof(uint32_t));
                reader.read(&this->max_dim_, sizeof(uint32_t));
                reader.read(&this->nr_inner_dims_, sizeof(uint32_t));
                InvertedIndexQuantType quant_type{};
                reader.read(&quant_type, sizeof(quant_type));
                if (packed_ ? quant_type != packed_quant_type() : !validate_posting_quant_type<QuantType>(quant_type)) {
                    return Status::invalid_serialized_index_type;
                }
                reader.advance(kInvertedIndexHeaderReservedBytes);
                // if there are zero rows, there should be no inner dims, something is wrong
                if (this->nr_rows_ == 0 && this->nr_inner_dims_ != 0) {
                    return Status::invalid_serialized_index_type;
                }

                return Status::success;
            };

            uint32_t nr_sections = 0;
            std::optional<InvertedIndexSectionHeader> h2_section;
            uint64_t posting_list_section_bytes = 0;
            uint64_t total_postings = 0;
            uint64_t window_nnz_bytes = 0;
            auto sections_handler = [&, this]() {
                reader.read(&nr_sections, sizeof(uint32_t));
                if (nr_sections < 3 || first_section_offset(nr_sections) > reader.total_) {
                    return Status::invalid_serialized_index_type;
                }
                const auto section_headers = read_section_headers(reader, nr_sections);
                if (h2_ && !validate_h2_sections(section_headers, reader.total_)) {
                    return Status::invalid_serialized_index_type;
                }
                const auto dim_map_storage =
                    find_section_header(section_headers, InvertedIndexSectionType::DIM_MAP_MPHF) == nullptr
                        ? DimMapMphfStorage::LegacyTrailer
                        : DimMapMphfStorage::SeparateSection;
                if (auto status =
                        this->dim_map_.load_sections(reader, section_headers, this->nr_inner_dims_, dim_map_storage);
                    status != Status::success) {
                    return status;
                }

                for (size_t i = 0; i < section_headers.size(); ++i) {
                    const auto& section_header = section_headers[i];

                    // Log high-level section info
                    LOG_KNOWHERE_INFO_ << "SindiInvertedIndex::deserialize section[" << i
                                       << "] type=" << static_cast<uint32_t>(section_header.type)
                                       << " offset=" << section_header.offset << " size_bytes=" << section_header.size;

                    switch (section_header.type) {
                        case InvertedIndexSectionType::POSTING_LISTS: {
                            if (posting_list_section_bytes != 0) {
                                return Status::invalid_serialized_index_type;
                            }
                            reader.seekg(section_header.offset);
                            posting_list_section_bytes = section_header.size;
                            reader.advance(sizeof(uint32_t));  // Posting layout checked above.

                            // check window params
                            reader.read(&this->window_size_, sizeof(uint32_t));
                            reader.read(&this->nr_windows_, sizeof(uint32_t));
                            if (packed_) {
                                reader.advance(3 * sizeof(uint32_t));  // descriptor checked in preflight
                                if constexpr (is_bm25) {
                                    reader.read(lut_.decode.data(), lut_.decode.size());
                                    reader.read(lut_.ends.data(), lut_.ends.size());
                                    float params[3];
                                    reader.read(params, sizeof(params));
                                    lut_.k1 = params[0];
                                    lut_.validate_and_encode();
                                    this->set_build_scorer(IndexScorerConfig{
                                        .scorer_type = IndexScorerType::BM25,
                                        .scorer_params = {
                                            .bm25 = {.k1 = params[0], .b = params[1], .avgdl = params[2]}}});
                                }
                            }

                            if (this->window_size_ == 0 || this->window_size_ >= 65536) {
                                LOG_KNOWHERE_INFO_ << "SindiInvertedIndex::deserialize invalid window_size_="
                                                   << this->window_size_;
                                return Status::invalid_serialized_index_type;
                            }
                            uint32_t expected_windows =
                                (this->nr_rows_ == 0)
                                    ? 0u
                                    : static_cast<uint32_t>((this->nr_rows_ + this->window_size_ - 1) /
                                                            this->window_size_);
                            if (this->nr_windows_ != expected_windows) {
                                LOG_KNOWHERE_INFO_
                                    << "SindiInvertedIndex::deserialize nr_windows_=" << this->nr_windows_
                                    << " != expected_windows=" << expected_windows;
                                return Status::invalid_serialized_index_type;
                            }

                            const size_t nr_dims = this->nr_inner_dims_;
                            const uint64_t bytes_header = static_cast<uint64_t>(posting_header_bytes());
                            const uint64_t section_end = section_header.offset + section_header.size;
                            if (h2_ && bytes_header + (nr_dims + 7) / 8 + (2 * nr_dims + 1) * sizeof(uint32_t) >
                                           section_header.size) {
                                return Status::invalid_serialized_index_type;
                            }

                            window_index_plists_sz_.clear();
                            window_index_plists_sz_spans_.clear();
                            total_plists_ids_.clear();
                            total_plists_vals_.clear();
                            total_plists_ids_flat_.clear();
                            total_plists_vals_flat_.clear();
                            total_plists_ids_spans_.clear();
                            total_plists_vals_spans_.clear();
                            total_plists_ids_flat_span_ = {};
                            total_plists_vals_flat_span_ = {};
                            bm25_u8_overflow_offsets_.clear();
                            bm25_u8_overflow_values_.clear();
                            bm25_u8_overflow_offsets_span_ = {};
                            bm25_u8_overflow_values_span_ = {};
                            plists_window_nnzs_.clear();
                            plists_window_nnzs_spans_.assign(nr_dims, {});
                            plists_window_nnzs_flat_.clear();
                            plists_window_nnzs_offsets_.clear();
                            plists_wnnzs_fmts_msk_.clear();

                            // plists window sizes: encoding mask
                            const size_t mask_sz = (nr_dims + 7) / 8;
                            uint64_t bytes_mask = 0;
                            if (mask_sz > 0) {
                                const uint8_t* mask_base =
                                    reinterpret_cast<const uint8_t*>(reader.data() + reader.tellg());
                                plists_wnnzs_fmts_msk_span_ = std::span<const uint8_t>(mask_base, mask_sz);
                                reader.advance(mask_sz);
                                bytes_mask = static_cast<uint64_t>(mask_sz) * sizeof(uint8_t);
                            } else {
                                plists_wnnzs_fmts_msk_span_ = {};
                            }

                            // Per-dimension window nnzs
                            uint64_t bytes_win_nnzs = 0;
                            for (size_t dimid = 0; dimid < nr_dims; ++dimid) {
                                uint32_t span_sz = 0;
                                reader.read(&span_sz, sizeof(uint32_t));

                                const uint8_t* dbase = reinterpret_cast<const uint8_t*>(reader.data() + reader.tellg());
                                plists_window_nnzs_spans_[dimid] = std::span<const uint8_t>(dbase, span_sz);
                                reader.advance(static_cast<size_t>(span_sz) * sizeof(uint8_t));
                                bytes_win_nnzs += sizeof(uint32_t) + static_cast<size_t>(span_sz) * sizeof(uint8_t);
                            }

                            // plists dim offsets
                            if (packed_) {
                                // Packed payload has byte alignment. Metadata uses memcpy, never typed byte casts.
                                plists_dim_offsets_.resize(nr_dims + 1);
                                reader.read(plists_dim_offsets_.data(), (nr_dims + 1) * sizeof(uint32_t));
                                plists_dim_offsets_span_ = plists_dim_offsets_;
                            } else {
                                plists_dim_offsets_span_ = std::span<const uint32_t>(
                                    reinterpret_cast<const uint32_t*>(reader.data() + reader.tellg()), nr_dims + 1);
                                reader.advance((nr_dims + 1) * sizeof(uint32_t));
                            }
                            total_postings = plists_dim_offsets_span_[nr_dims];

                            // Validate total_postings against section size
                            const uint64_t bytes_dim_offsets = static_cast<uint64_t>(nr_dims + 1) * sizeof(uint32_t);
                            const uint64_t bytes_postings_data = packed_ ? packed_payload_bytes(total_postings)
                                                                         : static_cast<uint64_t>(total_postings) *
                                                                               (sizeof(uint16_t) + sizeof(QuantType));
                            const uint64_t expected_section_bytes =
                                bytes_header + bytes_mask + bytes_win_nnzs + bytes_dim_offsets + bytes_postings_data;
                            if (expected_section_bytes != section_header.size) {
                                LOG_KNOWHERE_INFO_ << "SindiInvertedIndex::deserialize POSTING_LISTS size mismatch: "
                                                   << "expected=" << expected_section_bytes
                                                   << " actual=" << section_header.size;
                                return Status::invalid_serialized_index_type;
                            }

                            const uint64_t bytes_ids =
                                packed_ ? packed_id_bytes(total_postings) : total_postings * sizeof(uint16_t);
                            const uint64_t bytes_vals =
                                packed_ ? packed_value_bytes(total_postings) : total_postings * sizeof(QuantType);
                            if (packed_) {
                                packed_ids_span_ = {reader.data() + reader.tellg(), static_cast<size_t>(bytes_ids)};
                                reader.advance(bytes_ids);
                                packed_vals_span_ = {reader.data() + reader.tellg(), static_cast<size_t>(bytes_vals)};
                                reader.advance(bytes_vals);
                                packed_ready_ = true;
                            } else {
                                total_plists_ids_flat_span_ = {
                                    reinterpret_cast<const uint16_t*>(reader.data() + reader.tellg()),
                                    static_cast<size_t>(total_postings)};
                                reader.advance(bytes_ids);
                                total_plists_vals_flat_span_ = {
                                    reinterpret_cast<const QuantType*>(reader.data() + reader.tellg()),
                                    static_cast<size_t>(total_postings)};
                                reader.advance(bytes_vals);
                            }

                            // Log breakdown for POSTING_LISTS section
                            LOG_KNOWHERE_DEBUG_ << "SindiInvertedIndex::deserialize POSTING_LISTS breakdown: "
                                                << " header_bytes=" << bytes_header << " mask_bytes=" << bytes_mask
                                                << " window_nnzs_bytes=" << bytes_win_nnzs
                                                << " dim_offsets_bytes=" << (nr_dims + 1) * sizeof(uint32_t)
                                                << " ids_bytes=" << bytes_ids << " vals_bytes=" << bytes_vals
                                                << " total_section_bytes=" << section_header.size;
                            window_nnz_bytes = bytes_win_nnzs;

                            break;
                        }
                        case InvertedIndexSectionType::DIM_MAP_REVERSE:
                        case InvertedIndexSectionType::DIM_MAP_MPHF: {
                            break;
                        }
                        case InvertedIndexSectionType::MAX_SCORES_PER_DIM: {
                            reader.seekg(section_header.offset);
                            if (packed_) {
                                max_scores_per_dim_.resize(this->nr_inner_dims_);
                                reader.read(max_scores_per_dim_.data(), sizeof(float) * this->nr_inner_dims_);
                                max_scores_per_dim_span_ = max_scores_per_dim_;
                            } else {
                                max_scores_per_dim_span_ = std::span<const float>(
                                    reinterpret_cast<const float*>(reader.data() + section_header.offset),
                                    this->nr_inner_dims_);
                                reader.advance(sizeof(float) * this->nr_inner_dims_);
                            }
                            break;
                        }
                        case InvertedIndexSectionType::BM25_U8_OVERFLOWS: {
                            if constexpr (!is_bm25_u8) {
                                return Status::invalid_serialized_index_type;
                            }
                            if (section_header.size < sizeof(uint32_t)) {
                                return Status::invalid_serialized_index_type;
                            }
                            reader.seekg(section_header.offset);
                            uint32_t overflow_count = 0;
                            reader.read(&overflow_count, sizeof(uint32_t));
                            const uint64_t expected_size = sizeof(uint32_t) + static_cast<uint64_t>(overflow_count) *
                                                                                  (sizeof(uint32_t) + sizeof(uint16_t));
                            if (section_header.size != expected_size) {
                                return Status::invalid_serialized_index_type;
                            }

                            const auto* offsets = reinterpret_cast<const uint32_t*>(reader.data() + reader.tellg());
                            bm25_u8_overflow_offsets_span_ = std::span<const uint32_t>(offsets, overflow_count);
                            reader.advance(static_cast<size_t>(overflow_count) * sizeof(uint32_t));
                            const auto* values = reinterpret_cast<const uint16_t*>(reader.data() + reader.tellg());
                            bm25_u8_overflow_values_span_ = std::span<const uint16_t>(values, overflow_count);
                            reader.advance(static_cast<size_t>(overflow_count) * sizeof(uint16_t));

                            if (!std::is_sorted(bm25_u8_overflow_offsets_span_.begin(),
                                                bm25_u8_overflow_offsets_span_.end()) ||
                                (!bm25_u8_overflow_offsets_span_.empty() &&
                                 bm25_u8_overflow_offsets_span_.back() >= total_postings)) {
                                return Status::invalid_serialized_index_type;
                            }
                            for (uint16_t value : bm25_u8_overflow_values_span_) {
                                if (value <= 255) {
                                    return Status::invalid_serialized_index_type;
                                }
                            }
                            break;
                        }
                        case InvertedIndexSectionType::ROW_SUMS: {
                            // Row sums section for BM25
                            reader.seekg(section_header.offset);
                            row_sums_span_ = std::span<const float>(
                                reinterpret_cast<const float*>(reader.data() + section_header.offset), this->nr_rows_);
                            reader.advance(sizeof(float) * this->nr_rows_);

                            // Log breakdown for ROW_SUMS section
                            const uint64_t row_sums_bytes = static_cast<uint64_t>(this->nr_rows_) * sizeof(float);
                            LOG_KNOWHERE_DEBUG_ << "SindiInvertedIndex::deserialize ROW_SUMS breakdown: "
                                                << "row_sums_bytes=" << row_sums_bytes
                                                << " total_section_bytes=" << section_header.size;
                            break;
                        }
                        case InvertedIndexSectionType::SINDI_REFINEMENT: {
                            if (!is_ip || refine_ || section_header.size != 3 * sizeof(uint32_t) ||
                                section_header.offset > reader.total_ ||
                                section_header.size > reader.total_ - section_header.offset) {
                                return Status::invalid_serialized_index_type;
                            }

                            reader.seekg(section_header.offset);
                            uint32_t metadata[3];
                            reader.read(metadata, sizeof(metadata));
                            if (metadata[0] != 1 || metadata[1] != (packed_ ? 2u : 1u) ||
                                metadata[2] != static_cast<uint32_t>(packed_ ? InvertedIndexQuantType::IP_E5M7
                                                                             : InvertedIndexQuantType::IP_FP16)) {
                                return Status::invalid_serialized_index_type;
                            }

                            refine_ = true;
                            break;
                        }
                        case InvertedIndexSectionType::SINDI_DOC_ORDER: {
                            const uint64_t rows = this->nr_rows_;
                            const auto header_bytes = expect_public_ids ? kPublicIdHeaderBytes : kDocOrderHeaderBytes;
                            if (!expect_doc_order || rows == 0 || !doc_order_span_.empty() ||
                                section_header.size != header_bytes + sizeof(int32_t) * rows ||
                                section_header.offset > reader.total_ ||
                                section_header.size > reader.total_ - section_header.offset ||
                                section_header.offset % alignof(int32_t) != 0) {
                                return Status::invalid_serialized_index_type;
                            }
                            reader.seekg(section_header.offset);
                            uint32_t metadata[2];
                            reader.read(metadata, sizeof(metadata));
                            if (metadata[0] != 1 || metadata[1] != 1) {
                                return Status::invalid_serialized_index_type;
                            }
                            uint64_t out_count = rows;
                            if (expect_public_ids) {
                                reader.read(&out_count, sizeof(out_count));
                                if (out_count < rows || out_count > uint64_t{std::numeric_limits<int32_t>::max()} + 1) {
                                    return Status::invalid_serialized_index_type;
                                }
                            }
                            const auto* order =
                                reinterpret_cast<const int32_t*>(reader.data() + section_header.offset + header_bytes);
                            // Public maps allow holes, but IDs must remain unique and in range.
                            std::vector<bool> seen(out_count, false);
                            for (uint64_t i = 0; i < rows; ++i) {
                                if (order[i] < 0 || static_cast<uint64_t>(order[i]) >= out_count || seen[order[i]]) {
                                    return Status::invalid_serialized_index_type;
                                }
                                seen[order[i]] = true;
                            }
                            doc_order_span_ = std::span<const int32_t>(order, rows);
                            doc_order_ids_.SetView(order, rows);
                            doc_order_public_ = expect_public_ids;
                            doc_order_out_count_ = expect_public_ids ? out_count : 0;
                            reader.advance(sizeof(int32_t) * rows);
                            break;
                        }
                        case InvertedIndexSectionType::SINDI_H2:
                            h2_section = section_header;
                            break;
                        default:
                            // skip unknown sections
                            break;
                    }
                }

                return Status::success;
            };

            if (auto status = file_header_handler(); status != Status::success) {
                return status;
            }

            if (auto status = sections_handler(); status != Status::success) {
                return status;
            }
            if (expect_doc_order && doc_order_span_.empty()) {
                return Status::invalid_serialized_index_type;
            }

            if (packed_ && is_bm25) {
                for (const auto dl : row_sums_span_)
                    if (!std::isfinite(dl) || dl < 0)
                        return Status::invalid_serialized_index_type;
            }
            if (!h2_ && (refine_ || packed_)) {
                try {
                    // todo: reorganize rebuild_refinement_seek() in the next PRs
                    rebuild_refinement_seek();
                    if (packed_ && is_ip) {
                        for (size_t dim = 0; dim < this->nr_inner_dims_; ++dim) {
                            if (max_scores_per_dim_span_[dim] != packed_dimension_maximum(dim, refinement_seek_[dim]))
                                return Status::invalid_serialized_index_type;
                        }
                    }
                    if (packed_ && !refine_) {
                        std::vector<sindi::RefinementSeek>{}.swap(refinement_seek_);
                    }
                } catch (const std::exception&) {
                    return Status::invalid_serialized_index_type;
                }
            }

            if (h2_) {
                try {
                    h2_require(h2_section.has_value(), "Missing H2 bounds section");

                    // perform the loading without the validation
                    load_h2<false>(reader, *h2_section);
                } catch (const std::exception& e) {
                    clear_h2();
                    LOG_KNOWHERE_ERROR_ << "Invalid H2 source index: " << e.what();
                    return Status::invalid_serialized_index_type;
                }
            }

            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex::deserialize stats: rows=" << this->nr_rows_
                               << " max_dim=" << this->max_dim_ << " inner_dims=" << this->nr_inner_dims_
                               << " sections=" << nr_sections << " window_size=" << this->window_size_
                               << " windows=" << this->nr_windows_ << " postings=" << total_postings
                               << " posting_list_bytes=" << posting_list_section_bytes
                               << " window_nnz_bytes=" << window_nnz_bytes
                               << " dim_map_reverse_bytes=" << this->dim_map_.reverse_size_bytes()
                               << " mphf_bytes=" << this->dim_map_.mphf_serialized_size() << " byte_size=" << size();

            return Status::success;
        }
    }

    void
    search(const SparseRow<DataType>& query, size_t k, float* distances, label_t* labels, const BitsetView& bitset,
           const InvertedIndexSearchParams& search_params) const override {
        const bool require_sorted = refine_ || packed_;
        if (!search_params.sindi_request_validated && (require_sorted || h2_) &&
            !sindi::valid_pruning_row(query, require_sorted)) {
            throw std::invalid_argument("Invalid SINDI pruning query");
        }
        if (h2_ && !search_params.sindi_use_h2.has_value() && !valid_h2_scorer(search_params.scorer_config)) {
            throw std::invalid_argument("Invalid SINDI search scorer");
        }
        std::fill(distances, distances + k, std::numeric_limits<float>::quiet_NaN());
        std::fill(labels, labels + k, -1);

        if (query.size() == 0) {
            return;
        }

        if (doc_order_delegated_ || doc_order_span_.empty()) {
            // The node has already prepared the filter in storage order.
            return search_storage(query, k, distances, labels, bitset, search_params);
        }
        std::vector<uint8_t> internal_bits;
        search_storage(query, k, distances, labels, to_internal_bitset(bitset, internal_bits), search_params);
        for (size_t i = 0; i < k; ++i) {
            if (labels[i] >= 0) {
                labels[i] = doc_order_span_[labels[i]];
            }
        }
    }

    void
    search_storage(const SparseRow<DataType>& query, size_t k, float* distances, label_t* labels,
                   const BitsetView& bitset, const InvertedIndexSearchParams& search_params) const {
        const bool use_h2 = search_params.sindi_use_h2.has_value()
                                ? *search_params.sindi_use_h2
                                : has_matching_h2_bounds(search_params.scorer_config);
        if (refine_) {
            search_with_refinement(query, k, distances, labels, bitset, search_params, use_h2);
        } else {
            auto q_vec = parse_query_with_dim_map(query, this->dim_map_, search_params.approx.drop_ratio_search);
            search_coarse(std::move(q_vec), k, distances, labels, bitset, search_params, use_h2);
        }
    }

    // Projects a filter over the caller's row ids onto internal ids. A plain bitmap gets the
    // permutation as its id mapping; other forms are materialized into `storage`.
    BitsetView
    to_internal_bitset(const BitsetView& bitset, std::vector<uint8_t>& storage) const {
        if (bitset.empty()) {
            return bitset;
        }
        const size_t rows = doc_order_span_.size();
        // A bitmap shorter than the index also filters the rows past its end; the id mapping
        // would hide that boundary, so such bitmaps are materialized below.
        if (bitset.is_bitmap() && !bitset.has_out_ids() && bitset.id_offset() == 0 && bitset.num_bits() >= rows) {
            BitsetView mapped = bitset;
            mapped.set_out_ids(doc_order_ids_, doc_order_ids_.size());
            return mapped;
        }
        storage.assign((rows + 7) / 8, 0);
        size_t filtered = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (bitset.test(doc_order_span_[i])) {
                storage[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
                ++filtered;
            }
        }
        return BitsetView(storage.data(), rows, filtered);
    }

    void
    search_coarse(std::vector<std::pair<uint32_t, float>> q_vec, size_t k, float* distances, label_t* labels,
                  const BitsetView& bitset, const InvertedIndexSearchParams& search_params, bool use_h2) const {
        if (q_vec.empty() || k == 0) {
            return;
        }

        // Compute max contributions for each query term.
        // and sort query terms by max contributions descending for early termination
        std::vector<float> max_contributions(q_vec.size());
        for (size_t i = 0; i < q_vec.size(); ++i) {
            const auto& [qid, qval] = q_vec[i];
            float dim_max = (qid < max_scores_per_dim_span_.size()) ? max_scores_per_dim_span_[qid] : 0.0f;
            max_contributions[i] = qval * dim_max;
        }

        // Sort q_vec by max contribution descending (process high-impact terms first)
        std::vector<size_t> sorted_indices(q_vec.size());
        std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
        std::sort(sorted_indices.begin(), sorted_indices.end(),
                  [&max_contributions](size_t a, size_t b) { return max_contributions[a] > max_contributions[b]; });

        // Reorder q_vec and max_contributions according to sorted indices
        std::vector<std::pair<uint32_t, float>> sorted_q_vec(q_vec.size());
        std::vector<float> sorted_max_contributions(q_vec.size());
        for (size_t i = 0; i < q_vec.size(); ++i) {
            sorted_q_vec[i] = q_vec[sorted_indices[i]];
            sorted_max_contributions[i] = max_contributions[sorted_indices[i]];
        }

        // Compute suffix sums of max contributions for early termination
        // suffix_sum[i] = sum of max_contributions from index i to end
        std::vector<float> suffix_sum(q_vec.size() + 1, 0.0f);
        // A mismatched BM25 scorer can also invalidate the build-time global bounds.
        const bool use_global_bounds = !h2_;
        if (use_global_bounds) {
            for (size_t i = q_vec.size(); i-- > 0;) {
                suffix_sum[i] = suffix_sum[i + 1] + sorted_max_contributions[i];
            }
        }

        knowhere::ResultMinHeap<float, uint32_t> topk_q(k);
        std::vector<float> wscores_final_vec(window_size_, 0.0f);
        float* wscores_final = wscores_final_vec.data();

        float threshold = 0.0f;

        // Skip a window when every document in it is filtered out by the bitset.
        const auto window_all_filtered = [&bitset](size_t docid_start, size_t window_doc_count) {
            if (bitset.empty()) {
                return false;
            }
            const size_t end = docid_start + window_doc_count;
            if (end > bitset.size()) {
                return false;
            }
            return bitset.range_all_filtered(docid_start, end);
        };
        sindi::PostingFilter<QuantType> posting_filter;
        // The metric-specific search config bounds the actual window-local
        // survivor fraction. Zero disables posting prefiltering. Packed streams
        // read only surviving values into scratch.
        const double filter_threshold = search_params.sindi_filter_threshold;
        const auto prepare_filter = [&](size_t start, size_t count) {
            return filter_threshold > 0 &&
                   posting_filter.prepare(bitset, start, count, static_cast<size_t>(count * filter_threshold));
        };

        const auto select_postings = [&](const PostingCursor& cur, size_t soff, size_t count, bool enabled) {
            if (!packed_) {
                return posting_filter.select(bitset, {cur.ids_base + soff, cur.vals_base + soff, count}, enabled);
            }
            const auto* ids = packed_ids_data(cur.dim_id);
            const auto* vals = packed_vals_data(cur.dim_id);
            const size_t start = packed_posting_offset(cur.dim_id, soff);
            const auto load_id = [&](size_t offset) {
                return packed_u16_ids_ ? sindi::unpack_bm25_u16_id(ids, start + offset)
                                       : sindi::unpack12(ids, start + offset);
            };
            const auto load_value = [&](size_t offset) -> QuantType {
                if constexpr (is_ip) {
                    return sindi::decode_e5m7_half(sindi::unpack12(vals, start + offset));
                } else {
                    return sindi::unpack_bm25_u4(vals, start + offset);
                }
            };
            return posting_filter.select_decoded(bitset, count, load_id, load_value);
        };

        auto [cursors, overflow_cursors] = make_query_cursors(sorted_q_vec);

        // Inspect the existing cursor before advance_window(), without changing
        // any posting/overflow position. Sparse summaries share its entry index;
        // gaps contribute zero. Fully filtered windows do not need a suffix.
        const auto prepare_local_suffix = [&](size_t widx) {
            for (size_t ci = 0; ci < cursors.size(); ++ci) {
                const auto& cur = cursors[ci];
                float maximum = 0;
                if (cur.is_sparse) {
                    if (cur.cursor + sizeof(uint32_t) <= cur.wnnz_buf_sz) {
                        uint32_t entry;
                        std::memcpy(&entry, cur.wnnz_buf + cur.cursor, sizeof(entry));
                        if ((entry >> cur.wnnz_bits) == widx) {
                            maximum = h2_maximum(cur.dim_id, cur.cursor / sizeof(entry));
                        }
                    }
                } else {
                    maximum = h2_maximum(cur.dim_id, widx);
                }

                // Materialize FP32 products before the suffix, matching the
                // global-bound arithmetic and preserving the global term order.
                sorted_max_contributions[ci] = cur.qval * maximum;
            }

            for (size_t ci = cursors.size(); ci-- > 0;) {
                suffix_sum[ci] = suffix_sum[ci + 1] + sorted_max_contributions[ci];
            }
        };

        // Main search loop: iterate over windows and process each window
        if constexpr (is_ip) {
            const auto scatter_fn = sindi::get_ip_kernels().accumulate;
            const auto packed_fn = packed_ ? sindi::get_packed_ip_kernel() : nullptr;
            const auto batch_insert_fn = sindi::get_ip_kernels().batch_insert;

            const auto search_ip_windows = [&]<bool LocalBounds>() {
                for (size_t widx = 0; widx < nr_windows_; ++widx) {
                    const size_t docid_start = window_size_ * widx;
                    const uint32_t curr_window_size =
                        std::min(window_size_, static_cast<uint32_t>(this->nr_rows_ - docid_start));
                    if (window_all_filtered(docid_start, curr_window_size)) {
                        // Keep posting cursors in sync even when the window is skipped, so the
                        // cumulative posting offsets stay correct for subsequent windows.
                        for (auto& cur : cursors) {
                            if (cur.wnnz_buf == nullptr || cur.wnnz_buf_sz == 0) {
                                continue;
                            }

                            cur.advance_window(widx);
                        }

                        continue;
                    }

                    if constexpr (LocalBounds) {
                        prepare_local_suffix(widx);
                    }

                    std::fill_n(wscores_final, curr_window_size, 0);
                    const bool filter_postings = prepare_filter(docid_start, curr_window_size);

                    float curr_max_score = 0.0f;
                    bool skip_window_calc = false;
                    for (size_t ci = 0; ci < cursors.size(); ++ci) {
                        auto& cur = cursors[ci];
                        if (cur.wnnz_buf == nullptr || cur.wnnz_buf_sz == 0) {
                            continue;
                        }

                        auto [soff, wnnz] = cur.advance_window(widx);

                        if (skip_window_calc || wnnz == 0) {
                            continue;
                        }

                        // Skip window calculation if current max + remaining max contributions <= threshold
                        if ((LocalBounds || use_global_bounds) &&
                            curr_max_score + search_params.approx.dim_max_score_ratio * suffix_sum[ci] <= threshold) {
                            skip_window_calc = true;
                            continue;
                        }

                        float dispatch_max;
                        if (packed_ && !filter_postings) {
                            dispatch_max =
                                packed_fn(cur.qval, packed_vals_data(cur.dim_id), packed_ids_data(cur.dim_id),
                                          packed_posting_offset(cur.dim_id, soff), wnnz, wscores_final);
                        } else {
                            const auto postings = select_postings(cur, soff, wnnz, filter_postings);
                            if (postings.empty()) {
                                continue;
                            }

                            dispatch_max =
                                scatter_fn(cur.qval, postings.values, postings.ids, postings.count, wscores_final);
                        }

                        if (dispatch_max > curr_max_score) {
                            curr_max_score = dispatch_max;
                        }
                    }

                    if (curr_max_score > threshold) {
                        batch_insert_fn(wscores_final, docid_start, curr_window_size, topk_q, threshold, bitset);
                    }
                }
            };

            if (use_h2) {
                search_ip_windows.template operator()<true>();
            } else {
                search_ip_windows.template operator()<false>();
            }
        } else {
            const auto accumulate_fn = []() {
                if constexpr (is_bm25_u8) {
                    return sindi::get_bm25_u8_kernels().accumulate;
                } else {
                    return sindi::get_bm25_kernels().accumulate;
                }
            }();
            const auto batch_insert_fn = []() {
                if constexpr (is_bm25_u8) {
                    return sindi::get_bm25_u8_kernels().batch_insert;
                } else {
                    return sindi::get_bm25_kernels().batch_insert;
                }
            }();

            const auto packed_bm25_fn = packed_ ? sindi::get_packed_bm25_kernel(packed_u16_ids_) : nullptr;
            const auto filtered_bm25_fn = packed_ ? sindi::get_packed_bm25_kernel(true) : nullptr;
            std::vector<uint8_t> filtered_u4_values;
            const float bm25_k1 = search_params.scorer_config.scorer_params.bm25.k1;
            const float bm25_b = search_params.scorer_config.scorer_params.bm25.b;
            const float bm25_avgdl = search_params.scorer_config.scorer_params.bm25.avgdl;
            const float* row_sums_ptr = row_sums_span_.data();

            // Compile a correction-free loop for the overwhelmingly common case where the index has no
            // overflowing TFs. This keeps BM25 U8's hot loop identical to clamp-only U8 on those datasets.
            const auto search_bm25_windows = [&]<bool RestoreOverflow, bool LocalBounds>() {
                for (size_t widx = 0; widx < nr_windows_; ++widx) {
                    const size_t docid_start = window_size_ * widx;
                    const uint32_t curr_window_size =
                        std::min(window_size_, static_cast<uint32_t>(this->nr_rows_ - docid_start));
                    if (window_all_filtered(docid_start, curr_window_size)) {
                        // Keep posting cursors in sync even when the window is skipped, so the
                        // cumulative posting offsets stay correct for subsequent windows.
                        for (auto& cur : cursors) {
                            if (cur.wnnz_buf == nullptr || cur.wnnz_buf_sz == 0) {
                                continue;
                            }
                            cur.advance_window(widx);
                        }
                        if constexpr (RestoreOverflow) {
                            for (auto& overflow_query_cur : overflow_cursors) {
                                overflow_query_cur.cursor.advance(cursors[overflow_query_cur.query_cursor].offset);
                            }
                        }
                        continue;
                    }
                    if constexpr (LocalBounds)
                        prepare_local_suffix(widx);
                    std::fill_n(wscores_final, curr_window_size, 0);
                    const bool filter_postings = prepare_filter(docid_start, curr_window_size);

                    float curr_max_score = 0.0f;
                    bool skip_window_calc = false;
                    size_t next_overflow_cursor = 0;
                    for (size_t ci = 0; ci < cursors.size(); ++ci) {
                        auto& cur = cursors[ci];
                        if (cur.wnnz_buf == nullptr || cur.wnnz_buf_sz == 0) {
                            continue;
                        }

                        auto [soff, wnnz] = cur.advance_window(widx);
                        Bm25U8OverflowCursor* overflow_cur = nullptr;
                        if constexpr (RestoreOverflow) {
                            if (next_overflow_cursor < overflow_cursors.size() &&
                                overflow_cursors[next_overflow_cursor].query_cursor == ci) {
                                overflow_cur = &overflow_cursors[next_overflow_cursor++].cursor;
                                overflow_cur->advance(cur.offset);
                            }
                        }

                        if (skip_window_calc || wnnz == 0) {
                            continue;
                        }

                        // Skip window calculation if current max + remaining max contributions <= threshold
                        if ((LocalBounds || use_global_bounds) &&
                            curr_max_score + search_params.approx.dim_max_score_ratio * suffix_sum[ci] <= threshold) {
                            skip_window_calc = true;
                            continue;
                        }

                        const uint16_t* plist_ids = packed_ ? nullptr : cur.ids_base + soff;
                        float dispatch_max;
                        if (packed_ && !filter_postings) {
                            dispatch_max = packed_bm25_fn(cur.qval, packed_vals_span_.data(), packed_ids_span_.data(),
                                                          size_t(plists_dim_offsets_span_[cur.dim_id]) + soff, wnnz,
                                                          wscores_final, bm25_k1, bm25_b, bm25_avgdl,
                                                          row_sums_ptr + docid_start, lut_.decode.data());
                        } else {
                            const auto postings = select_postings(cur, soff, wnnz, filter_postings);
                            if (postings.empty()) {
                                continue;
                            }
                            if (packed_) {
                                // Keep U4's scoring arithmetic; U8 can group the denominator differently.
                                // Selected IDs are already U16; only the U4 codes need repacking.
                                filtered_u4_values.resize((postings.count + 1) / 2);
                                for (size_t i = 0; i < postings.count; i += 2) {
                                    filtered_u4_values[i / 2] = postings.values[i];
                                    if (i + 1 < postings.count) {
                                        filtered_u4_values[i / 2] |= postings.values[i + 1] << 4;
                                    }
                                }
                                dispatch_max = filtered_bm25_fn(
                                    cur.qval, filtered_u4_values.data(), reinterpret_cast<const uint8_t*>(postings.ids),
                                    0, postings.count, wscores_final, bm25_k1, bm25_b, bm25_avgdl,
                                    row_sums_ptr + docid_start, lut_.decode.data());
                            } else {
                                dispatch_max = accumulate_fn(cur.qval, postings.values, postings.ids, postings.count,
                                                             wscores_final, bm25_k1, bm25_b, bm25_avgdl,
                                                             row_sums_ptr + docid_start);
                            }
                        }
                        if constexpr (RestoreOverflow) {
                            if (overflow_cur != nullptr && overflow_cur->window_begin != overflow_cur->window_end) {
                                dispatch_max = apply_bm25_u8_overflow_corrections(
                                    overflow_cur->posting_begin, soff, plist_ids, wnnz, overflow_cur->window_begin,
                                    overflow_cur->window_end, cur.qval, wscores_final, dispatch_max, bm25_k1, bm25_b,
                                    bm25_avgdl, row_sums_ptr + docid_start, filter_postings ? &bitset : nullptr,
                                    docid_start);
                            }
                        }
                        if (dispatch_max > curr_max_score) {
                            curr_max_score = dispatch_max;
                        }
                    }

                    if (curr_max_score > threshold) {
                        batch_insert_fn(wscores_final, docid_start, curr_window_size, topk_q, threshold, bitset);
                    }
                }
            };

            const auto dispatch_bm25 = [&]<bool LocalBounds>() {
                if constexpr (is_bm25_u8) {
                    if (overflow_cursors.empty()) {
                        search_bm25_windows.template operator()<false, LocalBounds>();
                    } else {
                        search_bm25_windows.template operator()<true, LocalBounds>();
                    }
                } else {
                    search_bm25_windows.template operator()<false, LocalBounds>();
                }
            };

            if (use_h2) {
                dispatch_bm25.template operator()<true>();
            } else {
                dispatch_bm25.template operator()<false>();
            }
        }

        topk_q.Finalize();
        const auto& topk_vec = topk_q.Results();
        for (size_t i = 0; i < topk_vec.size(); ++i) {
            auto [score, vid] = topk_vec[i];
            distances[i] = score;
            labels[i] = vid;
        }
    }

    [[nodiscard]] std::vector<float>
    get_all_distances(const SparseRow<DataType>& query, const BitsetView& bitset,
                      const InvertedIndexSearchParams& search_params) const override {
        if (h2_ && !search_params.sindi_request_validated &&
            (!valid_h2_scorer(search_params.scorer_config) || !sindi::valid_pruning_row(query, false))) {
            throw std::invalid_argument("Invalid SINDI iterator query or scorer");
        }
        if (query.size() == 0) {
            return {};
        }

        auto q_vec = parse_query_with_dim_map(query, this->dim_map_, search_params.approx.drop_ratio_search);
        if (q_vec.empty()) {
            return {};
        }

        auto [cursors, overflow_cursors] = make_query_cursors(q_vec);

        std::vector<float> distances(this->nr_rows_, 0.0f);

        // Cache SIMD kernel function pointer and process windows
        // Use compile-time dispatch to select appropriate kernel
        if constexpr (is_ip) {
            // IP scoring path
            const auto scatter_fn = sindi::get_ip_kernels().accumulate;
            const auto packed_fn = packed_ ? sindi::get_packed_ip_kernel() : nullptr;

            for (size_t widx = 0; widx < nr_windows_; ++widx) {
                const size_t docid_start = window_size_ * widx;
                float* wscores_final = distances.data() + docid_start;

                for (auto& cur : cursors) {
                    if (cur.wnnz_buf == nullptr || cur.wnnz_buf_sz == 0) {
                        continue;
                    }

                    auto [soff, wnnz] = cur.advance_window(widx);
                    if (wnnz == 0) {
                        continue;
                    }

                    if (packed_) {
                        packed_fn(cur.qval, packed_vals_data(cur.dim_id), packed_ids_data(cur.dim_id),
                                  packed_posting_offset(cur.dim_id, soff), wnnz, wscores_final);
                    } else {
                        scatter_fn(cur.qval, cur.vals_base + soff, cur.ids_base + soff, wnnz, wscores_final);
                    }
                }
            }
        } else {
            // BM25 scoring path
            const auto scatter_fn = []() {
                if constexpr (is_bm25_u8) {
                    return sindi::get_bm25_u8_kernels().accumulate;
                } else {
                    return sindi::get_bm25_kernels().accumulate;
                }
            }();

            // Extract BM25 parameters
            const auto packed_bm25_fn = packed_ ? sindi::get_packed_bm25_kernel(packed_u16_ids_) : nullptr;
            const float bm25_k1 = search_params.scorer_config.scorer_params.bm25.k1;
            const float bm25_b = search_params.scorer_config.scorer_params.bm25.b;
            const float bm25_avgdl = search_params.scorer_config.scorer_params.bm25.avgdl;
            const float* row_sums_ptr = row_sums_span_.data();

            for (size_t widx = 0; widx < nr_windows_; ++widx) {
                const size_t docid_start = window_size_ * widx;
                float* wscores_final = distances.data() + docid_start;
                size_t next_overflow_cursor = 0;

                for (size_t ci = 0; ci < cursors.size(); ++ci) {
                    auto& cur = cursors[ci];
                    if (cur.wnnz_buf == nullptr || cur.wnnz_buf_sz == 0) {
                        continue;
                    }

                    auto [soff, wnnz] = cur.advance_window(widx);
                    Bm25U8OverflowCursor* overflow_cur = nullptr;
                    if constexpr (is_bm25_u8) {
                        if (next_overflow_cursor < overflow_cursors.size() &&
                            overflow_cursors[next_overflow_cursor].query_cursor == ci) {
                            overflow_cur = &overflow_cursors[next_overflow_cursor++].cursor;
                            overflow_cur->advance(cur.offset);
                        }
                    }
                    if (wnnz == 0) {
                        continue;
                    }

                    const uint16_t* plist_ids = packed_ ? nullptr : cur.ids_base + soff;
                    const QuantType* plist_vals = packed_ ? nullptr : cur.vals_base + soff;

                    if (packed_)
                        packed_bm25_fn(cur.qval, packed_vals_span_.data(), packed_ids_span_.data(),
                                       size_t(plists_dim_offsets_span_[cur.dim_id]) + soff, wnnz, wscores_final,
                                       bm25_k1, bm25_b, bm25_avgdl, row_sums_ptr + docid_start, lut_.decode.data());
                    else
                        scatter_fn(cur.qval, plist_vals, plist_ids, wnnz, wscores_final, bm25_k1, bm25_b, bm25_avgdl,
                                   row_sums_ptr + docid_start);
                    if constexpr (is_bm25_u8) {
                        if (overflow_cur != nullptr && overflow_cur->window_begin != overflow_cur->window_end) {
                            (void)apply_bm25_u8_overflow_corrections(
                                overflow_cur->posting_begin, soff, plist_ids, wnnz, overflow_cur->window_begin,
                                overflow_cur->window_end, cur.qval, wscores_final, 0.0f, bm25_k1, bm25_b, bm25_avgdl,
                                row_sums_ptr + docid_start);
                        }
                    }
                }
            }
        }

        // Scores of a reordered index are computed by internal id; return them by row id.
        if (!doc_order_delegated_ && !doc_order_span_.empty()) {
            std::vector<float> by_row(doc_order_public_ ? doc_order_out_count_ : distances.size(), 0.0f);
            for (size_t i = 0; i < doc_order_span_.size(); ++i) {
                by_row[doc_order_span_[i]] = distances[i];
            }
            distances.swap(by_row);
        }

        // Apply bitset filter: zero out scores for filtered documents
        if (!bitset.empty()) {
            for (size_t i = 0; i < distances.size(); ++i) {
                if (bitset.test(static_cast<int64_t>(i))) {
                    distances[i] = 0.0f;
                }
            }
        }

        return distances;
    }

    /**
     * @brief Get the row sums span for BM25 scoring
     *
     * @return std::span<const float> The row sums span (empty if not BM25 index)
     */
    [[nodiscard]] std::span<const float>
    get_row_sums_span() const noexcept {
        return row_sums_span_;
    }

    [[nodiscard]] Status
    convert_to_raw_data(MemoryIOWriter& writer) const override {
        return Status::not_implemented;
    }

 private:
    friend struct SindiH2TestAccess;

    static bool
    valid_h2_scorer(const IndexScorerConfig& config) noexcept {
        if constexpr (is_ip) {
            return config.scorer_type == IndexScorerType::IP;
        }
        return valid_bm25_scorer(config);
    }

    bool
    valid_h2_scorer() const noexcept {
        return this->build_scorer_ && valid_h2_scorer(this->get_scorer_config());
    }

    void
    clear_h2() noexcept {
        h2_ready_ = false;
        h2_offsets_span_ = {};
        h2_maxima_span_ = {};
        std::vector<uint64_t>{}.swap(h2_offsets_);
        std::vector<H2Maximum>{}.swap(h2_maxima_);
    }

    bool
    h2_sparse_dimension(size_t dim) const {
        return (plists_wnnzs_fmts_msk_span_[dim >> 3] & (1u << (dim & 7))) != 0;
    }

    static void
    h2_require(bool condition, const char* message) {
        if (!condition) {
            throw std::invalid_argument(message);
        }
    }

    // Unit-query bounds cover the actual fused SVE denominator and scalar
    // association orders. U8 also covers clamp-then-correct arithmetic. The
    // margin is an empirical FP32 guard, not a proof for arbitrary queries,
    // long FP32 suffix sums, or the existing approximate ratio policy.
    static float
    h2_bm25_maximum(float tf, float dl, float p1, float p2, float p3) {
        if (tf == 0) {
            return 0;
        }

        const volatile float product = p3 * dl;
        const float fused_norm = std::fma(p3, dl, p2);
        const float norm = p2 + product;
        const float denominator = std::min({tf + fused_norm, tf + norm, (tf + p2) + product});
        float maximum = p1 * tf / denominator;
        if constexpr (is_bm25_u8) {
            if (tf > 255) {
                const float capped = p1 * 255 / std::min({255 + fused_norm, 255 + norm, (255 + p2) + product});
                for (float n : {norm, fused_norm}) {
                    const float correction = p1 * (tf / (tf + n) - 255.0f / (255.0f + n));
                    maximum = std::max(maximum, capped + correction);
                }
            }
        }

        h2_require(denominator > 0 && std::isfinite(maximum), "Nonfinite H2 BM25 scoring arithmetic");

        return maximum;
    }

    float
    h2_maximum(size_t dim, size_t entry) const {
        return static_cast<float>(h2_maxima_span_[h2_offsets_span_[dim] + entry]);
    }

    bool
    validate_h2_sections(const std::vector<InvertedIndexSectionHeader>& headers, size_t file_bytes) const {
        uint64_t previous_end = first_section_offset(headers.size());
        std::unordered_set<InvertedIndexSectionType> types;
        for (const auto& header : headers) {
            if (header.offset < previous_end || header.offset > file_bytes ||
                header.size > file_bytes - header.offset || !types.insert(header.type).second) {
                return false;
            }

            switch (header.type) {
                case InvertedIndexSectionType::POSTING_LISTS:
                    if (header.size < posting_header_bytes()) {
                        return false;
                    }
                    break;

                case InvertedIndexSectionType::MAX_SCORES_PER_DIM:
                    if (header.size != uint64_t{this->nr_inner_dims_} * sizeof(float)) {
                        return false;
                    }
                    break;

                case InvertedIndexSectionType::ROW_SUMS:
                    if (header.size != uint64_t{this->nr_rows_} * sizeof(float)) {
                        return false;
                    }
                    break;

                default:
                    break;
            }

            previous_end = header.offset + header.size;
        }

        return types.contains(InvertedIndexSectionType::POSTING_LISTS) &&
               types.contains(InvertedIndexSectionType::MAX_SCORES_PER_DIM) &&
               types.contains(InvertedIndexSectionType::SINDI_H2);
    }

    template <bool Validate>
    void
    load_h2(const MemoryIOReader& reader, const InvertedIndexSectionHeader& section) {
        const auto started = std::chrono::steady_clock::now();
        const auto offset_count = size_t{this->nr_inner_dims_} + 1;
        const auto prefix_size = kH2HeaderBytes + offset_count * sizeof(uint64_t);
        const auto* data = reader.data() + section.offset;
        h2_require(reinterpret_cast<uintptr_t>(data) % alignof(uint64_t) == 0 && section.size >= prefix_size &&
                       (section.size - prefix_size) % sizeof(H2Maximum) == 0,
                   "Invalid H2 section layout");

        uint32_t format[2];
        std::memcpy(format, data, sizeof(format));
        h2_require(format[0] == kH2Version && format[1] == static_cast<uint32_t>(posting_quant_type<QuantType>()),
                   "Invalid H2 section format");

        IndexScorerConfig scorer{.scorer_type = is_ip ? IndexScorerType::IP : IndexScorerType::BM25};
        if constexpr (is_bm25) {
            float params[3];
            std::memcpy(params, data + sizeof(format), sizeof(params));

            scorer.scorer_params.bm25 = {.k1 = params[0], .b = params[1], .avgdl = params[2]};
            h2_require(valid_h2_scorer(scorer), "Invalid H2 build scorer");
            h2_require(row_sums_span_.size() == this->nr_rows_, "Missing H2 BM25 document lengths");

            if constexpr (Validate) {
                for (const float length : row_sums_span_) {
                    h2_require(std::isfinite(length) && length >= 0, "Invalid H2 document length");
                }
            }
        }

        const std::span offsets{reinterpret_cast<const uint64_t*>(data + kH2HeaderBytes), offset_count};
        const std::span maxima{reinterpret_cast<const H2Maximum*>(data + prefix_size),
                               (section.size - prefix_size) / sizeof(H2Maximum)};
        h2_require(offsets.front() == 0 && offsets.back() == maxima.size(), "Invalid H2 table offsets");
        h2_require(plists_dim_offsets_span_.size() == offset_count && plists_dim_offsets_span_.front() == 0,
                   "Invalid H2 posting offset layout");

        if constexpr (Validate) {
            h2_require(std::is_sorted(plists_dim_offsets_span_.begin(), plists_dim_offsets_span_.end()),
                       "Invalid H2 posting offset order");
        }

        // The scatter kernels use stored IDs to index window-sized buffers.
        // Validate IDs and window coverage without loading values or rescoring BM25 postings.
        std::vector<sindi::RefinementSeek> seeks(refine_ ? this->nr_inner_dims_ : 0);
        const uint32_t bits = 32 - __builtin_clz(window_size_), mask = (1u << bits) - 1;
        const auto windows_started = std::chrono::steady_clock::now();
        if (Validate || refine_) {
            parallel_for(this->nr_inner_dims_, [&](size_t dim) {
                const auto counts = encoded_window_nnzs(dim);
                const bool sparse = h2_sparse_dimension(dim);
                const auto width = sparse ? sizeof(uint32_t) : sizeof(uint16_t);
                const auto entries = counts.size() / width;
                if constexpr (Validate) {
                    h2_require(counts.size() % width == 0 && entries <= nr_windows_ &&
                                   (sparse || entries == nr_windows_) && offsets[dim] <= offsets[dim + 1] &&
                                   offsets[dim + 1] <= maxima.size() && offsets[dim + 1] - offsets[dim] == entries,
                               "Invalid H2 window offsets");
                }

                std::span<const uint16_t> ids;
                if constexpr (Validate) {
                    const auto start = plists_dim_offsets_span_[dim];
                    ids = total_plists_ids_flat_span_.subspan(start, plists_dim_offsets_span_[dim + 1] - start);
                }

                auto* seek = refine_ ? &seeks[dim] : nullptr;
                if (seek) {
                    seek->sparse = sparse;
                    seek->offsets.reserve(entries + 1);
                    if (sparse) {
                        seek->windows.reserve(entries);
                    }
                }

                size_t position = 0;
                uint32_t previous_window = 0;
                for (size_t i = 0; i < entries; ++i) {
                    uint32_t window = i;
                    uint32_t count;
                    if (sparse) {
                        uint32_t entry = 0;
                        std::memcpy(&entry, counts.data() + i * width, width);

                        window = entry >> bits;
                        count = entry & mask;
                        if constexpr (Validate) {
                            h2_require(count != 0 && (i == 0 || previous_window < window),
                                       "Invalid H2 sparse window order");
                        }
                    } else {
                        uint16_t entry = 0;
                        std::memcpy(&entry, counts.data() + i * width, width);
                        count = entry;
                    }

                    if constexpr (Validate) {
                        h2_require(window < nr_windows_ && count <= ids.size() - position, "Invalid H2 window count");
                    }

                    if constexpr (Validate) {
                        const size_t doc_start = size_t{window} * window_size_;
                        const size_t window_docs = std::min<size_t>(window_size_, this->nr_rows_ - doc_start);
                        h2_require(count <= window_docs, "Invalid H2 window size");
                        if (count != 0) {
                            const auto first = ids.begin() + position;
                            const auto last = first + count;
                            h2_require(last[-1] < window_docs &&
                                           std::adjacent_find(first, last, std::greater_equal<uint16_t>{}) == last,
                                       "Invalid H2 posting IDs");
                        }
                    }

                    if (seek) {
                        seek->offsets.push_back(static_cast<uint32_t>(position));
                        if (sparse) {
                            seek->windows.push_back(window);
                        }
                    }

                    if constexpr (Validate) {
                        const auto bound = static_cast<float>(maxima[offsets[dim] + i]);
                        h2_require(std::isfinite(bound) && bound >= 0, "Invalid H2 window maximum");
                    }

                    position += count;
                    previous_window = window;
                }

                if constexpr (Validate) {
                    h2_require(position == ids.size(), "Incomplete H2 postings");
                }

                if (seek) {
                    seek->offsets.push_back(static_cast<uint32_t>(position));
                }
            });
        }

        const auto windows_completed = std::chrono::steady_clock::now();
        refinement_seek_ = std::move(seeks);
        h2_offsets_span_ = offsets;
        h2_maxima_span_ = maxima;
        h2_scorer_ = scorer;
        h2_ready_ = true;
        const auto completed = std::chrono::steady_clock::now();
        LOG_KNOWHERE_INFO_ << "SINDI H2 persisted load: validated=" << Validate
                           << ", seconds=" << std::chrono::duration<double>(completed - started).count()
                           << ", window_pass_seconds="
                           << std::chrono::duration<double>(windows_completed - windows_started).count();
    }

    void
    build_h2() {
        h2_require(valid_h2_scorer(), "Invalid H2 scorer parameters");

        const auto config = this->get_scorer_config();
        float p1 = 0;
        float p2 = 0;
        float p3 = 0;

        if constexpr (is_bm25) {
            const auto& bm = config.scorer_params.bm25;
            p1 = bm.k1 + 1;
            p2 = bm.k1 * (1 - bm.b);
            p3 = bm.k1 * bm.b / bm.avgdl;
            h2_require(std::isfinite(p1) && std::isfinite(p2) && std::isfinite(p3), "Invalid H2 BM25 coefficients");
            h2_require(row_sums_span_.size() == this->nr_rows_, "Missing H2 BM25 document lengths");
            for (float dl : row_sums_span_) {
                h2_require(std::isfinite(dl) && dl >= 0, "Invalid H2 document length");
            }
        }

        h2_require(plists_wnnzs_fmts_msk_span_.size() >= (this->nr_inner_dims_ + 7ull) / 8,
                   "Missing H2 window format mask");

        std::vector<uint64_t> offsets(this->nr_inner_dims_ + 1ull, 0);
        for (size_t dim = 0; dim < this->nr_inner_dims_; ++dim) {
            const bool sparse = h2_sparse_dimension(dim);
            const auto bytes = encoded_window_nnzs(dim).size();

            const size_t width = sparse ? sizeof(uint32_t) : sizeof(uint16_t);
            h2_require(bytes % width == 0 && (sparse || bytes / width == nr_windows_), "Invalid H2 window metadata");

            const size_t count = bytes / width;
            h2_require(count <= nr_windows_ && count <= std::numeric_limits<size_t>::max() - offsets[dim],
                       "Invalid H2 summary count");
            offsets[dim + 1] = offsets[dim] + count;
        }

        std::vector<H2Maximum> maxima(offsets.back());
        std::vector<sindi::RefinementSeek> seeks(refine_ ? this->nr_inner_dims_ : 0);
        const uint32_t bits = 32 - __builtin_clz(window_size_), mask = (1u << bits) - 1;

        parallel_for(this->nr_inner_dims_, [&](size_t dim) {
            const auto counts = encoded_window_nnzs(dim);
            const bool sparse = h2_sparse_dimension(dim);
            const auto ids = posting_ids(dim);
            const auto vals = posting_vals(dim);
            h2_require(ids.size() == vals.size(), "Mismatched H2 postings");
            const size_t entries = offsets[dim + 1] - offsets[dim];
            auto* seek = refine_ ? &seeks[dim] : nullptr;
            if (seek) {
                h2_require(ids.size() <= std::numeric_limits<uint32_t>::max(), "Invalid refinement posting offsets");
                seek->sparse = sparse;
                seek->offsets.reserve(entries + 1);
                if (sparse) {
                    seek->windows.reserve(entries);
                }
            }

            const size_t begin = plists_dim_offsets_span_[dim];
            auto [overflow, overflow_end] = bm25_u8_overflow_range(begin, plists_dim_offsets_span_[dim + 1]);
            size_t offset = 0;
            uint32_t previous_window = 0;

            for (size_t i = 0; i < entries; ++i) {
                uint32_t wid = i;
                uint32_t count = 0;
                if (sparse) {
                    uint32_t entry;
                    std::memcpy(&entry, counts.data() + i * sizeof(entry), sizeof(entry));
                    wid = entry >> bits;
                    count = entry & mask;
                    h2_require(count > 0 && (i == 0 || wid > previous_window), "Invalid sparse H2 window order");
                } else {
                    uint16_t entry;
                    std::memcpy(&entry, counts.data() + i * sizeof(entry), sizeof(entry));
                    count = entry;
                }

                h2_require(wid < nr_windows_ && count <= window_size_ && count <= vals.size() - offset,
                           "Invalid H2 window posting count");
                if (seek) {
                    seek->offsets.push_back(static_cast<uint32_t>(offset));
                    if (sparse) {
                        seek->windows.push_back(wid);
                    }
                }

                const size_t doc_start = size_t(wid) * window_size_;
                float maximum = 0;
                for (size_t j = offset; j < offset + count; ++j) {
                    h2_require(ids[j] < window_size_ && doc_start + ids[j] < this->nr_rows_ &&
                                   (j == offset || ids[j] > ids[j - 1]),
                               "Invalid H2 posting ID");

                    float value;
                    if constexpr (is_ip) {
                        value = static_cast<float>(vals[j]);
                        h2_require(std::isfinite(value) && value >= 0, "Invalid H2 represented IP value");
                    } else {
                        const float tf = bm25_posting_value(begin + j, vals[j], overflow, overflow_end);
                        value = h2_bm25_maximum(tf, row_sums_span_[doc_start + ids[j]], p1, p2, p3);
                    }

                    maximum = std::max(maximum, value);
                }

                if constexpr (is_bm25) {
                    if (maximum > 0) {
                        maximum = std::nextafter(maximum * (1 + 16 * std::numeric_limits<float>::epsilon()),
                                                 std::numeric_limits<float>::infinity());
                    }

                    h2_require(std::isfinite(maximum), "Nonfinite H2 maximum");
                }

                maxima[offsets[dim] + i] = static_cast<H2Maximum>(maximum);
                offset += count;
                previous_window = wid;
            }

            h2_require(offset == vals.size() && overflow == overflow_end, "Incomplete H2 posting coverage");
            if (seek) {
                seek->offsets.push_back(static_cast<uint32_t>(offset));
            }
        });

        // Commit only a complete cache. Nothing partially built becomes visible.
        if (refine_) {
            refinement_seek_ = std::move(seeks);
        }
        h2_offsets_ = std::move(offsets);
        h2_maxima_ = std::move(maxima);
        h2_offsets_span_ = h2_offsets_;
        h2_maxima_span_ = h2_maxima_;
        h2_scorer_ = config;
        h2_ready_ = true;
        LOG_KNOWHERE_INFO_ << "SINDI H2 summaries built: entries=" << h2_summary_count()
                           << ", bytes=" << h2_summary_bytes();
    }

    void
    store_sealed_value(size_t offset, DataType value) noexcept {
        total_plists_vals_flat_[offset] = quantize_value(value);
    }

    void
    finalize_sealed_bm25_u8_overflows(const std::vector<std::vector<Bm25U8Overflow>>& overflows_by_worker) {
        if constexpr (is_bm25_u8) {
            size_t count = 0;
            for (const auto& worker_overflows : overflows_by_worker) {
                count += worker_overflows.size();
            }

            std::vector<Bm25U8Overflow> overflows;
            overflows.reserve(count);
            for (const auto& worker_overflows : overflows_by_worker) {
                overflows.insert(overflows.end(), worker_overflows.begin(), worker_overflows.end());
            }
            std::sort(overflows.begin(), overflows.end(),
                      [](const auto& lhs, const auto& rhs) { return lhs.posting_offset < rhs.posting_offset; });

            bm25_u8_overflow_offsets_.resize(count);
            bm25_u8_overflow_values_.resize(count);
            for (size_t i = 0; i < count; ++i) {
                bm25_u8_overflow_offsets_[i] = overflows[i].posting_offset;
                bm25_u8_overflow_values_[i] = overflows[i].value;
            }
            refresh_bm25_u8_overflow_spans();
            LOG_KNOWHERE_INFO_ << "SindiInvertedIndex BM25 U8 overflow sidecar built: count=" << count
                               << ", bytes=" << count * (sizeof(uint32_t) + sizeof(uint16_t));
        }
    }

    void
    refresh_bm25_u8_overflow_spans() noexcept {
        bm25_u8_overflow_offsets_span_ =
            std::span<const uint32_t>(bm25_u8_overflow_offsets_.data(), bm25_u8_overflow_offsets_.size());
        bm25_u8_overflow_values_span_ =
            std::span<const uint16_t>(bm25_u8_overflow_values_.data(), bm25_u8_overflow_values_.size());
    }

    [[nodiscard]] std::pair<uint32_t, uint32_t>
    bm25_u8_overflow_range(size_t posting_begin, size_t posting_end) const noexcept {
        if constexpr (is_bm25_u8) {
            const auto first = std::lower_bound(bm25_u8_overflow_offsets_span_.begin(),
                                                bm25_u8_overflow_offsets_span_.end(), posting_begin);
            const auto last = std::lower_bound(first, bm25_u8_overflow_offsets_span_.end(), posting_end);
            return {static_cast<uint32_t>(first - bm25_u8_overflow_offsets_span_.begin()),
                    static_cast<uint32_t>(last - bm25_u8_overflow_offsets_span_.begin())};
        } else {
            return {0, 0};
        }
    }

    [[nodiscard]] float
    bm25_posting_value(size_t posting_offset, QuantType value, uint32_t& overflow_cursor,
                       uint32_t overflow_end) const noexcept {
        if constexpr (is_bm25_u8) {
            if (overflow_cursor < overflow_end && bm25_u8_overflow_offsets_span_[overflow_cursor] == posting_offset) {
                return bm25_u8_overflow_values_span_[overflow_cursor++];
            }
        }
        return std::abs(static_cast<float>(value));
    }

    [[nodiscard]] float
    apply_bm25_u8_overflow_corrections(uint32_t posting_begin, uint32_t window_posting_offset,
                                       const uint16_t* posting_ids, uint16_t window_nnz, uint32_t overflow_begin,
                                       uint32_t overflow_end, float qval, float* scores, float current_max, float k1,
                                       float b, float avgdl, const float* row_sums, const BitsetView* bitset = nullptr,
                                       size_t docid_start = 0) const noexcept {
        if constexpr (is_bm25_u8) {
            const float p1 = k1 + 1.0f;
            const float p2 = k1 * (1.0f - b);
            const float p3 = k1 * b / avgdl;
            const uint32_t window_begin = posting_begin + window_posting_offset;
            for (uint32_t i = overflow_begin; i < overflow_end; ++i) {
                const uint32_t local_offset = bm25_u8_overflow_offsets_span_[i] - window_begin;
                if (local_offset >= window_nnz) {
                    continue;
                }
                const uint16_t docid = posting_ids[local_offset];
                if (bitset != nullptr && bitset->test(static_cast<int64_t>(docid_start + docid))) {
                    continue;
                }
                const float dl_term = p2 + p3 * row_sums[docid];
                const float true_tf = static_cast<float>(bm25_u8_overflow_values_span_[i]);
                const float correction = qval * p1 * (true_tf / (true_tf + dl_term) - 255.0f / (255.0f + dl_term));
                const float corrected_score = (scores[docid] += correction);
                current_max = std::max(current_max, corrected_score);
            }
        }
        return current_max;
    }

    [[nodiscard]] static uint16_t
    bm25_u16_value(DataType value) noexcept {
        // Match the existing BM25 u16 representation: truncate fractional TF
        // values and saturate values outside the representable range.
        const float bounded =
            std::clamp(static_cast<float>(value), 0.0f, static_cast<float>(std::numeric_limits<uint16_t>::max()));
        return static_cast<uint16_t>(bounded);
    }

    [[nodiscard]] QuantType
    quantize_value(DataType value) const {
        if constexpr (is_bm25_u8) {
            return static_cast<uint8_t>(std::min<uint16_t>(bm25_u16_value(value), 255));
        } else if constexpr (is_bm25) {
            return static_cast<QuantType>(bm25_u16_value(value));
        } else {
            const auto half = static_cast<QuantType>(static_cast<float>(value));
            return packed_ ? sindi::decode_e5m7_half(sindi::encode_e5m7(half)) : half;
        }
    }

    [[nodiscard]] std::span<const uint16_t>
    posting_ids(size_t dim_id) const {
        if (!total_plists_ids_flat_span_.empty()) {
            const size_t begin = plists_dim_offsets_span_[dim_id];
            const size_t count = plists_dim_offsets_span_[dim_id + 1] - begin;
            return total_plists_ids_flat_span_.subspan(begin, count);
        }
        return total_plists_ids_spans_[dim_id];
    }

    [[nodiscard]] std::span<const QuantType>
    posting_vals(size_t dim_id) const {
        if (!total_plists_vals_flat_span_.empty()) {
            const size_t begin = plists_dim_offsets_span_[dim_id];
            const size_t count = plists_dim_offsets_span_[dim_id + 1] - begin;
            return total_plists_vals_flat_span_.subspan(begin, count);
        }
        return total_plists_vals_spans_[dim_id];
    }

    [[nodiscard]] std::span<const uint8_t>
    encoded_window_nnzs(size_t dim_id) const {
        if (!plists_window_nnzs_offsets_.empty()) {
            const size_t begin = plists_window_nnzs_offsets_[dim_id];
            const size_t count = plists_window_nnzs_offsets_[dim_id + 1] - begin;
            return std::span<const uint8_t>(plists_window_nnzs_flat_.data(), plists_window_nnzs_flat_.size())
                .subspan(begin, count);
        }
        return plists_window_nnzs_spans_[dim_id];
    }

    // Global posting lists (per dimension, concatenated across windows)
    using aligned_u16_vec = std::vector<uint16_t, aligned_allocator<uint16_t, 64>>;
    using aligned_quant_vec = std::vector<QuantType, aligned_allocator<QuantType, 64>>;
    std::vector<aligned_u16_vec> total_plists_ids_;
    std::vector<aligned_quant_vec> total_plists_vals_;
    std::vector<std::span<const uint16_t>> total_plists_ids_spans_;
    std::vector<std::span<const QuantType>> total_plists_vals_spans_;
    // flatten posting for sealed index
    aligned_u16_vec total_plists_ids_flat_;
    aligned_quant_vec total_plists_vals_flat_;
    std::span<const uint16_t> total_plists_ids_flat_span_;
    std::span<const QuantType> total_plists_vals_flat_span_;
    // Window sizes encoding (per-dim window nnz) and bitset of formats
    // Bit=1 means sparse format (wid, wnnz pairs), Bit=0 means dense format (one entry per window)
    std::vector<uint8_t> plists_wnnzs_fmts_msk_;
    std::span<const uint8_t> plists_wnnzs_fmts_msk_span_;
    std::vector<std::vector<uint16_t>> window_index_plists_sz_;
    std::vector<std::span<const uint16_t>> window_index_plists_sz_spans_;
    std::vector<std::vector<uint8_t>> plists_window_nnzs_;
    std::vector<std::span<const uint8_t>> plists_window_nnzs_spans_;
    std::vector<uint8_t> plists_window_nnzs_flat_;
    std::vector<size_t> plists_window_nnzs_offsets_;
    std::vector<uint32_t> plists_dim_offsets_;
    std::span<const uint32_t> plists_dim_offsets_span_;
    std::vector<float> max_scores_per_dim_;
    std::span<const float> max_scores_per_dim_span_;

    // U8 keeps the hot posting array compact and stores exact TF only for values above 255.
    // Offsets are global positions in the dimension-concatenated posting array.
    std::vector<uint32_t> bm25_u8_overflow_offsets_;
    std::vector<uint16_t> bm25_u8_overflow_values_;
    std::span<const uint32_t> bm25_u8_overflow_offsets_span_;
    std::span<const uint16_t> bm25_u8_overflow_values_span_;

    // Row sums only needed for BM25
    std::vector<float> row_sums_;
    std::span<const float> row_sums_span_;

    // Document reordering (sealed only). After nullable composition this array
    // is shared with IndexNode::IdMap, and backend filters/results use storage IDs.
    bool doc_reorder_{false};
    reorder::BpKmeansOptions doc_reorder_options_;
    std::span<const int32_t> doc_order_span_;
    IdArray doc_order_ids_;
    BitmapArray published_validity_;
    size_t doc_order_out_count_{0};
    bool doc_order_public_{false};
    bool doc_order_delegated_{false};

    bool
    validate_packed_file(const MemoryIOReader& reader) {
        try {
            const auto* data = reader.data();
            const size_t size = reader.total_;
            auto u32 = [&](size_t offset) {
                if (offset > size || size - offset < 4) {
                    throw std::runtime_error("Truncated packed header");
                }

                uint32_t value;
                std::memcpy(&value, data + offset, 4);

                return value;
            };

            if (size < 36 || u32(16) != static_cast<uint32_t>(packed_quant_type())) {
                return false;
            }

            const size_t dims = u32(12), sections = u32(32);
            if (sections < 3 || sections > (size - 36) / sizeof(InvertedIndexSectionHeader)) {
                return false;
            }

            const size_t directory_end = 36 + sections * sizeof(InvertedIndexSectionHeader);

            std::vector<InvertedIndexSectionHeader> headers(sections);
            std::memcpy(headers.data(), data + 36, sections * sizeof(InvertedIndexSectionHeader));

            std::unordered_set<uint32_t> types;
            for (const auto& h : headers) {
                switch (h.type) {
                    case InvertedIndexSectionType::POSTING_LISTS:
                    case InvertedIndexSectionType::DIM_MAP_REVERSE:
                    case InvertedIndexSectionType::DIM_MAP_MPHF:
                    case InvertedIndexSectionType::MAX_SCORES_PER_DIM:
                    case InvertedIndexSectionType::SINDI_REFINEMENT:
                    case InvertedIndexSectionType::SINDI_DOC_ORDER:
                        break;
                    case InvertedIndexSectionType::ROW_SUMS:
                        if constexpr (is_bm25)
                            break;
                        return false;
                    default:
                        return false;
                }

                if (!types.insert(static_cast<uint32_t>(h.type)).second || h.offset < directory_end ||
                    h.offset > size || h.size > size - h.offset) {
                    return false;
                }
            }

            auto by_offset = headers;
            std::sort(by_offset.begin(), by_offset.end(),
                      [](const auto& a, const auto& b) { return a.offset < b.offset; });

            for (size_t i = 1; i < by_offset.size(); ++i) {
                if (by_offset[i - 1].offset + by_offset[i - 1].size > by_offset[i].offset) {
                    return false;
                }
            }

            auto* h = find_section_header(headers, InvertedIndexSectionType::POSTING_LISTS);
            auto* reverse = find_section_header(headers, InvertedIndexSectionType::DIM_MAP_REVERSE);
            if (!reverse || ((reinterpret_cast<uintptr_t>(data) + reverse->offset) % alignof(uint32_t))) {
                return false;
            }

            auto* maxima = find_section_header(headers, InvertedIndexSectionType::MAX_SCORES_PER_DIM);
            if (!h || !maxima || !find_section_header(headers, InvertedIndexSectionType::DIM_MAP_REVERSE) ||
                maxima->size != dims * 4 || h->size < posting_header_bytes() ||
                ((is_ip && u32(h->offset + 4) != 4096) || u32(h->offset + 4) < min_window_size ||
                 u32(h->offset + 4) > (packed_u16_ids_ ? max_window_size : 4096)) ||
                u32(h->offset + 12) != 1 || u32(h->offset + 16) != packed_id_layout() ||
                u32(h->offset + 20) != static_cast<uint32_t>(packed_quant_type())) {
                return false;
            }

            if (u32(h->offset + 8) != (uint64_t(u32(4)) + u32(h->offset + 4) - 1) / u32(h->offset + 4)) {
                return false;
            }

            if constexpr (is_bm25) {
                if (types.count(static_cast<uint32_t>(InvertedIndexSectionType::SINDI_REFINEMENT))) {
                    return false;
                }

                const auto* lengths = find_section_header(headers, InvertedIndexSectionType::ROW_SUMS);
                if ((u32(4) && !lengths) ||
                    (lengths && (lengths->size != uint64_t(u32(4)) * 4 || lengths->offset % 4))) {
                    return false;
                }

                sindi::Bm25U4Lut lut;
                std::memcpy(lut.decode.data(), data + h->offset + 24, 16);
                std::memcpy(lut.ends.data(), data + h->offset + 40, 16);

                float params[3];
                std::memcpy(params, data + h->offset + 56, 12);

                if (!std::isfinite(params[1]) || params[1] < 0 || params[1] > 1 || !std::isfinite(params[2]) ||
                    params[2] < 1) {
                    return false;
                }

                lut.k1 = params[0];
                lut.validate_and_encode();
            }

            size_t pos = h->offset + posting_header_bytes(), end = h->offset + h->size;
            auto advance = [&](size_t bytes) {
                if (pos > end || bytes > end - pos) {
                    throw std::runtime_error("Truncated packed postings");
                }

                pos += bytes;
            };

            advance((dims + 7) / 8);
            if (dims > (end - pos) / 4) {
                return false;
            }

            for (size_t i = 0; i < dims; ++i) {
                advance(4);
                const auto bytes = u32(pos - 4);
                advance(bytes);
            }

            const size_t offsets = pos;
            advance((dims + 1) * 4);
            if (u32(offsets) != 0) {
                return false;
            }

            for (size_t i = 0; i < dims; ++i) {
                if (u32(offsets + 4 * i) > u32(offsets + 4 * (i + 1))) {
                    return false;
                }
            }

            const auto count = u32(offsets + dims * 4);
            const auto bytes = packed_id_bytes(count);
            advance(bytes);

            const auto value_bytes = packed_value_bytes(count);
            advance(value_bytes);

            if (pos != end) {
                return false;
            }

            if ((count & 1) && ((data[end - 1] & 0xf0) || (!packed_u16_ids_ && (data[end - value_bytes - 1] & 0xf0)))) {
                return false;
            }

            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    bool packed_ = false;
    bool packed_u16_ids_ = false;
    bool packed_ready_ = false;
    std::vector<uint8_t> packed_ids_, packed_vals_;
    // Growing E5M7 owns each dimension separately: appending never shifts another
    // dimension's postings or changes its 12-bit pair alignment. Sealed storage
    // continues to use the global packed arrays and existing file format.
    struct GrowingPackedList {
        std::vector<uint8_t> ids, vals;
        uint32_t count = 0;

        void
        append(uint16_t id, uint16_t value) {
            const size_t bytes = sindi::packed12_bytes(size_t(count) + 1);
            if (bytes > ids.capacity()) {
                // Geometric 1.25x growth keeps amortized append cost without the
                // up-to-2x payload slack of the default vector growth policy.
                const size_t capacity = std::max(bytes, ids.capacity() + std::max<size_t>(1, ids.capacity() / 4));
                ids.reserve(capacity);
                vals.reserve(capacity);
            }
            ids.resize(bytes);
            vals.resize(bytes);
            sindi::pack12(ids.data(), count, id);
            sindi::pack12(vals.data(), count, value);
            ++count;
        }
    };
    std::vector<GrowingPackedList> growing_packed_lists_;
    sindi::Bm25U4Lut lut_;

    constexpr InvertedIndexQuantType
    packed_quant_type() const {
        if constexpr (is_ip)
            return InvertedIndexQuantType::IP_E5M7;
        return packed_u16_ids_ ? InvertedIndexQuantType::BM25_U4_LUT_U16 : InvertedIndexQuantType::BM25_U4_LUT_U12;
    }
    constexpr uint32_t
    packed_id_layout() const {
        return packed_u16_ids_ ? 1u : 2u;
    }
    constexpr InvertedIndexEncoding
    packed_encoding() const {
        if constexpr (is_ip)
            return InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_E5M7;
        return packed_u16_ids_ ? InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U16_U4_LUT
                               : InvertedIndexEncoding::FIXED_DOCID_WINDOWS_U12_U4_LUT;
    }
    size_t
    packed_id_bytes(size_t n) const {
        return packed_u16_ids_ ? n * sizeof(uint16_t) : sindi::packed12_bytes(n);
    }
    size_t
    posting_header_bytes() const {
        return (packed_ ? 24 : 12) + (packed_ && is_bm25 ? 44 : 0);
    }
    static size_t
    packed_value_bytes(size_t n) {
        return is_ip ? sindi::packed12_bytes(n) : n / 2 + n % 2;
    }
    size_t
    packed_payload_bytes(size_t n) const {
        return packed_id_bytes(n) + packed_value_bytes(n);
    }
    std::span<const uint8_t> packed_ids_span_, packed_vals_span_;

    size_t
    posting_count(size_t dim) const {
        return plists_dim_offsets_span_[dim + 1] - plists_dim_offsets_span_[dim];
    }

    const uint8_t*
    packed_ids_data(size_t dim) const {
        if constexpr (AllowIncremental && is_ip)
            return growing_packed_lists_[dim].ids.data();
        return packed_ids_span_.data();
    }

    const uint8_t*
    packed_vals_data(size_t dim) const {
        if constexpr (AllowIncremental && is_ip)
            return growing_packed_lists_[dim].vals.data();
        return packed_vals_span_.data();
    }

    size_t
    packed_posting_offset(size_t dim, size_t pos) const {
        if constexpr (AllowIncremental && is_ip)
            return pos;
        return size_t(plists_dim_offsets_span_[dim]) + pos;
    }

    uint16_t
    posting_id_at(size_t dim, size_t pos) const {
        if (!packed_ready_)
            return posting_ids(dim)[pos];
        const auto posting = packed_posting_offset(dim, pos);
        if (packed_u16_ids_)
            return sindi::unpack_bm25_u16_id(packed_ids_data(dim), posting);
        return sindi::unpack12(packed_ids_data(dim), posting);
    }

    float
    posting_value_at(size_t dim, size_t pos) const {
        if (!packed_ready_)
            return static_cast<float>(posting_vals(dim)[pos]);
        const size_t posting = packed_posting_offset(dim, pos);
        if constexpr (is_bm25)
            return lut_.decode[sindi::unpack_bm25_u4(packed_vals_data(dim), posting)];
        else
            return sindi::decode_e5m7(sindi::unpack12(packed_vals_data(dim), posting));
    }

    float
    packed_dimension_maximum(size_t dim, const sindi::RefinementSeek& seek) const {
        float maximum = 0;
        for (size_t w = 0; w + 1 < seek.offsets.size(); ++w) {
            const uint32_t wid = seek.sparse ? seek.windows[w] : w;
            for (size_t j = seek.offsets[w]; j < seek.offsets[w + 1]; ++j) {
                float score = posting_value_at(dim, j);
                if constexpr (is_bm25) {
                    const auto& p = this->build_scorer_->config().scorer_params.bm25;
                    const float dl = row_sums_span_[size_t(wid) * window_size_ + posting_id_at(dim, j)];
                    score = (p.k1 + 1) * score / (score + p.k1 * (1 - p.b) + p.k1 * p.b / p.avgdl * dl);
                }
                maximum = std::max(maximum, score);
            }
        }
        return maximum;
    }

    void
    pack_postings() {
        if constexpr (is_ip) {
            const size_t count = plists_dim_offsets_span_.back();
            std::vector<uint8_t> ids(sindi::packed12_bytes(count), 0), vals(ids.size(), 0);
            // Each task owns both words of a global 12-bit pair, including
            // pairs crossing dimension boundaries. No two workers share a byte.
            // Values were quantized during filling, and their represented-value
            // maxima were already computed in the parallel construction phase.
            parallel_for((count + 1) / 2, [&](size_t pair) {
                const size_t begin = pair * 2;
                for (size_t i = begin; i < std::min(begin + 2, count); ++i) {
                    sindi::pack12(ids.data(), i, total_plists_ids_flat_span_[i]);
                    sindi::pack12(vals.data(), i, sindi::encode_e5m7(total_plists_vals_flat_span_[i]));
                }
            });

            packed_ids_.swap(ids);
            packed_vals_.swap(vals);

            packed_ids_span_ = packed_ids_;
            packed_vals_span_ = packed_vals_;
            max_scores_per_dim_span_ = max_scores_per_dim_;
            packed_ready_ = true;
        } else if constexpr (is_bm25_u8) {
            std::array<uint64_t, 256> histogram{};
            for (const auto tf : total_plists_vals_flat_span_) ++histogram[tf];
            lut_ = sindi::fit_bm25_u4_lut(histogram, this->build_scorer_->config().scorer_params.bm25.k1);
            const size_t count = plists_dim_offsets_span_.back();
            packed_ids_.assign(packed_id_bytes(count), 0);
            packed_vals_.assign(packed_value_bytes(count), 0);
            for (size_t i = 0; i < count; ++i) {
                if (packed_u16_ids_)
                    std::memcpy(packed_ids_.data() + i * sizeof(uint16_t), &total_plists_ids_flat_span_[i],
                                sizeof(uint16_t));
                else
                    sindi::pack12(packed_ids_.data(), i, total_plists_ids_flat_span_[i]);
                packed_vals_[i / 2] |= lut_.encode[total_plists_vals_flat_span_[i]] << (4 * (i & 1));
            }
            packed_ids_span_ = packed_ids_;
            packed_vals_span_ = packed_vals_;
            packed_ready_ = true;
            rebuild_refinement_seek();  // temporary window validation; never retained by unrefined storage
            max_scores_per_dim_.assign(this->nr_inner_dims_, 0);
            for (size_t d = 0; d < this->nr_inner_dims_; ++d)
                max_scores_per_dim_[d] = packed_dimension_maximum(d, refinement_seek_[d]);
            max_scores_per_dim_span_ = max_scores_per_dim_;
            std::vector<sindi::RefinementSeek>{}.swap(refinement_seek_);
            aligned_u16_vec{}.swap(total_plists_ids_flat_);
            aligned_quant_vec{}.swap(total_plists_vals_flat_);
            std::vector<aligned_u16_vec>{}.swap(total_plists_ids_);
            std::vector<aligned_quant_vec>{}.swap(total_plists_vals_);
            std::vector<std::span<const uint16_t>>{}.swap(total_plists_ids_spans_);
            std::vector<std::span<const QuantType>>{}.swap(total_plists_vals_spans_);
            total_plists_ids_flat_span_ = {};
            total_plists_vals_flat_span_ = {};
            std::vector<uint32_t>{}.swap(bm25_u8_overflow_offsets_);
            std::vector<uint16_t>{}.swap(bm25_u8_overflow_values_);
            bm25_u8_overflow_offsets_span_ = {};
            bm25_u8_overflow_values_span_ = {};
        }
        if constexpr (is_ip) {
            aligned_u16_vec{}.swap(total_plists_ids_flat_);
            aligned_quant_vec{}.swap(total_plists_vals_flat_);
            std::vector<aligned_u16_vec>{}.swap(total_plists_ids_);
            std::vector<aligned_quant_vec>{}.swap(total_plists_vals_);
            std::vector<std::span<const uint16_t>>{}.swap(total_plists_ids_spans_);
            std::vector<std::span<const QuantType>>{}.swap(total_plists_vals_spans_);
            total_plists_ids_flat_span_ = {};
            total_plists_vals_flat_span_ = {};
        }
    }

    bool h2_ = false;
    bool h2_ready_ = false;
    IndexScorerConfig h2_scorer_{};

    using H2Maximum = std::conditional_t<is_ip, knowhere::fp16, float>;

    static constexpr uint32_t kH2Version = 1;
    static constexpr size_t kH2HeaderBytes = 2 * sizeof(uint32_t) + 4 * sizeof(float);

    std::vector<uint64_t> h2_offsets_;
    std::vector<H2Maximum> h2_maxima_;
    std::span<const uint64_t> h2_offsets_span_;
    std::span<const H2Maximum> h2_maxima_span_;

    bool legacy_dim_map_mphf_trailer_workaround_{true};
    bool refine_ = false;
    std::vector<sindi::RefinementSeek> refinement_seek_;

    void
    rebuild_refinement_seek() {
        std::vector<sindi::RefinementSeek> seeks(this->nr_inner_dims_);
        const uint32_t bits = 32 - __builtin_clz(window_size_);
        const uint32_t mask = (1u << bits) - 1;

        for (size_t dim = 0; dim < seeks.size(); ++dim) {
            auto& seek = seeks[dim];
            const auto counts = encoded_window_nnzs(dim);
            const auto count_ids = posting_count(dim);

            seek.sparse = (plists_wnnzs_fmts_msk_span_[dim >> 3] & (1u << (dim & 7))) != 0;
            const size_t entries = seek.sparse ? counts.size() / 4 : nr_windows_;
            if (counts.size() != entries * (seek.sparse ? 4 : 2)) {
                throw std::runtime_error("Invalid refinement window counts");
            }

            seek.offsets.reserve(entries + 1);
            if (seek.sparse) {
                seek.windows.reserve(entries);
            }

            size_t sum = 0;
            for (size_t i = 0; i < entries; ++i) {
                uint32_t wid = i, count = 0;
                if (seek.sparse) {
                    uint32_t packed;
                    std::memcpy(&packed, counts.data() + i * 4, 4);
                    wid = packed >> bits;
                    count = packed & mask;
                    if (wid >= nr_windows_ || (i && seek.windows.back() >= wid)) {
                        throw std::runtime_error("Invalid refinement sparse windows");
                    }

                    seek.windows.push_back(wid);
                } else {
                    uint16_t value;
                    std::memcpy(&value, counts.data() + i * 2, 2);
                    count = value;
                }

                if (count > window_size_ || sum + count > count_ids) {
                    throw std::runtime_error("Invalid refinement posting count");
                }

                seek.offsets.push_back(static_cast<uint32_t>(sum));
                // Builders emit document order; validate it also on deserialization.
                for (size_t j = sum; j < sum + count; ++j) {
                    const float represented = posting_value_at(dim, j);
                    if (!std::isfinite(represented) || represented < 0 ||
                        uint64_t(wid) * window_size_ + posting_id_at(dim, j) >= this->nr_rows_ ||
                        posting_id_at(dim, j) >= window_size_ ||
                        (j > sum && posting_id_at(dim, j - 1) >= posting_id_at(dim, j))) {
                        // no good
                        throw std::runtime_error("Invalid refinement posting IDs");
                    }
                }

                sum += count;
            }

            if (sum != count_ids || sum > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("Invalid refinement posting offsets");
            }

            seek.offsets.push_back(static_cast<uint32_t>(sum));
        }

        refinement_seek_.swap(seeks);
    }

    std::pair<uint32_t, uint32_t>
    window_posting_range(uint32_t dim, uint32_t window) const {
        return refinement_seek_.at(dim).range(window);
    }

    // Physical U16/FP16 lookup backend. Packed ID/value formats can replace this
    // operation without changing mass selection, pool sizing, or final selection.
    void
    score_candidate_ids(uint32_t dim, uint32_t begin, uint32_t end, float weight, std::span<const uint32_t> candidates,
                        std::span<float> scores) const {
        if (packed_) {
            for (size_t i = 0; i < candidates.size(); ++i) {
                const uint32_t local = candidates[i] % window_size_;
                uint32_t low = begin, high = end;
                while (low < high) {
                    const auto mid = low + (high - low) / 2;
                    if (posting_id_at(dim, mid) < local) {
                        low = mid + 1;
                    } else {
                        high = mid;
                    }
                }

                begin = low;
                if (low < end && posting_id_at(dim, low) == local) {
                    scores[i] = std::fma(weight, posting_value_at(dim, low), scores[i]);
                }
            }

            return;
        }

        const auto ids = posting_ids(dim);
        const auto vals = posting_vals(dim);
        if (begin == end)
            return;
        auto cursor = ids.begin() + begin;
        const auto stop = ids.begin() + end;
        for (size_t i = 0; i < candidates.size(); ++i) {
            const uint32_t local = candidates[i] % window_size_;
            cursor = std::lower_bound(cursor, stop, local);
            if (cursor != stop && *cursor == local)
                scores[i] = std::fma(weight, static_cast<float>(vals[cursor - ids.begin()]), scores[i]);
        }
    }

    void
    search_with_refinement(const SparseRow<DataType>& query, size_t k, float* distances, label_t* labels,
                           const BitsetView& bitset, const InvertedIndexSearchParams& params, bool use_h2) const {
        const auto count = sindi::refinement_pool_size(k, params.refine_k, this->nr_rows_);
        if (count == 0) {
            return;
        }

        const auto eligible =
            sindi::filter_query_dimensions(query, [&](uint32_t dim) { return this->dim_map_.lookup(dim).has_value(); });
        const auto selected = sindi::retain_validated_query_mass(eligible, params.refine_query_mass_percentage);
        auto coarse_query = parse_query_with_dim_map(selected, this->dim_map_, 0.0f);

        std::vector<float> coarse_scores(count, std::numeric_limits<float>::quiet_NaN());
        std::vector<label_t> coarse_ids(count, -1);
        search_coarse(std::move(coarse_query), count, coarse_scores.data(), coarse_ids.data(), bitset, params, use_h2);

        std::vector<uint32_t> candidates;
        candidates.reserve(count);
        for (auto id : coarse_ids) {
            if (id >= 0 && static_cast<size_t>(id) < this->nr_rows_ && (bitset.empty() || !bitset.test(id))) {
                candidates.push_back(static_cast<uint32_t>(id));
            }
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        std::vector<float> scores(candidates.size(), 0.0f);
        auto full = parse_query_with_dim_map(query, this->dim_map_, 0.0f);
        std::sort(full.begin(), full.end(), [&](const auto& a, const auto& b) {
            const float x = a.second * max_scores_per_dim_span_[a.first];
            const float y = b.second * max_scores_per_dim_span_[b.first];
            return x != y ? x > y : a.first < b.first;
        });

        for (const auto& [dim, weight] : full) {
            for (size_t start = 0; start < candidates.size();) {
                const auto window = candidates[start] / window_size_;
                size_t stop = start + 1;
                while (stop < candidates.size() && candidates[stop] / window_size_ == window) {
                    ++stop;
                }

                const auto [begin, end] = window_posting_range(dim, window);
                score_candidate_ids(dim, begin, end, weight,
                                    std::span<const uint32_t>(candidates).subspan(start, stop - start),
                                    std::span<float>(scores).subspan(start, stop - start));
                start = stop;
            }
        }

        std::vector<size_t> order(candidates.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return scores[a] != scores[b] ? (scores[a] > scores[b]) : (candidates[a] < candidates[b]);
        });

        for (size_t i = 0; i < std::min(k, order.size()); ++i) {
            labels[i] = candidates[order[i]];
            distances[i] = scores[order[i]];
        }
    }

    uint32_t window_size_{max_window_size};
    uint32_t nr_windows_{0};

    // Cursor for iterating over a dimension's posting list by windows
    struct PostingCursor {
        uint32_t dim_id{0};
        float qval{0.0f};
        const uint16_t* ids_base{nullptr};
        const QuantType* vals_base{nullptr};
        const uint8_t* wnnz_buf{nullptr};
        size_t wnnz_buf_sz{0};
        bool is_sparse{false};
        size_t cursor{0};       // for sparse format: byte offset into (wid, wnnz) pairs
        uint32_t offset{0};     // global postings offset for this dim
        uint32_t wnnz_bits{0};  // bit width for wnnz encoding
        uint32_t wnnz_mask{0};  // mask for extracting wnnz

        PostingCursor() = default;
        PostingCursor(uint32_t dim_id, float qval, const uint16_t* ids_base, const QuantType* vals_base,
                      const uint8_t* wnnz_buf, size_t wnnz_buf_sz, bool is_sparse, size_t cursor, uint32_t offset,
                      uint32_t wnnz_bits, uint32_t wnnz_mask)
            : dim_id(dim_id),
              qval(qval),
              ids_base(ids_base),
              vals_base(vals_base),
              wnnz_buf(wnnz_buf),
              wnnz_buf_sz(wnnz_buf_sz),
              is_sparse(is_sparse),
              cursor(cursor),
              offset(offset),
              wnnz_bits(wnnz_bits),
              wnnz_mask(wnnz_mask) {
        }

        // advance to next window, returns {start_offset, wnnz} for current window
        inline std::pair<uint32_t, uint16_t>
        advance_window(size_t widx) {
            uint32_t soff = offset;
            uint16_t wnnz = 0;
            if (is_sparse) {
                if (cursor + sizeof(uint32_t) <= wnnz_buf_sz) {
                    uint32_t wval;
                    std::memcpy(&wval, wnnz_buf + cursor, sizeof(uint32_t));
                    auto wid = wval >> wnnz_bits;
                    if (wid == widx) {
                        wnnz = static_cast<uint16_t>(wval & wnnz_mask);
                        offset += wnnz;
                        cursor += sizeof(uint32_t);
                    }
                }
            } else {
                std::memcpy(&wnnz, wnnz_buf + widx * sizeof(uint16_t), sizeof(uint16_t));
                offset += wnnz;
            }
            return {soff, wnnz};
        }
    };

    struct Bm25U8OverflowCursor {
        uint32_t posting_begin{0};
        const uint32_t* offsets{nullptr};
        uint32_t cursor{0};
        uint32_t end{0};
        uint32_t window_begin{0};
        uint32_t window_end{0};

        Bm25U8OverflowCursor(uint32_t posting_begin, const uint32_t* offsets, uint32_t cursor, uint32_t end)
            : posting_begin(posting_begin), offsets(offsets), cursor(cursor), end(end) {
        }

        inline void
        advance(uint32_t posting_offset) {
            window_begin = cursor;
            if (offsets != nullptr) {
                const uint32_t global_end = posting_begin + posting_offset;
                while (cursor < end && offsets[cursor] < global_end) {
                    ++cursor;
                }
            }
            window_end = cursor;
        }
    };

    struct Bm25U8QueryOverflowCursor {
        size_t query_cursor{0};
        Bm25U8OverflowCursor cursor;

        Bm25U8QueryOverflowCursor(size_t query_cursor, uint32_t posting_begin, const uint32_t* offsets,
                                  uint32_t cursor_begin, uint32_t cursor_end)
            : query_cursor(query_cursor), cursor(posting_begin, offsets, cursor_begin, cursor_end) {
        }
    };

    struct QueryCursors {
        std::vector<PostingCursor> postings;
        std::vector<Bm25U8QueryOverflowCursor> overflows;
    };

    QueryCursors
    make_query_cursors(std::span<const std::pair<uint32_t, float>> query) const {
        const uint32_t wnnz_bits = 32 - __builtin_clz(window_size_);
        const uint32_t wnnz_mask = (1u << wnnz_bits) - 1;

        QueryCursors result;
        auto& [cursors, overflow_cursors] = result;
        cursors.reserve(query.size());
        if constexpr (is_bm25_u8) {
            if (!bm25_u8_overflow_offsets_span_.empty()) {
                overflow_cursors.reserve(query.size());
            }
        }
        for (const auto& [qid, qval] : query) {
            const auto wnnz_buf_span = encoded_window_nnzs(qid);
            const auto ids = packed_ready_ ? std::span<const uint16_t>{} : posting_ids(qid);
            const auto vals = packed_ready_ ? std::span<const QuantType>{} : posting_vals(qid);

            bool is_sparse = !plists_wnnzs_fmts_msk_span_.empty() &&
                             ((plists_wnnzs_fmts_msk_span_[qid >> 3] & static_cast<uint8_t>(0x1u << (qid & 0x7))) != 0);

            cursors.emplace_back(static_cast<uint32_t>(qid),  // dim_id
                                 qval,                        // qval
                                 ids.data(),                  // ids_base
                                 vals.data(),                 // vals_base
                                 wnnz_buf_span.data(),        // wnnz_buf
                                 wnnz_buf_span.size(),        // wnnz_buf_sz
                                 is_sparse,                   // is_sparse
                                 0,                           // cursor
                                 0,                           // offset
                                 wnnz_bits,                   // wnnz_bits
                                 wnnz_mask                    // wnnz_mask
            );
            if constexpr (is_bm25_u8) {
                if (!bm25_u8_overflow_offsets_span_.empty()) {
                    const uint32_t posting_begin = plists_dim_offsets_span_[qid];
                    const auto [overflow_begin, overflow_end] =
                        bm25_u8_overflow_range(posting_begin, plists_dim_offsets_span_[qid + 1]);
                    if (overflow_begin != overflow_end) {
                        overflow_cursors.emplace_back(cursors.size() - 1, posting_begin,
                                                      bm25_u8_overflow_offsets_span_.data(), overflow_begin,
                                                      overflow_end);
                    }
                }
            }
        }

        return result;
    }
};

using SindiInvertedIndexIP = SindiInvertedIndex<float, knowhere::fp16>;
using SindiInvertedIndexBM25 = SindiInvertedIndex<float, uint16_t>;
using SindiInvertedIndexBM25U8 = SindiInvertedIndex<float, uint8_t>;
using GrowableSindiInvertedIndexIP = SindiInvertedIndex<float, knowhere::fp16, true>;
using GrowableSindiInvertedIndexBM25 = SindiInvertedIndex<float, uint16_t, true>;

}  // namespace knowhere::sparse::inverted
