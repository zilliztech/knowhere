// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

// ListBlocks: TieredQ fast storage in caller memory. A block laid out for `capacity` rows is
//   factor u16[capacity] | correction u16[capacity] | centroid u8[capacity] | 64-byte aligned codes | read slack
// with the codes in TieredQ's blocks of 256 rows, the last one shortened to the rows left.
#include "index/ivf/tieredq/list_blocks.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#include "tieredq_fast_fine.h"
#include "tieredq_fast_rows.h"
#include "tieredq_fast_scan.h"

namespace knowhere::ivf_tieredq {

namespace detail = tq::tieredq_detail;

namespace {
static_assert(ListBlocks::capacity_granularity == detail::lookup_vector_docs);
static_assert(ListBlocks::fine_read_slack == detail::fine_read_slack);

// Kernels load whole chunks, which may run past a short last block.
constexpr size_t block_read_slack = detail::lookup_chunk_docs;

struct BlockLayout {
    size_t capacity, whole_blocks, tail_rows, codes_offset, codes_bytes;

    BlockLayout(size_t capacity_in, size_t pairs)
        : capacity(capacity_in),
          whole_blocks(capacity / detail::lookup_block_docs),
          tail_rows(capacity % detail::lookup_block_docs),
          codes_offset((capacity * (2 * sizeof(uint16_t) + sizeof(uint8_t)) + ListBlocks::alignment - 1) /
                       ListBlocks::alignment * ListBlocks::alignment),
          codes_bytes(capacity * pairs) {
    }
    [[nodiscard]] size_t
    bytes() const {
        return capacity == 0 ? 0 : codes_offset + codes_bytes + block_read_slack;
    }
};

// Points view, a copy of the scan layout, at a caller's block.
void
borrow(detail::FastScanCache& view, const uint8_t* block, size_t capacity) {
    const BlockLayout layout(capacity, view.lookup->pairs());
    view.count = capacity;
    view.blocks = layout.whole_blocks + (layout.tail_rows != 0 ? 1 : 0);
    const auto* halves = reinterpret_cast<const uint16_t*>(block);
    view.factor.borrow(halves, capacity);
    view.correction.borrow(halves + capacity, capacity);
    view.centroid.borrow(block + capacity * 2 * sizeof(uint16_t), capacity);
    auto& lookup = *view.lookup;
    lookup.codes.borrow(block + layout.codes_offset, layout.codes_bytes);
    lookup.tail_block = layout.tail_rows != 0 ? layout.whole_blocks : SIZE_MAX;
    lookup.tail_docs = layout.tail_rows;
}

void
store_stored_row(const detail::FastScanLookupCache& lookup, size_t code_bytes, uint8_t* block, size_t capacity,
                 size_t slot, const uint8_t* row) {
    const BlockLayout layout(capacity, lookup.pairs());
    const detail::Layout fields{code_bytes};
    auto* halves = reinterpret_cast<uint16_t*>(block);
    halves[slot] = fields.half(row, fields.factor_offset());
    halves[capacity + slot] = fields.half(row, fields.correction_offset());
    block[capacity * 2 * sizeof(uint16_t) + slot] = row[code_bytes];

    const size_t code_block = slot / detail::lookup_block_docs;
    const size_t stride = code_block == layout.whole_blocks ? layout.tail_rows : detail::lookup_block_docs;
    uint8_t* first_pair = block + layout.codes_offset + code_block * lookup.pairs() * detail::lookup_block_docs +
                          slot % detail::lookup_block_docs;
    // Each byte holds the nibbles of two code groups.
    for (size_t g = 0; g < lookup.groups.size(); ++g) {
        const auto code = detail::lookup_group_code(lookup, lookup.groups[g], row);
        const uint32_t shift = static_cast<uint32_t>(g % detail::lookup_pair_groups * detail::lookup_code_bits);
        const uint32_t nibble_mask = static_cast<uint32_t>(detail::lookup_table_entries - 1) << shift;
        uint8_t& pair = first_pair[g / detail::lookup_pair_groups * stride];
        pair = static_cast<uint8_t>((pair & ~nibble_mask) | (code << shift));
    }
}

// The kernel TieredQ picks for this CPU with its prepared query tables, whose type depends on that kernel.
struct Kernel {
    virtual ~Kernel() = default;
    virtual void
    prepare(const detail::FastScanCache& view, const tq::TieredQ& codec, const tq::TieredQQuery& weights) = 0;
    virtual void
    scan(size_t rows, float* scores, size_t stride) const = 0;
};

template <class Prepared, class Scan>
struct TypedKernel final : Kernel {
    TypedKernel(Prepared prepared_in, Scan scan_in) : prepared(std::move(prepared_in)), scan_rows(std::move(scan_in)) {
    }
    void
    prepare(const detail::FastScanCache& view, const tq::TieredQ& codec, const tq::TieredQQuery& weights) override {
        detail::with_fast_scan(
            view, codec, nullptr, 1,
            [&](auto&& next, size_t, auto) {
                if constexpr (std::is_same_v<std::decay_t<decltype(next)>, Prepared>) {
                    prepared = std::move(next);
                }
            },
            &weights);
    }
    void
    scan(size_t rows, float* scores, size_t stride) const override {
        scan_rows(prepared.data(), 1, 0, rows, scores, stride);
    }

    Prepared prepared;
    Scan scan_rows;
};

std::unique_ptr<Kernel>
make_kernel(const detail::FastScanCache& view, const tq::TieredQ& codec, const tq::TieredQQuery& weights) {
    std::unique_ptr<Kernel> kernel;
    detail::with_fast_scan(
        view, codec, nullptr, 1,
        [&](auto&& prepared, size_t, auto scan) {
            using Prepared = std::decay_t<decltype(prepared)>;
            kernel = std::make_unique<TypedKernel<Prepared, decltype(scan)>>(std::move(prepared), std::move(scan));
        },
        &weights);
    return kernel;
}
}  // namespace

ListBlocks::ListBlocks(const tq::TieredQ& codec) : codec_(codec) {
    using detail::FastFine;
    if (codec_.manifolds() > 1) {
        detail::bad("ListBlocks expects a single-manifold codec");
    }
    const auto prefix_widths = FastFine::plan_split_prefix(codec_.tiers_, codec_.levels_, codec_.sigma_,
                                                           codec_.config(), codec_.has_query_decoder());
    std::vector<std::vector<float>> prefix_books;
    if (!prefix_widths.empty()) {
        size_t fine_bytes = 0;
        auto tiers = FastFine::layout_per_tier(codec_.tiers_, prefix_widths, fine_bytes);
        prefix_books = FastFine::build_prefix_books(tiers, codec_.levels_);
        const double residual = FastFine::compute_prefix_residual(tiers, codec_.levels_, codec_.sigma_);
        auto prefix = codec_.prefix_view(FastFine::prefix_tiers(tiers));
        fine_ = std::make_shared<const FastFine>(FastFine{.prefix = std::move(prefix),
                                                          .tiers = std::move(tiers),
                                                          .fine_bytes = fine_bytes,
                                                          .reader = nullptr,
                                                          .prefix_books = prefix_books,
                                                          .prefix_residual = residual});
    }
    const auto& stored = stored_codec();
    if (!detail::fast_lookup_supported(stored.tiers_)) {
        detail::bad("unsupported fast lookup tiers");
    }
    auto projection = detail::build_fast_query_projection(stored.model_dimensions(),
                                                          detail::FastQueryBasis::from(stored), stored.mean_);
    geometry_ = detail::build_fast_lookup_cache(stored.levels_, stored.tiers_, std::move(projection), 0,
                                                stored.bytes_per_vector(), stored.code_bytes(),
                                                stored.config().num_centroids, nullptr, false, std::move(prefix_books));
    reader_ = std::make_shared<const detail::FastRowReader>(*geometry_, stored.coded_dimensions(), stored.code_bytes(),
                                                            stored.bytes_per_vector());
}

const tq::TieredQ&
ListBlocks::stored_codec() const {
    return fine_ ? fine_->prefix : codec_;
}

size_t
ListBlocks::block_bytes(size_t capacity) const {
    return BlockLayout(capacity, geometry_->lookup->pairs()).bytes();
}

size_t
ListBlocks::fine_bytes() const {
    return fine_ ? fine_->fine_bytes : 0;
}

size_t
ListBlocks::candidate_depth(size_t k, size_t rows) const {
    return fine_ ? fine_->candidate_depth(k, rows) : k;
}

void
ListBlocks::write_row(uint8_t* block, uint8_t* fine, size_t capacity, size_t slot, const uint8_t* row) const {
    const auto& stored = stored_codec();
    if (!fine_) {
        store_stored_row(*geometry_->lookup, stored.code_bytes(), block, capacity, slot, row);
        return;
    }
    thread_local std::vector<uint8_t> prefix_row;
    prefix_row.resize(stored.bytes_per_vector());
    fine_->split(codec_, row, 1, prefix_row.data(), fine + slot * fine_->fine_bytes);
    store_stored_row(*geometry_->lookup, stored.code_bytes(), block, capacity, slot, prefix_row.data());
}

void
ListBlocks::read_rows(const uint8_t* block, const uint8_t* fine, size_t capacity, const uint32_t* slots, size_t count,
                      uint8_t* rows) const {
    if (count == 0) {
        return;
    }
    // Copying the scan layout costs more than reading a row, so each thread keeps the last one it used.
    thread_local std::shared_ptr<const detail::FastScanCache> view_geometry;
    thread_local std::shared_ptr<detail::FastScanCache> view;
    if (view_geometry != geometry_) {
        view = detail::copy_fast_storage(*geometry_);
        view_geometry = geometry_;
    }
    borrow(*view, block, capacity);
    if (!fine_) {
        reader_->read(*view, slots, count, rows);
        return;
    }
    const size_t fine_stride = fine_->fine_bytes;
    std::vector<uint8_t> prefix_rows(count * stored_codec().bytes_per_vector());
    std::vector<uint8_t> fine_rows(count * fine_stride);
    reader_->read(*view, slots, count, prefix_rows.data());
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(fine_rows.data() + i * fine_stride, fine + static_cast<size_t>(slots[i]) * fine_stride,
                    fine_stride);
    }
    fine_->join(codec_, prefix_rows.data(), fine_rows.data(), count, rows);
}

void
ListBlocks::score_exact(const detail::FastScanCache& view, const tq::TieredQQuery& weights, const uint8_t* fine,
                        const uint32_t* slots, size_t count, float* scores) const {
    const auto& stored = stored_codec();
    const size_t stride = stored.bytes_per_vector();
    const detail::Layout fields{stored.code_bytes()};
    thread_local std::vector<uint8_t> prefix_rows;
    prefix_rows.resize(count * stride + fine_read_slack);
    for (size_t first = 0; first < count; first += detail::fine_decode_docs) {
        reader_->read(view, slots + first, std::min(detail::fine_decode_docs, count - first),
                      prefix_rows.data() + first * stride);
    }
    const auto prefix_row = [&](size_t i) { return prefix_rows.data() + i * stride; };
    const auto fine_row = [&](size_t i) { return fine + static_cast<size_t>(slots[i]) * fine_->fine_bytes; };
    fine_->for_each_dot(codec_.levels_, weights.weights.data(), count, prefix_row, fine_row, [&](size_t i, float dot) {
        const uint8_t* row = prefix_row(i);
        const uint8_t centroid = row[fields.centroid_offset()];
        scores[i] = weights.centroid_scores[centroid] + weights.correction_weights[centroid] * fields.correction(row) +
                    fields.factor(row) * dot;
    });
}

struct ListBlocks::Scanner::State {
    const ListBlocks* blocks;
    std::shared_ptr<detail::FastScanCache> view;  // stays at one address: the kernel refers to it
    std::unique_ptr<Kernel> kernel;               // made by the first query
    std::vector<float> query;
    tq::TieredQQuery weights;
    std::vector<float> scratch;
};

ListBlocks::Scanner::Scanner(const ListBlocks& blocks) : state_(std::make_unique<State>()) {
    state_->blocks = &blocks;
    state_->view = detail::copy_fast_storage(*blocks.geometry_);
}

ListBlocks::Scanner::~Scanner() = default;
ListBlocks::Scanner::Scanner(Scanner&&) noexcept = default;
ListBlocks::Scanner&
ListBlocks::Scanner::operator=(Scanner&&) noexcept = default;

void
ListBlocks::Scanner::set_query(const float* query) {
    auto& s = *state_;
    const auto& codec = s.blocks->codec_;
    s.query.assign(query, query + codec.config().dimensions);
    // The prefix view shares the codec's projection, so these weights serve the scan and the rescoring.
    s.weights = codec.query_weights(query);
    const auto& stored = s.blocks->stored_codec();
    if (s.kernel) {
        s.kernel->prepare(*s.view, stored, s.weights);
    } else {
        s.kernel = make_kernel(*s.view, stored, s.weights);
    }
}

void
ListBlocks::Scanner::score(const uint8_t* block, size_t capacity, size_t live, float* scores) {
    auto& s = *state_;
    borrow(*s.view, block, capacity);
    // Kernels score whole blocks; the lanes past the live rows land in scratch.
    s.scratch.resize(s.view->blocks * detail::lookup_block_docs);
    s.kernel->scan(live, s.scratch.data(), s.scratch.size());
    std::copy_n(s.scratch.data(), live, scores);
    s.blocks->codec_.map_scores(s.query.data(), scores, live);
}

void
ListBlocks::Scanner::rescore(const uint8_t* fine, const uint32_t* slots, size_t count, float* scores) {
    if (count == 0) {
        return;
    }
    auto& s = *state_;
    s.scratch.resize(count);
    s.blocks->score_exact(*s.view, s.weights, fine, slots, count, s.scratch.data());
    s.blocks->codec_.map_scores(s.query.data(), s.scratch.data(), count);
    for (size_t i = 0; i < count; ++i) {
        scores[slots[i]] = s.scratch[i];
    }
}

}  // namespace knowhere::ivf_tieredq
