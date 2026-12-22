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

// The InvertedListScanner of IndexIVFTieredQ: one query's TieredQ fast-scan tables per manifold, prepared when the
// query first probes a list of that manifold and applied to a list's block in one call of the fast kernels, with scores
// mapped to Faiss's convention (similarities for inner product, squared distances for L2). Mirrors Faiss's
// run_scan_codes: the selector skips rows, the handler's threshold gates them. Top-k and range search share this path
// (Faiss's scan_codes_range runs scan_codes with a range handler).
// Fine tiers: the kernels score each row's scan prefix. Rows entering the query's running top `candidates` prefix
// scores across its lists are rescored exactly from their fine bits, and only exact scores reach the handler, so the
// rescored rows include every candidate TieredQ's own IVF search rescores. Without a depth (range search) every row is
// rescored.
#pragma once

#include <faiss/cppcontrib/knowhere/IndexIVF.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/invlists/DirectMap.h>

#include <algorithm>
#include <functional>
#include <optional>
#include <vector>

#include "index/ivf/tieredq/index_ivf_tieredq.h"

namespace knowhere::ivf_tieredq {

class ListScanner final : public faiss::cppcontrib::knowhere::InvertedListScanner {
 public:
    // candidates: the fine-tier rescoring depth; 0 rescores every row.
    ListScanner(const IndexIVFTieredQ& index, std::shared_ptr<ScannerPool> pool, bool store_pairs_in,
                const faiss::IDSelector* sel_in, size_t candidates)
        : faiss::cppcontrib::knowhere::InvertedListScanner(store_pairs_in, sel_in),
          pool_(std::move(pool)),
          blocks_(pool_->blocks()),
          lists_(index.lists()),
          dimensions_(index.d),
          distances_(index.metric_type == faiss::METRIC_L2),
          candidates_(candidates),
          weights_(blocks_.manifolds()),
          scanners_(blocks_.manifolds()),
          prepared_(blocks_.manifolds(), false) {
        // A sorted id range lets Faiss offset the codes pointer by rows, which blocks do not allow.
        if (const auto* range = dynamic_cast<const faiss::IDSelectorRange*>(sel_in)) {
            FAISS_THROW_IF_NOT_MSG(!range->assume_sorted, "IndexIVFTieredQ does not support sorted IDSelectorRange");
        }
        keep_max = !distances_;
        code_size = index.code_size;
    }

    ~ListScanner() override {
        for (size_t m = 0; m < scanners_.size(); ++m) {
            if (scanners_[m]) {
                pool_->give(m, std::move(*scanners_[m]));
            }
        }
    }

    void
    set_query(const float* query) override {
        query_.assign(query, query + dimensions_);
        std::fill(prepared_.begin(), prepared_.end(), false);
        single_.reset();
        prefix_top_.clear();
    }

    void
    set_list(idx_t list, float coarse_dis) override {
        InvertedListScanner::set_list(list, coarse_dis);
        manifold_ = lists_.manifold(size_t(list));
        if (prepared_[manifold_]) {
            return;
        }
        const auto& blocks = blocks_.blocks(manifold_);
        weights_[manifold_] = blocks.codec().query_weights(query_.data());
        auto& scanner = scanners_[manifold_];
        if (scanner) {
            blocks.reset(*scanner, weights_[manifold_]);
        } else {
            scanner.emplace(pool_->take(manifold_, weights_[manifold_]));
        }
        prepared_[manifold_] = true;
    }

    // One row-major codec encode() code, scored exactly by the codec; not the scan path.
    float
    distance_to_code(const uint8_t* code) const override {
        const auto& codec = blocks_.codec();
        if (!single_) {
            single_.emplace(codec.query(query_.data()));
        }
        float score = 0;
        codec.score(code, 1, *single_, &score);
        to_metric(codec, &score, 1);
        return score;
    }

    // codes: the list's block (get_codes), laid out for its capacity; list_size may stop short of the list's rows.
    size_t
    scan_codes(size_t list_size, const uint8_t* codes, const idx_t* ids, faiss::ResultHandler& handler) const override {
        if (list_size == 0) {
            return 0;
        }
        const auto& blocks = blocks_.blocks(manifold_);
        const size_t capacity = lists_.capacity(size_t(list_no));
        scores_.resize(list_size);
        scanners_[manifold_]->score(codes, capacity, list_size, scores_.data());
        handler.stats.scan_cnt += list_size;
        slots_.clear();
        if (blocks.fine_bytes() == 0) {
            to_metric(blocks.model(), scores_.data(), list_size);
            for (size_t j = 0; j < list_size; ++j) {
                if (!sel || sel->is_member(ids[j])) {
                    slots_.push_back(uint32_t(j));
                }
            }
            return add_results(ids, handler);
        }
        // Map raw model scores to the common metric scale (a no-op for IP/cosine; aligns local L2 lifts across
        // manifolds).
        blocks.model().map_scores(query_.data(), scores_.data(), list_size);
        select_fine_candidates(list_size, ids);
        rescore(blocks, codes, capacity);
        return add_results(ids, handler);
    }

    // Streams every unfiltered row's (id, distance) to `out` for knowhere's AnnIterator.
    void
    scan_codes_and_return(size_t list_size, const uint8_t* codes, const idx_t* ids,
                          std::vector<::knowhere::DistId>& out) const override {
        if (list_size == 0) {
            return;
        }
        const auto& blocks = blocks_.blocks(manifold_);
        const size_t capacity = lists_.capacity(size_t(list_no));
        scores_.resize(list_size);
        scanners_[manifold_]->score(codes, capacity, list_size, scores_.data());
        slots_.clear();
        if (blocks.fine_bytes() == 0) {
            to_metric(blocks.model(), scores_.data(), list_size);
            for (size_t j = 0; j < list_size; ++j) {
                if (!sel || sel->is_member(ids[j])) {
                    out.emplace_back(ids[j], scores_[j]);
                }
            }
            return;
        }
        blocks.model().map_scores(query_.data(), scores_.data(), list_size);
        select_fine_candidates(list_size, ids);
        rescore(blocks, codes, capacity);
        for (const uint32_t j : slots_) {
            out.emplace_back(ids[j], scores_[j]);
        }
    }

 private:
    // TieredQ's metric scores of codec (negative squared distances for L2), negated into Faiss distances for L2.
    void
    to_metric(const tq::TieredQ& codec, float* scores, size_t count) const {
        codec.map_scores(query_.data(), scores, count);
        if (!distances_) {
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            scores[i] = -scores[i];
        }
    }

    // slots_: selected rows whose prefix score enters the running top candidates_ (all selected rows without a depth).
    void
    select_fine_candidates(size_t list_size, const idx_t* ids) const {
        for (size_t j = 0; j < list_size; ++j) {
            if (sel && !sel->is_member(ids[j])) {
                continue;
            }
            const float score = scores_[j];
            if (candidates_ != 0) {
                if (prefix_top_.size() == candidates_) {
                    if (!(score > prefix_top_.front())) {
                        continue;
                    }
                    std::pop_heap(prefix_top_.begin(), prefix_top_.end(), std::greater<>());
                    prefix_top_.back() = score;
                } else {
                    prefix_top_.push_back(score);
                }
                std::push_heap(prefix_top_.begin(), prefix_top_.end(), std::greater<>());
            }
            slots_.push_back(uint32_t(j));
        }
    }

    // Exact scores of slots_ in scores_, from their prefix rows in the block and their fine rows.
    void
    rescore(const tq::TieredQFastBlocks& blocks, const uint8_t* codes, size_t capacity) const {
        const size_t count = slots_.size();
        if (count == 0) {
            return;
        }
        const size_t stride = blocks.codec().bytes_per_vector();
        const size_t fine_bytes = blocks.fine_bytes();
        const uint8_t* fine = lists_.fine_data(size_t(list_no));
        rows_.resize(count * stride + tq::TieredQFastBlocks::fine_read_slack);
        blocks.rows(codes, capacity, slots_.data(), count, rows_.data());
        row_of_.resize(count);
        fine_of_.resize(count);
        for (size_t i = 0; i < count; ++i) {
            row_of_[i] = rows_.data() + i * stride;
            fine_of_[i] = fine + size_t(slots_[i]) * fine_bytes;
        }
        exact_.resize(count);
        blocks.score_fine(weights_[manifold_], row_of_.data(), fine_of_.data(), count, exact_.data());
        to_metric(blocks.model(), exact_.data(), count);
        for (size_t i = 0; i < count; ++i) {
            scores_[slots_[i]] = exact_[i];
        }
    }

    // Offers the rows in slots_ with their scores_ to the handler.
    size_t
    add_results(const idx_t* ids, faiss::ResultHandler& handler) const {
        size_t updates = 0;
        float threshold = handler.threshold;
        for (const uint32_t j : slots_) {
            const float dis = scores_[j];
            if (!(keep_max ? dis > threshold : dis < threshold)) {
                continue;
            }
            const idx_t id = store_pairs ? idx_t(faiss::lo_build(list_no, j)) : ids[j];
            if (handler.add_result(dis, id)) {
                ++handler.stats.nheap_updates;
                ++updates;
                threshold = handler.threshold;
            }
        }
        return updates;
    }

    std::shared_ptr<ScannerPool> pool_;
    const ManifoldBlocks& blocks_;
    const TieredQInvertedLists& lists_;
    size_t dimensions_;
    bool distances_;
    size_t candidates_;
    std::vector<float> query_;
    // Per manifold: the query's weights, a borrowed scanner and whether both hold the current query.
    std::vector<tq::TieredQQuery> weights_;
    mutable std::vector<std::optional<tq::TieredQFastBlocks::Scanner>> scanners_;
    std::vector<bool> prepared_;
    size_t manifold_ = 0;
    mutable std::optional<tq::TieredQQuery> single_;
    // Min-heap of the query's best prefix scores so far (fine tiers).
    mutable std::vector<float> prefix_top_;
    mutable std::vector<float> scores_;
    mutable std::vector<uint32_t> slots_;
    mutable std::vector<uint8_t> rows_;
    mutable std::vector<const uint8_t*> row_of_;
    mutable std::vector<const uint8_t*> fine_of_;
    mutable std::vector<float> exact_;
};

}  // namespace knowhere::ivf_tieredq
