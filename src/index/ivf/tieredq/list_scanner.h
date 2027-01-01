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
        auto& scanner = scanners_[manifold_];
        if (!scanner) {
            scanner.emplace(pool_->take(manifold_));
        }
        scanner->set_query(query_.data());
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
        codec.map_scores(query_.data(), &score, 1);
        return to_distance(score);
    }

    // codes: the list's block (get_codes), laid out for its capacity; list_size may stop short of the list's rows.
    size_t
    scan_codes(size_t list_size, const uint8_t* codes, const idx_t* ids, faiss::ResultHandler& handler) const override {
        handler.stats.scan_cnt += list_size;
        score_list(list_size, codes, ids);
        size_t updates = 0;
        float threshold = handler.threshold;
        for (const uint32_t j : slots_) {
            const float dis = to_distance(scores_[j]);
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

    // Streams every unfiltered row's (id, distance) to `out` for knowhere's AnnIterator.
    void
    scan_codes_and_return(size_t list_size, const uint8_t* codes, const idx_t* ids,
                          std::vector<::knowhere::DistId>& out) const override {
        score_list(list_size, codes, ids);
        for (const uint32_t j : slots_) {
            out.emplace_back(ids[j], to_distance(scores_[j]));
        }
    }

 private:
    // Larger-is-better scores (negative squared distances for L2) to Faiss's convention.
    float
    to_distance(float score) const {
        return distances_ ? -score : score;
    }

    // Leaves the rows to report in slots_ with their final scores in scores_.
    void
    score_list(size_t list_size, const uint8_t* codes, const idx_t* ids) const {
        slots_.clear();
        if (list_size == 0) {
            return;
        }
        auto& scanner = *scanners_[manifold_];
        scores_.resize(list_size);
        scanner.score(codes, lists_.capacity(size_t(list_no)), list_size, scores_.data());
        const bool fine = blocks_.blocks(manifold_).fine_bytes() != 0;
        select_rows(list_size, ids, fine ? candidates_ : 0);
        if (fine) {
            scanner.rescore(lists_.fine_data(size_t(list_no)), slots_.data(), slots_.size(), scores_.data());
        }
    }

    // slots_: selected rows whose score enters the running top `depth` (all selected rows without a depth).
    void
    select_rows(size_t list_size, const idx_t* ids, size_t depth) const {
        for (size_t j = 0; j < list_size; ++j) {
            if (sel && !sel->is_member(ids[j])) {
                continue;
            }
            const float score = scores_[j];
            if (depth != 0) {
                if (prefix_top_.size() == depth) {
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
        // Rows that later ones of this list pushed out of the top need no rescoring.
        if (depth != 0 && prefix_top_.size() == depth) {
            std::erase_if(slots_, [&](uint32_t j) { return scores_[j] < prefix_top_.front(); });
        }
    }

    std::shared_ptr<ScannerPool> pool_;
    const ManifoldBlocks& blocks_;
    const TieredQInvertedLists& lists_;
    size_t dimensions_;
    bool distances_;
    size_t candidates_;
    std::vector<float> query_;
    // Per manifold: a borrowed scanner and whether it holds the current query.
    mutable std::vector<std::optional<ListBlocks::Scanner>> scanners_;
    std::vector<bool> prepared_;
    size_t manifold_ = 0;
    mutable std::optional<tq::TieredQQuery> single_;
    // Min-heap of the query's best prefix scores so far (fine tiers).
    mutable std::vector<float> prefix_top_;
    mutable std::vector<float> scores_;
    mutable std::vector<uint32_t> slots_;
};

}  // namespace knowhere::ivf_tieredq
