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

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "knowhere/bitsetview.h"
#include "knowhere/candidate_evaluator.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/config.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node.h"
#include "knowhere/version.h"
#include "utils.h"

namespace {

using namespace knowhere;

class PlainFakeIndexNode : public IndexNode {
 public:
    Status
    Train(const DataSetPtr, std::shared_ptr<Config>, bool) override {
        return Status::success;
    }

    Status
    Add(const DataSetPtr, std::shared_ptr<Config>, bool) override {
        return Status::success;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr, std::unique_ptr<Config>, const BitsetView&, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "plain search unused");
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "unused");
    }

    bool
    HasRawData(const std::string&) const override {
        return false;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "unused");
    }

    Status
    Serialize(BinarySet&) const override {
        return Status::success;
    }

    Status
    Deserialize(const BinarySet&, std::shared_ptr<Config>, milvus::OpContext* = nullptr) override {
        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string&, std::shared_ptr<Config>, milvus::OpContext* op_context) override {
        return Status::success;
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return std::make_unique<BaseConfig>();
    }

    int64_t
    Dim() const override {
        return 4;
    }

    int64_t
    Size() const override {
        return 0;
    }

    int64_t
    Count() const override {
        return 6;
    }

    std::string
    Type() const override {
        return "FAKE_PLAIN";
    }
};

class DeferredFakeIndexNode : public PlainFakeIndexNode {
 public:
    struct ObservedCall {
        size_t calls = 0;
        bool is_bitmap = true;
        size_t bitset_num_bits = 0;
        size_t bitset_size = 0;
        size_t bitset_count = 0;
        size_t evaluator_row_count = 0;
        float estimated_filter_ratio = -1.0f;
        FilterStrategy strategy = FilterStrategy::Pre;
    };

    explicit DeferredFakeIndexNode(ObservedCall* observed) : observed_(observed) {
    }

    bool
    NeedBitsetExactCount() const override {
        return true;
    }

    bool
    SupportsFilterStrategy(FilterStrategy strategy) const override {
        return strategy == FilterStrategy::Pre || strategy == FilterStrategy::In;
    }

    void
    SetEmbListOffset(std::shared_ptr<EmbListOffset> offset) {
        emb_list_offset_ = std::move(offset);
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config>, const BitsetView& bitset,
           milvus::OpContext*) const override {
        if (observed_ != nullptr) {
            ++observed_->calls;
            observed_->is_bitmap = bitset.is_bitmap();
            observed_->bitset_num_bits = bitset.num_bits();
            observed_->bitset_size = bitset.size();
            observed_->bitset_count = bitset.count();
            observed_->evaluator_row_count =
                bitset.candidate_evaluator() != nullptr ? bitset.candidate_evaluator()->row_count : 0;
            observed_->estimated_filter_ratio =
                bitset.candidate_evaluator() != nullptr ? bitset.candidate_evaluator()->estimated_filter_ratio : -1.0f;
            observed_->strategy = bitset.filter_strategy();
        }
        auto ids = std::make_unique<int64_t[]>(1);
        auto dists = std::make_unique<float[]>(1);
        ids[0] = 0;
        dists[0] = 0.0f;
        return GenResultDataSet(dataset->GetRows(), 1, std::move(ids), std::move(dists));
    }

    std::string
    Type() const override {
        return "FAKE_DEFERRED";
    }

 private:
    ObservedCall* observed_;
};

CandidateEvaluatorView
MakeValidEchoView(size_t row_count, unsigned* destroys) {
    CandidateEvaluatorView view;
    view.row_count = row_count;
    view.context = destroys;
    view.create_worker = [](const void* ctx, void** out) noexcept {
        *out = const_cast<void*>(ctx);
        return CandidateEvalStatus::Success;
    };
    view.destroy_worker = [](void* worker) noexcept { ++*static_cast<unsigned*>(worker); };
    view.eval_batch = [](void*, const int32_t*, size_t n, const uint64_t* active, uint64_t* out) noexcept {
        const size_t words = (n + 63) / 64;
        for (size_t w = 0; w < words; ++w) {
            if (active != nullptr) {
                out[w] = active[w];
            } else {
                const size_t rem = n % 64;
                out[w] = (w + 1 == words && rem != 0) ? ((uint64_t{1} << rem) - 1) : ~uint64_t{0};
            }
        }
        return CandidateEvalStatus::Success;
    };
    return view;
}

}  // namespace

TEST_CASE("CandidateEvaluatorView validates row domain and callback pointers", "[candidate]") {
    using namespace knowhere;

    unsigned destroys = 0;
    auto view = MakeValidEchoView(static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1, &destroys);
    REQUIRE(view.valid());

    view.row_count = static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 2;
    REQUIRE_FALSE(view.valid());

    view.row_count = 0;
    REQUIRE_FALSE(view.valid());

    view.row_count = 16;
    view.estimated_filter_ratio = 0.75f;
    REQUIRE(view.valid());

    view.estimated_filter_ratio = 1.2f;
    REQUIRE_FALSE(view.valid());

    view.estimated_filter_ratio = -0.5f;
    REQUIRE_FALSE(view.valid());

    view.estimated_filter_ratio = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_FALSE(view.valid());

    view.estimated_filter_ratio = -1.0f;
    view.eval_batch = nullptr;
    REQUIRE_FALSE(view.valid());
}

TEST_CASE("BitsetView deferred filter carrier and Index::Search gating", "[candidate]") {
    using namespace knowhere;

    unsigned destroys = 0;
    auto view = MakeValidEchoView(6, &destroys);
    std::vector<float> base_vec(6 * 4, 0.5f);
    std::vector<float> qvec(4, 1.0f);
    auto base_ds = GenDataSet(6, 4, base_vec.data());
    auto query_ds = GenDataSet(1, 4, qvec.data());
    Json ok_cfg = {{meta::METRIC_TYPE, metric::L2}, {meta::TOPK, 2}};

    SECTION("BitsetView carrier validates attachment, blocks raw data(), and marks non-empty") {
        BitsetView bv(nullptr);
        REQUIRE(bv.is_bitmap());
        REQUIRE(bv.empty());

        bv.set_candidate_evaluator(&view);
        REQUIRE_FALSE(bv.is_bitmap());
        REQUIRE_FALSE(bv.empty());
        REQUIRE_FALSE(bv.supports_direct_test(1));
        REQUIRE(bv.size() == 6);
        REQUIRE(bv.count() == 0);
        REQUIRE(bv.mandatory_data() == nullptr);
        REQUIRE(bv.filter_strategy() == FilterStrategy::In);
        REQUIRE_THROWS_AS(bv.data(), std::logic_error);

        bv.set_candidate_evaluator(nullptr);
        REQUIRE(bv.is_bitmap());
        REQUIRE(bv.empty());
        REQUIRE(bv.num_bits() == 0);
        REQUIRE(bv.size() == 0);
        REQUIRE(bv.filter_strategy() == FilterStrategy::Pre);

        REQUIRE_THROWS_AS(bv.set_candidate_evaluator(&view, FilterStrategy::Pre), std::invalid_argument);

        uint8_t mismatch_bytes[1]{0};
        BitsetView mismatch_bv(mismatch_bytes, 4);
        REQUIRE_THROWS_AS(mismatch_bv.set_candidate_evaluator(&view), std::invalid_argument);
    }

    SECTION("Unadapted consumers reject deferred BitsetView with Status::not_implemented") {
        BitsetView deferred_bv(nullptr);
        deferred_bv.set_candidate_evaluator(&view);

        Index<IndexNode> null_index;
        auto null_res = null_index.Search(query_ds, ok_cfg, deferred_bv);
        REQUIRE_FALSE(null_res.has_value());
        REQUIRE(null_res.error() == Status::not_implemented);

        Index<IndexNode> plain = Index<PlainFakeIndexNode>::Create();
        REQUIRE(plain.SupportsFilterStrategy(FilterStrategy::Pre));
        REQUIRE_FALSE(plain.SupportsFilterStrategy(FilterStrategy::In));
        auto plain_res = plain.Search(query_ds, ok_cfg, deferred_bv);
        REQUIRE_FALSE(plain_res.has_value());
        REQUIRE(plain_res.error() == Status::not_implemented);

        auto bf_res = BruteForce::Search<fp32>(base_ds, query_ds, ok_cfg, deferred_bv, nullptr);
        REQUIRE_FALSE(bf_res.has_value());
        REQUIRE(bf_res.error() == Status::not_implemented);
    }

    SECTION("Opt-in IndexNode validates query shape and forwards mandatory counts + evaluator") {
        DeferredFakeIndexNode::ObservedCall obs;
        Index<IndexNode> idx = Index<DeferredFakeIndexNode>::Create(&obs);
        REQUIRE(idx.SupportsFilterStrategy(FilterStrategy::In));

        view.estimated_filter_ratio = 0.625f;
        BitsetView deferred_bv(nullptr);
        deferred_bv.set_candidate_evaluator(&view);

        // Null dataset rejected
        auto res = idx.Search(nullptr, ok_cfg, deferred_bv);
        REQUIRE_FALSE(res.has_value());
        REQUIRE(res.error() == Status::invalid_args);

        // EMB_LIST_OFFSET dataset rejected
        std::vector<size_t> offsets{0, 1};
        auto el_ds = GenDataSet(1, 4, qvec.data());
        el_ds->Set(meta::EMB_LIST_OFFSET, static_cast<const size_t*>(offsets.data()));
        res = idx.Search(el_ds, ok_cfg, deferred_bv);
        REQUIRE_FALSE(res.has_value());
        REQUIRE(res.error() == Status::invalid_args);

        // Radius in Search rejected
        Json radius_cfg = ok_cfg;
        radius_cfg[meta::RADIUS] = 1.0f;
        res = idx.Search(query_ds, radius_cfg, deferred_bv);
        REQUIRE_FALSE(res.has_value());
        REQUIRE(res.error() == Status::invalid_args);

        // Null mandatory data with non-zero num_bits rejected in PrepareBitset
        BitsetView broken_bv(static_cast<const uint8_t*>(nullptr), 6);
        broken_bv.set_candidate_evaluator(&view);
        res = idx.Search(query_ds, ok_cfg, broken_bv);
        REQUIRE_FALSE(res.has_value());
        REQUIRE(res.error() == Status::invalid_args);
        REQUIRE(obs.calls == 0);

        // Evaluator-only dispatch
        auto ok_empty = idx.Search(query_ds, ok_cfg, deferred_bv);
        REQUIRE(ok_empty.has_value());
        REQUIRE(obs.calls == 1);
        REQUIRE_FALSE(obs.is_bitmap);
        REQUIRE(obs.bitset_num_bits == 0);
        REQUIRE(obs.bitset_size == 6);
        REQUIRE(obs.bitset_count == 0);
        REQUIRE(obs.evaluator_row_count == 6);
        REQUIRE(obs.estimated_filter_ratio == 0.625f);
        REQUIRE(obs.strategy == FilterStrategy::In);

        // Mandatory bitmap + evaluator dispatch (2 rows excluded in mandatory bitmap)
        uint8_t mandatory_bits[1]{0b000101};
        BitsetView mandatory_bv(mandatory_bits, 6);
        mandatory_bv.set_candidate_evaluator(&view);
        auto ok_mand = idx.Search(query_ds, ok_cfg, mandatory_bv);
        REQUIRE(ok_mand.has_value());
        REQUIRE(obs.calls == 2);
        REQUIRE_FALSE(obs.is_bitmap);
        REQUIRE(obs.bitset_num_bits == 6);
        REQUIRE(obs.bitset_size == 6);
        REQUIRE(obs.bitset_count == 2);
        REQUIRE(obs.evaluator_row_count == 6);

        // Lowered ValidBitmap-only IdMap (matching PrepareLoad + ClearIds()) remains supported and intersects validity
        auto* raw_node = idx.Node();
        raw_node->SetIdMapType(IdMap::Type::SEALED);
        const uint8_t valid_bits[1]{0b101101};  // valid public rows: 0, 2, 3, 5 (4 valid rows)
        raw_node->GetIdMap().AddFromData(IdMapData::FromValidBitmap(valid_bits, 6));
        REQUIRE(raw_node->GetIdMap().InToOutIds().empty());
        REQUIRE(idx.SupportsFilterStrategy(FilterStrategy::In));
        auto valid_only_res = idx.Search(query_ds, ok_cfg, mandatory_bv);
        REQUIRE(valid_only_res.has_value());
        REQUIRE(obs.calls == 3);
        REQUIRE(obs.bitset_num_bits == 6);
        REQUIRE(obs.bitset_count == 2);  // mandatory_bits={0,2}, both valid in valid_bits

        // EmbList layout is rejected centrally by Index::SupportsFilterStrategy and PrepareBitset
        auto* deferred_node = dynamic_cast<DeferredFakeIndexNode*>(raw_node);
        REQUIRE(deferred_node != nullptr);
        deferred_node->SetEmbListOffset(std::make_shared<EmbListOffset>(std::vector<size_t>{0, 3, 6}));
        REQUIRE_FALSE(idx.SupportsFilterStrategy(FilterStrategy::In));
        REQUIRE(idx.SupportsFilterStrategy(FilterStrategy::Pre));
        auto emb_list_res = idx.Search(query_ds, ok_cfg, mandatory_bv);
        REQUIRE_FALSE(emb_list_res.has_value());
        REQUIRE(emb_list_res.error() == Status::not_implemented);
        deferred_node->SetEmbListOffset(nullptr);

        // Un-lowered InToOutIds map causes SupportsFilterStrategy / PrepareBitset to reject with not_implemented
        raw_node->GetIdMap().FinalizeVectorIds();
        REQUIRE_FALSE(raw_node->GetIdMap().InToOutIds().empty());
        REQUIRE_FALSE(idx.SupportsFilterStrategy(FilterStrategy::In));
        auto mapped_res = idx.Search(query_ds, ok_cfg, mandatory_bv);
        REQUIRE_FALSE(mapped_res.has_value());
        REQUIRE(mapped_res.error() == Status::not_implemented);
    }
}

TEST_CASE("HNSW family Fusing In-Filter matches Pre-Filter with hop batching and mandatory MVCC bits", "[candidate]") {
    using namespace knowhere;

    const auto version = Version::GetCurrentVersion().VersionNumber();
    constexpr int kRows = 512;
    constexpr int kDim = 32;
    constexpr int kNq = 12;
    constexpr int kTopK = 10;

    auto base_ds = ::GenDataSet(kRows, kDim, 101);
    auto query_ds = ::GenDataSet(kNq, kDim, 202);

    // Legacy hnswlib fallback (version 0 < 6) safely declines FilterStrategy::In
    auto legacy_hnsw =
        IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_HNSW, Version::GetMinimalVersion().VersionNumber());
    REQUIRE(legacy_hnsw.has_value());
    REQUIRE_FALSE(legacy_hnsw.value().SupportsFilterStrategy(FilterStrategy::In));

    // 1. Verify strategy capability matrix across HNSW family, wrappers, and non-HNSW indexes
    for (const auto& hnsw_type : {IndexEnum::INDEX_HNSW, IndexEnum::INDEX_HNSW_SQ, IndexEnum::INDEX_HNSW_PQ,
                                  IndexEnum::INDEX_HNSW_PRQ, IndexEnum::INDEX_HNSW_RABITQ}) {
        auto idx = IndexFactory::Instance().Create<fp32>(hnsw_type, version);
        REQUIRE(idx.has_value());
        REQUIRE(idx.value().SupportsFilterStrategy(FilterStrategy::Pre));
        REQUIRE(idx.value().SupportsFilterStrategy(FilterStrategy::In));
    }
    auto fp16_hnsw = IndexFactory::Instance().Create<fp16>(IndexEnum::INDEX_HNSW, version);
    REQUIRE(fp16_hnsw.has_value());
    REQUIRE(fp16_hnsw.value().SupportsFilterStrategy(FilterStrategy::In));

    for (const auto& pre_only_type : {IndexEnum::INDEX_FAISS_IDMAP, IndexEnum::INDEX_FAISS_IVFFLAT}) {
        auto idx = IndexFactory::Instance().Create<fp32>(pre_only_type, version);
        REQUIRE(idx.has_value());
        REQUIRE_FALSE(idx.value().SupportsFilterStrategy(FilterStrategy::In));
    }

    // 2. Build substring corpus ("alpha_needle_omega" on rows % 3 == 0, plus mandatory MVCC deletes on rows % 9 == 0)
    struct SubstringEvalCtx {
        std::vector<std::string> docs;
        std::string needle;
        std::vector<uint8_t> mandatory_bits;
        std::atomic<size_t> active_workers{0};
        std::atomic<size_t> total_workers_created{0};
        std::atomic<size_t> total_workers_destroyed{0};
        std::atomic<size_t> batch_calls{0};
        std::atomic<size_t> evaluated_rows{0};
        std::atomic<bool> saw_mandatory_row{false};
        bool fail_eval = false;
    };

    SubstringEvalCtx ctx;
    ctx.needle = "needle_token";
    ctx.docs.resize(kRows);
    ctx.mandatory_bits.assign((kRows + 7) / 8, 0);
    std::vector<uint8_t> full_pre_bits((kRows + 7) / 8, 0);
    size_t pre_filtered_out = 0;

    for (int i = 0; i < kRows; ++i) {
        const bool matches_like = (i % 3 == 0);
        const bool mvcc_deleted = (i % 9 == 0);
        ctx.docs[i] = matches_like ? ("prefix_" + ctx.needle + "_suffix_" + std::to_string(i))
                                   : ("prefix_other_payload_" + std::to_string(i));
        if (mvcc_deleted) {
            ctx.mandatory_bits[i >> 3] |= static_cast<uint8_t>(1U << (i & 7));
        }
        if (mvcc_deleted || !matches_like) {
            full_pre_bits[i >> 3] |= static_cast<uint8_t>(1U << (i & 7));
            ++pre_filtered_out;
        }
    }

    auto make_view = [&](SubstringEvalCtx* c, float est_ratio) {
        CandidateEvaluatorView v;
        v.row_count = kRows;
        v.estimated_filter_ratio = est_ratio;
        v.context = c;
        v.create_worker = [](const void* raw_ctx, void** out) noexcept {
            auto* s = const_cast<SubstringEvalCtx*>(static_cast<const SubstringEvalCtx*>(raw_ctx));
            s->active_workers.fetch_add(1, std::memory_order_relaxed);
            s->total_workers_created.fetch_add(1, std::memory_order_relaxed);
            *out = s;
            return CandidateEvalStatus::Success;
        };
        v.destroy_worker = [](void* worker) noexcept {
            auto* s = static_cast<SubstringEvalCtx*>(worker);
            s->active_workers.fetch_sub(1, std::memory_order_relaxed);
            s->total_workers_destroyed.fetch_add(1, std::memory_order_relaxed);
        };
        v.eval_batch = [](void* worker, const int32_t* ids, size_t n, const uint64_t* active,
                          uint64_t* accepted) noexcept {
            auto* s = static_cast<SubstringEvalCtx*>(worker);
            if (s->fail_eval) {
                return CandidateEvalStatus::Failed;
            }
            s->batch_calls.fetch_add(1, std::memory_order_relaxed);
            const size_t words = (n + 63) / 64;
            for (size_t w = 0; w < words; ++w) {
                accepted[w] = 0;
            }
            size_t active_rows = 0;
            for (size_t i = 0; i < n; ++i) {
                if (active != nullptr && ((active[i >> 6] >> (i & 63)) & 1ULL) == 0) {
                    continue;
                }
                const int32_t row = ids[i];
                if (row < 0 || static_cast<size_t>(row) >= s->docs.size()) {
                    return CandidateEvalStatus::InvalidArgument;
                }
                if ((s->mandatory_bits[row >> 3] & (uint8_t{1} << (row & 7))) != 0) {
                    s->saw_mandatory_row.store(true, std::memory_order_relaxed);
                }
                ++active_rows;
                if (s->docs[row].find(s->needle) != std::string::npos) {
                    accepted[i >> 6] |= (uint64_t{1} << (i & 63));
                }
            }
            s->evaluated_rows.fetch_add(active_rows, std::memory_order_relaxed);
            return CandidateEvalStatus::Success;
        };
        return v;
    };

    // 3. Test all HNSW family variants (HNSW, HNSW_SQ+refine, HNSW_PQ, HNSW_PRQ, HNSW_RABITQ, and fp16 HNSW)
    //    for exact Pre-Filter parity + hop batching + mandatory MVCC fast-reject
    struct HnswVariantCase {
        std::string index_type;
        bool use_fp16 = false;
        Json extra_build = Json::object();
        Json extra_search = Json::object();
    };
    const std::vector<HnswVariantCase> variants = {
        {IndexEnum::INDEX_HNSW, false, {}, {}},
        {IndexEnum::INDEX_HNSW, true, {}, {}},
        {IndexEnum::INDEX_HNSW_SQ,
         false,
         {{"sq_type", "SQ8"}, {"refine", true}, {"refine_type", "FP32"}},
         {{"refine_k", 2.0f}}},
        {IndexEnum::INDEX_HNSW_PQ, false, {{"m", 4}, {"nbits", 8}}, {}},
        {IndexEnum::INDEX_HNSW_PRQ, false, {{"m", 2}, {"nrq", 2}, {"nbits", 8}}, {}},
        {IndexEnum::INDEX_HNSW_RABITQ, false, {{"rbq_bits", 8}}, {{"rbq_bits_query", 4}}},
    };

    auto base_fp16_ds = ::ConvertToDataTypeIfNeeded<fp16>(base_ds);
    auto query_fp16_ds = ::ConvertToDataTypeIfNeeded<fp16>(query_ds);

    for (const auto& variant : variants) {
        CAPTURE(variant.index_type, variant.use_fp16);
        auto idx_or = variant.use_fp16 ? IndexFactory::Instance().Create<fp16>(variant.index_type, version)
                                       : IndexFactory::Instance().Create<fp32>(variant.index_type, version);
        REQUIRE(idx_or.has_value());
        auto idx = std::move(idx_or.value());

        Json build_cfg = {
            {meta::METRIC_TYPE, metric::L2},
            {meta::DIM, kDim},
            {indexparam::M, 16},
            {indexparam::EFCONSTRUCTION, 100},
        };
        for (auto it = variant.extra_build.begin(); it != variant.extra_build.end(); ++it) {
            build_cfg[it.key()] = it.value();
        }
        const auto active_base = variant.use_fp16 ? base_fp16_ds : base_ds;
        const auto active_query = variant.use_fp16 ? query_fp16_ds : query_ds;
        REQUIRE(idx.Build(active_base, build_cfg) == Status::success);

        Json search_cfg = {
            {meta::METRIC_TYPE, metric::L2},
            {meta::TOPK, kTopK},
            {indexparam::EF, 64},
        };
        for (auto it = variant.extra_search.begin(); it != variant.extra_search.end(); ++it) {
            search_cfg[it.key()] = it.value();
        }

        BitsetView pre_bv(full_pre_bits.data(), kRows);
        auto pre_res = idx.Search(active_query, search_cfg, pre_bv);
        REQUIRE(pre_res.has_value());

        ctx.total_workers_created = 0;
        ctx.total_workers_destroyed = 0;
        ctx.batch_calls = 0;
        ctx.evaluated_rows = 0;
        ctx.saw_mandatory_row = false;

        const float exact_ratio = static_cast<float>(pre_filtered_out) / static_cast<float>(kRows);
        auto view = make_view(&ctx, exact_ratio);
        BitsetView fusing_bv(ctx.mandatory_bits.data(), kRows);
        fusing_bv.set_candidate_evaluator(&view, FilterStrategy::In);

        auto fusing_res = idx.Search(active_query, search_cfg, fusing_bv);
        REQUIRE(fusing_res.has_value());

        REQUIRE(ctx.active_workers.load() == 0);
        REQUIRE(ctx.total_workers_created.load() == static_cast<size_t>(kNq));
        REQUIRE(ctx.total_workers_destroyed.load() == static_cast<size_t>(kNq));
        REQUIRE_FALSE(ctx.saw_mandatory_row.load());
        // Hop-level batching must amortize multiple candidates per eval_batch call
        REQUIRE(ctx.evaluated_rows.load() > ctx.batch_calls.load() * 2);

        const auto* pre_ids = pre_res.value()->GetIds();
        const auto* fusing_ids = fusing_res.value()->GetIds();
        const auto* pre_dists = pre_res.value()->GetDistance();
        const auto* fusing_dists = fusing_res.value()->GetDistance();
        for (int i = 0; i < kNq * kTopK; ++i) {
            REQUIRE(fusing_ids[i] == pre_ids[i]);
            REQUIRE(fusing_dists[i] == pre_dists[i]);
            if (fusing_ids[i] >= 0) {
                REQUIRE(fusing_ids[i] % 3 == 0);
                REQUIRE(fusing_ids[i] % 9 != 0);
            }
        }
    }

    // 4. Rare predicate (< topK matches across entire index) must NOT trigger full-segment brute-force scan,
    //    and evaluator failure surfaces cleanly as Status::faiss_inner_error.
    auto hnsw = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_HNSW, version).value();
    REQUIRE(hnsw.Build(base_ds, {{meta::METRIC_TYPE, metric::L2},
                                 {meta::DIM, kDim},
                                 {indexparam::M, 16},
                                 {indexparam::EFCONSTRUCTION, 100}}) == Status::success);

    SubstringEvalCtx rare_ctx;
    rare_ctx.needle = "ultra_rare_needle";
    rare_ctx.docs.assign(kRows, "miss");
    rare_ctx.docs[7] = "hit_ultra_rare_needle";
    rare_ctx.docs[19] = "hit_ultra_rare_needle";
    rare_ctx.mandatory_bits.assign((kRows + 7) / 8, 0);

    auto rare_view = make_view(&rare_ctx, 0.99f);
    BitsetView rare_bv(nullptr);
    rare_bv.set_candidate_evaluator(&rare_view, FilterStrategy::In);

    auto single_q = ::GenDataSet(1, kDim, 303);
    // Even with k = 64 (>= 0.1 * 512, which triggers BF threshold in bitmap mode),
    // Fusing In-Filter stays on HNSW hops and evaluates fewer than kRows rows.
    Json rare_cfg = {{meta::METRIC_TYPE, metric::L2}, {meta::TOPK, 64}, {indexparam::EF, 64}};
    auto rare_res = hnsw.Search(single_q, rare_cfg, rare_bv);
    REQUIRE(rare_res.has_value());
    REQUIRE(rare_ctx.evaluated_rows.load() < static_cast<size_t>(kRows));
    for (int i = 0; i < 64; ++i) {
        const auto id = rare_res.value()->GetIds()[i];
        if (id >= 0) {
            REQUIRE((id == 7 || id == 19));
        }
    }

    rare_ctx.fail_eval = true;
    auto err_res = hnsw.Search(single_q, rare_cfg, rare_bv);
    REQUIRE_FALSE(err_res.has_value());
    REQUIRE(err_res.error() == Status::faiss_inner_error);
    REQUIRE(rare_ctx.active_workers.load() == 0);
}
