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

// IVF_TIEREDQ: build, search, range search, AnnIterator, bitset filtering, refine + HasRawData/GetVectorByIds,
// serialization/mmap and config checks, plus the Faiss-level IndexIVFTieredQ's merge_from (which the knowhere API does
// not reach) and fine-tier search/iterator/mmap on steep-spectrum data.
// Recall bounds are loose on purpose: TieredQ training follows the toolchain's and CPU's numerics, so trained models
// differ slightly between hosts.

#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/io.h>
#include <faiss/impl/mapped_io.h>
#include <faiss/invlists/DirectMap.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <unordered_set>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/ivf/tieredq/index_ivf_tieredq.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/index/index_factory.h"
#include "utils.h"

namespace {
constexpr int64_t kRows = 2000;
constexpr int64_t kQueries = 20;
constexpr int64_t kDim = 128;
constexpr int64_t kTopk = 10;
constexpr int64_t kNlist = 16;
constexpr float kBitsPerDim = 4.0f;
constexpr float kMinRecall = 0.7f;
// Forced local PCA manifolds, so the multi-manifold lists run on random data, which automatic selection keeps global.
constexpr int64_t kMultiManifolds = 4;
constexpr const char* kIndexFile = "/tmp/knowhere_ivf_tieredq_test.index";

knowhere::Json
TieredQJson(const std::string& metric, int64_t nprobe, float bits_per_dim, int64_t manifolds = 1, int64_t dim = kDim) {
    knowhere::Json json;
    json[knowhere::meta::DIM] = dim;
    json[knowhere::meta::METRIC_TYPE] = metric;
    json[knowhere::meta::TOPK] = kTopk;
    json[knowhere::indexparam::NLIST] = kNlist;
    json[knowhere::indexparam::NPROBE] = nprobe;
    json[knowhere::indexparam::TIEREDQ_BITS] = bits_per_dim;
    json[knowhere::indexparam::TIEREDQ_MANIFOLDS] = manifolds;
    return json;
}

knowhere::Index<knowhere::IndexNode>
BuildIndex(const knowhere::DataSetPtr& train_ds, const knowhere::Json& json) {
    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                   .value();
    REQUIRE(idx.Build(train_ds, json) == knowhere::Status::success);
    return idx;
}

void
RequireSameResults(const knowhere::DataSet& a, const knowhere::DataSet& b, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        REQUIRE(a.GetIds()[i] == b.GetIds()[i]);
        REQUIRE(a.GetDistance()[i] == b.GetDistance()[i]);
    }
}

void
WriteBinaryToFile(const knowhere::BinarySet& bs, const std::string& name, const char* path) {
    auto binary = bs.GetByName(name);
    REQUIRE(binary != nullptr);
    std::remove(path);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
    REQUIRE(out.good());
}

knowhere::DataSetPtr
CollectIteratorTopK(const std::vector<knowhere::IndexNode::IteratorPtr>& iterators, int64_t k, bool larger_is_closer,
                    const knowhere::BitsetView* bitset = nullptr) {
    const int64_t nq = static_cast<int64_t>(iterators.size());
    auto ids = std::make_unique<int64_t[]>(nq * k);
    auto dists = std::make_unique<float[]>(nq * k);
    for (int64_t i = 0; i < nq; ++i) {
        auto& it = iterators[i];
        bool has_prev = false;
        float prev_dist = 0.0f;
        for (int64_t j = 0; j < k; ++j) {
            auto has_next = it->HasNext();
            REQUIRE(has_next.has_value());
            REQUIRE(has_next.value());
            auto next = it->Next();
            REQUIRE(next.has_value());
            const auto [id, dist] = next.value();
            REQUIRE(id >= 0);
            if (bitset != nullptr) {
                REQUIRE_FALSE(bitset->test(id));
            }
            if (has_prev) {
                if (larger_is_closer) {
                    REQUIRE(dist <= prev_dist);
                } else {
                    REQUIRE(dist >= prev_dist);
                }
            }
            prev_dist = dist;
            has_prev = true;
            ids[i * k + j] = id;
            dists[i * k + j] = dist;
        }
    }
    return knowhere::GenResultDataSet(nq, k, std::move(ids), std::move(dists));
}

knowhere::DataSetPtr
GenSteepDataSet(int64_t rows, int64_t dim, uint32_t seed) {
    constexpr double decay = 0.9;
    std::mt19937 random(seed);
    auto data = std::make_unique<float[]>(rows * dim);
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < dim; ++j) {
            const double uniform = double(random()) / double(std::mt19937::max()) * 2.0 - 1.0;
            data[i * dim + j] = float(uniform * std::pow(decay, double(j)));
        }
    }
    return knowhere::GenDataSet(rows, dim, data.release());
}
}  // namespace

TEST_CASE("Test IVF_TIEREDQ", "[ivf_tieredq]") {
    const auto metric =
        GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE);
    const auto manifolds = GENERATE(int64_t(1), kMultiManifolds);
    const auto train_ds = GenDataSet(kRows, kDim);
    const auto query_ds = GenDataSet(kQueries, kDim, 7);
    const auto json = TieredQJson(metric, kNlist, kBitsPerDim, manifolds);
    const bool larger_is_closer = !knowhere::IsMetricType(metric, knowhere::metric::L2);

    SECTION("build and search: recall against brute force") {
        auto idx = BuildIndex(train_ds, json);
        REQUIRE(idx.Type() == knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ);
        REQUIRE(idx.Count() == kRows);
        REQUIRE(idx.Size() > 0);
        REQUIRE_FALSE(idx.HasRawData(metric));
        REQUIRE(idx.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(
                                              knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList(), json));
        REQUIRE(knowhere::KnowhereCheck::SupportMmapIndexTypeCheck(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ));

        auto results = idx.Search(query_ds, json, nullptr);
        REQUIRE(results.has_value());
        auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, nullptr);
        REQUIRE(gt.has_value());
        const float recall = GetKNNRecall(*gt.value(), *results.value());
        CAPTURE(metric, recall);
        REQUIRE(recall > kMinRecall);
    }

    SECTION("fewer bits per dimension take less memory") {
        auto small = BuildIndex(train_ds, TieredQJson(metric, kNlist, 1.5f));
        auto large = BuildIndex(train_ds, json);
        REQUIRE(small.Size() < large.Size());
        REQUIRE(small.Search(query_ds, json, nullptr).has_value());
    }

    SECTION("serialize, deserialize and mmap keep results") {
        auto idx = BuildIndex(train_ds, json);
        auto before = idx.Search(query_ds, json, nullptr);
        REQUIRE(before.has_value());
        auto before_its = idx.AnnIterator(query_ds, json, nullptr);
        REQUIRE(before_its.has_value());
        auto before_iter = CollectIteratorTopK(before_its.value(), kTopk, larger_is_closer);

        knowhere::BinarySet bs;
        REQUIRE(idx.Serialize(bs) == knowhere::Status::success);
        auto loaded = knowhere::IndexFactory::Instance()
                          .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                          .value();
        REQUIRE(loaded.Deserialize(bs, json) == knowhere::Status::success);
        REQUIRE(loaded.Count() == kRows);
        auto after = loaded.Search(query_ds, json, nullptr);
        REQUIRE(after.has_value());
        RequireSameResults(*before.value(), *after.value(), kQueries * kTopk);

        WriteBinaryToFile(bs, idx.Type(), kIndexFile);
        for (const bool enable_mmap : {false, true}) {
            knowhere::Json load_json = json;
            load_json["enable_mmap"] = enable_mmap;
            auto from_file =
                knowhere::IndexFactory::Instance()
                    .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                    .value();
            REQUIRE(from_file.DeserializeFromFile(kIndexFile, load_json) == knowhere::Status::success);
            REQUIRE(from_file.Count() == kRows);
            REQUIRE(from_file.Size() > 0);
            auto after_file = from_file.Search(query_ds, json, nullptr);
            REQUIRE(after_file.has_value());
            RequireSameResults(*before.value(), *after_file.value(), kQueries * kTopk);

            auto its = from_file.AnnIterator(query_ds, json, nullptr);
            REQUIRE(its.has_value());
            auto iter_res = CollectIteratorTopK(its.value(), kTopk, larger_is_closer);
            RequireSameResults(*before_iter, *iter_res, kQueries * kTopk);

            if (enable_mmap) {
                // Mmap-loaded index can also be re-serialized cleanly.
                knowhere::BinarySet roundtrip_bs;
                REQUIRE(from_file.Serialize(roundtrip_bs) == knowhere::Status::success);
                auto reloaded =
                    knowhere::IndexFactory::Instance()
                        .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                        .value();
                REQUIRE(reloaded.Deserialize(roundtrip_bs, json) == knowhere::Status::success);
                auto after_reloaded = reloaded.Search(query_ds, json, nullptr);
                REQUIRE(after_reloaded.has_value());
                RequireSameResults(*before.value(), *after_reloaded.value(), kQueries * kTopk);
            }
        }
        std::remove(kIndexFile);
    }

    SECTION("bitset filtering skips filtered rows") {
        auto idx = BuildIndex(train_ds, json);
        auto bitset_data = GenerateBitsetWithFirstTbitsSet(kRows, kRows / 2);
        knowhere::BitsetView bitset(bitset_data.data(), kRows);
        auto results = idx.Search(query_ds, json, bitset);
        REQUIRE(results.has_value());
        auto ids = results.value()->GetIds();
        for (int64_t i = 0; i < kQueries * kTopk; ++i) {
            REQUIRE(ids[i] >= 0);
            REQUIRE_FALSE(bitset.test(ids[i]));
        }
    }

    SECTION("range search returns rows inside the radius") {
        auto idx = BuildIndex(train_ds, json);
        auto top = idx.Search(query_ds, json, nullptr);
        REQUIRE(top.has_value());

        // A radius around each query's 10th score admits about ten rows per query.
        float radius = top.value()->GetDistance()[kTopk - 1];
        knowhere::Json range_json = json;
        range_json[knowhere::meta::RADIUS] = radius;
        range_json[knowhere::meta::RANGE_FILTER] = larger_is_closer ? 1.0e9f : 0.0f;

        auto results = idx.RangeSearch(query_ds, range_json, nullptr);
        REQUIRE(results.has_value());
        auto lims = results.value()->GetLims();
        auto distances = results.value()->GetDistance();
        REQUIRE(lims[1] > 0);
        for (size_t i = 0; i < lims[kQueries]; ++i) {
            if (larger_is_closer) {
                REQUIRE(distances[i] > radius);
            } else {
                REQUIRE(distances[i] < radius);
            }
        }
    }

    SECTION("iterator returns ordered results, high recall, and respects bitset filter") {
        auto idx = BuildIndex(train_ds, json);
        auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, nullptr);
        REQUIRE(gt.has_value());

        // Full nprobe: verify order and recall.
        auto its = idx.AnnIterator(query_ds, json, nullptr);
        REQUIRE(its.has_value());
        REQUIRE(its.value().size() == size_t(kQueries));
        auto iter_res = CollectIteratorTopK(its.value(), kTopk, larger_is_closer);
        const float recall = GetKNNRecall(*gt.value(), *iter_res);
        CAPTURE(metric, manifolds, recall);
        REQUIRE(recall > kMinRecall);

        // Partial nprobe: verify iterator expands across batches to cover all rows without duplicates.
        knowhere::Json partial_json = json;
        partial_json[knowhere::indexparam::NPROBE] = 4;
        auto single_q = knowhere::GenDataSet(1, kDim, query_ds->GetTensor());
        single_q->SetIsOwner(false);
        auto partial_its = idx.AnnIterator(single_q, partial_json, nullptr);
        REQUIRE(partial_its.has_value());
        std::unordered_set<int64_t> seen;
        auto& it = partial_its.value()[0];
        while (it->HasNext().value()) {
            auto [id, dist] = it->Next().value();
            (void)dist;
            REQUIRE(id >= 0);
            REQUIRE(id < kRows);
            REQUIRE(seen.insert(id).second);
        }
        REQUIRE(seen.size() == size_t(kRows));

        // Bitset filter: verify filtered rows never appear and all remaining rows are returned.
        auto bitset_data = GenerateBitsetWithFirstTbitsSet(kRows, kRows / 2);
        knowhere::BitsetView bitset(bitset_data.data(), kRows);
        auto filtered_its = idx.AnnIterator(query_ds, json, bitset);
        REQUIRE(filtered_its.has_value());
        CollectIteratorTopK(filtered_its.value(), kTopk, larger_is_closer, &bitset);
        size_t remaining = 0;
        auto& fit = filtered_its.value()[0];
        while (fit->HasNext().value()) {
            auto [id, dist] = fit->Next().value();
            (void)dist;
            REQUIRE_FALSE(bitset.test(id));
            ++remaining;
        }
        REQUIRE(remaining + size_t(kTopk) == size_t(kRows - kRows / 2));
    }
}

TEST_CASE("Test IVF_TIEREDQ refine, HasRawData, GetVectorByIds and mmap", "[ivf_tieredq]") {
    const auto metric =
        GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE);
    const auto refine_type = GENERATE(as<std::string>{}, "FLAT", "FP16", "BF16", "SQ8");
    const auto version = GenTestVersionList();
    const auto train_ds = GenDataSet(kRows, kDim);
    const auto train_ds_copy = CopyDataSet(train_ds, kRows);
    const auto query_ds = GenDataSet(kQueries, kDim, 7);
    const bool larger_is_closer = !knowhere::IsMetricType(metric, knowhere::metric::L2);
    const bool expect_raw_data = (refine_type == "FLAT") && !knowhere::IsMetricType(metric, knowhere::metric::COSINE);

    // Low TieredQ bit budget so refine visibly boosts recall.
    knowhere::Json base_json = TieredQJson(metric, kNlist, 1.5f, 1);
    knowhere::Json refine_json = base_json;
    refine_json[knowhere::indexparam::REFINE] = true;
    refine_json[knowhere::indexparam::REFINE_TYPE] = refine_type;
    refine_json[knowhere::indexparam::REFINE_K] = 4.0f;

    auto base_idx = BuildIndex(CopyDataSet(train_ds, kRows), base_json);
    auto refine_idx = BuildIndex(train_ds, refine_json);

    REQUIRE(refine_idx.Count() == kRows);
    REQUIRE(refine_idx.Size() > base_idx.Size());
    REQUIRE(refine_idx.HasRawData(metric) == expect_raw_data);
    REQUIRE(refine_idx.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(
                                                 knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, version, refine_json));

    auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds_copy, query_ds, base_json, nullptr);
    REQUIRE(gt.has_value());
    auto base_res = base_idx.Search(query_ds, base_json, nullptr);
    auto refine_res = refine_idx.Search(query_ds, refine_json, nullptr);
    REQUIRE(base_res.has_value());
    REQUIRE(refine_res.has_value());
    const float base_recall = GetKNNRecall(*gt.value(), *base_res.value());
    const float refine_recall = GetKNNRecall(*gt.value(), *refine_res.value());
    CAPTURE(metric, refine_type, base_recall, refine_recall);
    REQUIRE(refine_recall >= base_recall);
    if (refine_type == "FLAT") {
        REQUIRE(refine_recall > 0.8f);
    }

    // AnnIterator with refine attached.
    auto bitset_data = GenerateBitsetWithFirstTbitsSet(kRows, kRows / 4);
    knowhere::BitsetView bitset(bitset_data.data(), kRows);
    auto its = refine_idx.AnnIterator(query_ds, refine_json, nullptr);
    REQUIRE(its.has_value());
    auto iter_res = CollectIteratorTopK(its.value(), kTopk, larger_is_closer);
    const float iter_recall = GetKNNRecall(*gt.value(), *iter_res);
    CAPTURE(metric, refine_type, iter_recall);
    REQUIRE(iter_recall > kMinRecall);

    auto filtered_its = refine_idx.AnnIterator(query_ds, refine_json, bitset);
    REQUIRE(filtered_its.has_value());
    CollectIteratorTopK(filtered_its.value(), kTopk, larger_is_closer, &bitset);

    // GetVectorByIds: succeeds with exact raw vectors when HasRawData is true, errors otherwise.
    auto ids_ds = GenIdsDataSet(kRows, 32);
    auto check_get_vectors = [&](const knowhere::Index<knowhere::IndexNode>& idx) {
        auto vecs = idx.GetVectorByIds(ids_ds);
        if (!expect_raw_data) {
            if (!knowhere::IsMetricType(metric, knowhere::metric::COSINE)) {
                REQUIRE_FALSE(vecs.has_value());
            }
            return;
        }
        REQUIRE(vecs.has_value());
        REQUIRE(vecs.value()->GetRows() == 32);
        REQUIRE(vecs.value()->GetDim() == kDim);
        const auto* expected_xb = static_cast<const float*>(train_ds_copy->GetTensor());
        const auto* actual = static_cast<const float*>(vecs.value()->GetTensor());
        const auto* ids = ids_ds->GetIds();
        for (int64_t i = 0; i < 32; ++i) {
            for (int64_t j = 0; j < kDim; ++j) {
                REQUIRE(actual[i * kDim + j] == expected_xb[ids[i] * kDim + j]);
            }
        }
    };
    check_get_vectors(refine_idx);

    // Unrefined index must reject GetVectorByIds.
    REQUIRE_FALSE(base_idx.GetVectorByIds(ids_ds).has_value());

    // Serialize/Deserialize and DeserializeFromFile(enable_mmap=true) round trip.
    knowhere::BinarySet bs;
    REQUIRE(refine_idx.Serialize(bs) == knowhere::Status::success);

    auto loaded = knowhere::IndexFactory::Instance()
                      .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, version)
                      .value();
    REQUIRE(loaded.Deserialize(bs, refine_json) == knowhere::Status::success);
    REQUIRE(loaded.HasRawData(metric) == expect_raw_data);
    auto loaded_res = loaded.Search(query_ds, refine_json, nullptr);
    REQUIRE(loaded_res.has_value());
    RequireSameResults(*refine_res.value(), *loaded_res.value(), kQueries * kTopk);
    check_get_vectors(loaded);

    WriteBinaryToFile(bs, refine_idx.Type(), kIndexFile);
    knowhere::Json mmap_json = refine_json;
    mmap_json["enable_mmap"] = true;
    auto mmapped = knowhere::IndexFactory::Instance()
                       .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, version)
                       .value();
    REQUIRE(mmapped.DeserializeFromFile(kIndexFile, mmap_json) == knowhere::Status::success);
    REQUIRE(mmapped.Count() == kRows);
    REQUIRE(mmapped.Size() > 0);
    REQUIRE(mmapped.HasRawData(metric) == expect_raw_data);
    auto mmapped_res = mmapped.Search(query_ds, refine_json, nullptr);
    REQUIRE(mmapped_res.has_value());
    RequireSameResults(*refine_res.value(), *mmapped_res.value(), kQueries * kTopk);
    auto mmapped_its = mmapped.AnnIterator(query_ds, refine_json, nullptr);
    REQUIRE(mmapped_its.has_value());
    auto mmapped_iter_res = CollectIteratorTopK(mmapped_its.value(), kTopk, larger_is_closer);
    RequireSameResults(*iter_res, *mmapped_iter_res, kQueries * kTopk);
    check_get_vectors(mmapped);
    std::remove(kIndexFile);
}

TEST_CASE("Test IVF_TIEREDQ fp16 data", "[ivf_tieredq]") {
    const auto train_ds = GenDataSet(kRows, kDim);
    const auto query_ds = GenDataSet(kQueries, kDim, 7);
    const auto train_fp16 = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(train_ds);
    const auto query_fp16 = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(query_ds);
    const auto json = TieredQJson(knowhere::metric::L2, kNlist, kBitsPerDim);
    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::fp16>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                   .value();
    REQUIRE(idx.Build(train_fp16, json) == knowhere::Status::success);
    REQUIRE_FALSE(idx.HasRawData(knowhere::metric::L2));
    auto results = idx.Search(query_fp16, json, nullptr);
    REQUIRE(results.has_value());

    knowhere::Json refine_json = json;
    refine_json[knowhere::indexparam::REFINE] = true;
    refine_json[knowhere::indexparam::REFINE_TYPE] = "FLAT";
    refine_json[knowhere::indexparam::REFINE_K] = 4.0f;
    auto refine_idx = knowhere::IndexFactory::Instance()
                          .Create<knowhere::fp16>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                          .value();
    REQUIRE(refine_idx.Build(train_fp16, refine_json) == knowhere::Status::success);
    REQUIRE(refine_idx.HasRawData(knowhere::metric::L2));
    REQUIRE(refine_idx.HasRawData(knowhere::metric::L2) ==
            knowhere::IndexStaticFaced<knowhere::fp16>::HasRawData(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ,
                                                                   GenTestVersionList(), refine_json));
    auto ids_ds = GenIdsDataSet(kRows, 16);
    auto vecs = refine_idx.GetVectorByIds(ids_ds);
    REQUIRE(vecs.has_value());
    const auto* expected_xb = static_cast<const knowhere::fp16*>(train_fp16->GetTensor());
    const auto* actual = static_cast<const knowhere::fp16*>(vecs.value()->GetTensor());
    const auto* ids = ids_ds->GetIds();
    for (int64_t i = 0; i < 16; ++i) {
        for (int64_t j = 0; j < kDim; ++j) {
            REQUIRE(actual[i * kDim + j] == expected_xb[ids[i] * kDim + j]);
        }
    }
}

TEST_CASE("Test IVF_TIEREDQ config", "[ivf_tieredq]") {
    const auto train_ds = GenDataSet(kRows, kDim);
    for (const float bits_per_dim : {0.0f, 8.5f}) {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                       .value();
        CAPTURE(bits_per_dim);
        REQUIRE(idx.Build(train_ds, TieredQJson(knowhere::metric::L2, kNlist, bits_per_dim)) !=
                knowhere::Status::success);
    }
    for (const int64_t manifolds : {int64_t(-1), int64_t(17)}) {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                       .value();
        CAPTURE(manifolds);
        REQUIRE(idx.Build(train_ds, TieredQJson(knowhere::metric::L2, kNlist, kBitsPerDim, manifolds)) !=
                knowhere::Status::success);
    }
    {
        auto idx = knowhere::IndexFactory::Instance()
                       .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                       .value();
        knowhere::Json bad_refine = TieredQJson(knowhere::metric::L2, kNlist, kBitsPerDim);
        bad_refine[knowhere::indexparam::REFINE] = true;
        bad_refine[knowhere::indexparam::REFINE_TYPE] = "invalid_type";
        REQUIRE(idx.Build(train_ds, bad_refine) != knowhere::Status::success);
    }
}

TEST_CASE("Test IndexIVFTieredQ merge_from", "[ivf_tieredq]") {
    using knowhere::ivf_tieredq::IndexIVFTieredQ;
    const auto manifolds = GENERATE(uint32_t(1), uint32_t(kMultiManifolds));
    const auto data = GenDataSet(kRows, kDim);
    const auto* x = static_cast<const float*>(data->GetTensor());
    const auto queries = GenDataSet(kQueries, kDim, 7);
    const auto* q = static_cast<const float*>(queries->GetTensor());
    const int64_t first_rows = kRows / 2;

    auto full =
        std::make_unique<IndexIVFTieredQ>(new faiss::IndexFlatL2(kDim), kDim, kNlist, uint32_t(kBitsPerDim * kDim));
    full->own_fields = true;
    full->manifolds = manifolds;
    full->train(kRows, x);
    // Empty copies share the trained quantizer, codec and list manifolds.
    faiss::VectorIOWriter writer;
    knowhere::ivf_tieredq::write_index_tieredq(*full, &writer);
    const auto empty_copy = [&] {
        faiss::VectorIOReader reader;
        reader.data = writer.data;
        return knowhere::ivf_tieredq::read_index_tieredq(&reader);
    };
    auto merged = empty_copy();
    auto other = empty_copy();
    full->add(kRows, x);
    merged->add(first_rows, x);
    other->add(kRows - first_rows, x + first_rows * kDim);
    merged->merge_from(*other, first_rows);
    REQUIRE(merged->ntotal == kRows);
    REQUIRE(other->ntotal == 0);

    full->nprobe = kNlist;
    merged->nprobe = kNlist;
    std::vector<float> full_distances(kQueries * kTopk), merged_distances(kQueries * kTopk);
    std::vector<faiss::idx_t> full_ids(kQueries * kTopk), merged_ids(kQueries * kTopk);
    full->search(kQueries, q, kTopk, full_distances.data(), full_ids.data());
    merged->search(kQueries, q, kTopk, merged_distances.data(), merged_ids.data());
    REQUIRE(merged_ids == full_ids);
    REQUIRE(merged_distances == full_distances);

    std::vector<uint8_t> codes(full->coarse_code_size() + full->code_size);
    REQUIRE_THROWS(full->encode_vectors(1, x, nullptr, codes.data(), true));
}

TEST_CASE("Test ManifoldBlocks chunked encode", "[ivf_tieredq]") {
    using knowhere::ivf_tieredq::ManifoldBlocks;
    constexpr int64_t dim = 16;
    constexpr uint32_t manifolds = 2;
    // Each manifold's rows span a full chunk and a partial one.
    constexpr size_t rows = manifolds * (ManifoldBlocks::encode_chunk_rows + 100);
    constexpr size_t batch_rows = 1000;
    static_assert(batch_rows < ManifoldBlocks::encode_chunk_rows);
    const auto data = GenDataSet(rows, dim);
    const auto* x = static_cast<const float*>(data->GetTensor());

    auto config = tq::TieredQConfig::target_code_bits(uint32_t(dim), uint32_t(kBitsPerDim * dim));
    config.metric = tq::TieredQMetric::l2;
    config.manifolds = manifolds;
    config.num_centroids = kNlist;
    const ManifoldBlocks blocks(tq::TieredQ::train(config, x, kRows, 0));
    REQUIRE(blocks.manifolds() == manifolds);

    std::vector<uint8_t> row_manifolds(rows);
    for (size_t i = 0; i < rows; ++i) {
        row_manifolds[i] = uint8_t(i % manifolds);
    }
    const size_t stride = blocks.codec().bytes_per_vector();
    std::vector<uint8_t> chunked(rows * stride);
    std::vector<uint8_t> batched(rows * stride);
    blocks.encode(x, rows, row_manifolds.data(), chunked.data());
    // Batches below the chunk size never split a manifold's rows.
    for (size_t first = 0; first < rows; first += batch_rows) {
        blocks.encode(x + first * dim, std::min(batch_rows, rows - first), row_manifolds.data() + first,
                      batched.data() + first * stride);
    }
    REQUIRE(chunked == batched);
}

TEST_CASE("Test IndexIVFTieredQ mmap with empty lists", "[ivf_tieredq]") {
    using knowhere::ivf_tieredq::IndexIVFTieredQ;
    constexpr faiss::idx_t stored_rows = 3;  // fewer than lists, so most lists never get a block
    const auto train_ds = GenDataSet(kRows, kDim, 7);
    const auto* x = static_cast<const float*>(train_ds->GetTensor());
    IndexIVFTieredQ index(new faiss::IndexFlat(kDim, faiss::METRIC_L2), kDim, kNlist, uint32_t(kBitsPerDim * kDim),
                          faiss::METRIC_L2);
    index.own_fields = true;
    index.manifolds = 1;
    index.train(kRows, x);
    index.add(stored_rows, x);
    index.nprobe = kNlist;
    std::vector<float> distances(stored_rows);
    std::vector<faiss::idx_t> labels(stored_rows);
    index.search(1, x, stored_rows, distances.data(), labels.data());

    faiss::VectorIOWriter writer;
    knowhere::ivf_tieredq::write_index_tieredq(index, &writer);
    {
        std::ofstream out(kIndexFile, std::ios::binary);
        out.write(reinterpret_cast<const char*>(writer.data.data()), writer.data.size());
        REQUIRE(out.good());
    }
    {
        faiss::MappedFileIOReader reader(std::make_shared<faiss::MmappedFileMappingOwner>(kIndexFile));
        const auto mapped = knowhere::ivf_tieredq::read_index_tieredq(&reader);
        mapped->nprobe = kNlist;
        std::vector<float> mapped_distances(stored_rows);
        std::vector<faiss::idx_t> mapped_labels(stored_rows);
        mapped->search(1, x, stored_rows, mapped_distances.data(), mapped_labels.data());
        REQUIRE(mapped_labels == labels);
        REQUIRE(mapped_distances == distances);
    }
    std::remove(kIndexFile);
}

TEST_CASE("Test IndexIVFTieredQ fine tiers", "[ivf_tieredq]") {
    using knowhere::ivf_tieredq::IndexIVFTieredQ;
    // Steep spectra make models code top ranks wider than the fast-scan prefix, so they get fine tiers.
    constexpr int64_t dim = 64;
    constexpr uint32_t bits_per_dim = 6;
    // Rescored scores match the codec's within TieredQ's compact 2-byte metadata tolerance.
    constexpr float score_tolerance = 2e-2f;
    constexpr float radius_margin = 1e-3f;
    constexpr float min_recall = 0.9f;
    const auto metric = GENERATE(faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2);
    const auto manifolds = GENERATE(uint32_t(1), uint32_t(kMultiManifolds));
    const uint32_t fine_bits_per_dim = metric == faiss::METRIC_L2 ? 8u : bits_per_dim;
    const auto train_ds = GenSteepDataSet(kRows, dim, 79);
    const auto query_ds = GenSteepDataSet(kQueries, dim, 179);
    const auto* x = static_cast<const float*>(train_ds->GetTensor());
    const auto* q = static_cast<const float*>(query_ds->GetTensor());

    auto index = std::make_unique<IndexIVFTieredQ>(new faiss::IndexFlat(dim, metric), dim, kNlist,
                                                   fine_bits_per_dim * dim, metric);
    index->own_fields = true;
    index->manifolds = manifolds;
    index->train(kRows, x);
    index->add(kRows, x);
    REQUIRE(index->blocks().fine_tiers());
    index->nprobe = kNlist;
    std::vector<float> distances(kQueries * kTopk);
    std::vector<faiss::idx_t> labels(kQueries * kTopk);
    index->search(kQueries, q, kTopk, distances.data(), labels.data());

    // Every hit's distance is the codec's exact score of its stored row, which joins the block's prefix and fine bits.
    index->make_direct_map(true);
    std::unique_ptr<faiss::InvertedListScanner> scanner(index->get_InvertedListScanner());
    for (int64_t i = 0; i < kQueries; ++i) {
        scanner->set_query(q + i * dim);
        for (int64_t j = 0; j < kTopk; ++j) {
            const auto location = index->direct_map.get(labels[i * kTopk + j]);
            const auto list = faiss::lo_listno(location);
            scanner->set_list(list, 0);
            faiss::InvertedLists::ScopedCodes code(index->invlists, list, faiss::lo_offset(location));
            const float exact = scanner->distance_to_code(code.get());
            REQUIRE(std::fabs(exact - distances[i * kTopk + j]) <= score_tolerance * (1 + std::fabs(exact)));
        }
    }

    // Recall against exact metric over the raw rows.
    size_t found = 0;
    for (int64_t i = 0; i < kQueries; ++i) {
        std::vector<std::pair<float, int64_t>> exact(kRows);
        for (int64_t r = 0; r < kRows; ++r) {
            float value = 0;
            for (int64_t j = 0; j < dim; ++j) {
                if (metric == faiss::METRIC_L2) {
                    const float diff = q[i * dim + j] - x[r * dim + j];
                    value += diff * diff;
                } else {
                    value -= q[i * dim + j] * x[r * dim + j];
                }
            }
            exact[r] = {value, r};
        }
        std::partial_sort(exact.begin(), exact.begin() + kTopk, exact.end());
        for (int64_t j = 0; j < kTopk; ++j) {
            found += std::count(labels.begin() + i * kTopk, labels.begin() + (i + 1) * kTopk, exact[j].second);
        }
    }
    REQUIRE(float(found) / float(kQueries * kTopk) >= min_recall);

    // Persisted fine rows give the same hits (both in-memory and zero-copy mmap).
    faiss::VectorIOWriter writer;
    knowhere::ivf_tieredq::write_index_tieredq(*index, &writer);
    faiss::VectorIOReader reader;
    reader.data = writer.data;
    auto loaded = knowhere::ivf_tieredq::read_index_tieredq(&reader);
    loaded->nprobe = kNlist;
    std::vector<float> loaded_distances(kQueries * kTopk);
    std::vector<faiss::idx_t> loaded_labels(kQueries * kTopk);
    loaded->search(kQueries, q, kTopk, loaded_distances.data(), loaded_labels.data());
    REQUIRE(loaded_labels == labels);
    REQUIRE(loaded_distances == distances);

    std::remove(kIndexFile);
    {
        std::ofstream out(kIndexFile, std::ios::binary);
        out.write(reinterpret_cast<const char*>(writer.data.data()), writer.data.size());
        REQUIRE(out.good());
    }
    {
        auto owner = std::make_shared<faiss::MmappedFileMappingOwner>(kIndexFile);
        faiss::MappedFileIOReader mapped_reader(owner);
        auto mmapped = knowhere::ivf_tieredq::read_index_tieredq(&mapped_reader);
        REQUIRE(mmapped->lists().is_mmap());
        REQUIRE(mmapped->blocks().fine_tiers());
        for (size_t list = 0; list < mmapped->nlist; ++list) {
            if (mmapped->lists().block_nbytes(list) > 0) {
                const auto addr = reinterpret_cast<uintptr_t>(mmapped->lists().block_data(list));
                REQUIRE(addr % knowhere::ivf_tieredq::ListBlocks::alignment == 0);
            }
        }
        REQUIRE_THROWS(mmapped->lists().resize(0, 0));
        mmapped->nprobe = kNlist;
        std::vector<float> mmap_distances(kQueries * kTopk);
        std::vector<faiss::idx_t> mmap_labels(kQueries * kTopk);
        mmapped->search(kQueries, q, kTopk, mmap_distances.data(), mmap_labels.data());
        REQUIRE(mmap_labels == labels);
        REQUIRE(mmap_distances == distances);
    }
    std::remove(kIndexFile);

    // A selector keeps only its ids.
    const faiss::idx_t kept_rows = kRows / 2;
    faiss::IDSelectorRange first_half(0, kept_rows);
    faiss::SearchParametersIVF filtered;
    filtered.sel = &first_half;
    filtered.nprobe = kNlist;
    std::vector<float> filtered_distances(kQueries * kTopk);
    std::vector<faiss::idx_t> filtered_labels(kQueries * kTopk);
    loaded->search(kQueries, q, kTopk, filtered_distances.data(), filtered_labels.data(), &filtered);
    for (const auto label : filtered_labels) {
        REQUIRE(label >= 0);
        REQUIRE(label < kept_rows);
    }

    // Range search rescores every row: a radius just outside the first query's k-th score returns at least its top-k.
    faiss::RangeSearchResult range(1);
    const float radius =
        metric == faiss::METRIC_L2 ? distances[kTopk - 1] + radius_margin : distances[kTopk - 1] - radius_margin;
    loaded->range_search(1, q, radius, &range);
    REQUIRE(range.lims[1] >= size_t(kTopk));
    for (size_t i = 0; i < range.lims[1]; ++i) {
        if (metric == faiss::METRIC_L2) {
            REQUIRE(range.distances[i] < radius);
        } else {
            REQUIRE(range.distances[i] > radius);
        }
    }

    // Knowhere-level AnnIterator + mmap on fine-tier steep-spectrum data.
    const std::string kh_metric = metric == faiss::METRIC_L2 ? knowhere::metric::L2 : knowhere::metric::IP;
    const auto kh_json = TieredQJson(kh_metric, kNlist, float(fine_bits_per_dim), int64_t(manifolds), dim);
    auto kh_idx = BuildIndex(train_ds, kh_json);
    auto kh_gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, kh_json, nullptr);
    REQUIRE(kh_gt.has_value());
    auto kh_its = kh_idx.AnnIterator(query_ds, kh_json, nullptr);
    REQUIRE(kh_its.has_value());
    auto kh_iter_res = CollectIteratorTopK(kh_its.value(), kTopk, metric != faiss::METRIC_L2);
    REQUIRE(GetKNNRecall(*kh_gt.value(), *kh_iter_res) >= min_recall);

    knowhere::BinarySet kh_bs;
    REQUIRE(kh_idx.Serialize(kh_bs) == knowhere::Status::success);
    WriteBinaryToFile(kh_bs, kh_idx.Type(), kIndexFile);
    knowhere::Json kh_mmap_json = kh_json;
    kh_mmap_json["enable_mmap"] = true;
    auto kh_mmapped = knowhere::IndexFactory::Instance()
                          .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                          .value();
    REQUIRE(kh_mmapped.DeserializeFromFile(kIndexFile, kh_mmap_json) == knowhere::Status::success);
    auto kh_mmap_its = kh_mmapped.AnnIterator(query_ds, kh_json, nullptr);
    REQUIRE(kh_mmap_its.has_value());
    auto kh_mmap_iter_res = CollectIteratorTopK(kh_mmap_its.value(), kTopk, metric != faiss::METRIC_L2);
    RequireSameResults(*kh_iter_res, *kh_mmap_iter_res, kQueries * kTopk);
    std::remove(kIndexFile);
}
