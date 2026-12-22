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

// IVF_TIEREDQ: build, search, range search, bitset filtering, serialization and config checks, plus the Faiss-level
// IndexIVFTieredQ's merge_from (which the knowhere API does not reach) and fine-tier search on steep-spectrum data.
// Recall bounds are loose on purpose: TieredQ training follows the toolchain's and BLAS's numerics, so trained models
// differ slightly between hosts.

#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/io.h>
#include <faiss/invlists/DirectMap.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "index/ivf/tieredq/index_ivf_tieredq.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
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
TieredQJson(const std::string& metric, int64_t nprobe, float bits_per_dim, int64_t manifolds = 1) {
    knowhere::Json json;
    json[knowhere::meta::DIM] = kDim;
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
}  // namespace

TEST_CASE("Test IVF_TIEREDQ", "[ivf_tieredq]") {
    const auto metric =
        GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE);
    const auto manifolds = GENERATE(int64_t(1), kMultiManifolds);
    const auto train_ds = GenDataSet(kRows, kDim);
    const auto query_ds = GenDataSet(kQueries, kDim, 7);
    const auto json = TieredQJson(metric, kNlist, kBitsPerDim, manifolds);

    SECTION("build and search: recall against brute force") {
        auto idx = BuildIndex(train_ds, json);
        REQUIRE(idx.Type() == knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ);
        REQUIRE(idx.Count() == kRows);
        REQUIRE(idx.Size() > 0);
        REQUIRE_FALSE(idx.HasRawData(metric));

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

    SECTION("serialize and deserialize keep results") {
        auto idx = BuildIndex(train_ds, json);
        auto before = idx.Search(query_ds, json, nullptr);
        REQUIRE(before.has_value());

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

        auto binary = bs.GetByName(idx.Type());
        REQUIRE(binary != nullptr);
        std::remove(kIndexFile);
        {
            std::ofstream out(kIndexFile, std::ios::binary);
            out.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
        }
        auto from_file = knowhere::IndexFactory::Instance()
                             .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                             .value();
        REQUIRE(from_file.DeserializeFromFile(kIndexFile, json) == knowhere::Status::success);
        auto after_file = from_file.Search(query_ds, json, nullptr);
        REQUIRE(after_file.has_value());
        RequireSameResults(*before.value(), *after_file.value(), kQueries * kTopk);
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
        const bool larger_is_closer = !knowhere::IsMetricType(metric, knowhere::metric::L2);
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

    SECTION("iterator is not supported") {
        auto idx = BuildIndex(train_ds, json);
        REQUIRE_FALSE(idx.AnnIterator(query_ds, json, nullptr).has_value());
    }
}

TEST_CASE("Test IVF_TIEREDQ fp16 data", "[ivf_tieredq]") {
    const auto train_ds = GenDataSet(kRows, kDim);
    const auto query_ds = GenDataSet(kQueries, kDim, 7);
    const auto json = TieredQJson(knowhere::metric::L2, kNlist, kBitsPerDim);
    auto idx = knowhere::IndexFactory::Instance()
                   .Create<knowhere::fp16>(knowhere::IndexEnum::INDEX_FAISS_IVFTIEREDQ, GenTestVersionList())
                   .value();
    REQUIRE(idx.Build(knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(train_ds), json) ==
            knowhere::Status::success);
    auto results = idx.Search(knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(query_ds), json, nullptr);
    REQUIRE(results.has_value());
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

TEST_CASE("Test IndexIVFTieredQ fine tiers", "[ivf_tieredq]") {
    using knowhere::ivf_tieredq::IndexIVFTieredQ;
    // Steep spectra make models code top ranks wider than the fast-scan prefix, so they get fine tiers.
    constexpr int64_t dim = 64;
    constexpr uint32_t bits_per_dim = 6;
    constexpr double decay = 0.9;
    // Rescored scores match the codec's within TieredQ's compact 2-byte metadata tolerance.
    constexpr float score_tolerance = 2e-2f;
    constexpr float radius_margin = 1e-3f;
    constexpr float min_recall = 0.9f;
    const auto metric = GENERATE(faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2);
    const auto manifolds = GENERATE(uint32_t(1), uint32_t(kMultiManifolds));
    const uint32_t fine_bits_per_dim = metric == faiss::METRIC_L2 ? 8u : bits_per_dim;
    // Uniform values from the generator's raw output, identical on every standard library.
    std::mt19937 random(79);
    const auto steep_rows = [&](int64_t count) {
        std::vector<float> rows(count * dim);
        for (int64_t i = 0; i < count; ++i) {
            for (int64_t j = 0; j < dim; ++j) {
                const double uniform = double(random()) / double(std::mt19937::max()) * 2 - 1;
                rows[i * dim + j] = float(uniform * std::pow(decay, double(j)));
            }
        }
        return rows;
    };
    const auto x = steep_rows(kRows);
    const auto q = steep_rows(kQueries);

    auto index = std::make_unique<IndexIVFTieredQ>(new faiss::IndexFlat(dim, metric), dim, kNlist,
                                                   fine_bits_per_dim * dim, metric);
    index->own_fields = true;
    index->manifolds = manifolds;
    index->train(kRows, x.data());
    index->add(kRows, x.data());
    REQUIRE(index->fine_tiers());
    index->nprobe = kNlist;
    std::vector<float> distances(kQueries * kTopk);
    std::vector<faiss::idx_t> labels(kQueries * kTopk);
    index->search(kQueries, q.data(), kTopk, distances.data(), labels.data());

    // Every hit's distance is the codec's exact score of its stored row, which joins the block's prefix and fine bits.
    index->make_direct_map(true);
    std::unique_ptr<faiss::InvertedListScanner> scanner(index->get_InvertedListScanner());
    for (int64_t i = 0; i < kQueries; ++i) {
        scanner->set_query(q.data() + i * dim);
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

    // Persisted fine rows give the same hits.
    faiss::VectorIOWriter writer;
    knowhere::ivf_tieredq::write_index_tieredq(*index, &writer);
    faiss::VectorIOReader reader;
    reader.data = writer.data;
    auto loaded = knowhere::ivf_tieredq::read_index_tieredq(&reader);
    loaded->nprobe = kNlist;
    std::vector<float> loaded_distances(kQueries * kTopk);
    std::vector<faiss::idx_t> loaded_labels(kQueries * kTopk);
    loaded->search(kQueries, q.data(), kTopk, loaded_distances.data(), loaded_labels.data());
    REQUIRE(loaded_labels == labels);
    REQUIRE(loaded_distances == distances);

    // A selector keeps only its ids.
    const faiss::idx_t kept_rows = kRows / 2;
    faiss::IDSelectorRange first_half(0, kept_rows);
    faiss::SearchParametersIVF filtered;
    filtered.sel = &first_half;
    filtered.nprobe = kNlist;
    std::vector<float> filtered_distances(kQueries * kTopk);
    std::vector<faiss::idx_t> filtered_labels(kQueries * kTopk);
    loaded->search(kQueries, q.data(), kTopk, filtered_distances.data(), filtered_labels.data(), &filtered);
    for (const auto label : filtered_labels) {
        REQUIRE(label >= 0);
        REQUIRE(label < kept_rows);
    }

    // Range search rescores every row: a radius just outside the first query's k-th score returns at least its top-k.
    faiss::RangeSearchResult range(1);
    const float radius =
        metric == faiss::METRIC_L2 ? distances[kTopk - 1] + radius_margin : distances[kTopk - 1] - radius_margin;
    loaded->range_search(1, q.data(), radius, &range);
    REQUIRE(range.lims[1] >= size_t(kTopk));
    for (size_t i = 0; i < range.lims[1]; ++i) {
        if (metric == faiss::METRIC_L2) {
            REQUIRE(range.distances[i] < radius);
        } else {
            REQUIRE(range.distances[i] > radius);
        }
    }
}
