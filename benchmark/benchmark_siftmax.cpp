// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/utils/simd_levels.h>

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>

#include "gtest/gtest.h"
#include "index/emb_list/siftmax/builder.h"
#include "index/emb_list/siftmax/reranker.h"
#include "knowhere/index/emb_list_strategy.h"
#include "knowhere/index/index_factory.h"
#include "siftmax_fixture.h"

TEST(SiftMax, BuildAndSearch) {
    const float vectors[] = {1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f};
    const size_t offsets[] = {0, 2, 3};
    auto dataset = knowhere::GenDataSet(3, 2, vectors);
    dataset->Set<const size_t*>(knowhere::meta::EMB_LIST_OFFSET, offsets);
    dataset->Set(knowhere::meta::EMB_LIST_COUNT, int64_t{2});

    const float minilm[] = {1, 0, 0, 1};
    dataset->SetEmbListDenseVectors(minilm, 2, 2);

    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::meta::EMB_LIST_STRATEGY_SIFTMAX,
                                                                           knowhere::kEmbListMetaV2MinVersion);
    ASSERT_TRUE(index.has_value()) << index.what();

    const knowhere::Json config = {
        {"emb_list_strategy", "siftmax"},
        {knowhere::meta::METRIC_TYPE, knowhere::metric::MAX_SIM_IP},
        {knowhere::meta::TOPK, 1},
    };
    ASSERT_EQ(index.value().Build(dataset, config), knowhere::Status::success);

    auto results = index.value().Search(dataset, config, nullptr);
    ASSERT_TRUE(results.has_value()) << results.what();
    EXPECT_EQ(results.value()->GetIds()[0], 0);
    EXPECT_EQ(results.value()->GetIds()[1], 1);
}

namespace {
using siftmax_benchmark::Fixture;

float
DocumentMaxSim(std::span<const float> query, size_t first, size_t end, auto&& score) {
    float sum = 0;
    for (size_t q = 0; q < query.size(); q += Fixture::kDim) {
        float best = std::numeric_limits<float>::lowest();
        for (size_t i = first; i < end; ++i) {
            best = std::max(best, score(query.subspan(q, Fixture::kDim), i));
        }
        sum += best;
    }
    return sum;
}

struct AuthorRecord {
    // Four-bit logical values before sign/extra stream splitting.
    std::array<uint8_t, Fixture::kDim> code{};

    // Additive term in the reference encoder's distance convention.
    float add = 0;

    // Scale for the centered code direction in the same convention.
    float scale = 0;
};

// Compare both scoring conventions on identical decoded four-bit values. Use the full query
// in the authors' formula and q-c with Faiss's IP refinement factors.
void
CheckReferenceArithmetic(const Fixture& fixture, std::span<const AuthorRecord> author) {
    constexpr size_t dim = Fixture::kDim;
    const auto q = std::span(fixture.queries).first(dim);
    float max_error = 0;
    for (size_t i = 0; i < author.size(); ++i) {
        const auto& rec = author[i];
        const float* center = fixture.centers.data() + fixture.assignments[i] * dim;
        std::array<uint8_t, dim / 8> signs{};
        // Faiss's scalar unpacker can read into the following two floats in a normal refinement record.
        std::array<uint8_t, dim * 3 / 8 + sizeof(faiss::rabitq_utils::ExtraBitsFactors)> extra{};
        std::array<float, dim> residual{};
        float center_dot = 0;
        float query_dot = 0;
        for (size_t j = 0; j < dim; ++j) {
            signs[j / 8] |= (rec.code[j] >> 3) << (j % 8);
            for (size_t b = 0; b < 3; ++b) {
                const size_t bit = 3 * j + b;
                extra[bit / 8] |= ((rec.code[j] >> b) & 1u) << (bit % 8);
            }
            const float direction = static_cast<float>(rec.code[j]) - 7.5f;
            center_dot += center[j] * direction;
            query_dot += q[j] * direction;
            residual[j] = q[j] - center[j];
        }

        faiss::rabitq_utils::ExtraBitsFactors factors;
        factors.f_rescale_ex = -rec.scale;
        factors.f_add_ex = 1.f - rec.add + factors.f_rescale_ex * center_dot;
        const float qc = std::inner_product(q.begin(), q.end(), center, 0.f);
        const float actual = faiss::rabitq_utils::compute_full_multibit_distance(
            signs.data(), extra.data(), factors, residual.data(), qc, dim, 3, faiss::METRIC_INNER_PRODUCT);
        const float expected = 1.f - (rec.add + rec.scale * query_dot) + qc;
        ASSERT_TRUE(std::isfinite(actual));
        max_error = std::max(max_error, std::abs(expected - actual));
    }
    EXPECT_LT(max_error, 2e-5f);
    std::cout << "Maximum same-code IP difference over " << author.size() << " tokens: " << max_error << '\n';
}

knowhere::siftmax::TokenStore
BuildFixtureStore(const Fixture& fixture) {
    const knowhere::siftmax::CorpusView corpus{fixture.tokens, fixture.offsets, Fixture::kDim};
    const knowhere::siftmax::ClusteringResult clusters{fixture.centers, fixture.assignments};
    auto rotation = std::make_unique<faiss::LinearTransform>(Fixture::kDim, Fixture::kDim);
    rotation->A.resize(Fixture::kDim * Fixture::kDim);
    for (size_t i = 0; i < Fixture::kDim; ++i) {
        rotation->A[i * Fixture::kDim + i] = 1;
    }
    rotation->set_is_orthonormal();
    rotation->is_trained = true;
    // The released arithmetic fixture contains four-bit document codes.
    return knowhere::siftmax::EncodeTokenStore(corpus, clusters, std::move(rotation), 4);
}

TEST(SiftMax, ExhaustiveFixedCandidates) {
    const Fixture fixture;
    const auto store = BuildFixtureStore(fixture);

    // Optional output from siftmax_export_reference. Score its full codes in float, with no LUT or pruning.
    std::vector<AuthorRecord> author;
    if (const char* path = std::getenv("SIFTMAX_REFERENCE_CODES"); path != nullptr) {
        std::ifstream input(path, std::ios::binary);
        uint64_t fingerprint = 0;
        ASSERT_TRUE(input.read(reinterpret_cast<char*>(&fingerprint), sizeof(fingerprint)).good());
        ASSERT_EQ(fingerprint, fixture.Fingerprint());
        author.resize(fixture.assignments.size());
        for (auto& rec : author) {
            input.read(reinterpret_cast<char*>(rec.code.data()), rec.code.size());
            input.read(reinterpret_cast<char*>(&rec.add), sizeof(rec.add));
            input.read(reinterpret_cast<char*>(&rec.scale), sizeof(rec.scale));
            ASSERT_TRUE(input.good());
            ASSERT_TRUE(std::isfinite(rec.add) && std::isfinite(rec.scale));
            ASSERT_LE(*std::max_element(rec.code.begin(), rec.code.end()), 15);
        }
        ASSERT_EQ(input.peek(), std::ifstream::traits_type::eof());
        ASSERT_NO_FATAL_FAILURE(CheckReferenceArithmetic(fixture, author));
    }

    constexpr size_t k = 10;
    size_t faiss_hits = 0;
    size_t author_hits = 0;
    double seconds = 0;
    for (size_t query_id = 0; query_id < Fixture::kQueries; ++query_id) {
        const auto candidates = fixture.Candidates(query_id);
        const auto query =
            std::span(fixture.queries)
                .subspan(query_id * Fixture::kQueryTokens * Fixture::kDim, Fixture::kQueryTokens * Fixture::kDim);
        const auto start = std::chrono::steady_clock::now();
        knowhere::siftmax::PreparedQuery prepared;
        knowhere::siftmax::PrepareQuery(query, store, prepared);
        std::vector<knowhere::siftmax::RankedDocument> packed;
        knowhere::siftmax::RerankExhaustive(store, prepared, candidates, k, packed);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ASSERT_EQ(packed.size(), k);

        std::array<float, Fixture::kDocs> raw_scores{};
        std::array<float, Fixture::kDocs> author_scores{};
        for (const size_t doc : candidates) {
            const size_t begin = fixture.offsets[doc];
            const size_t end = fixture.offsets[doc + 1];
            raw_scores[doc] = DocumentMaxSim(query, begin, end, [&](auto q, size_t id) {
                return std::inner_product(q.begin(), q.end(), fixture.tokens.data() + id * Fixture::kDim, 0.f);
            });
            if (!author.empty()) {
                author_scores[doc] = DocumentMaxSim(query, begin, end, [&](auto q, size_t id) {
                    const float* center = fixture.centers.data() + fixture.assignments[id] * Fixture::kDim;
                    const auto& rec = author[id];
                    float dot = 0;
                    for (size_t j = 0; j < q.size(); ++j) {
                        dot += q[j] * (static_cast<float>(rec.code[j]) - 7.5f);
                    }
                    return 1.f - (rec.add + rec.scale * dot) + std::inner_product(q.begin(), q.end(), center, 0.f);
                });
            }
        }
        auto raw = candidates;
        std::stable_sort(raw.begin(), raw.end(), [&](size_t a, size_t b) { return raw_scores[a] > raw_scores[b]; });
        auto in_top_k = [&](size_t doc) { return std::find(raw.begin(), raw.begin() + k, doc) != raw.begin() + k; };
        for (const auto& result : packed) {
            faiss_hits += static_cast<size_t>(in_top_k(result.doc_id));
        }
        if (!author.empty()) {
            auto ids = candidates;
            std::stable_sort(ids.begin(), ids.end(),
                             [&](size_t a, size_t b) { return author_scores[a] > author_scores[b]; });
            author_hits += std::count_if(ids.begin(), ids.begin() + k, in_top_k);
        }
    }

    std::cout << "Fixed candidates per query: " << Fixture::kCandidates
              << ", Faiss packed top-10 overlap with raw: " << faiss_hits << "/" << Fixture::kQueries * k
              << ", exhaustive QPS: " << Fixture::kQueries / seconds << '\n';
    if (!author.empty()) {
        std::cout << "Authors' full-code top-10 overlap with raw: " << author_hits << "/" << Fixture::kQueries * k
                  << '\n';
    }
}

// Compare the document filter with exhaustive four-bit scores on identical ordered candidates.
// Include each path's query preparation in the timing. Compute raw IP coverage outside both timers.
void
CompareDocumentFilter(const Fixture& fixture) {
    constexpr size_t k = 10;
    const auto store = BuildFixtureStore(fixture);
    size_t filtered_docs = 0;
    size_t refined_pairs = 0;
    size_t total_pairs = 0;
    size_t covered_pairs = 0;
    size_t matches = 0;
    size_t changed_queries = 0;
    size_t exhaustive_raw_hits = 0;
    size_t progressive_raw_hits = 0;
    double exhaustive_seconds = 0;
    double progressive_seconds = 0;

    size_t full_blocks = 0;
    size_t scanned_blocks = 0;
    size_t early_stops = 0;
    size_t propagated_pairs = 0;
    size_t propagated_filtered = 0;
    size_t propagated_common = 0;
    size_t propagated_raw_hits = 0;
    double ordered_seconds = 0;
    double propagated_seconds = 0;

    for (size_t id = 0; id < Fixture::kQueries; ++id) {
        const auto candidates = fixture.Candidates(id);
        const auto rows =
            std::span(fixture.queries)
                .subspan(id * Fixture::kQueryTokens * Fixture::kDim, Fixture::kQueryTokens * Fixture::kDim);
        knowhere::siftmax::PreparedQuery exhaustive_query;
        knowhere::siftmax::PreparedQuery sign_query;
        std::vector<knowhere::siftmax::RankedDocument> exhaustive;
        std::vector<knowhere::siftmax::RankedDocument> progressive;
        knowhere::siftmax::RerankStats stats;
        auto run_exhaustive = [&] {
            const auto start = std::chrono::steady_clock::now();
            knowhere::siftmax::PrepareQuery(rows, store, exhaustive_query);
            knowhere::siftmax::RerankExhaustive(store, exhaustive_query, candidates, k, exhaustive);
            exhaustive_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        auto run_progressive = [&] {
            const auto start = std::chrono::steady_clock::now();
            knowhere::siftmax::PrepareSignQuery(rows, store, sign_query);
            stats = knowhere::siftmax::RerankProgressive(store, sign_query, candidates, k, progressive);
            progressive_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        std::vector<knowhere::siftmax::RankedDocument> ordered;
        std::vector<knowhere::siftmax::RankedDocument> propagated;
        auto run_geometry = [&](bool enable, auto& results, double& seconds) {
            knowhere::siftmax::PreparedQuery geometry;
            const auto start = std::chrono::steady_clock::now();
            knowhere::siftmax::PrepareProgressiveQuery(rows, store, geometry);
            const auto work = knowhere::siftmax::RerankProgressive(store, geometry, candidates, k, results, enable);
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (enable) {
                scanned_blocks += work.scanned_sign_blocks;
                early_stops += work.early_stopped_documents;
                propagated_pairs += work.refined_pairs;
                propagated_filtered += work.filtered_documents;
            }
        };
        if (id % 2 == 0) {
            run_exhaustive();
            run_progressive();
            run_geometry(false, ordered, ordered_seconds);
            run_geometry(true, propagated, propagated_seconds);
        } else {
            run_geometry(true, propagated, propagated_seconds);
            run_geometry(false, ordered, ordered_seconds);
            run_progressive();
            run_exhaustive();
        }

        full_blocks += stats.scanned_sign_blocks;
        ASSERT_EQ(ordered.size(), k);
        ASSERT_EQ(progressive.size(), k);
        ASSERT_EQ(propagated.size(), k);
        for (size_t i = 0; i < k; ++i) {
            ASSERT_EQ(ordered[i].doc_id, progressive[i].doc_id);
            ASSERT_EQ(ordered[i].maxsim, progressive[i].maxsim);
            const auto match = std::find_if(progressive.begin(), progressive.end(),
                                            [&](const auto& item) { return item.doc_id == propagated[i].doc_id; });
            if (match != progressive.end()) {
                EXPECT_EQ(match->maxsim, propagated[i].maxsim);
                ++propagated_common;
            }
        }
        filtered_docs += stats.filtered_documents;
        refined_pairs += stats.refined_pairs;
        ASSERT_EQ(progressive.size(), k);
        ASSERT_EQ(exhaustive.size(), k);
        size_t common = 0;
        for (const auto& result : progressive) {
            const auto same_doc = std::find_if(exhaustive.begin(), exhaustive.end(),
                                               [&](const auto& item) { return item.doc_id == result.doc_id; });
            if (same_doc != exhaustive.end()) {
                // Exhaustive scoring recomputes centroid terms in a different FP32 reduction order.
                EXPECT_FLOAT_EQ(result.maxsim, same_doc->maxsim);
                ++common;
            }
        }
        matches += common;
        changed_queries += static_cast<size_t>(common != k);

        std::array<double, Fixture::kDocs> raw_scores{};
        std::array<knowhere::siftmax::SignScore, knowhere::siftmax::TokenStore::kBlockSize> scores;
        for (const size_t doc : candidates) {
            for (size_t q = 0; q < sign_query.tokens.size(); ++q) {
                const auto raw = rows.subspan(q * Fixture::kDim, Fixture::kDim);
                double best = std::numeric_limits<double>::lowest();
                for (size_t b = 0; b < store.doc_block_offsets[doc + 1] - store.doc_block_offsets[doc]; ++b) {
                    const size_t count = knowhere::siftmax::ScoreSignBlock(store, doc, b, sign_query.tokens[q], scores);
                    const size_t first = fixture.offsets[doc] + b * scores.size();
                    for (size_t lane = 0; lane < count; ++lane) {
                        const float* token = fixture.tokens.data() + (first + lane) * Fixture::kDim;
                        const double ip = std::inner_product(raw.begin(), raw.end(), token, 0.0);
                        covered_pairs +=
                            static_cast<size_t>(scores[lane].bounds.lower <= ip && ip <= scores[lane].bounds.upper);
                        best = std::max(best, ip);
                    }
                    total_pairs += count;
                }
                raw_scores[doc] += best;
            }
        }
        auto raw_ids = candidates;
        std::stable_sort(raw_ids.begin(), raw_ids.end(),
                         [&](size_t a, size_t b) { return raw_scores[a] > raw_scores[b]; });
        const auto raw_hit = [&](const auto& item) {
            return std::find(raw_ids.begin(), raw_ids.begin() + k, item.doc_id) != raw_ids.begin() + k;
        };
        propagated_raw_hits += std::count_if(propagated.begin(), propagated.end(), raw_hit);
        exhaustive_raw_hits += std::count_if(exhaustive.begin(), exhaustive.end(), raw_hit);
        progressive_raw_hits += std::count_if(progressive.begin(), progressive.end(), raw_hit);
    }

    std::cout << "Propagation at alpha=1: scanned blocks " << scanned_blocks << "/" << full_blocks << ", early stops "
              << early_stops << ", filtered documents " << propagated_filtered << ", refined pairs " << propagated_pairs
              << ", overlap with document filter " << propagated_common << "/" << Fixture::kQueries * k
              << ", raw top-10 hits " << propagated_raw_hits << ", ordered QPS " << Fixture::kQueries / ordered_seconds
              << ", propagated QPS " << Fixture::kQueries / propagated_seconds << '\n';
    std::cout << "Filtered documents: " << filtered_docs << "/" << Fixture::kQueries * Fixture::kCandidates
              << ", refined pairs: " << refined_pairs << "/" << total_pairs
              << ", top-10 overlap with exhaustive: " << matches << "/" << Fixture::kQueries * k
              << ", changed queries: " << changed_queries
              << ", exhaustive/progressive top-10 hits vs raw: " << exhaustive_raw_hits << "/" << progressive_raw_hits
              << ", raw IPs inside one-bit intervals: " << covered_pairs << "/" << total_pairs
              << ", exhaustive QPS: " << Fixture::kQueries / exhaustive_seconds
              << ", progressive QPS: " << Fixture::kQueries / progressive_seconds << '\n';
}

TEST(SiftMax, DocumentFilterFixedCandidates) {
    CompareDocumentFilter(Fixture{});
}

Fixture
SeparatedFixture() {
    Fixture fixture;
    // Construct a selective control by moving one half of the documents toward the query direction and
    // the other half away. Keep the original document lengths, assignment IDs and first-stage order.
    auto shift = [](std::span<float> row, float bias) {
        for (float& value : row) {
            value += bias;
        }
        const double norm = std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.0));
        for (float& value : row) {
            value = static_cast<float>(value / norm);
        }
    };
    for (size_t doc = 0; doc < Fixture::kDocs; ++doc) {
        for (size_t i = fixture.offsets[doc]; i < fixture.offsets[doc + 1]; ++i) {
            shift(std::span(fixture.tokens).subspan(i * Fixture::kDim, Fixture::kDim), doc % 2 == 0 ? 0.25f : -0.25f);
        }
    }
    for (size_t i = 0; i < fixture.queries.size(); i += Fixture::kDim) {
        shift(std::span(fixture.queries).subspan(i, Fixture::kDim), 0.25f);
    }
    return fixture;
}

TEST(SiftMax, DocumentFilterSeparatedCandidates) {
    CompareDocumentFilter(SeparatedFixture());
}

struct PairGateMeasurements {
    // End-to-end query preparation, filtering and reranking time.
    double seconds = 0;

    // Extra sign block reads during refinement.
    size_t rescans = 0;

    // Four-bit scores actually computed.
    size_t refined = 0;

    // Top-ten documents shared with full refinement of the same survivors.
    size_t full_hits = 0;

    // Top-ten documents shared with the raw candidate ranking.
    size_t raw_hits = 0;

    // Queries with at least one change in top-ten membership.
    size_t changed_queries = 0;

    // Query-token/document rows where all occurrences of the full four-bit maximum were missed.
    size_t missed_maxima = 0;

    // Sum of document MaxSim losses over all survivor visits.
    double sum_loss = 0;

    // Largest document MaxSim loss over all survivor visits.
    float max_loss = 0;
};

auto
RawCandidateRanking(const Fixture& fixture, std::span<const float> rows, auto candidates) {
    std::vector<float> raw_scores(fixture.offsets.size() - 1);
    for (const size_t doc : candidates) {
        raw_scores[doc] =
            DocumentMaxSim(rows, fixture.offsets[doc], fixture.offsets[doc + 1], [&](auto q, size_t token) {
                return std::inner_product(q.begin(), q.end(), fixture.tokens.data() + token * Fixture::kDim, 0.f);
            });
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [&](size_t a, size_t b) { return raw_scores[a] > raw_scores[b]; });
    return candidates;
}

void
ComparePairGates(const Fixture& fixture) {
    using knowhere::siftmax::PairRefinement;
    constexpr std::array modes{PairRefinement::Full, PairRefinement::ReferenceGate, PairRefinement::RoundingAwareGate,
                               PairRefinement::ArticleGate};
    constexpr std::array names{"full", "reference", "rounding-aware", "article"};
    constexpr size_t k = 10;
    const auto store = BuildFixtureStore(fixture);
    std::array<PairGateMeasurements, modes.size()> measurements;
    size_t survivor_visits = 0;

    for (size_t id = 0; id < Fixture::kQueries; ++id) {
        const auto candidates = fixture.Candidates(id);
        const auto rows =
            std::span(fixture.queries)
                .subspan(id * Fixture::kQueryTokens * Fixture::kDim, Fixture::kQueryTokens * Fixture::kDim);
        std::array<std::vector<knowhere::siftmax::RankedDocument>, modes.size()> ranked;
        std::array<knowhere::siftmax::RerankStats, modes.size()> work;
        knowhere::siftmax::PreparedQuery query;
        for (size_t pass = 0; pass < modes.size(); ++pass) {
            const size_t m = (id + pass) % modes.size();
            const auto start = std::chrono::steady_clock::now();
            knowhere::siftmax::PrepareProgressiveQuery(rows, store, query);
            work[m] = knowhere::siftmax::RerankProgressive(store, query, candidates, k, ranked[m], true, modes[m]);
            measurements[m].seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            measurements[m].refined += work[m].refined_pairs;
            measurements[m].rescans += work[m].rescanned_sign_blocks;
            ASSERT_EQ(ranked[m].size(), k);
        }

        // Reproduce the timed filter and pair gates with the same centroid arithmetic at strict cutoffs.
        knowhere::siftmax::QueryCentroidTable centroids;
        centroids.Prepare(store, query, candidates);

        knowhere::siftmax::RerankStats filter;
        const auto survivors = knowhere::siftmax::FilterDocuments(store, query, candidates, k, true, filter, centroids);
        survivor_visits += survivors.size();

        std::array<std::array<float, Fixture::kDocs>, modes.size()> scores{};
        std::array<knowhere::siftmax::RerankStats, modes.size()> audit;
        knowhere::siftmax::RefinementScratch scratch;
        for (const size_t doc : survivors) {
            for (size_t token_index = 0; token_index < query.tokens.size(); ++token_index) {
                float full = std::numeric_limits<float>::lowest();
                for (size_t m = 0; m < modes.size(); ++m) {
                    const float best = knowhere::siftmax::RefineTokenMaximum(
                        store, doc, query.tokens[token_index], modes[m], scratch, audit[m], centroids.Row(token_index));
                    if (m == 0) {
                        full = best;
                    }
                    ASSERT_LE(best, full);
                    measurements[m].missed_maxima += static_cast<size_t>(best < full);
                    scores[m][doc] += best;
                }
            }
            for (size_t m = 1; m < modes.size(); ++m) {
                const float loss = scores[0][doc] - scores[m][doc];
                measurements[m].sum_loss += loss;
                measurements[m].max_loss = std::max(measurements[m].max_loss, loss);
            }
        }

        const auto raw = RawCandidateRanking(fixture, rows, candidates);
        for (size_t m = 0; m < modes.size(); ++m) {
            EXPECT_EQ(work[m].filtered_documents, filter.filtered_documents);
            EXPECT_EQ(work[m].scanned_sign_blocks, filter.scanned_sign_blocks);
            EXPECT_EQ(work[m].refined_pairs, audit[m].refined_pairs);
            EXPECT_EQ(work[m].rescanned_sign_blocks, audit[m].rescanned_sign_blocks);
            size_t common = 0;
            for (const auto& item : ranked[m]) {
                EXPECT_EQ(item.maxsim, scores[m][item.doc_id]);
                common += std::count_if(ranked[0].begin(), ranked[0].end(),
                                        [&](const auto& ref) { return ref.doc_id == item.doc_id; });
                measurements[m].raw_hits +=
                    static_cast<size_t>(std::find(raw.begin(), raw.begin() + k, item.doc_id) != raw.begin() + k);
            }
            measurements[m].full_hits += common;
            measurements[m].changed_queries += static_cast<size_t>(common != k);
        }
    }
    for (size_t m = 0; m < modes.size(); ++m) {
        const auto& result = measurements[m];
        std::cout << "Pair gate " << names[m] << ", survivors " << survivor_visits << ", rescans " << result.rescans
                  << ", refined " << result.refined << ", missed maxima " << result.missed_maxima << "/"
                  << survivor_visits * Fixture::kQueryTokens << ", mean/max document loss "
                  << result.sum_loss / survivor_visits << "/" << result.max_loss << ", full/raw top-10 hits "
                  << result.full_hits << "/" << result.raw_hits << ", changed queries " << result.changed_queries
                  << ", QPS " << Fixture::kQueries / result.seconds << '\n';
    }
}

TEST(SiftMax, PairGatesFixedCandidates) {
    ComparePairGates(Fixture{});
}

TEST(SiftMax, PairGatesSeparatedCandidates) {
    ComparePairGates(SeparatedFixture());
}

struct StoppingMode {
    const char* name;
    knowhere::siftmax::DocumentRefinement traversal;
    knowhere::siftmax::CrossDocumentStop cross = knowhere::siftmax::CrossDocumentStop::Disabled;
};

using knowhere::siftmax::CrossDocumentStop;
using knowhere::siftmax::DocumentRefinement;
constexpr StoppingMode kWithinModes[] = {{"candidate-order", DocumentRefinement::CandidateOrder},
                                         {"upper-order", DocumentRefinement::UpperBoundOrder},
                                         {"stop", DocumentRefinement::WithinDocumentStop}};
constexpr StoppingMode kCrossModes[] = {
    {"candidate-order", DocumentRefinement::CandidateOrder},
    {"upper-order", DocumentRefinement::UpperBoundOrder},
    {"per-document", DocumentRefinement::UpperBoundOrder, CrossDocumentStop::PerDocument},
    {"batch64", DocumentRefinement::UpperBoundOrder, CrossDocumentStop::Batch64},
    {"batch64-live-within", DocumentRefinement::WithinDocumentStop, CrossDocumentStop::Batch64},
    {"batch64-frozen-within", DocumentRefinement::WithinDocumentStopBatch64, CrossDocumentStop::Batch64}};

struct StoppingMeasurements {
    double seconds = 0;
    size_t stops = 0;
    size_t last_row_rejections = 0;
    size_t skipped_rows = 0;
    size_t skipped_survivors = 0;
    size_t pairs = 0;
    size_t peak_scratch = 0;
    size_t full_hits = 0;
    size_t raw_hits = 0;
    size_t displaced = 0;
};

void
CompareStopping(const Fixture& fixture, knowhere::siftmax::PairRefinement pairs, const char* experiment,
                std::span<const StoppingMode> modes = kWithinModes, size_t candidate_count = Fixture::kCandidates) {
    using namespace knowhere::siftmax;
    constexpr size_t k = 10;
    const auto store = BuildFixtureStore(fixture);
    std::vector<StoppingMeasurements> measurements(modes.size());
    size_t survivor_visits = 0;
    size_t min_survivors = candidate_count;
    for (size_t id = 0; id < Fixture::kQueries; ++id) {
        const auto rows =
            std::span(fixture.queries)
                .subspan(id * Fixture::kQueryTokens * Fixture::kDim, Fixture::kQueryTokens * Fixture::kDim);
        std::vector<size_t> candidates(candidate_count);
        fixture.Candidates(id, candidates);
        std::vector<std::vector<RankedDocument>> ranked(modes.size());
        std::vector<RerankStats> work(modes.size());
        for (size_t pass = 0; pass < modes.size(); ++pass) {
            const size_t m = (id + pass) % modes.size();
            PreparedQuery query;
            const auto start = std::chrono::steady_clock::now();
            PrepareProgressiveQuery(rows, store, query);
            work[m] = RerankProgressive(store, query, candidates, k, ranked[m], true, pairs, modes[m].traversal,
                                        modes[m].cross);
            measurements[m].seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }

        // Independently finish every survivor, including stopped documents, outside the timer.
        PreparedQuery query;
        PrepareProgressiveQuery(rows, store, query);
        QueryCentroidTable centroids;
        centroids.Prepare(store, query, candidates);

        RerankStats filter;
        const auto survivors = FilterDocuments(store, query, candidates, k, true, filter, centroids);
        survivor_visits += survivors.size();
        min_survivors = std::min(min_survivors, survivors.size());

        std::vector<RankedDocument> full;
        RerankExhaustive(store, query, survivors, k, full);
        const auto raw = RawCandidateRanking(fixture, rows, candidates);
        ASSERT_EQ(full.size(), k);
        for (const auto& result : ranked) {
            ASSERT_EQ(result.size(), k);
        }
        for (size_t i = 0; i < k; ++i) {
            ASSERT_EQ(ranked[0][i].doc_id, ranked[1][i].doc_id);
            ASSERT_EQ(ranked[0][i].maxsim, ranked[1][i].maxsim);
            if (pairs == PairRefinement::Full) {
                ASSERT_EQ(ranked[1][i].doc_id, full[i].doc_id);
                // The exhaustive control recomputes the centroid dot products.
                ASSERT_FLOAT_EQ(ranked[1][i].maxsim, full[i].maxsim);
            }
        }
        ASSERT_EQ(work[0].refined_pairs, work[1].refined_pairs);

        for (size_t m = 0; m < modes.size(); ++m) {
            const auto& w = work[m];
            auto& totals = measurements[m];
            EXPECT_LE(w.refined_pairs, work[1].refined_pairs);
            EXPECT_LE(w.skipped_survivors, survivors.size());
            if (modes[m].cross == CrossDocumentStop::Batch64 && w.skipped_survivors != 0) {
                EXPECT_EQ((survivors.size() - w.skipped_survivors) % 64, 0);
            }
            totals.skipped_survivors += w.skipped_survivors;
            EXPECT_EQ(w.scanned_sign_blocks, filter.scanned_sign_blocks);
            EXPECT_EQ(w.filtered_documents, filter.filtered_documents);
            totals.stops += w.refinement_stops;
            totals.last_row_rejections += w.last_row_rejections;
            totals.skipped_rows += w.skipped_refinement_rows;
            totals.pairs += w.refined_pairs;
            totals.peak_scratch = std::max(totals.peak_scratch, w.peak_ordered_scratch_bytes);
            size_t matched = 0;
            for (const auto& item : ranked[m]) {
                const auto same_id = [&](const auto& ref) { return ref.doc_id == item.doc_id; };
                totals.full_hits += std::count_if(full.begin(), full.end(), same_id);
                totals.raw_hits +=
                    static_cast<size_t>(std::find(raw.begin(), raw.begin() + k, item.doc_id) != raw.begin() + k);
                const auto match = std::find_if(ranked[1].begin(), ranked[1].end(), same_id);
                if (match != ranked[1].end()) {
                    EXPECT_EQ(item.maxsim, match->maxsim);
                    ++matched;
                }
            }
            // Completed scores and tie order are identical. Every missing same-mode control winner was stopped.
            EXPECT_LE(k - matched, w.refinement_stops + w.last_row_rejections + w.skipped_survivors);
            totals.displaced += k - matched;
        }
    }
    for (size_t m = 0; m < modes.size(); ++m) {
        const auto& r = measurements[m];
        if (candidate_count > 64) {
            EXPECT_GT(min_survivors, 64);
            if (modes[m].cross != CrossDocumentStop::Disabled) {
                EXPECT_GT(r.skipped_survivors, 0);
            }
        }
        std::cout << experiment << " " << modes[m].name << ", survivors " << survivor_visits << ", skipped survivors "
                  << r.skipped_survivors << ", stops " << r.stops << ", last-row rejects " << r.last_row_rejections
                  << ", skipped rows " << r.skipped_rows << ", four-bit calls " << r.pairs
                  << ", peak ordered scratch bytes " << r.peak_scratch << ", full/raw top-10 hits " << r.full_hits
                  << "/" << r.raw_hits << ", displaced same-mode winners " << r.displaced << ", QPS "
                  << Fixture::kQueries / r.seconds << '\n';
    }
}

TEST(SiftMax, WithinDocumentFixedCandidates) {
    CompareStopping(Fixture{}, knowhere::siftmax::PairRefinement::Full, "Within-document full");
}

TEST(SiftMax, WithinDocumentSeparatedCandidates) {
    CompareStopping(SeparatedFixture(), knowhere::siftmax::PairRefinement::Full, "Within-document full");
}

TEST(SiftMax, WithinDocumentPairGatesFixedCandidates) {
    const Fixture fixture;
    CompareStopping(fixture, knowhere::siftmax::PairRefinement::ReferenceGate, "Within-document reference");
    CompareStopping(fixture, knowhere::siftmax::PairRefinement::RoundingAwareGate, "Within-document rounding-aware");
}

TEST(SiftMax, WithinDocumentPairGatesSeparatedCandidates) {
    const auto fixture = SeparatedFixture();
    CompareStopping(fixture, knowhere::siftmax::PairRefinement::ReferenceGate, "Within-document reference");
    CompareStopping(fixture, knowhere::siftmax::PairRefinement::RoundingAwareGate, "Within-document rounding-aware");
}

TEST(SiftMax, CrossDocumentFixedCandidates) {
    CompareStopping(Fixture{}, knowhere::siftmax::PairRefinement::Full, "Cross-document full", kCrossModes);
}

TEST(SiftMax, CrossDocumentSeparatedCandidates) {
    CompareStopping(SeparatedFixture(), knowhere::siftmax::PairRefinement::Full, "Cross-document full", kCrossModes);
}

TEST(SiftMax, CrossDocumentTwoBatches) {
    // Give 12 documents a high four-bit score with a loose one-bit lower. The remaining documents can
    // survive filtering yet fall below the refined cutoff. Use the ordinary encoder for every token.
    constexpr size_t docs = 96;
    Fixture fixture(docs);
    std::fill(fixture.centers.begin(), fixture.centers.end(), 0.f);
    for (size_t doc = 0; doc < docs; doc += 8) {
        for (size_t t = fixture.offsets[doc]; t < fixture.offsets[doc + 1]; ++t) {
            auto row = std::span(fixture.tokens).subspan(t * Fixture::kDim, Fixture::kDim);
            std::fill(row.begin(), row.end(), 0.f);
            row[0] = 1.f;
        }
    }
    for (size_t i = 0; i < fixture.queries.size(); i += Fixture::kDim) {
        auto row = std::span(fixture.queries).subspan(i, Fixture::kDim);
        row[0] += 30.f;
        const double norm = std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.0));
        for (auto& value : row) {
            value = static_cast<float>(value / norm);
        }
    }
    CompareStopping(fixture, knowhere::siftmax::PairRefinement::Full, "Cross-document full", kCrossModes, docs);
}

TEST(SiftMax, FastScanSignBlocks) {
    const Fixture fixture;
    const auto store = BuildFixtureStore(fixture);
    knowhere::siftmax::PreparedQuery query;
    knowhere::siftmax::PrepareSignQuery(fixture.queries, store, query);

    std::ifstream reference;
    const char* path = std::getenv("SIFTMAX_REFERENCE_SIGN_DOTS");
    if (path != nullptr) {
        reference.open(path, std::ios::binary);
        uint64_t fingerprint = 0;
        ASSERT_TRUE(reference.read(reinterpret_cast<char*>(&fingerprint), sizeof(fingerprint)).good());
        ASSERT_EQ(fingerprint, fixture.Fingerprint());
    }

    constexpr size_t lanes = knowhere::siftmax::TokenStore::kBlockSize;
    std::array<knowhere::siftmax::SignScore, lanes> scores;
    double max_byte_error = 0;
    double max_split_error = 0;
    size_t pairs = 0;
    for (const auto& q : query.tokens) {
        ASSERT_NE(q.packed_lut.size(), 0u);
        float split_slack = 0;
        if (path != nullptr) {
            ASSERT_TRUE(reference.read(reinterpret_cast<char*>(&split_slack), sizeof(float)).good());
        }
        for (size_t doc = 0; doc < Fixture::kDocs; ++doc) {
            for (size_t b = store.doc_block_offsets[doc]; b < store.doc_block_offsets[doc + 1]; ++b) {
                const size_t local_block = b - store.doc_block_offsets[doc];
                const size_t count = knowhere::siftmax::ScoreSignBlock(store, doc, local_block, q, scores);
                for (size_t lane = 0; lane < count; ++lane) {
                    const size_t token = fixture.offsets[doc] + local_block * lanes + lane;
                    const float* row = fixture.tokens.data() + token * Fixture::kDim;
                    const float* center = fixture.centers.data() + fixture.assignments[token] * Fixture::kDim;
                    double dot = 0;
                    double qc = 0;
                    for (size_t j = 0; j < Fixture::kDim; ++j) {
                        const double coordinate = q.rotated_vector[j];
                        dot += row[j] > center[j] ? coordinate : -coordinate;
                        qc += coordinate * center[j];
                    }
                    knowhere::siftmax::SignFactors factors;
                    const uint8_t* block = store.sign_blocks.data() + b * store.BlockBytes();
                    std::memcpy(&factors, block + lanes * store.SignBytes() + lane * sizeof(factors), sizeof(factors));
                    const double ip = qc + factors.centroid_offset + factors.multiplier * dot;
                    const double error = std::abs(scores[lane].estimate - ip);
                    max_byte_error = std::max(max_byte_error, error);
                    ASSERT_LE(error, std::abs(factors.multiplier) * q.lut_rounding_slack + 2e-7);
                    ASSERT_LE(scores[lane].bounds.lower, ip);
                    ASSERT_GE(scores[lane].bounds.upper, ip);
                    ++pairs;
                    if (path != nullptr) {
                        float split_dot = 0;
                        ASSERT_TRUE(reference.read(reinterpret_cast<char*>(&split_dot), sizeof(float)).good());
                        const double split_error = std::abs(factors.multiplier * (split_dot - dot));
                        ASSERT_LE(split_error, std::abs(factors.multiplier) * split_slack + 2e-6);
                        max_split_error = std::max(max_split_error, split_error);
                    }
                }
            }
        }
    }
    if (path != nullptr) {
        ASSERT_EQ(reference.peek(), std::ifstream::traits_type::eof());
        std::cout << "Max split-16 LUT absolute IP error: " << max_split_error << '\n';
    }
    std::cout << "Max Faiss byte LUT absolute IP error: " << max_byte_error << ", valid pairs: " << pairs << '\n';

    // Time the same fixed candidate blocks in both passes. Exclude query preparation, the scalar oracle and file I/O.
    auto visit = [&](auto&& scan) {
        for (size_t id = 0; id < Fixture::kQueries; ++id) {
            for (const size_t doc : fixture.Candidates(id)) {
                for (size_t t = 0; t < Fixture::kQueryTokens; ++t) {
                    const auto& q = query.tokens[id * Fixture::kQueryTokens + t];
                    for (size_t b = store.doc_block_offsets[doc]; b < store.doc_block_offsets[doc + 1]; ++b) {
                        scan(q, doc, b);
                    }
                }
            }
        }
    };
    alignas(64) std::array<uint16_t, lanes> sums;
    uint64_t checksum = 0;
    const auto start = std::chrono::steady_clock::now();
    visit([&](const auto& q, size_t, size_t b) {
        faiss::accumulate_to_mem(1, lanes, 2 * store.SignBytes(), store.sign_blocks.data() + b * store.BlockBytes(),
                                 q.packed_lut.data(), sums.data());
        checksum += sums[0];
    });
    const auto kernel_end = std::chrono::steady_clock::now();
    size_t blocks = 0;
    size_t valid = 0;
    double bound_sum = 0;
    visit([&](const auto& q, size_t doc, size_t b) {
        valid += knowhere::siftmax::ScoreSignBlock(store, doc, b - store.doc_block_offsets[doc], q, scores);
        bound_sum += scores[0].bounds.upper;
        ++blocks;
    });
    const auto end = std::chrono::steady_clock::now();
    ASSERT_GT(checksum, 0u);
    ASSERT_TRUE(std::isfinite(bound_sum));
    const double kernel_ns = std::chrono::duration<double, std::nano>(kernel_end - start).count() / blocks;
    const double full_ns = std::chrono::duration<double, std::nano>(end - kernel_end).count() / blocks;
    const double store_bytes = lanes * store.SignBytes() +
                               double(valid) / blocks * (sizeof(knowhere::siftmax::SignFactors) + sizeof(uint32_t));
    // The six fixture centroids occupy distinct cache slots within a block.
    size_t center_bytes = 0;
    visit([&](const auto&, size_t doc, size_t b) {
        const size_t first = fixture.offsets[doc] + (b - store.doc_block_offsets[doc]) * lanes;
        const size_t end_token = std::min(first + lanes, fixture.offsets[doc + 1]);
        uint32_t mask = 0;
        for (size_t i = first; i < end_token; ++i) {
            mask |= 1u << store.centroid_ids[i];
        }
        center_bytes += std::popcount(mask) * Fixture::kDim * sizeof(float);
    });
    std::cout << "Faiss SIMD dispatch: " << faiss::to_string(faiss::SIMDConfig::get_dispatched_level()) << '\n';
    std::cout << "Timed blocks: " << blocks << ", valid lanes: " << valid << ", kernel ns/block: " << kernel_ns
              << ", corrected ns/block: " << full_ns << ", logical sign/factor/ID bytes/block: " << store_bytes
              << ", logical centroid bytes/block: " << double(center_bytes) / blocks
              << ", query LUT bytes/block: " << query.tokens.front().packed_lut.size() << '\n';
}

}  // namespace
