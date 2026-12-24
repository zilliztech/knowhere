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

#include "emb_list_strategy_siftmax.h"

#include <faiss/IndexFlat.h>
#include <faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/mapped_io.h>
#include <faiss/index_io.h>
#include <folly/ScopeGuard.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include "io/memory_io.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/context.h"
#include "knowhere/feature.h"
#include "knowhere/index/emb_list_strategy.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/thread_pool.h"
#include "siftmax/builder.h"
#include "siftmax/reranker.h"
#include "siftmax/store_header.h"

namespace knowhere {
namespace {

// TODO: To remove SiftMaxConfig, move its parameters to BaseConfig and have callers supply
// MAX_SIM_IP and the siftmax build strategy explicitly.
// Validate the index and strategy together so CreateSiftMaxEmbListStrategy() no longer needs this config type.
class SiftMaxConfig final : public BaseConfig {
 public:
    // Number of centroids used to encode document tokens.
    CFG_INT siftmax_centroid_count;

    // Total document-code bits per coordinate, including the coarse sign. Search uses the stored width.
    CFG_INT siftmax_rabitq_bits;

    // Maximum number of MiniLM candidates to rerank per query.
    CFG_INT siftmax_candidate_count;

    // Fraction of the geometric correction retained during one-bit filtering (SiftMax, relaxed MIP propagation).
    // At 1 the geometric bound is conservative. Smaller values can prune a true top-k document.
    CFG_FLOAT siftmax_geometry_alpha;

    // "candidate_order" refines surviving documents in first-stage order. "batch64" follows the authors'
    // released scorer: sort by descending one-bit upper bound and refine groups of 64 documents. Each group
    // shares a within-document cutoff. Between groups, the best remaining bound can stop the search.
    CFG_STRING siftmax_document_refinement;

    // For each query token and surviving document, select which document tokens to score at the stored width
    // when computing the MaxSim maximum for that query token. Skipping pairs can change the final ranking.
    // - "full" (default) scores every document token and takes the largest refined score.
    // - "article" follows Section 5.4 of the SiftMax paper. Compute a one-bit score interval for every
    //   document token, then refine each token whose upper endpoint is at least the largest lower endpoint.
    // - "reference" follows the authors' code. Score the first document token at the stored width. Refine a later token
    //   only if its one-bit inner product estimate plus its RaBitQ radius divided by 2^(bits - 1) exceeds the best
    //   refined score seen so far.
    // - "rounding_aware" uses the same running best as "reference". Before the strict comparison, add the
    //   FastScan byte lookup table's rounding allowance to the estimate plus the scaled radius and round the result
    //   upward.
    CFG_STRING siftmax_pair_refinement;

    SiftMaxConfig() {
        KNOWHERE_CONFIG_DECLARE_FIELD(metric_type)
            .set_default(metric::MAX_SIM_IP)
            .for_train_and_search()
            .for_static()
            .for_iterator()
            .for_deserialize()
            .for_deserialize_from_file();
        KNOWHERE_CONFIG_DECLARE_FIELD(emb_list_strategy)
            .set_default(meta::EMB_LIST_STRATEGY_SIFTMAX)
            .for_train()
            .for_deserialize()
            .for_deserialize_from_file();
        KNOWHERE_CONFIG_DECLARE_FIELD(siftmax_centroid_count)
            .description("Number of SiftMax centroids")
            .allow_empty_without_default()
            .set_range(1, INT32_MAX)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(siftmax_rabitq_bits)
            .description("Total RaBitQ bits per SiftMax document coordinate, including the sign bit")
            .set_default(siftmax::kDefaultRaBitQBits)
            .set_range(siftmax::kMinRaBitQBits, siftmax::kMaxRaBitQBits)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(siftmax_candidate_count)
            .description("Maximum MiniLM documents per query before SiftMax reranking")
            .set_default(200)
            .set_range(1, INT32_MAX)
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(siftmax_geometry_alpha)
            .description("Fraction of the propagated MIP bound correction retained during SiftMax filtering")
            .set_default(1.f)
            .set_range(0.f, 1.f)
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(siftmax_document_refinement)
            .description("SiftMax document refinement: candidate_order or batch64")
            .set_default("candidate_order")
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(siftmax_pair_refinement)
            .description("SiftMax pair refinement: full, reference, rounding_aware or article")
            .set_default("full")
            .for_search();
    }

    std::optional<siftmax::DocumentRefinement>
    DocumentMode() const {
        if (siftmax_document_refinement == "candidate_order") {
            return siftmax::DocumentRefinement::CandidateOrder;
        }
        if (siftmax_document_refinement == "batch64") {
            return siftmax::DocumentRefinement::WithinDocumentStopBatch64;
        }
        return std::nullopt;
    }

    std::optional<siftmax::PairRefinement>
    PairMode() const {
        if (!siftmax_pair_refinement.has_value() || siftmax_pair_refinement == "full") {
            return siftmax::PairRefinement::Full;
        }
        if (siftmax_pair_refinement == "reference") {
            return siftmax::PairRefinement::ReferenceGate;
        }
        if (siftmax_pair_refinement == "rounding_aware") {
            return siftmax::PairRefinement::RoundingAwareGate;
        }
        if (siftmax_pair_refinement == "article") {
            return siftmax::PairRefinement::ArticleGate;
        }
        return std::nullopt;
    }

 protected:
    Status
    CheckAndAdjust(PARAM_TYPE type, std::string* error) override {
        if (type == PARAM_TYPE::TRAIN && emb_list_strategy != meta::EMB_LIST_STRATEGY_SIFTMAX) {
            return HandleError(error, "SIFTMAX requires the siftmax strategy", Status::invalid_args);
        }
        if (metric_type.has_value() && metric_type != metric::MAX_SIM_IP) {
            return HandleError(error, "SiftMax requires MAX_SIM_IP", Status::invalid_args);
        }
        if (type == PARAM_TYPE::SEARCH && !PairMode().has_value()) {
            return HandleError(error, "unknown SiftMax pair refinement", Status::invalid_args);
        }
        if (type == PARAM_TYPE::SEARCH && !DocumentMode().has_value()) {
            return HandleError(error, "unknown SiftMax document refinement", Status::invalid_args);
        }
        if (enable_mmap.value_or(false)) {
            return HandleError(error, "SiftMax loads index data into RAM and does not support enable_mmap",
                               Status::invalid_args);
        }
        return BaseConfig::CheckAndAdjust(type, error);
    }
};

constexpr size_t kMaxDimension = 46340;  // Faiss RandomRotationMatrix uses int for the matrix element count.
static_assert(sizeof(size_t) == sizeof(uint64_t));

std::unique_ptr<faiss::VectorTransform>
ReadRotation(std::span<const uint8_t>& input, size_t dim) {
    MemoryIOReader reader(const_cast<uint8_t*>(input.data()), input.size());
    uint32_t version = 0;
    if (reader(&version, sizeof(version), 1) != 1 || version != siftmax::kRotationVersion) {
        throw std::invalid_argument("missing or unsupported SiftMax rotation version");
    }

    auto rotation = faiss::read_VectorTransform_up(&reader);
    if (!rotation->is_trained || std::cmp_not_equal(rotation->d_in, dim) || std::cmp_not_equal(rotation->d_out, dim)) {
        throw std::invalid_argument("invalid SiftMax rotation");
    }

    input = input.subspan(reader.tellg());
    return rotation;
}

template <typename T>
void
ReadArray(std::span<const uint8_t>& input, std::vector<T>& out, size_t rows, size_t width = 1) {
    if (width == 0 || rows > input.size() / sizeof(T) / width) {
        throw std::invalid_argument("truncated SiftMax array");
    }

    out.resize(rows * width);
    const size_t bytes = out.size() * sizeof(T);
    if (bytes != 0) {
        std::memcpy(out.data(), input.data(), bytes);
    }

    input = input.subspan(bytes);
}

siftmax::StoreHeader
ReadHeader(std::span<const uint8_t>& input) {
    siftmax::StoreHeader header;
    if (input.size() < sizeof(header)) {
        throw std::invalid_argument("truncated SiftMax header");
    }

    std::memcpy(&header, input.data(), sizeof(header));
    input = input.subspan(sizeof(header));

    const auto [version, bits, dim, centers, docs, tokens, has_dense_index] = header;
    if (version != 1 || bits < siftmax::kMinRaBitQBits || bits > siftmax::kMaxRaBitQBits || dim == 0 ||
        dim > kMaxDimension || centers == 0 || centers > UINT32_MAX || centers > tokens || docs == 0 ||
        docs >= INT64_MAX || tokens > INT64_MAX || has_dense_index > 1) {
        throw std::invalid_argument("invalid SiftMax header");
    }
    return header;
}

siftmax::TokenStore
ReadStore(std::span<const uint8_t> input, const siftmax::StoreHeader& header) {
    const size_t docs = header.docs;
    const size_t tokens = header.tokens;
    const size_t centers = header.centers;
    const size_t dim = header.dim;

    siftmax::TokenStore store;
    store.bits = header.bits;
    store.rotation = ReadRotation(input, dim);
    auto finite = [](float value) { return std::isfinite(value); };
    ReadArray(input, store.rotated_centroids, centers, dim);
    if (!std::all_of(store.rotated_centroids.begin(), store.rotated_centroids.end(), finite)) {
        throw std::invalid_argument("invalid SiftMax centroids");
    }

    ReadArray(input, store.doc_token_offsets, docs + 1);
    const auto& offsets = store.doc_token_offsets;
    if (offsets.front() != 0 || offsets.back() != tokens || !std::is_sorted(offsets.begin(), offsets.end())) {
        throw std::invalid_argument("invalid SiftMax document offsets");
    }

    store.doc_block_offsets.reserve(docs + 1);
    for (size_t i = 1; i <= docs; ++i) {
        size_t n = offsets[i] - offsets[i - 1];
        store.doc_block_offsets.push_back(store.doc_block_offsets.back() +
                                          (n + siftmax::TokenStore::kBlockSize - 1) / siftmax::TokenStore::kBlockSize);
    }

    ReadArray(input, store.centroid_ids, tokens);
    for (auto id : store.centroid_ids) {
        if (id >= centers) {
            throw std::invalid_argument("invalid SiftMax centroid ID");
        }
    }

    ReadArray(input, store.sign_blocks, store.doc_block_offsets.back(), store.BlockBytes());
    ReadArray(input, store.refinement_records, tokens, store.RefinementBytes());
    if (!input.empty()) {
        throw std::invalid_argument("trailing SiftMax bytes");
    }

    store.PrepareCentroidNorms();
    return store;
}

size_t
PayloadBytes(const siftmax::TokenStore& store, size_t rotation_bytes) {
    return sizeof(siftmax::StoreHeader) + rotation_bytes + sizeof(float) * store.rotated_centroids.size() +
           sizeof(size_t) * store.doc_token_offsets.size() + sizeof(uint32_t) * store.centroid_ids.size() +
           store.sign_blocks.size() + store.refinement_records.size();
}

// Apply token eligibility before the dense index fills its shortlist.
class NonEmptyDocumentSelector final : public faiss::IDSelector {
 public:
    NonEmptyDocumentSelector(std::span<const size_t> offsets, const BitsetViewIDSelector* filter)
        : offsets_(offsets), filter_(filter) {
    }

    [[nodiscard]] bool
    is_member(faiss::idx_t id) const override {
        return offsets_[id] != offsets_[id + 1] && (filter_ == nullptr || filter_->is_member(id));
    }

 private:
    // Dense row IDs are compact document IDs in the token store.
    std::span<const size_t> offsets_;

    // Optional caller filter in the same ID space.
    const BitsetViewIDSelector* filter_;
};

template <typename Worker>
void
RunSearchWorkers(size_t nq, Worker worker) {
    const auto pool = ThreadPool::GetGlobalSearchThreadPool();
    const size_t count = std::min(nq, pool->size());
    std::vector<folly::Future<folly::Unit>> tasks;
    tasks.reserve(count);
    // Finish every submitted task before unwinding the batch's input, scratch and output buffers.
    SCOPE_FAIL {
        for (auto& task : tasks) {
            task.wait();
        }
    };
    for (size_t i = 0; i < count; ++i) {
        tasks.push_back(pool->push(worker));
    }
    for (auto& task : tasks) {
        task.wait().value();
    }
}

class SiftMaxEmbListStrategy final : public EmbListStrategy {
 public:
    [[nodiscard]] std::string
    Type() const override {
        return meta::EMB_LIST_STRATEGY_SIFTMAX;
    }

    bool
    AssignDenseIndex(const std::shared_ptr<faiss::Index>& index) {
        if (store_.rotation == nullptr || !CompatibleDense(index.get(), GetDocCount())) {
            return false;
        }
        dense_ = index;
        return true;
    }

    [[nodiscard]] const faiss::Index*
    DenseIndex() const {
        return dense_.get();
    }

    [[nodiscard]] int64_t
    Dim() const {
        return store_.rotation != nullptr ? store_.rotation->d_in : 0;
    }

    [[nodiscard]] int64_t
    Size() const {
        if (store_.rotation == nullptr) {
            return 0;
        }

        faiss::cppcontrib::knowhere::CountSizeIOWriter rotation_writer;
        siftmax::WriteRotation(*store_.rotation, rotation_writer);

        faiss::cppcontrib::knowhere::CountSizeIOWriter dense_writer;
        if (dense_ != nullptr) {
            faiss::write_index(dense_.get(), &dense_writer);
        }

        return PayloadBytes(store_, rotation_writer.total_size) + dense_writer.total_size +
               store_.centroid_norms.size() * sizeof(siftmax::VectorNorm);
    }

    expected<EmbListBuildShape>
    GetBuildShape(DataSetPtr data, size_t docs, const BaseConfig& config) const override {
        if (config.metric_type != metric::MAX_SIM_IP || data == nullptr || docs == 0 || data->GetRows() <= 0 ||
            data->GetDim() <= 0 || data->GetDim() > static_cast<int64_t>(kMaxDimension)) {
            return expected<EmbListBuildShape>::Err(Status::invalid_args,
                                                    "SiftMax requires nonempty FP32 MAX_SIM_IP data");
        }

        const auto dense = data->GetEmbListDenseVectors();
        if (!dense.has_value()) {
            // No document vectors will be passed to a first-stage index.
            return EmbListBuildShape{.rows = 0, .dim = 0};
        }
        if (dense->data == nullptr || std::cmp_not_equal(dense->rows, docs) || dense->dim <= 0 ||
            dense->dim > INT32_MAX) {
            return expected<EmbListBuildShape>::Err(Status::invalid_args, "expected one FP32 MiniLM row per document");
        }

        return EmbListBuildShape{.rows = dense->rows, .dim = dense->dim};
    }

    expected<std::optional<DataSetPtr>>
    PrepareDataForBuild(DataSetPtr data, const EmbListOffset& offsets, const BaseConfig& config) override {
        const auto* siftmax_config = dynamic_cast<const SiftMaxConfig*>(&config);
        if (siftmax_config == nullptr) {
            return expected<std::optional<DataSetPtr>>::Err(Status::invalid_args, "expected SiftMax config");
        }

        auto shape = GetBuildShape(data, offsets.num_el(), config);
        if (!shape.has_value()) {
            return expected<std::optional<DataSetPtr>>::Err(shape.error(), shape.what());
        }

        size_t dim = data->GetDim(), rows = data->GetRows();
        size_t centers = siftmax_config->siftmax_centroid_count.value_or(
            std::min(rows, std::bit_floor(static_cast<size_t>(4 * std::sqrt(rows)))));

        try {
            const siftmax::CorpusView corpus{
                .tokens = Rows(data), .doc_token_offsets = offsets.offset, .dimension = dim};
            auto rotation = std::make_unique<faiss::RandomRotationMatrix>(dim, dim);
            rotation->init(42);

            std::shared_ptr<faiss::Index> dense;
            const auto embeddings = data->GetEmbListDenseVectors();
            if (embeddings.has_value()) {
                ValidateDenseValues({embeddings->data, offsets.num_el() * embeddings->dim});
                dense = std::make_shared<faiss::IndexFlatIP>(embeddings->dim);
                dense->add(embeddings->rows, embeddings->data);
            }

            Install(siftmax::BuildTokenStore(corpus, centers, std::move(rotation),
                                             siftmax_config->siftmax_rabitq_bits.value()));
            dense_ = std::move(dense);
            return std::optional<DataSetPtr>{};
        } catch (const std::invalid_argument& e) {
            return expected<std::optional<DataSetPtr>>::Err(Status::invalid_args, e.what());
        }
    }

    [[nodiscard]] bool
    NeedsBaseIndexIDMap() const override {
        return false;
    }

    expected<DataSetPtr>
    Search(DataSetPtr data, const EmbListOffset& offsets, const IndexNode*, std::unique_ptr<Config> cfg,
           const BitsetView& bitset, milvus::OpContext* context) const override {
        const auto* config = dynamic_cast<const SiftMaxConfig*>(cfg.get());
        if (config == nullptr || data == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "expected SiftMax query and config");
        }

        if (store_.rotation == nullptr || config->metric_type != metric::MAX_SIM_IP ||
            data->GetDim() != store_.rotation->d_in || config->k.value_or(0) <= 0) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "invalid SiftMax query");
        }

        const auto mode = config->PairMode();
        if (!mode.has_value()) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "unknown SiftMax pair refinement");
        }

        const auto document_mode = config->DocumentMode();
        if (!document_mode.has_value()) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "unknown SiftMax document refinement");
        }

        auto candidates = data->GetEmbListCandidates();
        const size_t nq = offsets.num_el(), k = config->k.value(), dim = data->GetDim(), docs = GetDocCount();
        if ((candidates != nullptr && candidates->rows.size() != nq) || nq > SIZE_MAX / sizeof(int64_t) / k) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "invalid SiftMax query batch");
        }

        std::vector<size_t> all_visible;
        auto eligible = [&](size_t doc) { return bitset.empty() || !bitset.test(doc); };

        const size_t limit = std::min<size_t>(docs, config->siftmax_candidate_count.value_or(200));

        auto ids = std::make_unique<int64_t[]>(nq * k);
        auto scores = std::make_unique<float[]>(nq * k);
        std::fill_n(ids.get(), nq * k, -1);
        std::fill_n(scores.get(), nq * k, std::numeric_limits<float>::lowest());

        try {
            auto rows = Rows(data);
            const bool scan_all = candidates == nullptr && dense_ == nullptr;
            const bool search_dense = candidates == nullptr && dense_ != nullptr && dense_->ntotal > 0;
            std::span<const float> dense_rows;
            if (search_dense) {
                const auto dense_queries = data->GetEmbListDenseVectors();
                if (!dense_queries.has_value() || dense_queries->data == nullptr || nq == 0 ||
                    std::cmp_not_equal(dense_queries->rows, nq) || dense_queries->dim != dense_->d) {
                    return expected<DataSetPtr>::Err(Status::invalid_args,
                                                     "expected one matching FP32 MiniLM row per query");
                }
                dense_rows = {dense_queries->data, nq * dense_queries->dim};
            }

            std::once_flag scan_once;
            std::atomic<size_t> next{0};
            RunSearchWorkers(nq, [&] {
                // A multithreaded dense search over the whole batch can substantially improve QPS.
                // We intentionally run dense search per query so the same worker handles retrieval and
                // reranking on one thread, keeping CPU parallelism under the search pool's control.
                ThreadPool::ScopedSearchOmpSetter setter(1);
                SCOPE_FAIL {
                    next.store(nq, std::memory_order_relaxed);
                };

                if (scan_all) {
                    std::call_once(scan_once, [&] {
                        checkCancellation(context);
                        for (size_t doc = 0; doc < docs; ++doc) {
                            if (eligible(doc)) {
                                all_visible.push_back(doc);
                            }
                        }
                    });
                }

                BitsetViewIDSelector selector(bitset);
                auto* filter = bitset.empty() ? nullptr : &selector;
                NonEmptyDocumentSelector nonempty(store_.doc_token_offsets, filter);
                faiss::SearchParameters params;
                params.sel = filter;
                if (has_empty_documents_) {
                    params.sel = &nonempty;
                }
                std::vector<faiss::idx_t> labels(search_dense ? limit : 0);
                std::vector<float> dense_scores(labels.size());

                std::vector<size_t> visible;
                siftmax::PreparedQuery query;
                std::vector<siftmax::RankedDocument> ranked;
                while (true) {
                    const size_t q = next.fetch_add(1, std::memory_order_relaxed);
                    if (q >= nq) {
                        return;
                    }
                    checkCancellation(context);
                    if (candidates != nullptr) {
                        visible.clear();
                        for (auto doc : candidates->rows[q]) {
                            if (doc >= docs) {
                                throw std::invalid_argument("invalid SiftMax candidate document ID");
                            }
                            if (eligible(doc)) {
                                visible.push_back(doc);
                            }
                        }
                    } else if (search_dense) {
                        const auto row = dense_rows.subspan(q * dense_->d, dense_->d);
                        ValidateDenseValues(row);
                        dense_->search(1, row.data(), limit, dense_scores.data(), labels.data(), &params);

                        visible.clear();
                        for (auto label : labels) {
                            if (label >= 0) {
                                visible.push_back(static_cast<size_t>(label));
                            }
                        }
                    }

                    const size_t len = offsets.get_el_len(q);
                    if (len == 0) {
                        continue;
                    }

                    const auto& documents = scan_all ? all_visible : visible;
                    siftmax::PrepareAndRerank(store_, rows.subspan(offsets.offset[q] * dim, len * dim), documents, k,
                                              *mode, query, ranked, config->siftmax_geometry_alpha.value(),
                                              *document_mode);

                    for (size_t i = 0; i < ranked.size(); ++i) {
                        ids[q * k + i] = ranked[i].doc_id;
                        scores[q * k + i] = ranked[i].maxsim;
                    }
                }
            });
        } catch (const std::invalid_argument& e) {
            return expected<DataSetPtr>::Err(Status::invalid_args, e.what());
        }

        return GenResultDataSet(nq, k, std::move(ids), std::move(scores));
    }

    Status
    Serialize(std::shared_ptr<uint8_t[]>& data, int64_t& size) const override {
        if (store_.rotation == nullptr) {
            return Status::empty_index;
        }

        faiss::VectorIOWriter transform;
        siftmax::WriteRotation(*store_.rotation, transform);

        size = PayloadBytes(store_, transform.data.size());
        data.reset(new uint8_t[size]);
        uint8_t* dst = data.get();
        auto append = [&dst](const auto& array) {
            size_t bytes = sizeof(array[0]) * array.size();
            if (bytes != 0) {
                std::memcpy(dst, array.data(), bytes);
            }
            dst += bytes;
        };

        const auto header = siftmax::MakeStoreHeader(store_, dense_ != nullptr);
        std::memcpy(dst, &header, sizeof(header));
        dst += sizeof(header);

        append(transform.data);
        append(store_.rotated_centroids);
        append(store_.doc_token_offsets);
        append(store_.centroid_ids);
        append(store_.sign_blocks);
        append(store_.refinement_records);
        return Status::success;
    }

    Status
    Deserialize(const uint8_t* data, int64_t size, const BaseConfig& config) override {
        if (config.metric_type != metric::IP || data == nullptr || size < 0) {
            return Status::invalid_args;
        }

        try {
            std::span<const uint8_t> payload(data, static_cast<size_t>(size));
            const auto header = ReadHeader(payload);
            return Restore(payload, header, dense_);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << e.what();
            return Status::invalid_binary_set;
        }
    }

    Status
    Restore(std::span<const uint8_t> payload, const siftmax::StoreHeader& header, std::shared_ptr<faiss::Index> dense) {
        if ((header.has_dense_index == 1) != (dense != nullptr) || !CompatibleDense(dense.get(), header.docs)) {
            return Status::invalid_binary_set;
        }

        if (dense != nullptr) {
            const auto& flat = static_cast<const faiss::IndexFlat&>(*dense);
            ValidateDenseValues({flat.get_xb(), flat.codes.size() / sizeof(float)});
        }

        Install(ReadStore(payload, header));
        dense_ = std::move(dense);
        return Status::success;
    }

    [[nodiscard]] int64_t
    GetDocCount() const override {
        return store_.doc_token_offsets.size() - 1;
    }

    [[nodiscard]] std::shared_ptr<EmbListOffset>
    GetEmbListOffset() const override {
        return offsets_;
    }

 private:
    static bool
    CompatibleDense(const faiss::Index* index, int64_t docs) {
        if (index == nullptr) {
            return true;
        }
        // TODO: Add other Faiss backends once their filtered search and serialization are supported.
        // Accept the plain Flat implementation, including its inner-product specialization.
        const bool supported =
            typeid(*index) == typeid(faiss::IndexFlat) || typeid(*index) == typeid(faiss::IndexFlatIP);
        return supported && index->metric_type == faiss::METRIC_INNER_PRODUCT && index->d > 0 &&
               (index->ntotal == 0 || index->ntotal == docs);
    }

    static std::span<const float>
    Rows(const DataSetPtr& data) {
        const size_t dim = data->GetDim();
        if (data->GetRows() < 0 || static_cast<size_t>(data->GetRows()) > SIZE_MAX / dim) {
            throw std::invalid_argument("invalid SiftMax row count");
        }

        const size_t count = data->GetRows() * dim;
        const void* ptr = data->GetTensor();
        if (count == 0) {
            return {};
        }
        if (ptr == nullptr) {
            throw std::invalid_argument("missing SiftMax tensor");
        }

        return {static_cast<const float*>(ptr), count};
    }

    void
    Install(siftmax::TokenStore store) {
        auto offsets = std::make_shared<EmbListOffset>(store.doc_token_offsets);
        const auto& rows = store.doc_token_offsets;
        has_empty_documents_ = std::adjacent_find(rows.begin(), rows.end()) != rows.end();
        store_ = std::move(store);
        offsets_ = std::move(offsets);
    }

    static void
    ValidateDenseValues(std::span<const float> values) {
        if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); })) {
            throw std::invalid_argument("nonfinite MiniLM embedding");
        }
    }

    // Optional first-stage Flat index. A populated index has one MiniLM vector per compact document.
    std::shared_ptr<faiss::Index> dense_;

    // Compressed ColBERT tokens and the rotation used to score them.
    siftmax::TokenStore store_;

    // Skip the token-count selector when every dense row has a scorable document.
    bool has_empty_documents_ = false;

    // Token offsets exposed through the EmbList interface.
    std::shared_ptr<EmbListOffset> offsets_;
};

// SiftMax can rerank supplied candidates or scan all documents using only its compressed ColBERT tokens.
// The dedicated node therefore reports document count and token dimension from the token store, even when
// no MiniLM index was built. On reload, the strategy header tells the node whether to load a separate Faiss index.
class SiftMaxNativeNode : public IndexNode {
 public:
    using IndexNode::IndexNode;

    Status
    Train(DataSetPtr, std::shared_ptr<Config>, bool) override {
        return Status::not_implemented;
    }

    Status
    Add(DataSetPtr, std::shared_ptr<Config>, bool) override {
        return Status::not_implemented;
    }

    expected<DataSetPtr>
    Search(DataSetPtr, std::unique_ptr<Config>, const BitsetView&, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::invalid_args,
                                         "SIFTMAX requires a MAX_SIM_IP query with embedding lists");
    }

    expected<DataSetPtr>
    GetVectorByIds(DataSetPtr, milvus::OpContext*) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "SIFTMAX stores compressed token vectors");
    }

    bool
    HasRawData(const std::string&) const override {
        return false;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "SIFTMAX index metadata");
    }

    Status
    Serialize(BinarySet& binset) const override {
        const auto* strategy = Strategy();
        if (strategy == nullptr) {
            return Status::empty_index;
        }
        if (strategy->DenseIndex() == nullptr) {
            binset.Erase(Type());
            return Status::success;
        }

        MemoryIOWriter writer;
        faiss::write_index(strategy->DenseIndex(), &writer);

        binset.Append(Type(), std::shared_ptr<uint8_t[]>(writer.data()), writer.tellg());
        return Status::success;
    }

    Status
    DeserializeEmbListIfNeed(const BinarySet& binset, std::shared_ptr<Config> cfg,
                             milvus::OpContext* op_context) override {
        return Deserialize(binset, std::move(cfg), op_context);
    }

    Status
    DeserializeFromFileIfNeed(const std::string& filename, std::shared_ptr<Config> cfg,
                              milvus::OpContext* op_context) override {
        return DeserializeFromFile(filename, std::move(cfg), op_context);
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> config, milvus::OpContext*) override {
        const auto meta_blob = binset.GetByName(meta::EMB_LIST_META);
        if (meta_blob == nullptr || meta_blob->data == nullptr || meta_blob->size <= 0) {
            return Status::invalid_binary_set;
        }

        const auto blob = binset.GetByName(Type());
        auto read_dense = [&]() -> std::shared_ptr<faiss::Index> {
            if (blob == nullptr || blob->data == nullptr || blob->size <= 0) {
                throw std::invalid_argument("missing SiftMax dense payload");
            }
            return ReadDense(blob->data.get(), blob->size);
        };
        return Restore(meta_blob->data.get(), meta_blob->size, *config, binset.Contains(Type()), read_dense);
    }

    Status
    DeserializeFromFile(const std::string& path, std::shared_ptr<Config> config, milvus::OpContext*) override {
        const auto& meta_path = static_cast<const BaseConfig&>(*config).emb_list_meta_file_path;
        const bool paired = meta_path.has_value() && !meta_path->empty();
        try {
            const auto metadata = MapInputFile(paired ? *meta_path : path);
            auto read_dense = [&]() {
                const auto dense = MapInputFile(path);
                return ReadDense(static_cast<uint8_t*>(dense.data()), dense.size());
            };
            return Restore(static_cast<const uint8_t*>(metadata.data()), metadata.size(), *config, paired, read_dense);
        } catch (const StatusException& e) {
            LOG_KNOWHERE_WARNING_ << e.what();
            return e.status();
        }
    }

    bool
    AssignDenseIndex(const std::shared_ptr<faiss::Index>& index) {
        auto* strategy = dynamic_cast<SiftMaxEmbListStrategy*>(emb_list_strategy_.get());
        return strategy != nullptr && strategy->AssignDenseIndex(index);
    }

    int64_t
    Dim() const override {
        const auto* strategy = Strategy();
        return strategy != nullptr ? strategy->Dim() : 0;
    }

    int64_t
    Count() const override {
        const auto* strategy = Strategy();
        return strategy != nullptr ? strategy->GetDocCount() : 0;
    }

    int64_t
    Size() const override {
        const auto* strategy = Strategy();
        return strategy != nullptr ? strategy->Size() : 0;
    }

    std::string
    Type() const override {
        return meta::EMB_LIST_STRATEGY_SIFTMAX;
    }

 private:
    const SiftMaxEmbListStrategy*
    Strategy() const {
        return dynamic_cast<const SiftMaxEmbListStrategy*>(emb_list_strategy_.get());
    }

    // Use a temporary mapping for decoding. The restored index owns its arrays.
    static faiss::MmappedFileMappingOwner
    MapInputFile(const std::string& path) {
        try {
            faiss::FileIOReader file(path.c_str());
            struct stat info;
            if (fstat(file.filedescriptor(), &info) != 0 || !S_ISREG(info.st_mode)) {
                throw StatusException(Status::disk_file_error, "cannot access SiftMax index file " + path);
            }
            if (info.st_size == 0) {
                throw StatusException(Status::invalid_binary_set, "empty SiftMax index file " + path);
            }
            return faiss::MmappedFileMappingOwner(file.f);
        } catch (const faiss::FaissException& e) {
            throw StatusException(Status::disk_file_error, e.what());
        }
    }

    static std::shared_ptr<faiss::Index>
    ReadDense(uint8_t* data, size_t size) {
        MemoryIOReader reader(data, size);
        auto dense = faiss::read_index_up(&reader);
        if (reader.remaining() != 0) {
            throw std::invalid_argument("trailing SiftMax dense index bytes");
        }
        return dense;
    }

    template <typename ReadDense>
    Status
    Restore(const uint8_t* data, int64_t size, const Config& config, bool dense_supplied, ReadDense read_dense) {
        if (static_cast<const BaseConfig&>(config).metric_type != metric::MAX_SIM_IP) {
            return Status::invalid_args;
        }

        try {
            const auto meta = ParseEmbListMetaHeader(data, size);
            if (meta.strategy_type != Type()) {
                return Status::invalid_binary_set;
            }
            std::span<const uint8_t> payload(meta.strategy_blob, static_cast<size_t>(meta.strategy_blob_size));
            const auto header = ReadHeader(payload);
            if ((header.has_dense_index == 1) != dense_supplied) {
                return Status::invalid_binary_set;
            }
            auto dense = dense_supplied ? read_dense() : nullptr;

            auto strategy = std::make_unique<SiftMaxEmbListStrategy>();
            RETURN_IF_ERROR(strategy->Restore(payload, header, std::move(dense)));

            el_metric_type_ = metric::MAX_SIM;
            emb_list_offset_ = strategy->GetEmbListOffset();
            emb_list_strategy_ = std::move(strategy);
            return Status::success;
        } catch (const StatusException& e) {
            LOG_KNOWHERE_WARNING_ << e.what();
            return e.status();
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << e.what();
            return Status::invalid_binary_set;
        }
    }
};

template <typename T>
class SiftMaxNode final : public SiftMaxNativeNode {
    static_assert(std::is_same_v<T, fp32>);

 public:
    SiftMaxNode(int32_t version, const Object&) : SiftMaxNativeNode(version) {
        if (version < kEmbListMetaV2MinVersion) {
            throw StatusException(Status::invalid_args,
                                  "SiftMax requires strategy-aware EmbList metadata (index version " +
                                      std::to_string(kEmbListMetaV2MinVersion) + " or later)");
        }
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<SiftMaxConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }
};
}  // namespace

bool
assign_external_dense_index_for_siftmax(IndexNode& node, const std::shared_ptr<faiss::Index>& external_index) {
    auto* native = dynamic_cast<SiftMaxNativeNode*>(&node);
    return native != nullptr && native->AssignDenseIndex(external_index);
}

expected<EmbListStrategyPtr>
CreateSiftMaxEmbListStrategy(const BaseConfig& config) {
    if (dynamic_cast<const SiftMaxConfig*>(&config) == nullptr) {
        return expected<EmbListStrategyPtr>::Err(Status::invalid_args, "SiftMax requires the native SIFTMAX config");
    }

    EmbListStrategyPtr strategy = std::make_unique<SiftMaxEmbListStrategy>();
    return strategy;
}

KNOWHERE_SIMPLE_REGISTER_GLOBAL(siftmax, SiftMaxNode, fp32, knowhere::feature::FLOAT32 | knowhere::feature::EMB_LIST);
}  // namespace knowhere
