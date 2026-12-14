// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include "faiss/cppcontrib/knowhere/IndexCosine.h"
#include "folly/ScopeGuard.h"
#include "index/emb_list/cblas_decl.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/task.h"
#include "knowhere/config.h"
#include "knowhere/index/emb_list_strategy.h"
#include "knowhere/index/index_node.h"
#include "knowhere/log.h"
#include "knowhere/object.h"
#include "knowhere/thread_pool.h"
#include "lemur_sampling.h"
#include "lemur_training_memory.h"
#include "simd/hook.h"
#include "simple_mlp.h"

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
#include "knowhere/comp/time_recorder.h"
#include "knowhere/prometheus_client.h"
#endif

namespace knowhere {

namespace {

constexpr size_t kDocumentsPerFitBlock = 1024;

// Each worker reduces its SGEMM scores to per-document maxima immediately. The encoder targets
// 50,000 tokens per chunk so the score tile can stay in L3 cache between the multiply and the reduction.
// At 512 samples this is about 98 MiB of FP32 scores per worker. Keeping documents whole can make a chunk larger.
constexpr size_t kTargetChunkVecs = 50000;
constexpr size_t kFitChunkVecs = kTargetChunkVecs / 3;
constexpr int32_t kLabelBatchSize = 512;

struct LabelChunk {
    // Index of the first document in the supplied offsets.
    size_t doc_start = 0;

    // Index just past the last document in the chunk.
    size_t doc_end = 0;

    // Index of the first token in the underlying token matrix.
    size_t vec_start = 0;

    // Index just past the last token in the chunk.
    size_t vec_end = 0;
};

// Keep whole documents together, including a single document larger than the target.
std::vector<LabelChunk>
MakeLabelChunks(std::span<const size_t> offsets, size_t target_chunk_vecs) {
    // Each nonfinal chunk contains at least the target number of tokens. Reserve once so planning and
    // execution can hold at most one descriptor per document, even while the memory limit is being checked.
    const size_t num_vectors = offsets.back() - offsets.front();
    const size_t num_docs = offsets.size() - 1;
    const size_t max_chunks = num_vectors / target_chunk_vecs + (num_vectors % target_chunk_vecs != 0);
    std::vector<LabelChunk> chunks;
    chunks.reserve(std::min(num_docs, max_chunks));

    size_t first_doc = 0;
    while (first_doc < num_docs) {
        size_t end_doc = first_doc + 1;
        while (end_doc < num_docs && offsets[end_doc] - offsets[first_doc] < target_chunk_vecs) {
            ++end_doc;
        }

        if (offsets[end_doc] != offsets[first_doc]) {
            chunks.push_back({.doc_start = first_doc,
                              .doc_end = end_doc,
                              .vec_start = offsets[first_doc],
                              .vec_end = offsets[end_doc]});
        }
        first_doc = end_doc;
    }

    return chunks;
}

size_t
LabelScratchBytes(std::span<const size_t> offsets, size_t target, size_t samples, size_t workers, bool is_l2) {
    auto chunks = MakeLabelChunks(offsets, target);
    size_t scratch_bytes = chunks.capacity() * sizeof(LabelChunk);
    scratch_bytes += std::min(chunks.size(), workers) * sizeof(folly::Future<folly::Unit>);
    if (is_l2) {
        scratch_bytes += (offsets.back() - offsets.front()) * sizeof(float);
    }

    // Each worker holds one score tile. Bound any scheduling order by the largest runnable tiles.
    if (chunks.size() > workers) {
        std::nth_element(chunks.begin(), chunks.begin() + workers, chunks.end(), [](const auto& a, const auto& b) {
            return a.vec_end - a.vec_start > b.vec_end - b.vec_start;
        });
        chunks.resize(workers);
    }

    const size_t batch_rows = std::min<size_t>(samples, kLabelBatchSize);
    for (const auto& chunk : chunks) {
        scratch_bytes += (chunk.vec_end - chunk.vec_start) * batch_rows * sizeof(float);
    }

    return scratch_bytes;
}

bool
FitsIntProduct(size_t rows, size_t columns) {
    return rows == 0 || columns <= static_cast<size_t>(std::numeric_limits<int>::max()) / rows;
}

std::vector<size_t>
SampleRows(size_t total_rows, size_t count, std::mt19937& rng) {
    std::vector<size_t> rows(count);
    std::iota(rows.begin(), rows.end(), size_t{0});
    for (size_t i = count; i < total_rows; ++i) {
        std::uniform_int_distribution<size_t> dist(0, i);
        const size_t j = dist(rng);
        if (j < count) {
            rows[j] = i;
        }
    }
    return rows;
}

std::vector<float>
SampleTokens(const float* data, size_t total, int count, int dim, std::mt19937& rng) {
    const auto rows = SampleRows(total, count, rng);
    std::vector<float> tokens(static_cast<size_t>(count) * dim);
    for (size_t i = 0; i < rows.size(); ++i) {
        std::copy_n(data + rows[i] * dim, dim, tokens.data() + i * dim);
    }
    return tokens;
}

}  // namespace

std::vector<size_t>
SampleLemurDocumentIds(size_t num_docs, size_t count, int32_t seed) {
    // Give document targets their own stream. With one token per document, seeding both
    // reservoirs identically can select the same IDs for encoder targets and fit tokens.
    std::seed_seq document_seed{seed, 1};
    std::mt19937 rng(document_seed);
    auto docs = SampleRows(num_docs, count, rng);
    std::sort(docs.begin(), docs.end());
    return docs;
}

Status
CheckLemurTrainingMemory(size_t estimated_bytes, float limit_gib) {
    const double limit_bytes = std::ldexp(static_cast<double>(limit_gib), 30);
    if (!(limit_bytes > 0.0 && limit_bytes < std::ldexp(1.0, std::numeric_limits<size_t>::digits))) {
        return Status::arithmetic_overflow;
    }
    if (estimated_bytes > static_cast<size_t>(limit_bytes)) {
        return Status::emb_list_inner_error;
    }
    return Status::success;
}

// Find max value in an array
static inline float
FindMax(const float* data, size_t len) {
    float max_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < len; ++i) {
        max_val = std::max(max_val, data[i]);
    }
    return max_val;
}

/**
 * @brief LEMUR (Learned Multi-Vector Retrieval) strategy.
 *
 * LEMUR learns a neural network to compress multi-vector documents into
 * fixed-dimensional representations. Unlike MUVERA's random projections,
 * LEMUR is data-aware and can adapt to the corpus distribution.
 *
 * Training:
 *   1. Sample vectors from corpus as training inputs
 *   2. Compute MaxSim labels against the encoder's document targets
 *   3. Train the MLP to predict these labels
 *   4. Fit one weight vector per corpus document using the trained encoder
 *
 * Search:
 *   1. Extract query features: feature_extractor(query_vectors)
 *   2. Aggregate query features (sum/mean)
 *   3. Approximate scoring: query_feat @ W.T
 *   4. ANN search on W to find candidates
 *   5. MaxSim reranking on candidates
 */
class LemurEmbListStrategy : public EmbListStrategy {
 public:
    [[nodiscard]] std::string
    Type() const override {
        return meta::EMB_LIST_STRATEGY_LEMUR;
    }

    expected<EmbListBuildShape>
    GetBuildShape(const DataSetPtr dataset, size_t num_docs, const BaseConfig& config) const override {
        if (num_docs > std::numeric_limits<int32_t>::max()) {
            return expected<EmbListBuildShape>::Err(Status::emb_list_inner_error, "num_docs exceeds int32 limit");
        }
        return EmbListBuildShape{.rows = static_cast<int64_t>(num_docs), .dim = config.lemur_hidden_dim.value()};
    }

    expected<std::optional<DataSetPtr>>
    PrepareDataForBuild(const DataSetPtr dataset, const EmbListOffset& doc_offset, const BaseConfig& config) override {
        if (dataset == nullptr) {
            return expected<std::optional<DataSetPtr>>::Err(Status::emb_list_inner_error,
                                                            "LEMUR requires non-null dataset for training");
        }

        auto shape = GetBuildShape(dataset, doc_offset.num_el(), config);
        if (!shape.has_value()) {
            return expected<std::optional<DataSetPtr>>::Err(shape.error(), shape.what());
        }
        auto start_time = std::chrono::high_resolution_clock::now();

        // 1. Read the encoder configuration, dimensions, and label metric.
        hidden_dim_ = config.lemur_hidden_dim.value();
        num_train_samples_ = config.lemur_num_train_samples.value();
        num_epochs_ = config.lemur_num_epochs.value();
        batch_size_ = config.lemur_batch_size.value();
        learning_rate_ = config.lemur_learning_rate.value();
        seed_ = config.lemur_seed.value();
        num_layers_ = config.lemur_num_layers.value();

        if (dataset->GetDim() <= 0 || dataset->GetDim() > std::numeric_limits<int32_t>::max()) {
            return expected<std::optional<DataSetPtr>>::Err(Status::emb_list_inner_error,
                                                            "LEMUR vector dimension is outside the int32 range");
        }
        original_dim_ = dataset->GetDim();
        num_docs_ = shape.value().rows;
        final_hidden_dim_ = shape.value().dim;
        const size_t total_vectors = doc_offset.offset.back();

        auto metric_or = ParseEmbListMetric(config);
        if (!metric_or.has_value()) {
            return expected<std::optional<DataSetPtr>>::Err(metric_or.error(), metric_or.what());
        }
        is_l2_ = (metric_or.value().sub_metric_type == metric::L2);

        LOG_KNOWHERE_INFO_ << "LEMUR PrepareDataForBuild: num_docs=" << num_docs_ << ", total_vectors=" << total_vectors
                           << ", original_dim=" << original_dim_ << ", hidden_dim=" << hidden_dim_
                           << ", num_train_samples=" << num_train_samples_ << ", epochs=" << num_epochs_;

        // 2. Locate the input token vectors and check for an empty corpus.
        const float* raw_data = static_cast<const float*>(dataset->GetTensor());

        if (num_docs_ == 0 || total_vectors == 0) {
            return expected<std::optional<DataSetPtr>>::Err(Status::emb_list_inner_error,
                                                            "LEMUR requires documents and training tokens");
        }

        // 3. Choose the encoder and fit sample counts and decide whether fit labels can be reused.
        const auto num_docs = static_cast<size_t>(num_docs_);
        const auto encoder_samples = static_cast<int>(std::min(total_vectors, static_cast<size_t>(num_train_samples_)));
        const auto fit_samples = static_cast<int>(
            std::min(total_vectors, static_cast<size_t>(config.lemur_num_fit_samples.value_or(num_train_samples_))));
        const auto encoder_docs = std::min(
            num_docs, static_cast<size_t>(config.lemur_num_train_documents.value_or(static_cast<int>(num_docs))));
        const bool sample_documents = encoder_docs < num_docs;
        const bool stream_fit_labels = sample_documents || config.lemur_num_fit_samples.has_value();
        const auto block_capacity = stream_fit_labels ? std::min(kDocumentsPerFitBlock, num_docs) : num_docs;

        // 4. Check the dimensions used by the MLP buffers and BLAS kernels before allocation.
        const auto first_layer_dim = num_layers_ == 1 ? final_hidden_dim_ : hidden_dim_;
        const auto largest_layer_dim = std::max(hidden_dim_, final_hidden_dim_);
        if (!FitsIntProduct(original_dim_, first_layer_dim) ||
            !FitsIntProduct(batch_size_, std::max(original_dim_, largest_layer_dim)) ||
            !FitsIntProduct(batch_size_, encoder_docs) || !FitsIntProduct(encoder_docs, final_hidden_dim_) ||
            !FitsIntProduct(fit_samples, largest_layer_dim)) {
            return expected<std::optional<DataSetPtr>>::Err(Status::arithmetic_overflow,
                                                            "LEMUR MLP dimensions exceed the int buffer range");
        }

        size_t max_doc_tokens = 0;
        for (size_t doc = 0; doc < num_docs; ++doc) {
            max_doc_tokens = std::max(max_doc_tokens, doc_offset.offset[doc + 1] - doc_offset.offset[doc]);
        }
        if (max_doc_tokens > static_cast<size_t>(std::numeric_limits<int>::max()) - kTargetChunkVecs) {
            return expected<std::optional<DataSetPtr>>::Err(Status::arithmetic_overflow,
                                                            "LEMUR document chunk exceeds the BLAS dimension range");
        }

        // 5. Read the training budget before sampling documents.
        const size_t corpus_bytes = total_vectors * original_dim_ * sizeof(float);
        const auto training_limit_gb = config.lemur_training_memory_limit_gb.value();
        // Keep the admitted label concurrency for this build even if the global pool grows.
        const size_t label_workers = GetSearchThreadPoolSize();
        std::vector<size_t> selected_docs;
        std::vector<size_t> selected_offsets;
        size_t offsets_bytes = doc_offset.offset.size() * sizeof(size_t);  // retained for reranking
        if (sample_documents) {
            offsets_bytes += encoder_docs * sizeof(size_t);        // selected document IDs
            offsets_bytes += (encoder_docs + 1) * sizeof(size_t);  // offsets in the packed token matrix
        }

        // Every fit needs the output weights. This lower bound also covers the smaller temporary chunk plan.
        size_t estimated_peak_bytes = offsets_bytes + num_docs * final_hidden_dim_ * sizeof(float);
        auto memory_status = CheckLemurTrainingMemory(estimated_peak_bytes, training_limit_gb);
        if (memory_status == Status::arithmetic_overflow) {
            return expected<std::optional<DataSetPtr>>::Err(
                memory_status, "LEMUR training memory limit exceeds the addressable range");
        }

        // 6. Use the actual selected document lengths to estimate packed tokens and label scratch.
        if (memory_status == Status::success) {
            if (sample_documents) {
                selected_docs = SampleLemurDocumentIds(num_docs, encoder_docs, seed_);

                selected_offsets.reserve(encoder_docs + 1);
                selected_offsets.push_back(0);
                for (const auto doc : selected_docs) {
                    selected_offsets.push_back(selected_offsets.back() + doc_offset.get_el_len(doc));
                }
            }

            estimated_peak_bytes =
                EstimateTrainingPeak(offsets_bytes, doc_offset.offset, selected_offsets, encoder_samples, fit_samples,
                                     stream_fit_labels, block_capacity, label_workers);
            memory_status = CheckLemurTrainingMemory(estimated_peak_bytes, training_limit_gb);
        }

        if (memory_status != Status::success) {
            LOG_KNOWHERE_ERROR_ << "LEMUR: estimated training memory " << estimated_peak_bytes
                                << " bytes exceeds the limit of " << training_limit_gb << " GiB"
                                << " (actual_samples=" << encoder_samples << ", num_docs=" << encoder_docs << ")";
            return expected<std::optional<DataSetPtr>>::Err(
                Status::emb_list_inner_error, "LEMUR training memory exceeds " + std::to_string(training_limit_gb) +
                                                  " GiB limit, reduce num_train_samples or num_docs");
        }

        LOG_KNOWHERE_INFO_ << "LEMUR: encoder_samples=" << encoder_samples << ", encoder_documents=" << encoder_docs
                           << ", fit_samples=" << fit_samples << ", fit_documents=" << num_docs
                           << ", streamed_fit_labels=" << stream_fit_labels << ", input_corpus_bytes=" << corpus_bytes
                           << ", estimated_training_bytes=" << estimated_peak_bytes
                           << ", training_memory_limit_gb=" << training_limit_gb;

        // 7. Sample corpus tokens and train the encoder on the selected documents' MaxSim labels.
        emb_list_offset_ = std::make_shared<EmbListOffset>(doc_offset.offset);
        std::mt19937 token_rng(seed_);
        auto samples = SampleTokens(raw_data, total_vectors, encoder_samples, original_dim_, token_rng);
        auto cached_fit_labels = TrainEncoder(samples.data(), encoder_samples, raw_data, doc_offset, selected_docs,
                                              selected_offsets, stream_fit_labels, label_workers);

        // 8. Fit every document's weights, reusing the encoder tokens unless a new sample was requested.
        if (config.lemur_num_fit_samples.has_value()) {
            // Release the encoder sample before allocating the fit sample.
            std::vector<float>().swap(samples);
            samples = SampleTokens(raw_data, total_vectors, fit_samples, original_dim_, token_rng);
        }

        // LEMUR's corpus fit learns one weight vector per document so that Z W^T approximates
        // the raw MaxSim labels Y. Ridge regression gives the normal equations (Z^T Z + lambda I) W^T = Z^T Y.
        auto ols_start = std::chrono::high_resolution_clock::now();

        // Each row of Z is the encoder output for one fit token: [fit_samples, final_hidden_dim_].
        std::vector<float> features(static_cast<size_t>(fit_samples) * final_hidden_dim_);
        mlp_->ExtractFeatures(samples.data(), fit_samples, features.data());

        // Form the Gram matrix Z^T Z [final_hidden_dim_, final_hidden_dim_] with a single BLAS product.
        std::vector<float> gram(static_cast<size_t>(final_hidden_dim_) * final_hidden_dim_);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, final_hidden_dim_, final_hidden_dim_, fit_samples, 1.0f,
                    features.data(), final_hidden_dim_, features.data(), final_hidden_dim_, 0.0f, gram.data(),
                    final_hidden_dim_);
        // Add the ridge penalty to the diagonal to stabilize the fit when feature columns are dependent.
        constexpr float lambda = 1e-4f;
        for (int32_t i = 0; i < final_hidden_dim_; ++i) {
            gram[i * final_hidden_dim_ + i] += lambda;
        }

        // Factor Z^T Z + lambda I = L L^T. Store L in the lower triangle of gram and reuse it for every block.
        // The regularized matrix is positive definite in exact arithmetic, but FP32 can yield a nonpositive pivot.
        for (int32_t i = 0; i < final_hidden_dim_; ++i) {
            for (int32_t j = 0; j <= i; ++j) {
                float sum = gram[i * final_hidden_dim_ + j];
                for (int32_t k = 0; k < j; ++k) {
                    sum -= gram[i * final_hidden_dim_ + k] * gram[j * final_hidden_dim_ + k];
                }
                if (i == j) {
                    if (sum <= 0.0f) {
                        return expected<std::optional<DataSetPtr>>::Err(
                            Status::emb_list_inner_error,
                            "LEMUR: Cholesky decomposition failed at diagonal " + std::to_string(i));
                    }
                    gram[i * final_hidden_dim_ + i] = std::sqrt(sum);
                } else {
                    gram[i * final_hidden_dim_ + j] = sum / gram[j * final_hidden_dim_ + j];
                }
            }
        }

        std::vector<float> generated_labels(stream_fit_labels ? fit_samples * block_capacity : 0);
        std::vector<float> rhs(block_capacity * final_hidden_dim_);
        auto document_weights = std::make_unique<float[]>(num_docs * final_hidden_dim_);

        // Use the cached full label matrix or generate labels for one document block at a time.
        for (size_t first_doc = 0; first_doc < num_docs; first_doc += block_capacity) {
            const auto block_docs = static_cast<int>(std::min(block_capacity, num_docs - first_doc));
            const float* labels = cached_fit_labels.data();
            if (stream_fit_labels) {
                const auto block_offsets = std::span(doc_offset.offset).subspan(first_doc, block_docs + 1);
                ComputeMaxSimLabels(samples.data(), fit_samples, raw_data, block_offsets, generated_labels.data(),
                                    label_workers, kFitChunkVecs);
                labels = generated_labels.data();
            }

            // Y contains raw MaxSim labels [fit_samples, block_docs]. Form rhs = Z^T Y for this block.
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, final_hidden_dim_, block_docs, fit_samples, 1.0f,
                        features.data(), final_hidden_dim_, labels, block_docs, 0.0f, rhs.data(), block_docs);
            // Solve L U = Z^T Y, then L^T W^T = U. Each triangular solve overwrites rhs in place.
            cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, final_hidden_dim_, block_docs,
                        1.0f, gram.data(), final_hidden_dim_, rhs.data(), block_docs);
            cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit, final_hidden_dim_, block_docs,
                        1.0f, gram.data(), final_hidden_dim_, rhs.data(), block_docs);

            // rhs now holds W^T [final_hidden_dim_, block_docs]. Write one row per document for the ANN index.
            const size_t block_docs_size_t = static_cast<size_t>(block_docs);
            const size_t final_hidden_dim_size_t = static_cast<size_t>(final_hidden_dim_);

            for (size_t d = 0; d < block_docs_size_t; ++d) {
                for (size_t h = 0; h < final_hidden_dim_size_t; ++h) {
                    document_weights[(first_doc + d) * final_hidden_dim_size_t + h] = rhs[h * block_docs_size_t + d];
                }
            }
        }

        auto ols_end = std::chrono::high_resolution_clock::now();
        double ols_ms = std::chrono::duration<double, std::milli>(ols_end - ols_start).count();

        LOG_KNOWHERE_INFO_ << "LEMUR: Fitted W in FP32 [" << num_docs_ << " x " << final_hidden_dim_ << "] in "
                           << ols_ms << " ms";

        // 9. Pass the FP32 document weights to the ANN backend.
        auto W_dataset = GenDataSet(num_docs_, final_hidden_dim_, document_weights.release());
        W_dataset->SetIsOwner(true);

        auto end_time = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
        LOG_KNOWHERE_INFO_ << "LEMUR PrepareDataForBuild completed in " << total_ms << " ms";

        return std::optional<DataSetPtr>(W_dataset);
    }

    [[nodiscard]] bool
    NeedsBaseIndexIDMap() const override {
        return false;
    }

    [[nodiscard]] bool
    NeedsRawVectorStorage() const override {
        return true;
    }

    [[nodiscard]] std::unique_ptr<faiss::IndexFlat>
    PrepareRawIndex(std::unique_ptr<faiss::IndexFlat> index, const std::string& sub_metric) const override {
        if (sub_metric != metric::COSINE || faiss::cppcontrib::knowhere::is_cosine_index(index.get())) {
            return index;
        }

        // Store norms even for unit vectors so mmap reloads can leave the vector pages untouched.
        // Legacy plain inner-product indexes also come through here to recover the missing cosine norms.
        auto cosine = std::make_unique<faiss::cppcontrib::knowhere::IndexFlatCosine>(index->d);
        cosine->inverse_norms_storage.add(index->get_xb(), index->ntotal, index->d);
        cosine->codes = std::move(index->codes);
        cosine->ntotal = index->ntotal;
        return cosine;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr query_dataset, const EmbListOffset& query_offset, const IndexNode* index,
           std::unique_ptr<Config> cfg, const BitsetView& bitset, milvus::OpContext* op_context) const override {
        // 1. Validate state
        if (!mlp_ || !emb_list_offset_) {
            return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "LEMUR not initialized");
        }

        // 2. Parse config and metric
        auto& config = static_cast<BaseConfig&>(*cfg);
        auto k = config.k.value();
        auto metric_or = ParseEmbListMetric(config);
        if (!metric_or.has_value()) {
            return expected<DataSetPtr>::Err(metric_or.error(), metric_or.what());
        }
        auto& mi = metric_or.value();

        auto num_query_docs = query_offset.num_el();
        const float* query_data = static_cast<const float*>(query_dataset->GetTensor());

        LOG_KNOWHERE_DEBUG_ << "LEMUR Search: num_query_docs=" << num_query_docs << ", k=" << k;

        // 3. Extract query features, aggregate, and ANN search
        bool do_rerank = config.emb_list_rerank.value_or(true);

        int32_t ann_k;
        if (do_rerank) {
            auto retrieval_ann_ratio = config.retrieval_ann_ratio.value();
            ann_k =
                std::min(std::max(static_cast<int32_t>(k * retrieval_ann_ratio), 1), static_cast<int32_t>(num_docs_));
        } else {
            ann_k = std::min(k, static_cast<int32_t>(num_docs_));
        }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
        if (do_rerank) {
            knowhere_search_emb_list_retrieval_ann_ratio.Observe(config.retrieval_ann_ratio.value());
        }
        TimeRecorder rc("LEMUR Search - 1st round feature extraction + ann search");
#endif

        // Batch extract features for all query tokens at once
        size_t total_query_tokens = query_offset.offset[num_query_docs];
        if (total_query_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "total query tokens exceeds int32 limit");
        }
        std::vector<float> all_feats(total_query_tokens * final_hidden_dim_);
        mlp_->ExtractFeatures(query_data, static_cast<int32_t>(total_query_tokens), all_feats.data());

        // Aggregate per query doc: sum over tokens
        std::vector<float> query_feats(num_query_docs * final_hidden_dim_, 0.0f);
        for (size_t q = 0; q < num_query_docs; ++q) {
            size_t q_vec_start = query_offset.offset[q];
            size_t q_vec_end = query_offset.offset[q + 1];
            size_t nq = q_vec_end - q_vec_start;

            float* q_feat = query_feats.data() + q * final_hidden_dim_;
            const float* token_feats = all_feats.data() + q_vec_start * final_hidden_dim_;
            for (size_t t = 0; t < nq; ++t) {
                cblas_saxpy(final_hidden_dim_, 1.0f, token_feats + t * final_hidden_dim_, 1, q_feat, 1);
            }
        }

        // 4. ANN search on W
        auto query_feat_dataset = GenDataSet(num_query_docs, final_hidden_dim_, query_feats.data());
        config.k = ann_k;
        config.metric_type = mi.sub_metric_type;
        auto ann_result = index->Search(query_feat_dataset, std::move(cfg), bitset, op_context);
        if (!ann_result.has_value()) {
            // A cancellation is the caller's request, not a failure of this
            // index: pass it through unchanged and do not report it as an error.
            if (ann_result.error() == Status::cancelled) {
                return expected<DataSetPtr>::Err(Status::cancelled, ann_result.what());
            }
            LOG_KNOWHERE_ERROR_ << "LEMUR ANN search failed: " << ann_result.what();
            return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "ANN search failed");
        }
        const auto* ann_ids = ann_result.value()->GetIds();
        // Encoded-list ANN search crosses the normal IndexNode boundary and returns
        // public list out ids. Map them back to compact list ids before using
        // emb_list_offset_ and rerank state.
        auto to_in_list_id = [&](int64_t out_id) -> expected<int64_t> {
            if (out_id < 0) {
                return -1;
            }
            const auto in_id = index->MapOutToIn(out_id);
            if (in_id < 0) {
                return expected<int64_t>::Err(Status::invalid_args, "list id maps outside compact storage");
            }
            return in_id;
        };

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
        auto time = rc.ElapseFromBegin("done");
        time *= 0.001;
        knowhere_search_emb_list_1st_ann_latency.Observe(time);
#endif

        LOG_KNOWHERE_DEBUG_ << "[LEMUR] Stage2 ANN search: ann_k=" << ann_k;

        // 5. If reranking disabled, return ANN results directly
        if (!do_rerank) {
            auto ids = std::make_unique<int64_t[]>(num_query_docs * k);
            auto dists = std::make_unique<float[]>(num_query_docs * k);
            const auto* ann_dists = ann_result.value()->GetDistance();

            for (size_t q = 0; q < num_query_docs; ++q) {
                for (int32_t i = 0; i < k; ++i) {
                    if (i < ann_k) {
                        auto list_id = to_in_list_id(ann_ids[q * ann_k + i]);
                        if (!list_id.has_value()) {
                            return expected<DataSetPtr>::Err(list_id.error(), list_id.what());
                        }
                        ids[q * k + i] = list_id.value();
                        dists[q * k + i] = ann_dists[q * ann_k + i];
                    } else {
                        ids[q * k + i] = -1;
                        dists[q * k + i] = mi.larger_is_closer ? -std::numeric_limits<float>::infinity()
                                                               : std::numeric_limits<float>::infinity();
                    }
                }
            }
            return GenResultDataSet(static_cast<int64_t>(num_query_docs), static_cast<int64_t>(k), std::move(ids),
                                    std::move(dists));
        }

        // 6. MaxSim reranking via CalcDistByIDs
        auto ids = std::make_unique<int64_t[]>(num_query_docs * k);
        auto dists = std::make_unique<float[]>(num_query_docs * k);

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
        TimeRecorder rc2("LEMUR Search - 2nd round bf and agg");
#endif

        // Statistics for logging
        size_t total_candidates = 0;
        size_t total_doc_vecs = 0;
        size_t total_query_vecs = 0;
        size_t total_distance_computations = 0;

        std::vector<int64_t> candidate_docs;
        candidate_docs.reserve(ann_k);
        for (size_t q = 0; q < num_query_docs; ++q) {
            size_t q_vec_start = query_offset.offset[q];
            size_t q_vec_end = query_offset.offset[q + 1];
            size_t nq = q_vec_end - q_vec_start;
            total_query_vecs += nq;

            // Convert stage1 list/doc out ids to list/doc in ids for rerank.
            candidate_docs.clear();
            for (int32_t i = 0; i < ann_k; ++i) {
                auto doc_id_or = to_in_list_id(ann_ids[q * ann_k + i]);
                if (!doc_id_or.has_value()) {
                    return expected<DataSetPtr>::Err(doc_id_or.error(), doc_id_or.what());
                }
                int64_t doc_id = doc_id_or.value();
                if (doc_id >= 0 && doc_id < num_docs_) {
                    candidate_docs.push_back(doc_id);
                }
            }
            total_candidates += candidate_docs.size();

            // Build query dataset for this query document
            auto bf_query_dataset = GenDataSet(nq, original_dim_, query_data + q_vec_start * original_dim_);

            auto status = RerankByCalcDistByStorageIds(candidate_docs, bf_query_dataset, nq, k, mi.larger_is_closer,
                                                       mi.is_cosine, emb_list_offset_, index, bitset, op_context,
                                                       mi.agg_func, ids.get() + q * k, dists.get() + q * k,
                                                       total_doc_vecs, total_distance_computations);
            if (status == Status::cancelled) {
                return expected<DataSetPtr>::Err(Status::cancelled, "rerank cancelled by the caller");
            }
            if (status != Status::success) {
                return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "rerank distance computation error");
            }
        }

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
        auto time2 = rc2.ElapseFromBegin("done");
        time2 *= 0.001;
        knowhere_search_emb_list_2nd_bf_agg_latency.Observe(time2);
#endif

        LOG_KNOWHERE_DEBUG_ << "[LEMUR] Stage3 Rerank"
                            << ", total_candidates=" << total_candidates << ", avg_doc_len="
                            << (total_candidates > 0 ? static_cast<double>(total_doc_vecs) / total_candidates : 0)
                            << ", avg_query_len="
                            << (num_query_docs > 0 ? static_cast<double>(total_query_vecs) / num_query_docs : 0)
                            << ", total_dist_comps=" << total_distance_computations;

        return GenResultDataSet(static_cast<int64_t>(num_query_docs), static_cast<int64_t>(k), std::move(ids),
                                std::move(dists));
    }

    Status
    Serialize(std::shared_ptr<uint8_t[]>& data, int64_t& size) const override {
        // Blob format: [config][mlp_flag][mlp_data (feature_extractor only, no W_out)][offsets]
        // Config: [magic][version][hidden_dim][final_hidden_dim][num_layers][original_dim][num_docs]
        constexpr int32_t kMagic = 0x4C454D52;  // "LEMR"
        constexpr int32_t kVersion = 1;
        size_t config_size = 6 * sizeof(int32_t) + sizeof(int64_t);  // magic + version + 4 fields + num_docs

        // Calculate MLP size (feature_extractor weights only)
        int32_t has_mlp = mlp_ ? 1 : 0;
        size_t mlp_size = 0;
        if (mlp_) {
            const auto& fc_weights = mlp_->GetFcWeights();
            const auto& fc_biases = mlp_->GetFcBiases();
            const auto& ln_gammas = mlp_->GetLnGammas();
            const auto& ln_betas = mlp_->GetLnBetas();

            mlp_size = sizeof(int32_t);  // num_layers
            for (int32_t i = 0; i < num_layers_; ++i) {
                mlp_size += 4 * sizeof(size_t);
                mlp_size += fc_weights[i].size() * sizeof(float);
                mlp_size += fc_biases[i].size() * sizeof(float);
                mlp_size += ln_gammas[i].size() * sizeof(float);
                mlp_size += ln_betas[i].size() * sizeof(float);
            }
        }

        size_t offset_size = EmbListOffsetByteSize(emb_list_offset_);
        size = static_cast<int64_t>(config_size + sizeof(int32_t) + mlp_size + offset_size);
        data = std::shared_ptr<uint8_t[]>(new uint8_t[size]);
        uint8_t* ptr = data.get();

        // 1. Config
        std::memcpy(ptr, &kMagic, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(ptr, &kVersion, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(ptr, &hidden_dim_, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(ptr, &final_hidden_dim_, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(ptr, &num_layers_, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(ptr, &original_dim_, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(ptr, &num_docs_, sizeof(int64_t));
        ptr += sizeof(int64_t);

        // 2. MLP flag + feature_extractor weights (no W_out)
        std::memcpy(ptr, &has_mlp, sizeof(int32_t));
        ptr += sizeof(int32_t);
        if (mlp_) {
            const auto& fc_weights = mlp_->GetFcWeights();
            const auto& fc_biases = mlp_->GetFcBiases();
            const auto& ln_gammas = mlp_->GetLnGammas();
            const auto& ln_betas = mlp_->GetLnBetas();

            std::memcpy(ptr, &num_layers_, sizeof(int32_t));
            ptr += sizeof(int32_t);

            for (int32_t i = 0; i < num_layers_; ++i) {
                size_t sz = fc_weights[i].size();
                std::memcpy(ptr, &sz, sizeof(size_t));
                ptr += sizeof(size_t);
                std::memcpy(ptr, fc_weights[i].data(), sz * sizeof(float));
                ptr += sz * sizeof(float);

                sz = fc_biases[i].size();
                std::memcpy(ptr, &sz, sizeof(size_t));
                ptr += sizeof(size_t);
                std::memcpy(ptr, fc_biases[i].data(), sz * sizeof(float));
                ptr += sz * sizeof(float);

                sz = ln_gammas[i].size();
                std::memcpy(ptr, &sz, sizeof(size_t));
                ptr += sizeof(size_t);
                std::memcpy(ptr, ln_gammas[i].data(), sz * sizeof(float));
                ptr += sz * sizeof(float);

                sz = ln_betas[i].size();
                std::memcpy(ptr, &sz, sizeof(size_t));
                ptr += sizeof(size_t);
                std::memcpy(ptr, ln_betas[i].data(), sz * sizeof(float));
                ptr += sz * sizeof(float);
            }
        }

        // 3. Offsets
        SerializeEmbListOffsetToBytes(emb_list_offset_, ptr);

        LOG_KNOWHERE_DEBUG_ << "LEMUR Serialize completed";
        return Status::success;
    }

    Status
    Deserialize(const uint8_t* data, int64_t size, const BaseConfig& config) override {
        constexpr int32_t kMagic = 0x4C454D52;  // "LEMR"
        const uint8_t* ptr = data;
        const uint8_t* end = data + size;

        // 1. Read magic and version
        constexpr int64_t kMinConfigSize = 6 * sizeof(int32_t) + sizeof(int64_t);  // must match Serialize
        if (size < kMinConfigSize) {
            LOG_KNOWHERE_ERROR_ << "LEMUR: blob too small: " << size << " < " << kMinConfigSize;
            return Status::emb_list_inner_error;
        }

        int32_t magic = 0;
        std::memcpy(&magic, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
        if (magic != kMagic) {
            LOG_KNOWHERE_ERROR_ << "LEMUR: invalid magic number 0x" << std::hex << magic;
            return Status::emb_list_inner_error;
        }

        int32_t version = 0;
        std::memcpy(&version, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);

        // 2. Deserialize config: [hidden_dim][final_hidden_dim][num_layers][original_dim][num_docs(i64)]
        if (version > 1) {
            LOG_KNOWHERE_ERROR_ << "LEMUR: unsupported serialization version " << version << " (max supported: 1)";
            return Status::emb_list_inner_error;
        }

        std::memcpy(&hidden_dim_, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(&final_hidden_dim_, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(&num_layers_, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(&original_dim_, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);
        std::memcpy(&num_docs_, ptr, sizeof(int64_t));
        ptr += sizeof(int64_t);

        LOG_KNOWHERE_INFO_ << "LEMUR Deserialize config (v" << version << "): hidden_dim=" << hidden_dim_
                           << ", final_hidden_dim=" << final_hidden_dim_ << ", num_layers=" << num_layers_
                           << ", original_dim=" << original_dim_ << ", num_docs=" << num_docs_;

        if (num_docs_ > std::numeric_limits<int32_t>::max()) {
            LOG_KNOWHERE_ERROR_ << "LEMUR: num_docs " << num_docs_ << " exceeds int32 limit";
            return Status::emb_list_inner_error;
        }

        // 3. Deserialize MLP weights
        int32_t has_mlp = 0;
        std::memcpy(&has_mlp, ptr, sizeof(int32_t));
        ptr += sizeof(int32_t);

        if (has_mlp) {
            const uint8_t* mlp_ptr = ptr;
            const uint8_t* mlp_end = end;

            int32_t saved_num_layers;
            std::memcpy(&saved_num_layers, mlp_ptr, sizeof(int32_t));
            mlp_ptr += sizeof(int32_t);

            if (saved_num_layers != num_layers_) {
                LOG_KNOWHERE_ERROR_ << "LEMUR: saved num_layers " << saved_num_layers << " != expected " << num_layers_;
                return Status::emb_list_inner_error;
            }

            std::vector<std::vector<float>> fc_weights(saved_num_layers);
            std::vector<std::vector<float>> fc_biases(saved_num_layers);
            std::vector<std::vector<float>> ln_gammas(saved_num_layers);
            std::vector<std::vector<float>> ln_betas(saved_num_layers);

            for (int32_t i = 0; i < saved_num_layers; ++i) {
                size_t sz;

                if (mlp_ptr + sizeof(size_t) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at layer " << i;
                    return Status::emb_list_inner_error;
                }
                std::memcpy(&sz, mlp_ptr, sizeof(size_t));
                mlp_ptr += sizeof(size_t);
                if (mlp_ptr + sz * sizeof(float) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at fc_weights layer " << i;
                    return Status::emb_list_inner_error;
                }
                fc_weights[i].resize(sz);
                std::memcpy(fc_weights[i].data(), mlp_ptr, sz * sizeof(float));
                mlp_ptr += sz * sizeof(float);

                if (mlp_ptr + sizeof(size_t) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at layer " << i;
                    return Status::emb_list_inner_error;
                }
                std::memcpy(&sz, mlp_ptr, sizeof(size_t));
                mlp_ptr += sizeof(size_t);
                if (mlp_ptr + sz * sizeof(float) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at fc_biases layer " << i;
                    return Status::emb_list_inner_error;
                }
                fc_biases[i].resize(sz);
                std::memcpy(fc_biases[i].data(), mlp_ptr, sz * sizeof(float));
                mlp_ptr += sz * sizeof(float);

                if (mlp_ptr + sizeof(size_t) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at layer " << i;
                    return Status::emb_list_inner_error;
                }
                std::memcpy(&sz, mlp_ptr, sizeof(size_t));
                mlp_ptr += sizeof(size_t);
                if (mlp_ptr + sz * sizeof(float) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at ln_gammas layer " << i;
                    return Status::emb_list_inner_error;
                }
                ln_gammas[i].resize(sz);
                std::memcpy(ln_gammas[i].data(), mlp_ptr, sz * sizeof(float));
                mlp_ptr += sz * sizeof(float);

                if (mlp_ptr + sizeof(size_t) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at layer " << i;
                    return Status::emb_list_inner_error;
                }
                std::memcpy(&sz, mlp_ptr, sizeof(size_t));
                mlp_ptr += sizeof(size_t);
                if (mlp_ptr + sz * sizeof(float) > mlp_end) {
                    LOG_KNOWHERE_ERROR_ << "LEMUR: MLP binary truncated at ln_betas layer " << i;
                    return Status::emb_list_inner_error;
                }
                ln_betas[i].resize(sz);
                std::memcpy(ln_betas[i].data(), mlp_ptr, sz * sizeof(float));
                mlp_ptr += sz * sizeof(float);
            }

            mlp_ = std::make_unique<SimpleMLP>(original_dim_, static_cast<int32_t>(num_docs_), hidden_dim_,
                                               final_hidden_dim_, num_layers_, std::move(fc_weights),
                                               std::move(fc_biases), std::move(ln_gammas), std::move(ln_betas));

            ptr = mlp_ptr;
        }

        // 4. Deserialize document offsets
        DeserializeEmbListOffsetFromBytes(ptr, emb_list_offset_);

        LOG_KNOWHERE_DEBUG_ << "LEMUR Deserialize completed";
        return Status::success;
    }

    [[nodiscard]] int64_t
    GetDocCount() const override {
        return num_docs_;
    }

    [[nodiscard]] std::shared_ptr<EmbListOffset>
    GetEmbListOffset() const override {
        return emb_list_offset_;
    }

 private:
    // Peak of the simultaneously live LEMUR buffers. The caller's corpus, allocator overhead,
    // thread stacks and library-internal workspaces are outside this estimate.
    [[nodiscard]] size_t
    EstimateTrainingPeak(size_t offsets_bytes, std::span<const size_t> corpus, std::span<const size_t> selected,
                         size_t encoder_samples, size_t fit_samples, bool stream_fit_labels, size_t block_capacity,
                         size_t label_workers) const {
        const auto targets = selected.empty() ? corpus : selected;
        const size_t encoder_docs = targets.size() - 1;
        const size_t num_docs = corpus.size() - 1;
        const size_t dim = original_dim_;
        const size_t hidden = final_hidden_dim_;  // All LEMUR feature layers have the configured hidden width.
        const size_t layers = num_layers_;

        const size_t sample_bytes = offsets_bytes + encoder_samples * dim * sizeof(float);
        const size_t sampling_bytes =
            sample_bytes + encoder_samples * sizeof(size_t);  // reservoir used by SampleTokens

        // Label generation releases packed tokens, L2 norms and score tiles before the MLP is trained.
        const size_t encoder_bytes = sample_bytes + encoder_samples * encoder_docs * sizeof(float);
        size_t label_generation_bytes = encoder_bytes;
        if (!selected.empty()) {
            label_generation_bytes += selected.back() * dim * sizeof(float);
        }
        label_generation_bytes += LabelScratchBytes(targets, kTargetChunkVecs, encoder_samples, label_workers, is_l2_);

        // Each layer owns its weights, bias and both LayerNorm vectors. Training keeps gradients and two Adam moments.
        const size_t extractor_params = hidden * (dim + (layers - 1) * hidden + 3 * layers);
        size_t training_bytes = encoder_bytes;
        if (!stream_fit_labels) {
            training_bytes += encoder_samples * encoder_docs * sizeof(float);  // unnormalized copy for the fit
        }
        training_bytes += extractor_params * 4 * sizeof(float);
        training_bytes += encoder_docs * hidden * 4 * sizeof(float);  // output layer
        training_bytes += encoder_samples * sizeof(int32_t);          // shuffled row IDs
        training_bytes += std::max(dim, hidden) * sizeof(float);      // LayerNorm scratch

        // Gathered inputs, targets, predictions and output gradients.
        training_bytes += batch_size_ * (dim + 3 * encoder_docs) * sizeof(float);
        // Three forward activations and two backward intermediates for each feature layer.
        training_bytes += layers * hidden * 5 * batch_size_ * sizeof(float);
        // Input gradients for each feature layer and the output layer.
        training_bytes += batch_size_ * (dim + layers * hidden) * sizeof(float);

        // Only the feature extractor survives training. An independent fit sample replaces the encoder sample.
        size_t fit_bytes = offsets_bytes + extractor_params * sizeof(float);
        fit_bytes += fit_samples * dim * sizeof(float);
        if (!stream_fit_labels) {
            fit_bytes += fit_samples * num_docs * sizeof(float);  // cached labels
        }

        // The feature matrix is larger than the temporary row IDs used to draw an independent fit sample.
        fit_bytes += fit_samples * hidden * sizeof(float);  // extracted features Z
        // Linear, LayerNorm and GELU outputs are released after feature extraction.
        const size_t extraction_bytes = fit_bytes + fit_samples * 3 * hidden * sizeof(float);

        fit_bytes += hidden * hidden * sizeof(float);          // Gram matrix, factored in place
        fit_bytes += num_docs * hidden * sizeof(float);        // final document weights
        fit_bytes += block_capacity * hidden * sizeof(float);  // right-hand side, solved in place
        if (stream_fit_labels) {
            fit_bytes += fit_samples * block_capacity * sizeof(float);
            size_t max_scratch = 0;
            for (size_t first = 0; first < num_docs; first += block_capacity) {
                const auto block = corpus.subspan(first, std::min(block_capacity, num_docs - first) + 1);
                max_scratch =
                    std::max(max_scratch, LabelScratchBytes(block, kFitChunkVecs, fit_samples, label_workers, is_l2_));
            }
            fit_bytes += max_scratch;
        }

        return std::max({sampling_bytes, label_generation_bytes, training_bytes, extraction_bytes, fit_bytes});
    }

    std::vector<float>
    TrainEncoder(const float* samples, int num_samples, const float* raw_data, const EmbListOffset& doc_offset,
                 const std::vector<size_t>& selected_docs, const std::vector<size_t>& selected_offsets,
                 bool stream_fit_labels, size_t label_workers) {
        // 1. Compute one MaxSim label per sampled token and encoder target document.
        const auto num_target_docs = selected_docs.empty() ? doc_offset.num_el() : selected_docs.size();
        std::vector<float> labels(static_cast<size_t>(num_samples) * num_target_docs);

        const auto label_start = std::chrono::steady_clock::now();
        if (selected_docs.empty()) {
            ComputeMaxSimLabels(samples, num_samples, raw_data, doc_offset.offset, labels.data(), label_workers);
        } else {
            // Pack the selected documents in the token order described by selected_offsets.
            std::vector<float> packed_tokens(selected_offsets.back() * original_dim_);
            for (size_t i = 0; i < selected_docs.size(); ++i) {
                const auto doc = selected_docs[i];
                const auto source_offset = doc_offset.offset[doc] * original_dim_;
                const auto packed_offset = selected_offsets[i] * original_dim_;
                const auto num_values = (selected_offsets[i + 1] - selected_offsets[i]) * original_dim_;
                std::copy_n(raw_data + source_offset, num_values, packed_tokens.data() + packed_offset);
            }

            ComputeMaxSimLabels(samples, num_samples, packed_tokens.data(), selected_offsets, labels.data(),
                                label_workers);
        }

        const auto label_end = std::chrono::steady_clock::now();
        LOG_KNOWHERE_INFO_ << "LEMUR: Computed MaxSim labels in "
                           << std::chrono::duration<double, std::milli>(label_end - label_start).count() << " ms";

        // 2. Keep the raw labels when the document fit will reuse them.
        std::vector<float> cached_fit_labels;
        if (!stream_fit_labels) {
            cached_fit_labels = labels;
        }

        // 3. Accumulate the statistics in FP64, then normalize the FP32 encoder labels in place.
        double sum = 0.0;
        for (float label : labels) {
            sum += label;
        }
        const double mean = sum / labels.size();

        double squared_deviations = 0.0;
        for (float label : labels) {
            const double diff = label - mean;
            squared_deviations += diff * diff;
        }
        const double stddev = std::sqrt(squared_deviations / labels.size());

        const float mean_for_normalization = static_cast<float>(mean);
        const float stddev_for_normalization = stddev < 1e-6 ? 1.0f : static_cast<float>(stddev);
        for (float& label : labels) {
            label = (label - mean_for_normalization) / stddev_for_normalization;
        }
        LOG_KNOWHERE_INFO_ << "LEMUR: Label normalization - mean=" << mean_for_normalization
                           << ", std=" << stddev_for_normalization;

        // 4. Train the encoder, then release its training buffers before the document fit.
        const auto train_start = std::chrono::steady_clock::now();
        // The MLP maps an original_dim_ token to final_hidden_dim_ features and predicts one label per target document.
        mlp_ = std::make_unique<SimpleMLP>(original_dim_, static_cast<int>(num_target_docs), hidden_dim_,
                                           final_hidden_dim_, num_layers_, seed_);
        const float final_loss =
            mlp_->Train(samples, labels.data(), num_samples, num_epochs_, batch_size_, learning_rate_);
        mlp_->ReleaseTrainingBuffers();

        const auto train_end = std::chrono::steady_clock::now();
        LOG_KNOWHERE_INFO_ << "LEMUR: MLP training completed in "
                           << std::chrono::duration<double, std::milli>(train_end - train_start).count()
                           << " ms, final_loss=" << final_loss;

        return cached_fit_labels;
    }

    /**
     * @brief Compute MaxSim labels for training (chunk-parallel, fused sgemm+reduce).
     *
     * For each sample vector v and each document d:
     *   label[v, d] = MaxSim(v, d) = max over all tokens t in d: IP(v, t)
     *
     * Splits raw_data into doc-aligned chunks. Each thread pool task computes a small
     * sgemm for its chunk and immediately reduces to MaxSim, avoiding a massive
     * intermediate IP matrix.
     */
    void
    ComputeMaxSimLabels(const float* samples, int32_t num_samples, const float* raw_data,
                        std::span<const size_t> offsets, float* labels, size_t label_workers,
                        size_t target_chunk_vecs = kTargetChunkVecs) const {
        ScopedBLASThreads blas_guard(1);

        auto pool = ThreadPool::GetGlobalSearchThreadPool();
        const size_t num_docs = offsets.size() - 1;
        const size_t first_vector = offsets.front();
        const size_t total_vecs = offsets.back() - first_vector;

        // For L2 metric: score = 2*IP(v,t) - ||t||^2, take max over tokens
        // (equivalent to min L2, since ||v||^2 is constant per sample and cancels in z-score normalization)
        std::vector<float> token_sq_norms;
        if (is_l2_) {
            token_sq_norms.resize(total_vecs);
            for (size_t i = 0; i < total_vecs; ++i) {
                const float* vec = raw_data + (first_vector + i) * original_dim_;
                float norm = 0.0f;
                for (int32_t d = 0; d < original_dim_; ++d) {
                    norm += vec[d] * vec[d];
                }
                token_sq_norms[i] = norm;
            }
        }

        // Empty document lists have no MaxSim training target. Leave their labels at zero.
        std::fill_n(labels, static_cast<size_t>(num_samples) * num_docs, 0.0f);

        // Each worker allocates one FP32 score tile for its document-aligned chunk and current sample batch.
        const auto chunks = MakeLabelChunks(offsets, target_chunk_vecs);
        std::vector<folly::Future<folly::Unit>> futs;
        const size_t workers = std::min(chunks.size(), label_workers);
        futs.reserve(workers);
        for (int32_t sample_start = 0; sample_start < num_samples; sample_start += kLabelBatchSize) {
            int32_t sample_end = std::min(sample_start + kLabelBatchSize, num_samples);
            int32_t batch_samples = sample_end - sample_start;
            const float* batch_samples_data = samples + static_cast<size_t>(sample_start) * original_dim_;

            const auto compute_chunk = [&](const LabelChunk& chunk) {
                const auto chunk_vecs = static_cast<int>(chunk.vec_end - chunk.vec_start);

                // sgemm computes IP: (batch_samples, dim) × (dim, chunk_vecs)
                std::vector<float> local_ips(static_cast<size_t>(batch_samples) * chunk_vecs);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, batch_samples, chunk_vecs, original_dim_, 1.0f,
                            batch_samples_data, original_dim_, raw_data + chunk.vec_start * original_dim_,
                            original_dim_, 0.0f, local_ips.data(), chunk_vecs);

                // For L2: convert IP to negative L2 score: 2*IP - ||t||^2
                if (is_l2_) {
                    for (int32_t s = 0; s < batch_samples; ++s) {
                        float* ip_row = local_ips.data() + static_cast<size_t>(s) * chunk_vecs;
                        for (int v = 0; v < chunk_vecs; ++v) {
                            ip_row[v] = 2.0f * ip_row[v] - token_sq_norms[chunk.vec_start - first_vector + v];
                        }
                    }
                }

                // Immediate reduce: MaxSim per doc within this chunk
                for (int32_t s = 0; s < batch_samples; ++s) {
                    const float* ip_row = local_ips.data() + static_cast<size_t>(s) * chunk_vecs;
                    float* label_row = labels + (sample_start + s) * num_docs;

                    for (size_t d = chunk.doc_start; d < chunk.doc_end; ++d) {
                        size_t doc_vec_start = offsets[d] - chunk.vec_start;
                        size_t doc_vec_end = offsets[d + 1] - chunk.vec_start;
                        if (doc_vec_end > doc_vec_start) {
                            label_row[d] = FindMax(ip_row + doc_vec_start, doc_vec_end - doc_vec_start);
                        }
                    }
                }
            };

            // One task per admitted worker. Each score tile is released before that worker starts its next chunk.
            futs.clear();
            // A submission or worker can fail while other tasks still borrow this batch's buffers.
            auto join_on_error = folly::makeGuard([&] {
                for (auto& future : futs) {
                    future.wait();
                }
            });
            for (size_t worker = 0; worker < workers; ++worker) {
                futs.emplace_back(pool->push([&, worker] {
                    for (size_t i = worker; i < chunks.size(); i += workers) {
                        compute_chunk(chunks[i]);
                    }
                }));
            }
            for (auto& future : futs) {
                future.wait().value();
            }
            join_on_error.dismiss();
        }
    }

 private:
    // Config
    int32_t hidden_dim_ = 256;
    int32_t final_hidden_dim_ = 256;
    int32_t num_layers_ = 2;
    int32_t num_train_samples_ = 10000;
    int32_t num_epochs_ = 50;
    int32_t batch_size_ = 64;
    float learning_rate_ = 0.001f;
    int32_t seed_ = 42;

    int32_t original_dim_ = 0;
    int64_t num_docs_ = 0;
    bool is_l2_ = false;

    // MLP model
    std::unique_ptr<SimpleMLP> mlp_;

    // Storage for reranking
    std::shared_ptr<EmbListOffset> emb_list_offset_;
};

EmbListStrategyPtr
CreateLemurEmbListStrategy() {
    return std::make_unique<LemurEmbListStrategy>();
}

}  // namespace knowhere
