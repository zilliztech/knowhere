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

#ifndef IVF_CONFIG_H
#define IVF_CONFIG_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "knowhere/config.h"
#include "knowhere/tolower.h"
#include "simd/hook.h"

namespace knowhere {
// Physics-based gating thresholds for faiss::SuperKMeans coarse quantizer
// training, calibrated across x86_64 (AVX-512) and ARM64 (Neoverse-V2 SVE2)
// over 13 dimensions (32..3072), 6 real datasets, niter=10/25, and
// omp=1/2/4/8 with single-threaded OpenBLAS (OPENBLAS_NUM_THREADS=1):
// 1. Hard dimension floor: SuperKMeans requires dim >= 2 * d_prime_min (32).
// 2. Work floor: BLAS-backed faiss::Clustering runs single-threaded SGEMM,
//    whereas SuperKMeans parallelizes ADSampling pruning across OpenMP
//    threads. SuperKMeans only amortizes its setup/pruning overhead when
//    dim * nlist * clamp(omp_threads, 1, 8) >= 1M (1024 * 1024).
// 3. Dense rotation amortization: faiss::SuperKMeans only uses O(n d log d)
//    HadamardRotation when (spherical && is_pow2(dim)); all L2 and
//    non-power-of-two spherical workloads run single-threaded O(n d^2 + d^3)
//    dense RandomRotationMatrix, requiring nlist * niter >= 2.5 * dim
//    (i.e. 2 * nlist * niter >= 5 * dim) to break even.
inline constexpr int64_t kSuperKMeansMinDim = 32;
inline constexpr int64_t kSuperKMeansWorkThreshold = 1024 * 1024;
inline constexpr int64_t kSuperKMeansMaxEffThreads = 8;
inline constexpr int64_t kSuperKMeansRotNlistNiterFactor = 2;
inline constexpr int64_t kSuperKMeansRotDimFactor = 5;

inline bool
ShouldUseSuperKMeans(bool enabled, int64_t dim, size_t nlist, bool spherical, int niter, int omp_threads) {
    if (!enabled || dim < kSuperKMeansMinDim || nlist == 0 || niter <= 0) {
        return false;
    }
    const int64_t eff_threads = std::clamp<int64_t>(omp_threads, 1, kSuperKMeansMaxEffThreads);
    if (dim < kSuperKMeansWorkThreshold) {
        const int64_t work_per_list = dim * eff_threads;
        const auto min_nlist_work =
            static_cast<size_t>((kSuperKMeansWorkThreshold + work_per_list - 1) / work_per_list);
        if (nlist < min_nlist_work) {
            return false;
        }
    }
    const bool fast_hadamard = spherical && ((dim & (dim - 1)) == 0);
    if (fast_hadamard) {
        return true;
    }
    const uint64_t dim_u64 = static_cast<uint64_t>(dim);
    const uint64_t rot_denom = static_cast<uint64_t>(kSuperKMeansRotNlistNiterFactor) * static_cast<uint64_t>(niter);
    const uint64_t quot = dim_u64 / rot_denom;
    const uint64_t rem = dim_u64 % rot_denom;
    if (quot > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(kSuperKMeansRotDimFactor)) {
        return false;
    }
    const uint64_t scaled_quot = quot * static_cast<uint64_t>(kSuperKMeansRotDimFactor);
    const uint64_t extra = (rem * static_cast<uint64_t>(kSuperKMeansRotDimFactor) + rot_denom - 1) / rot_denom;
    if (scaled_quot > std::numeric_limits<uint64_t>::max() - extra) {
        return false;
    }
    return static_cast<uint64_t>(nlist) >= scaled_quot + extra;
}

class IvfConfig : public BaseConfig {
 public:
    CFG_INT nlist;
    CFG_INT nprobe;
    CFG_BOOL use_elkan;
    CFG_BOOL use_super_kmeans;
    CFG_BOOL ensure_topk_full;  // internal config, used for temp index
    CFG_INT max_empty_result_buckets;
    KNOWHERE_DECLARE_CONFIG(IvfConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(nlist)
            .description("number of inverted lists.")
            .set_default(128)
            .for_train()
            .set_range(1, 65536);
        KNOWHERE_CONFIG_DECLARE_FIELD(nprobe)
            .set_default(8)
            .description("number of probes at query time.")
            .for_search()
            .for_range_search()
            .for_iterator()
            .set_range(1, 65536);
        KNOWHERE_CONFIG_DECLARE_FIELD(use_elkan)
            .set_default(true)
            .description("whether to use elkan algorithm")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(use_super_kmeans)
            .set_default(true)
            .description(
                "use SuperKMeans for coarse quantizer training when workload meets the cost model "
                "(dim >= 32, dim * nlist * min(omp_threads, 8) >= 1M, and either spherical power-of-two dim "
                "or 2 * nlist * niter >= 5 * dim); otherwise fall back to Clustering")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(ensure_topk_full)
            .set_default(true)
            .description("whether to make sure topk results full")
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(max_empty_result_buckets)
            .set_default(2)
            .description(
                "the maximum of continuous buckets with empty result; 0 disables the heuristic and scans all nprobe "
                "lists")
            .for_range_search()
            .set_range(0, 65536);
    }
};

inline bool
WhetherAcceptableRefineType(const std::string& refine_type) {
    // 'flat' is identical to 'fp32'
    std::vector<std::string> allowed_list = {"sq6", "sq8", "fp16", "bf16", "fp32", "flat"};
    std::string refine_type_tolower = str_to_lower(refine_type);

    for (const auto& allowed : allowed_list) {
        if (refine_type_tolower == allowed) {
            return true;
        }
    }

    return false;
}

inline bool
WhetherAcceptableSQType(const std::string& sq_type) {
    std::vector<std::string> allowed_list = {"sq4", "sq6", "sq8"};
    std::string sq_type_tolower = str_to_lower(sq_type);

    for (const auto& allowed : allowed_list) {
        if (sq_type_tolower == allowed) {
            return true;
        }
    }

    return false;
}

class IvfFlatConfig : public IvfConfig {};

class IvfFlatCcConfig : public IvfFlatConfig {
 public:
    CFG_INT ssize;
    KNOWHERE_DECLARE_CONFIG(IvfFlatCcConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(ssize)
            .description("segment size")
            .set_default(48)
            .for_train()
            .set_range(32, 2048);
    }
};

class IvfPqConfig : public IvfConfig {
 public:
    CFG_INT m;
    CFG_INT nbits;

    // whether an index is built with a refine support
    CFG_BOOL refine;
    // undefined value leads to a search without a refine
    CFG_FLOAT refine_k;
    // type of refine
    CFG_STRING refine_type;
    KNOWHERE_DECLARE_CONFIG(IvfPqConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(m).description("m").for_train().set_range(1, 65536);
        // FAISS rejects nbits > 24, because it is not practical
        KNOWHERE_CONFIG_DECLARE_FIELD(nbits).description("nbits").set_default(8).for_train().set_range(1, 24);
        KNOWHERE_CONFIG_DECLARE_FIELD(refine)
            .description("whether the refine is used during the train")
            .set_default(false)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_k)
            .description("refine k")
            .set_default(1)
            .set_range(1, std::numeric_limits<CFG_FLOAT::value_type>::max())
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_type)
            .description("the type of a refine index")
            .allow_empty_without_default()
            .for_train()
            .for_static();
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        switch (param_type) {
            case PARAM_TYPE::TRAIN: {
                if (dim.has_value() && m.has_value()) {
                    int vec_dim = dim.value();
                    int param_m = m.value();
                    if (vec_dim % param_m != 0) {
                        std::string msg =
                            "The dimension of a vector (dim) should be a multiple of the number of subquantizers "
                            "(m). Dimension: " +
                            std::to_string(vec_dim) + ", m: " + std::to_string(param_m);
                        return HandleError(err_msg, msg, Status::invalid_args);
                    }
                }
            }
            default:
                break;
        }

        // check our parameters
        if (param_type == PARAM_TYPE::TRAIN) {
            // check refine
            if (refine_type.has_value()) {
                if (!WhetherAcceptableRefineType(refine_type.value())) {
                    std::string msg = "invalid refine type : " + refine_type.value() +
                                      ", optional types are [sq6, sq8, fp16, bf16, fp32, flat]";
                    return HandleError(err_msg, msg, Status::invalid_args);
                }
            }
        }
        return Status::success;
    }
};

class ScannConfig : public IvfFlatConfig {
 public:
    CFG_INT reorder_k;
    CFG_BOOL with_raw_data;
    CFG_INT sub_dim;
    CFG_BOOL ensure_topk_full;
    KNOWHERE_DECLARE_CONFIG(ScannConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(reorder_k)
            .description("reorder k used for refining")
            .allow_empty_without_default()
            .set_range(1, std::numeric_limits<CFG_INT::value_type>::max())
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(with_raw_data)
            .description("with raw data in index")
            .set_default(true)
            .for_static()
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(sub_dim)
            .description("sub dim of each sub dimension space")
            .set_default(2)
            .for_train()
            .set_range(1, 65536);
        KNOWHERE_CONFIG_DECLARE_FIELD(ensure_topk_full)
            .set_default(false)
            .description("whether to make sure topk results full")
            .for_search();
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        switch (param_type) {
            case PARAM_TYPE::TRAIN: {
                // TODO: handle vec_dim % vec_sub_dim != 0 with scann
                if (dim.has_value()) {
                    int vec_dim = dim.value();
                    int vec_sub_dim = sub_dim.value();
                    if (vec_dim % vec_sub_dim != 0) {
                        std::string msg =
                            "The dimension of a vector (dim) should be a multiple of sub_dim. Dimension:" +
                            std::to_string(vec_dim) + ", sub_dim:" + std::to_string(vec_sub_dim);
                        return HandleError(err_msg, msg, Status::invalid_args);
                    }
                }
            }
            case PARAM_TYPE::SEARCH: {
                if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
                    LOG_KNOWHERE_ERROR_ << "SCANN index is not supported on the current CPU model, avx2 support is "
                                           "needed for x86 arch.";
                    return Status::invalid_instruction_set;
                }
                if (!reorder_k.has_value()) {
                    reorder_k = k.value();
                } else if (reorder_k.value() < k.value()) {
                    if (!err_msg) {
                        err_msg = new std::string();
                    }
                    std::string msg = "reorder_k(" + std::to_string(reorder_k.value()) + ") should be larger than k(" +
                                      std::to_string(k.value()) + ")";
                    return HandleError(err_msg, msg, Status::out_of_range_in_json);
                }
                break;
            }
            default: {
                if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
                    std::string msg =
                        "SCANN index is not supported on the current CPU model, avx2 support is "
                        "needed for x86 arch.";
                    return HandleError(err_msg, msg, Status::invalid_instruction_set);
                }
                break;
            }
        }
        return Status::success;
    }
};

class IvfSqConfig : public IvfConfig {
 public:
    CFG_STRING sq_type;

    // whether an index is built with a refine support
    CFG_BOOL refine;
    // undefined value leads to a search without a refine
    CFG_FLOAT refine_k;
    // type of refine
    CFG_STRING refine_type;
    KNOWHERE_DECLARE_CONFIG(IvfSqConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(sq_type)
            .description("the type of sq")
            .set_default("SQ8")
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine)
            .description("whether the refine is used during the train")
            .set_default(false)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_k)
            .description("refine k")
            .set_default(1)
            .set_range(1, std::numeric_limits<CFG_FLOAT::value_type>::max())
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_type)
            .description("the type of a refine index")
            .allow_empty_without_default()
            .for_train()
            .for_static();
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        // check the base class
        const auto base_status = IvfConfig::CheckAndAdjust(param_type, err_msg);
        if (base_status != Status::success) {
            return base_status;
        }

        // check our parameters
        if (param_type == PARAM_TYPE::TRAIN) {
            // check sq_type
            if (sq_type.has_value()) {
                if (!WhetherAcceptableSQType(sq_type.value())) {
                    std::string msg = "invalid sq_type : " + sq_type.value() + ", optional types are [sq4, sq6, sq8]";
                    return HandleError(err_msg, msg, Status::invalid_args);
                }
            }

            // check refine
            if (refine_type.has_value()) {
                if (!WhetherAcceptableRefineType(refine_type.value())) {
                    std::string msg = "invalid refine type : " + refine_type.value() +
                                      ", optional types are [sq6, sq8, fp16, bf16, fp32, flat]";
                    return HandleError(err_msg, msg, Status::invalid_args);
                }
            }
        }
        return Status::success;
    }
};

class IvfBinConfig : public IvfConfig {
 public:
    KNOWHERE_DECLARE_CONFIG(IvfBinConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(use_super_kmeans)
            .set_default(false)
            .description("not applicable to Binary IVF; binary coarse quantizer training uses Clustering")
            .for_train();
    }

 private:
    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        if (param_type == PARAM_TYPE::TRAIN) {
            constexpr std::array<std::string_view, 2> legal_metric_list{"HAMMING", "JACCARD"};
            std::string metric = metric_type.value();
            if (std::find(legal_metric_list.begin(), legal_metric_list.end(), metric) == legal_metric_list.end()) {
                std::string msg = "metric type " + metric + " not found or not supported, supported: [HAMMING JACCARD]";
                return HandleError(err_msg, msg, Status::invalid_metric_type);
            }
        }
        return Status::success;
    }
};

class IvfSqCcConfig : public IvfFlatCcConfig {
 public:
    // user can use code size to control ivf_sq_cc quntizer type
    CFG_INT code_size;
    // IVF_SQ_CC holds all vectors in file when raw_data_store_prefix has value;
    // cc index is a just-in-time index, raw data is avaliable after training if raw_data_store_prefix has value.
    // ivf sq cc index will not keep raw data after using binaryset to create a new ivf sq cc index.
    CFG_STRING raw_data_store_prefix;
    KNOWHERE_DECLARE_CONFIG(IvfSqCcConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(code_size)
            .set_default(8)
            .description("code size, range in [4, 6, 8 and 16]")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(raw_data_store_prefix)
            .description("Raw data will be set in this prefix path")
            .for_train()
            .for_static()
            .allow_empty_without_default();
    };
    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        if (param_type == PARAM_TYPE::TRAIN) {
            auto code_size_v = code_size.value();
            auto legal_code_size_list = std::vector<int>{4, 6, 8, 16};
            if (std::find(legal_code_size_list.begin(), legal_code_size_list.end(), code_size_v) ==
                legal_code_size_list.end()) {
                std::string msg =
                    "compress a vector into (code_size * dim)/8 bytes, code size value should be in 4, 6, 8 and 16";
                return HandleError(err_msg, msg, Status::invalid_value_in_json);
            }
        }
        return Status::success;
    }
};

class IvfRaBitQConfig : public IvfConfig {
 public:
    // whether an index is built with a refine support
    CFG_BOOL refine;
    // undefined value leads to a search without a refine
    CFG_FLOAT refine_k;
    // type of refine
    CFG_STRING refine_type;

    // Number of bits per database vector dimension. Baseline RaBitQ accepts
    // 1-bit sign codes and 2..9-bit multi-bit codes.
    CFG_INT rbq_bits;
    // the value `0` means that the query won't be quantized and will
    //   be processed as is.
    CFG_INT rbq_bits_query;
    KNOWHERE_DECLARE_CONFIG(IvfRaBitQConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(rbq_bits)
            .description("rbq_bits")
            .set_default(1)
            .set_range(1, 9)
            .for_train()
            .for_static()
            .for_range_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(rbq_bits_query)
            .description("rbq_bits_query")
            .set_default(0)
            .set_range(0, 8)
            .for_search()
            .for_range_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine)
            .description("whether the refine is used during the train")
            .set_default(false)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_k)
            .description("refine k")
            .set_default(1)
            .set_range(1, std::numeric_limits<CFG_FLOAT::value_type>::max())
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_type)
            .description("the type of a refine index")
            .allow_empty_without_default()
            .for_train()
            .for_static();
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        // check the base class
        const auto base_status = IvfConfig::CheckAndAdjust(param_type, err_msg);
        if (base_status != Status::success) {
            return base_status;
        }

        // check our parameters
        if (param_type == PARAM_TYPE::TRAIN) {
            // check refine
            if (refine_type.has_value()) {
                if (!WhetherAcceptableRefineType(refine_type.value())) {
                    std::string msg = "invalid refine type : " + refine_type.value() +
                                      ", optional types are [sq6, sq8, fp16, bf16, fp32, flat]";
                    return HandleError(err_msg, msg, Status::invalid_args);
                }
            }
        }
        return Status::success;
    }
};

// Config for the dedicated FastScan IVFRaBitQ index type.
// FastScan is intentionally modeled as a separate index family because it has
// different backend types, IO, and feature support from the legacy IVFRaBitQ
// path.
//
// Current limitations in this wrapper:
//   - always uses index-level qb=8
//   - supports flat/fp32 refine only
//   - does not support iterators
class IvfRaBitQFastScanConfig : public IvfConfig {
 public:
    CFG_BOOL refine;
    CFG_FLOAT refine_k;
    CFG_STRING refine_type;

    // Declared so that passing rbq_bits_query > 0 is caught and rejected
    // rather than silently ignored. FastScan always uses qb=8 internally.
    CFG_INT rbq_bits_query;
    KNOWHERE_DECLARE_CONFIG(IvfRaBitQFastScanConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(rbq_bits_query)
            .description("not supported on IVF_RABITQ_FASTSCAN; must be 0 or omitted")
            .set_default(0)
            .set_range(0, 8)
            .for_search()
            .for_range_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine)
            .description("whether the refine is used during the train")
            .set_default(false)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_k)
            .description("refine k")
            .set_default(1)
            .set_range(1, std::numeric_limits<CFG_FLOAT::value_type>::max())
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_type)
            .description("the type of a refine index")
            .allow_empty_without_default()
            .for_train()
            .for_static();
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        const auto base_status = IvfConfig::CheckAndAdjust(param_type, err_msg);
        if (base_status != Status::success) {
            return base_status;
        }

        if (param_type == PARAM_TYPE::SEARCH || param_type == PARAM_TYPE::RANGE_SEARCH) {
            if (rbq_bits_query.value_or(0) > 0) {
                return HandleError(err_msg,
                                   "rbq_bits_query > 0 is not supported on IVF_RABITQ_FASTSCAN "
                                   "(FastScan always uses index-level qb=8)",
                                   Status::invalid_args);
            }
        }

        if (param_type == PARAM_TYPE::TRAIN) {
            // Only flat/fp32 refine is supported.
            if (refine.value_or(false) && refine_type.has_value()) {
                std::string rt = str_to_lower(refine_type.value());
                if (rt != "fp32" && rt != "flat") {
                    return HandleError(
                        err_msg, "IVF_RABITQ_FASTSCAN only supports refine_type=flat/fp32, got: " + refine_type.value(),
                        Status::invalid_args);
                }
            }
        }
        return Status::success;
    }
};

// Config for IVF_TIEREDQ: an IVF index whose lists hold TieredQ codes (thirdparty/tieredq).
// The codec's budget is tq_bits per dimension (fractional budgets allowed), with optional IndexRefine rescoring.
class IvfTieredQConfig : public IvfConfig {
 public:
    CFG_FLOAT tq_bits;
    CFG_INT tq_manifolds;

    // whether an index is built with a refine support
    CFG_BOOL refine;
    // undefined value leads to a search without a refine
    CFG_FLOAT refine_k;
    // type of refine
    CFG_STRING refine_type;
    KNOWHERE_DECLARE_CONFIG(IvfTieredQConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(tq_bits)
            .description("TieredQ code bits per dimension")
            .set_default(1.0f)
            .set_range(0.0f, 8.0f, false, true)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(tq_manifolds)
            .description("TieredQ local PCA manifolds: 0 automatic, 1 one global PCA, 2-16 fixed")
            .set_default(0)
            .set_range(0, 16)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine)
            .description("whether the refine is used during the train")
            .set_default(false)
            .for_train()
            .for_static();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_k)
            .description("refine k")
            .set_default(1)
            .set_range(1, std::numeric_limits<CFG_FLOAT::value_type>::max())
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(refine_type)
            .description("the type of a refine index")
            .allow_empty_without_default()
            .for_train()
            .for_static();
    }

    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* err_msg) override {
        const auto base_status = IvfConfig::CheckAndAdjust(param_type, err_msg);
        if (base_status != Status::success) {
            return base_status;
        }

        if (param_type == PARAM_TYPE::TRAIN) {
            if (refine_type.has_value()) {
                if (!WhetherAcceptableRefineType(refine_type.value())) {
                    std::string msg = "invalid refine type : " + refine_type.value() +
                                      ", optional types are [sq6, sq8, fp16, bf16, fp32, flat]";
                    return HandleError(err_msg, msg, Status::invalid_args);
                }
            }
        }
        return Status::success;
    }
};

}  // namespace knowhere

#endif /* IVF_CONFIG_H */
