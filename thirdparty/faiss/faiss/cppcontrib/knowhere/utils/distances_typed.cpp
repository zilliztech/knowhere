// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License. You may obtain a copy of
// the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations under
// the License

#include <algorithm>
#include <cfloat>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/cppcontrib/knowhere/impl/ResultHandler.h>
#include <faiss/cppcontrib/knowhere/utils/distances.h>
#include <faiss/cppcontrib/knowhere/utils/distances_if.h>
#include <faiss/cppcontrib/knowhere/utils/distances_typed.h>
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/operands.h"
#include "simd/hook.h"



namespace faiss::cppcontrib::knowhere {

namespace {
template <typename DataType, class BlockResultHandler, class IDSelector>
void exhaustive_inner_product_impl_typed(
        const DataType* __restrict x,
        const DataType* __restrict y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const IDSelector& selector) {
    using SingleResultHandler =
            typename BlockResultHandler::SingleResultHandler;

    SingleResultHandler resi(res);
    for (int64_t i = 0; i < nx; i++) {
        const DataType* x_i = x + i * d;
        resi.begin(i);

        // the lambda that applies a filtered element.
        auto apply = [&resi](const float ip, const idx_t j) {
            resi.add_result(ip, j);
        };
        if constexpr (std::is_same_v<IDSelector, IDSelectorArray>) {
            auto filter = [&selector, ny](const size_t pos) {
                return selector.ids[pos] >= 0 &&
                        static_cast<size_t>(selector.ids[pos]) < ny;
            };
            auto apply_by_idx = [&apply, &selector](
                                        const float ip, const size_t pos) {
                apply(ip, selector.ids[pos]);
            };
            if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
                fp16_vec_inner_products_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
                bf16_vec_inner_products_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
                int8_vec_inner_products_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            }
        } else {
            // the lambda that filters acceptable elements.
            auto filter = [&selector](const size_t j) {
                return selector.is_member(j);
            };
            if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
                fp16_vec_inner_products_ny_if(x_i, y, d, ny, filter, apply);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
                bf16_vec_inner_products_ny_if(x_i, y, d, ny, filter, apply);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
                int8_vec_inner_products_ny_if(x_i, y, d, ny, filter, apply);
            }
        }
        resi.end();
    }
}

template <typename DataType, class BlockResultHandler, class IDSelector>
void exhaustive_L2sqr_seq_impl_typed(
        const DataType* __restrict x,
        const DataType* __restrict y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const IDSelector& selector) {
    using SingleResultHandler =
            typename BlockResultHandler::SingleResultHandler;

    SingleResultHandler resi(res);
    for (int64_t i = 0; i < nx; i++) {
        const DataType* x_i = x + i * d;
        resi.begin(i);

        // the lambda that applies a filtered element.
        auto apply = [&resi](const float ip, const idx_t j) {
            resi.add_result(ip, j);
        };
        if constexpr (std::is_same_v<IDSelector, IDSelectorArray>) {
            auto filter = [&selector, ny](const size_t pos) {
                return selector.ids[pos] >= 0 &&
                        static_cast<size_t>(selector.ids[pos]) < ny;
            };
            auto apply_by_idx = [&apply, &selector](
                                        const float dis, const size_t pos) {
                apply(dis, selector.ids[pos]);
            };
            if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
                fp16_vec_L2sqr_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
                bf16_vec_L2sqr_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
                int8_vec_L2sqr_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            }
        } else {
            // the lambda that filters acceptable elements.
            auto filter = [&selector](const size_t j) {
                return selector.is_member(j);
            };
            if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
                fp16_vec_L2sqr_ny_if(x_i, y, d, ny, filter, apply);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
                bf16_vec_L2sqr_ny_if(x_i, y, d, ny, filter, apply);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
                int8_vec_L2sqr_ny_if(x_i, y, d, ny, filter, apply);
            }
        }
        resi.end();
    }
}

template <typename DataType, class BlockResultHandler, class IDSelector>
void exhaustive_cosine_seq_impl_typed(
        const DataType* __restrict x,
        const DataType* __restrict y,
        const float* __restrict y_inv_norms,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const IDSelector& selector) {
    using SingleResultHandler =
            typename BlockResultHandler::SingleResultHandler;
    typedef float (*NormComputer)(const DataType*, size_t);
    NormComputer norm_computer;
    if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
        norm_computer = fp16_vec_norm_L2sqr;
    } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
        norm_computer = bf16_vec_norm_L2sqr;
    } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
        norm_computer = int8_vec_norm_L2sqr;
    }
    SingleResultHandler resi(res);
    for (int64_t i = 0; i < nx; i++) {
        const DataType* x_i = x + i * d;
        // distance div x_norm before pushing into the heap
        auto x_inv_norm = sqrtf(norm_computer(x_i, d));
        x_inv_norm = (x_inv_norm == 0.0f) ? 1.0f : 1.0f / x_inv_norm;
        auto apply = [&resi, x_inv_norm, y, y_inv_norms, d, norm_computer](
                             const float ip, const idx_t j) {
            float y_inv_norm = (y_inv_norms != nullptr)
                    ? y_inv_norms[j]
                    : 1.0f / std::max(sqrtf(norm_computer(y + j * d, d)), FLT_MIN);

            resi.add_result(ip * (x_inv_norm * y_inv_norm), j);
        };
        resi.begin(i);
        // the lambda that applies a filtered element
        if constexpr (std::is_same_v<IDSelector, IDSelectorArray>) {
            auto filter = [&selector, ny](const size_t pos) {
                return selector.ids[pos] >= 0 &&
                        static_cast<size_t>(selector.ids[pos]) < ny;
            };
            auto apply_by_idx = [&apply, &selector](
                                        const float ip, const size_t pos) {
                apply(ip, selector.ids[pos]);
            };
            if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
                fp16_vec_inner_products_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
                bf16_vec_inner_products_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
                int8_vec_inner_products_ny_by_idx_if(
                        x_i, y, selector.ids, d, selector.n, filter, apply_by_idx);
            }
        } else {
            // the lambda that filters acceptable elements.
            auto filter = [&selector](const size_t j) {
                return selector.is_member(j);
            };
            if constexpr (std::is_same_v<DataType, ::knowhere::fp16>) {
                fp16_vec_inner_products_ny_if(x_i, y, d, ny, filter, apply);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::bf16>) {
                bf16_vec_inner_products_ny_if(x_i, y, d, ny, filter, apply);
            } else if constexpr (std::is_same_v<DataType, ::knowhere::int8>) {
                int8_vec_inner_products_ny_if(x_i, y, d, ny, filter, apply);
            }
        }
        resi.end();
    }
}
} // namespace

template <typename DataType>
void knn_inner_product_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const IDSelector* sel) {
    int64_t imin = 0;
    if (auto selr = dynamic_cast<const IDSelectorRange*>(sel)) {
        imin = std::max(selr->imin, int64_t(0));
        int64_t imax = std::min(selr->imax, int64_t(ny));
        ny = imax - imin;
        y += d * imin;
        sel = nullptr;
    }
    if (k < distance_compute_min_k_reservoir) {
        HeapBlockResultHandler<CMin<float, int64_t>> res(nx, vals, ids, k);
        if (const auto* sel_bs =
                    dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
            exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel_bs);
        } else if (const auto* sel_arr =
                           dynamic_cast<const IDSelectorArray*>(sel)) {
            exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel_arr);
        } else if (sel == nullptr) {
            exhaustive_inner_product_impl_typed(
                    x, y, d, nx, ny, res, IDSelectorAll());
        } else {
            exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel);
        }
    } else {
        ReservoirBlockResultHandler<CMin<float, int64_t>> res(nx, vals, ids, k);
        if (const auto* sel_bs =
                    dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
            exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel_bs);
        } else if (const auto* sel_arr =
                           dynamic_cast<const IDSelectorArray*>(sel)) {
            exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel_arr);
        } else if (sel == nullptr) {
            exhaustive_inner_product_impl_typed(
                    x, y, d, nx, ny, res, IDSelectorAll());
        } else {
            exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel);
        }
    }

    if (imin != 0) {
        for (size_t i = 0; i < nx * k; i++) {
            if (ids[i] >= 0) {
                ids[i] += imin;
            }
        }
    }
    return;
}

template <typename DataType>
void all_inner_product_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        std::vector<::knowhere::DistId>& output,
        const IDSelector* sel) {
    size_t n = nx * ny;
    const std::pair<int64_t, float> sentinel{-1, CMax<float, int64_t>::neutral()};
    std::vector<std::pair<int64_t, float>> pairs(n, sentinel);
    CollectAllResultHandler<CMax<float, int64_t>> res(nx, ny, pairs.data());
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_inner_product_impl_typed(
                x, y, d, nx, ny, res, IDSelectorAll());
    } else {
        exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel);
    }
    pairs_to_distids(pairs.data(), output, n);
}

template <typename DataType>
void all_inner_product_distances_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        float* output,
        const IDSelector* sel) {
    CollectAllDistancesHandler<CMax<float, int64_t>> res(nx, ny, output);
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_inner_product_impl_typed(
                x, y, d, nx, ny, res, IDSelectorAll());
    } else {
        exhaustive_inner_product_impl_typed(x, y, d, nx, ny, res, *sel);
    }
    return;
}

template <typename DataType>
void knn_L2sqr_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2,
        const IDSelector* sel) {
    int64_t imin = 0;
    if (auto selr = dynamic_cast<const IDSelectorRange*>(sel)) {
        imin = std::max(selr->imin, int64_t(0));
        int64_t imax = std::min(selr->imax, int64_t(ny));
        ny = imax - imin;
        y += d * imin;
        sel = nullptr;
    }
    if (k < distance_compute_min_k_reservoir) {
        HeapBlockResultHandler<CMax<float, int64_t>> res(nx, vals, ids, k);
        if (const auto* sel_bs =
                    dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
            exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel_bs);
        } else if (const auto* sel_arr =
                           dynamic_cast<const IDSelectorArray*>(sel)) {
            exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel_arr);
        } else if (sel == nullptr) {
            exhaustive_L2sqr_seq_impl_typed(
                    x, y, d, nx, ny, res, IDSelectorAll());
        } else {
            exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel);
        }
    } else {
        ReservoirBlockResultHandler<CMax<float, int64_t>> res(nx, vals, ids, k);
        if (const auto* sel_bs =
                    dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
            exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel_bs);
        } else if (const auto* sel_arr =
                           dynamic_cast<const IDSelectorArray*>(sel)) {
            exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel_arr);
        } else if (sel == nullptr) {
            exhaustive_L2sqr_seq_impl_typed(
                    x, y, d, nx, ny, res, IDSelectorAll());
        } else {
            exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel);
        }
    }
    if (imin != 0) {
        for (size_t i = 0; i < nx * k; i++) {
            if (ids[i] >= 0) {
                ids[i] += imin;
            }
        }
    }
    return;
}

template <typename DataType>
void all_L2sqr_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        std::vector<::knowhere::DistId>& output,
        const float* y_norms,
        const IDSelector* sel) {
    size_t n = nx * ny;
    const std::pair<int64_t, float> sentinel{-1, CMax<float, int64_t>::neutral()};
    std::vector<std::pair<int64_t, float>> pairs(n, sentinel);
    CollectAllResultHandler<CMax<float, int64_t>> res(nx, ny, pairs.data());
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, IDSelectorAll());
    } else {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel);
    }
    pairs_to_distids(pairs.data(), output, n);
}

template <typename DataType>
void all_L2sqr_distances_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        float* output,
        const float* y_norms,
        const IDSelector* sel) {
    CollectAllDistancesHandler<CMax<float, int64_t>> res(nx, ny, output);
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, IDSelectorAll());
    } else {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, res, *sel);
    }
    return;
}

template <typename DataType>
void knn_cosine_typed(
        const DataType* x,
        const DataType* y,
        const float* y_inv_norms,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const IDSelector* sel) {
    int64_t imin = 0;
    if (auto selr = dynamic_cast<const IDSelectorRange*>(sel)) {
        imin = std::max(selr->imin, int64_t(0));
        int64_t imax = std::min(selr->imax, int64_t(ny));
        ny = imax - imin;
        y += d * imin;
        sel = nullptr;
    }
    if (k < distance_compute_min_k_reservoir) {
        HeapBlockResultHandler<CMin<float, int64_t>> res(nx, vals, ids, k);
        if (const auto* sel_bs =
                    dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, *sel_bs);
        } else if (const auto* sel_arr =
                           dynamic_cast<const IDSelectorArray*>(sel)) {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, *sel_arr);
        } else if (sel == nullptr) {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, IDSelectorAll());
        } else {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, *sel);
        }
    } else {
        ReservoirBlockResultHandler<CMin<float, int64_t>> res(nx, vals, ids, k);
        if (const auto* sel_bs =
                    dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, *sel_bs);
        } else if (const auto* sel_arr =
                           dynamic_cast<const IDSelectorArray*>(sel)) {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, *sel_arr);
        } else if (sel == nullptr) {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, IDSelectorAll());
        } else {
            exhaustive_cosine_seq_impl_typed(
                    x, y, y_inv_norms, d, nx, ny, res, *sel);
        }
    }
    if (imin != 0) {
        for (size_t i = 0; i < nx * k; i++) {
            if (ids[i] >= 0) {
                ids[i] += imin;
            }
        }
    }
    return;
}

template <typename DataType>
void all_cosine_typed(
        const DataType* x,
        const DataType* y,
        const float* y_inv_norms,
        size_t d,
        size_t nx,
        size_t ny,
        std::vector<::knowhere::DistId>& output,
        const IDSelector* sel) {
    size_t n = nx * ny;
    const std::pair<int64_t, float> sentinel{-1, CMax<float, int64_t>::neutral()};
    std::vector<std::pair<int64_t, float>> pairs(n, sentinel);
    CollectAllResultHandler<CMax<float, int64_t>> res(nx, ny, pairs.data());
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_cosine_seq_impl_typed(
                x, y, y_inv_norms, d, nx, ny, res, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_cosine_seq_impl_typed(
                x, y, y_inv_norms, d, nx, ny, res, IDSelectorAll());
    } else {
        exhaustive_cosine_seq_impl_typed(x, y, y_inv_norms, d, nx, ny, res, *sel);
    }
    pairs_to_distids(pairs.data(), output, n);
}

template <typename DataType>
void all_cosine_distances_typed(
        const DataType* x,
        const DataType* y,
        const float* y_inv_norms,
        size_t d,
        size_t nx,
        size_t ny,
        float* distances,
        const IDSelector* sel) {
    CollectAllDistancesHandler<CMax<float, int64_t>> res(nx, ny, distances);
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_cosine_seq_impl_typed(
                x, y, y_inv_norms, d, nx, ny, res, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_cosine_seq_impl_typed(
                x, y, y_inv_norms, d, nx, ny, res, IDSelectorAll());
    } else {
        exhaustive_cosine_seq_impl_typed(x, y, y_inv_norms, d, nx, ny, res, *sel);
    }
    return;
}

/***************************************************************************
 * Range search
 ***************************************************************************/

template <typename DataType>
void range_search_L2sqr_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        float radius,
        faiss::RangeSearchResult* res,
        const IDSelector* sel) {
    RangeSearchBlockResultHandler<CMax<float, int64_t>> resh(res, radius);
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, resh, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, resh, IDSelectorAll());
    } else {
        exhaustive_L2sqr_seq_impl_typed(x, y, d, nx, ny, resh, *sel);
    }
    return;
}

template <typename DataType>
void range_search_inner_product_typed(
        const DataType* x,
        const DataType* y,
        size_t d,
        size_t nx,
        size_t ny,
        float radius,
        faiss::RangeSearchResult* res,
        const IDSelector* sel) {
    RangeSearchBlockResultHandler<CMin<float, int64_t>> resh(res, radius);
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_inner_product_impl_typed(x, y, d, nx, ny, resh, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_inner_product_impl_typed(
                x, y, d, nx, ny, resh, IDSelectorAll());
    } else {
        exhaustive_inner_product_impl_typed(x, y, d, nx, ny, resh, *sel);
    }
    return;
}

// Knowhere-specific function
template <typename DataType>
void range_search_cosine_typed(
        const DataType* x,
        const DataType* y,
        const float* y_inv_norms,
        size_t d,
        size_t nx,
        size_t ny,
        float radius,
        faiss::RangeSearchResult* res,
        const IDSelector* sel) {
    RangeSearchBlockResultHandler<CMin<float, int64_t>> resh(res, radius);
    if (const auto* sel_bs =
                dynamic_cast<const ::knowhere::BitsetViewIDSelector*>(sel)) {
        exhaustive_cosine_seq_impl_typed(
                x, y, y_inv_norms, d, nx, ny, resh, *sel_bs);
    } else if (sel == nullptr) {
        exhaustive_cosine_seq_impl_typed(
                x, y, y_inv_norms, d, nx, ny, resh, IDSelectorAll());
    } else {
        exhaustive_cosine_seq_impl_typed(x, y, y_inv_norms, d, nx, ny, resh, *sel);
    }
    return;
}

// fp16 knn functions
template void faiss::cppcontrib::knowhere::knn_inner_product_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_inner_product_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_inner_product_distances_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::knn_L2sqr_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_L2sqr_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_L2sqr_distances_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        float*,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::knn_cosine_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        const float*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_cosine_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        const float*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_cosine_distances_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        const float*,
        size_t,
        size_t,
        size_t,
        float*,
        const IDSelector*);

// bf16 knn functions
template void faiss::cppcontrib::knowhere::knn_inner_product_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_inner_product_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_inner_product_distances_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::knn_L2sqr_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_L2sqr_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_L2sqr_distances_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        float*,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::knn_cosine_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        const float*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_cosine_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        const float*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_cosine_distances_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        const float*,
        size_t,
        size_t,
        size_t,
        float*,
        const IDSelector*);

// int8 knn functions
template void faiss::cppcontrib::knowhere::knn_inner_product_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_inner_product_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_inner_product_distances_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::knn_L2sqr_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_L2sqr_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_L2sqr_distances_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        float*,
        const float*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::knn_cosine_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        const float*,
        size_t,
        size_t,
        size_t,
        size_t,
        float*,
        int64_t*,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_cosine_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        const float*,
        size_t,
        size_t,
        size_t,
        std::vector<::knowhere::DistId>&,
        const IDSelector*);

template void faiss::cppcontrib::knowhere::all_cosine_distances_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        const float*,
        size_t,
        size_t,
        size_t,
        float*,
        const IDSelector*);

// fp16 range search functions
template void faiss::cppcontrib::knowhere::range_search_L2sqr_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

template void faiss::cppcontrib::knowhere::range_search_inner_product_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

template void faiss::cppcontrib::knowhere::range_search_cosine_typed<::knowhere::fp16>(
        const ::knowhere::fp16*,
        const ::knowhere::fp16*,
        const float*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

// bf16 range search functions
template void faiss::cppcontrib::knowhere::range_search_L2sqr_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

template void faiss::cppcontrib::knowhere::range_search_inner_product_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

template void faiss::cppcontrib::knowhere::range_search_cosine_typed<::knowhere::bf16>(
        const ::knowhere::bf16*,
        const ::knowhere::bf16*,
        const float*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

// int8 range search functions
template void faiss::cppcontrib::knowhere::range_search_L2sqr_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

template void faiss::cppcontrib::knowhere::range_search_inner_product_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

template void faiss::cppcontrib::knowhere::range_search_cosine_typed<::knowhere::int8>(
        const ::knowhere::int8*,
        const ::knowhere::int8*,
        const float*,
        size_t,
        size_t,
        size_t,
        float,
        faiss::RangeSearchResult*,
        const faiss::IDSelector*);

}

