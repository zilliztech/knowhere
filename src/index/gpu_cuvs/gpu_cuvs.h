/**
 * SPDX-FileCopyrightText: Copyright (c) 2023,NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef GPU_CUVS_H
#define GPU_CUVS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/cuvs/integration/cuvs_knowhere_config.hpp"
#include "common/cuvs/integration/cuvs_knowhere_index.hpp"
#include "common/cuvs/integration/type_mappers.hpp"
#include "common/cuvs/proto/cuvs_index_kind.hpp"
#include "index/gpu_cuvs/gpu_cuvs_brute_force_config.h"
#include "index/gpu_cuvs/gpu_cuvs_cagra_config.h"
#include "index/gpu_cuvs/gpu_cuvs_ivf_flat_config.h"
#include "index/gpu_cuvs/gpu_cuvs_ivf_pq_config.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/expected.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"

namespace knowhere {

auto static constexpr cuda_concurrent_size_per_device = std::uint32_t{4};

template <cuvs_proto::cuvs_index_kind K>
struct KnowhereConfigType {};

template <>
struct KnowhereConfigType<cuvs_proto::cuvs_index_kind::brute_force> {
    using Type = GpuCuvsBruteForceConfig;
};

template <>
struct KnowhereConfigType<cuvs_proto::cuvs_index_kind::ivf_flat> {
    using Type = GpuCuvsIvfFlatConfig;
};

template <>
struct KnowhereConfigType<cuvs_proto::cuvs_index_kind::ivf_pq> {
    using Type = GpuCuvsIvfPqConfig;
};

template <>
struct KnowhereConfigType<cuvs_proto::cuvs_index_kind::cagra> {
    using Type = GpuCuvsCagraConfig;
};

inline void
SortCuvsIvfResults(int64_t* ids, float* scores, int64_t rows, int k, bool similarity) {
    using Hit = std::pair<int64_t, float>;
    const auto before = [similarity](const Hit& a, const Hit& b) {
        if (a.first < 0 || b.first < 0) {
            return a.first >= 0;
        }
        if (std::isnan(a.second) || std::isnan(b.second)) {
            return !std::isnan(a.second);
        }
        return similarity ? a.second > b.second : a.second < b.second;
    };
    std::vector<Hit> hits;
    for (int64_t row = 0; row < rows; ++row, ids += k, scores += k) {
        int i = 1;
        for (; i < k && !before({ids[i], scores[i]}, {ids[i - 1], scores[i - 1]}); ++i) {
        }
        if (i >= k) {
            continue;
        }
        hits.resize(k);
        for (int j = 0; j < k; ++j) {
            hits[j] = {ids[j], scores[j]};
        }
        std::stable_sort(hits.begin(), hits.end(), before);
        for (int j = 0; j < k; ++j) {
            std::tie(ids[j], scores[j]) = hits[j];
        }
    }
}

template <typename DataType, cuvs_proto::cuvs_index_kind K>
struct GpuCuvsIndexNode : public IndexNode {
    auto static constexpr index_kind = K;
    using knowhere_config_type = typename KnowhereConfigType<index_kind>::Type;
    using data_type = typename cuvs_knowhere::cuvs_data_type_mapper<DataType>::data_type;

    GpuCuvsIndexNode(int32_t, const Object& object) {
    }

    bool
    NeedBitsetExactCount() const override {
        return true;
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        RETURN_IF_ERROR(CheckCpuAdaptation(static_cast<const knowhere_config_type&>(*cfg)));
        auto result = Status::success;
        auto cuvs_cfg = cuvs_knowhere::cuvs_knowhere_config{};
        try {
            cuvs_cfg = to_cuvs_knowhere_config(static_cast<const knowhere_config_type&>(*cfg));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << e.what();
            result = Status::invalid_args;
        }
        auto& cuvs_index = GetOrCreateIndex();
        if (cuvs_index.is_trained()) {
            result = Status::index_already_trained;
        }
        if (result == Status::success) {
            auto rows = dataset->GetRows();
            auto dim = dataset->GetDim();
            auto const* data = reinterpret_cast<const data_type*>(dataset->GetTensor());
            try {
                cuvs_index.train(cuvs_cfg, data, rows, dim);
                cuvs_index.synchronize(true);
            } catch (const std::exception& e) {
                LOG_KNOWHERE_ERROR_ << e.what();
                result = Status::cuvs_inner_error;
            }
        }
        return result;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        return Status::success;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        if (!bitset.is_bitmap()) {
            return expected<DataSetPtr>::Err(Status::not_implemented,
                                             "GPU search consumers are not adapted for deferred filters");
        }
        auto result = Status::success;
        auto cuvs_cfg = cuvs_knowhere::cuvs_knowhere_config{};
        auto err_msg = std::string{};
        try {
            cuvs_cfg = to_cuvs_knowhere_config(static_cast<const knowhere_config_type&>(*cfg));
        } catch (const std::exception& e) {
            err_msg = std::string{e.what()};
            LOG_KNOWHERE_ERROR_ << e.what();
            result = Status::invalid_args;
        }
        if (result == Status::success) {
            try {
                auto rows = dataset->GetRows();
                auto dim = dataset->GetDim();
                auto const* data = reinterpret_cast<const data_type*>(dataset->GetTensor());
                if (!index_) {
                    LOG_KNOWHERE_ERROR_ << "Empty index.";
                    return expected<DataSetPtr>::Err(Status::empty_index, "empty index");
                }
                std::vector<uint8_t> in_bitset;
                BitsetView in_bitset_view;
                const BitsetView* search_bitset = nullptr;
                const auto has_bitset = bitset.data() != nullptr && bitset.num_bits() != 0;
                if (has_bitset && bitset.has_out_ids()) {
                    // cuVS accepts a contiguous bitset in the searched id domain. If PrepareBitset()
                    // installed an internal-id -> public-id view, materialize the equivalent
                    // internal-id bitset before calling cuVS.
                    const auto in_bit_count = bitset.out_ids_count();
                    in_bitset.assign((in_bit_count + 7) / 8, 0);
                    for (size_t in_id = 0; in_id < in_bit_count; ++in_id) {
                        if (bitset.test(in_id)) {
                            in_bitset[in_id >> 3] |= static_cast<uint8_t>(1U << (in_id & 7));
                        }
                    }
                    in_bitset_view = BitsetView(in_bitset.data(), in_bit_count, bitset.count());
                    search_bitset = &in_bitset_view;
                } else if (has_bitset) {
                    search_bitset = &bitset;
                }
                if (search_bitset != nullptr) {
                    const auto filtered_count = search_bitset->count();
                    if (filtered_count >= search_bitset->size()) {
                        const auto output_count = static_cast<size_t>(cuvs_cfg.k) * rows;
                        auto p_id = std::make_unique<int64_t[]>(output_count);
                        auto p_dist = std::make_unique<float[]>(output_count);
                        std::fill_n(p_id.get(), output_count, -1);
                        std::fill_n(p_dist.get(), output_count, std::numeric_limits<float>::infinity());
                        return GenResultDataSet(rows, cuvs_cfg.k, p_id.release(), p_dist.release());
                    }
                }
                auto search_result = search_bitset == nullptr
                                         ? index_->search(cuvs_cfg, data, rows, dim)
                                         : index_->search(cuvs_cfg, data, rows, dim, search_bitset->data(),
                                                          search_bitset->byte_size(), search_bitset->size());
                std::this_thread::yield();
                index_->synchronize();
                auto res = GenResultDataSet(rows, cuvs_cfg.k, std::get<0>(search_result), std::get<1>(search_result));
                if constexpr (K == cuvs_proto::cuvs_index_kind::ivf_flat || K == cuvs_proto::cuvs_index_kind::ivf_pq) {
                    // cuVS does not guarantee sorted IVF results. Sort each query's results according to the metric.
                    // TODO: Remove this sort once cuVS guarantees ordered IVF results (NVIDIA/cuvs#317).
                    SortCuvsIvfResults(std::get<0>(search_result), std::get<1>(search_result), rows, cuvs_cfg.k,
                                       cuvs_cfg.is_similarity());
                }
                MapSearchResultIdsToOutIds(res);
                return res;
            } catch (const std::exception& e) {
                err_msg = std::string{e.what()};
                LOG_KNOWHERE_ERROR_ << e.what();
                result = Status::cuvs_inner_error;
            }
        }
        return expected<DataSetPtr>::Err(result, err_msg.c_str());
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "RangeSearch not implemented");
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetVectorByIds not implemented");
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        return false;
    }

    Status
    Serialize(BinarySet& binset) const override {
        auto result = Status::success;
        std::stringbuf buf;
        if (!index_ || !index_->is_trained()) {
            result = Status::empty_index;
        } else {
            std::ostream os(&buf);

            try {
                index_->serialize(os);
                index_->synchronize(true);
            } catch (const std::exception& e) {
                LOG_KNOWHERE_ERROR_ << e.what();
                result = Status::cuvs_inner_error;
            }
            os.flush();
        }
        if (result == Status::success) {
            std::shared_ptr<uint8_t[]> index_binary(new (std::nothrow) uint8_t[buf.str().size()]);
            memcpy(index_binary.get(), buf.str().c_str(), buf.str().size());
            binset.Append(this->Type(), index_binary, buf.str().size());
        }
        return result;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg, milvus::OpContext* op_context) override {
        RETURN_IF_ERROR(CheckCpuAdaptation(static_cast<const knowhere_config_type&>(*cfg)));
        auto result = Status::success;
        std::stringbuf buf;
        auto binary = binset.GetByName(this->Type());
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
            result = Status::invalid_binary_set;
        } else {
            buf.sputn((char*)binary->data.get(), binary->size);
            std::istream is(&buf);
            result = DeserializeFromStream(is);
        }
        return result;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config>, milvus::OpContext* op_context) override {
        return Status::not_implemented;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<knowhere_config_type>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not implemented");
    }

    int64_t
    Dim() const override {
        return index_ ? index_->dim() : 0;
    }

    int64_t
    Size() const override {
        return 0;
    }

    int64_t
    Count() const override {
        return index_ ? index_->size() : 0;
    }

    std::string
    Type() const override {
        if constexpr (index_kind == cuvs_proto::cuvs_index_kind::brute_force) {
            return knowhere::IndexEnum::INDEX_CUVS_BRUTEFORCE;
        } else if constexpr (index_kind == cuvs_proto::cuvs_index_kind::ivf_flat) {
            return knowhere::IndexEnum::INDEX_CUVS_IVFFLAT;
        } else if constexpr (index_kind == cuvs_proto::cuvs_index_kind::ivf_pq) {
            return knowhere::IndexEnum::INDEX_CUVS_IVFPQ;
        } else if constexpr (index_kind == cuvs_proto::cuvs_index_kind::cagra) {
            return knowhere::IndexEnum::INDEX_CUVS_CAGRA;
        }
    }

    using cuvs_knowhere_index_type = typename cuvs_knowhere::cuvs_knowhere_index<K, DataType>;

 protected:
    std::unique_ptr<cuvs_knowhere_index_type> index_;

    static Status
    CheckCpuAdaptation(const knowhere_config_type& cfg) {
        if constexpr (index_kind == cuvs_proto::cuvs_index_kind::cagra && std::is_same_v<DataType, knowhere::int8>) {
            if (cfg.adapt_for_cpu.value_or(false)) {
                LOG_KNOWHERE_ERROR_ << "INT8 CAGRA does not support adapt_for_cpu=true";
                return Status::invalid_args;
            }
        }
        return Status::success;
    }

    cuvs_knowhere_index_type&
    GetOrCreateIndex() {
        if (!index_) {
            index_ = std::make_unique<cuvs_knowhere_index_type>();
        }
        return *index_;
    }

    Status
    DeserializeFromStream(std::istream& stream) {
        auto result = Status::success;
        try {
            index_ = std::make_unique<cuvs_knowhere_index_type>(cuvs_knowhere_index_type::deserialize(stream));
            index_->synchronize(true);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << e.what();
            result = Status::cuvs_inner_error;
        }
        stream.sync();
        return result;
    }
};

template <typename DataType>
using GpuCuvsBruteForceIndexNode = GpuCuvsIndexNode<DataType, cuvs_proto::cuvs_index_kind::brute_force>;
template <typename DataType>
using GpuCuvsIvfFlatIndexNode = GpuCuvsIndexNode<DataType, cuvs_proto::cuvs_index_kind::ivf_flat>;
template <typename DataType>
using GpuCuvsIvfPqIndexNode = GpuCuvsIndexNode<DataType, cuvs_proto::cuvs_index_kind::ivf_pq>;
template <typename DataType>
using GpuCuvsCagraIndexNode = GpuCuvsIndexNode<DataType, cuvs_proto::cuvs_index_kind::cagra>;

}  // namespace knowhere

#endif /* GPU_CUVS_H */
