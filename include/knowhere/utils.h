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

#pragma once

#include <strings.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <memory>
#include <vector>

#include "knowhere/binaryset.h"
#include "knowhere/dataset.h"
#include "knowhere/operands.h"

namespace knowhere {

extern const float FloatAccuracy;

inline bool
IsMetricType(const std::string& str, const knowhere::MetricType& metric_type) {
    return !strcasecmp(str.data(), metric_type.c_str());
}

inline bool
IsFlatIndex(const knowhere::IndexType& index_type) {
    static std::vector<knowhere::IndexType> flat_index_list = {
        IndexEnum::INDEX_FAISS_IDMAP, IndexEnum::INDEX_FAISS_GPU_IDMAP, IndexEnum::INDEX_GPU_BRUTEFORCE};
    return std::find(flat_index_list.begin(), flat_index_list.end(), index_type) != flat_index_list.end();
}

template <typename DataType>
float
GetL2Norm(const DataType* x, int32_t d);

template <typename DataType>
std::vector<float>
GetL2Norms(const DataType* x, int32_t d, int32_t n);

template <typename DataType>
extern float
NormalizeVec(DataType* x, int32_t d);

template <typename DataType>
extern std::vector<float>
NormalizeVecs(DataType* x, size_t rows, int32_t dim);

template <typename DataType>
extern std::unique_ptr<DataType[]>
CopyAndNormalizeVecs(const DataType* x, size_t rows, int32_t dim);

template <typename DataType>
extern void
NormalizeDataset(DataSetPtr dataset);

template <typename DataType>
extern std::tuple<DataSetPtr, std::vector<float>>
CopyAndNormalizeDataset(const DataSetPtr dataset);

constexpr inline uint64_t seed = 0xc70f6907UL;

inline uint64_t
hash_vec(const float* x, size_t d) {
    uint64_t h = seed;
    for (size_t i = 0; i < d; ++i) {
        h = h * 13331 + *(uint32_t*)(x + i);
    }
    return h;
}

inline uint64_t
hash_u8_vec(const uint8_t* x, size_t d) {
    uint64_t h = seed;
    for (size_t i = 0; i < d; ++i) {
        h = h * 13331 + *(x + i);
    }
    return h;
}

inline uint64_t
hash_binary_vec(const uint8_t* x, size_t d) {
    size_t len = (d + 7) / 8;
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h = h * 13331 + x[i];
    }
    return h;
}

inline uint64_t
hash_half_precision_float(const void* x, size_t d) {
    uint64_t h = seed;
    auto u16_x = (uint16_t*)(x);
    for (size_t i = 0; i < d; ++i) {
        h = h * 13331 + u16_x[i];
    }
    return h;
}

template <typename DataType>
inline std::string
GetKey(const std::string& name) {
    static_assert(KnowhereDataTypeCheck<DataType>::value == true);
    if (std::is_same_v<DataType, fp32>) {
        return name + std::string("_fp32");
    } else if (std::is_same_v<DataType, fp16>) {
        return name + std::string("_fp16");
    } else if (std::is_same_v<DataType, bf16>) {
        return name + std::string("_bf16");
    } else if (std::is_same_v<DataType, bin1>) {
        return name + std::string("_bin1");
    } else if (std::is_same_v<DataType, int8>) {
        return name + std::string("_int8");
    } else if (std::is_same_v<DataType, sparse_u32_f32>) {
        return name + std::string("_sparse_u32_f32");
    }
}

template <typename InType, typename OutType>
inline DataSetPtr
data_type_conversion(const DataSet& src, const std::optional<int64_t> start = std::nullopt,
                     const std::optional<int64_t> count = std::nullopt,
                     const std::optional<int64_t> count_dim = std::nullopt) {
    auto in_dim = src.GetDim();
    auto out_dim = count_dim.value_or(in_dim);
    auto rows = src.GetRows();

    // check the acceptable range
    int64_t start_row = start.value_or(0);
    if (start_row < 0 || start_row >= rows) {
        return nullptr;
    }

    int64_t count_rows = count.value_or(rows - start_row);
    if (count_rows < 0 || count_rows > rows - start_row || in_dim < 0 || out_dim < 0 ||
        in_dim > std::numeric_limits<int64_t>::max() / rows || out_dim > std::numeric_limits<int64_t>::max() / rows) {
        return nullptr;
    }

    const auto copy_dim = std::min(in_dim, out_dim);
    auto convert_rows = [&](const InType* input, int64_t n) {
        auto output = std::make_unique_for_overwrite<OutType[]>(n * out_dim);
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t d = 0; d < copy_dim; ++d) {
                output[row * out_dim + d] = static_cast<OutType>(input[row * in_dim + d]);
            }
            for (int64_t d = copy_dim; d < out_dim; ++d) {
                output[row * out_dim + d] = OutType{};
            }
        }
        return output;
    };
    auto des = std::make_shared<DataSet>();
    bool is_chunk = src.GetIsChunk();
    if (is_chunk) {
        // make sure the start == 0 and count == rows
        if (start_row != 0 || count_rows != rows) {
            throw std::runtime_error("splitting chunk dataset is not supported.");
        }
        auto* src_data = static_cast<const InType* const*>(src.GetTensor());
        auto num_chunk = src.GetNumChunk();
        auto chunk_lims = src.Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
        if (chunk_lims == nullptr || num_chunk <= 0 || chunk_lims[num_chunk] < chunk_lims[0] ||
            chunk_lims[num_chunk] - chunk_lims[0] != static_cast<size_t>(rows)) {
            throw std::runtime_error("chunk dataset must provide offsets matching its row count.");
        }
        if (!std::is_sorted(chunk_lims, chunk_lims + num_chunk + 1)) {
            throw std::runtime_error("invalid chunk offsets.");
        }
        auto des_data = std::make_unique<OutType*[]>(num_chunk);
        std::vector<std::unique_ptr<OutType[]>> chunks(num_chunk);
        for (int64_t i = 0; i < num_chunk; ++i) {
            chunks[i] = convert_rows(src_data[i], chunk_lims[i + 1] - chunk_lims[i]);
            des_data[i] = chunks[i].get();
        }
        des->SetIsChunk(true);
        des->SetNumChunk(num_chunk);
        des->SetTensor(std::move(des_data));
        for (auto& chunk : chunks) {
            chunk.release();
        }
        des->SetRows(rows);
        des->SetDim(out_dim);
        des->SetTensorBeginId(src.GetTensorBeginId());
    } else {
        const auto* src_data = static_cast<const InType*>(src.GetTensor());
        auto des_data = convert_rows(src_data + start_row * in_dim, count_rows);
        des->SetRows(count_rows);
        des->SetDim(out_dim);
        des->SetTensor(std::move(des_data));
        des->SetTensorBeginId(src.GetTensorBeginId() + start_row);
    }

    // for emb_list
    auto lims = src.Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    if (lims != nullptr) {
        size_t lims_size = 0;
        if (is_chunk) {
            lims_size = src.GetNumChunk();
        } else {
            auto offset_start = lims[0];
            auto offset_end = offset_start + rows;
            auto num_el = src.Get<int64_t>(knowhere::meta::EMB_LIST_COUNT);
            if (num_el <= 0) {
                throw std::runtime_error("emb_list dataset must provide a positive EMB_LIST_COUNT.");
            }
            lims_size = static_cast<size_t>(num_el);
            if (lims[lims_size] != (size_t)offset_end) {
                throw std::runtime_error("emb_list offsets mismatch with rows.");
            }
        }
        auto lims_data = std::make_unique<size_t[]>(lims_size + 1);
        for (size_t i = 0; i < lims_size + 1; i++) {
            lims_data[i] = lims[i];
        }
        des->Set(knowhere::meta::EMB_LIST_OFFSET, static_cast<const size_t*>(lims_data.get()));
        lims_data.release();
        des->Set(knowhere::meta::EMB_LIST_COUNT, static_cast<int64_t>(lims_size));
        des->Set(knowhere::meta::NQ, static_cast<int64_t>(lims_size));
    }

    // The OOD query-training sample is always fp32 and is not owned by the DataSet, so it is forwarded as-is
    // rather than converted alongside the tensor. See knowhere::meta::TRAIN_QUERY_TENSOR.
    auto train_queries = src.Get<const float*>(knowhere::meta::TRAIN_QUERY_TENSOR);
    if (train_queries != nullptr) {
        des->Set(knowhere::meta::TRAIN_QUERY_TENSOR, train_queries);
        des->Set(knowhere::meta::TRAIN_QUERY_ROWS, src.Get<int64_t>(knowhere::meta::TRAIN_QUERY_ROWS));
    }
    return des;
}

// Convert DataSet from DataType to float
// * no start, no count, float -> returns the source without cloning
// * no start, no count, no float -> returns a clone with a different type
// * start, no count -> returns a clone that starts from a given row 'start'
// * no start, count -> returns a clone that starts from a row 0 and has 'count' rows
// * start, count -> returns a clone that start from a given row 'start' and has 'count' rows
// * invalid start, count values -> returns nullptr
template <typename DataType>
inline DataSetPtr
ConvertFromDataTypeIfNeeded(const DataSetPtr& ds, const std::optional<int64_t> start = std::nullopt,
                            const std::optional<int64_t> count = std::nullopt,
                            const std::optional<int64_t> count_dim = std::nullopt) {
    if constexpr (std::is_same_v<DataType, typename MockData<DataType>::type>) {
        if (!start.has_value() && !count.has_value() && (!count_dim.has_value() || ds->GetDim() == count_dim.value())) {
            return ds;
        }
    }

    return data_type_conversion<DataType, typename MockData<DataType>::type>(*ds, start, count, count_dim);
}

// Convert DataSet from float to DataType
template <typename DataType>
inline DataSetPtr
ConvertToDataTypeIfNeeded(const DataSetPtr& ds, const std::optional<int64_t> start = std::nullopt,
                          const std::optional<int64_t> count = std::nullopt,
                          const std::optional<int64_t> count_dim = std::nullopt) {
    if constexpr (std::is_same_v<DataType, typename MockData<DataType>::type>) {
        if (!start.has_value() && !count.has_value() && (!count_dim.has_value() || ds->GetDim() == count_dim.value())) {
            return ds;
        }
    }

    return data_type_conversion<typename MockData<DataType>::type, DataType>(*ds, start, count, count_dim);
}

template <typename T>
inline T
round_down(const T value, const T align) {
    return value / align * align;
}

bool
UseDiskLoad(const std::string& index_type, const int32_t& /*version*/);

template <typename T, typename W>
static void
writeBinaryPOD(W& out, const T& podRef) {
    out.write((char*)&podRef, sizeof(T));
}

template <typename T, typename R>
static void
readBinaryPOD(R& in, T& podRef) {
    in.read((char*)&podRef, sizeof(T));
}

template <typename T>
inline void
load_vec_meta(const std::string& bin_file, size_t& rows, size_t& dim) {
    uint32_t u32_rows, u32_dim;
    std::ifstream file(bin_file, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("fail to open file: " + bin_file);
    }
    size_t autual_file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(&u32_rows), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&u32_dim), sizeof(uint32_t));
    rows = u32_rows;
    dim = u32_dim;
    // check data dim and size
    size_t expect_file_size = 0;
    if constexpr (std::is_same_v<T, bin1>) {
        if (dim % 8 != 0) {
            throw std::runtime_error("fail to load binary vector base file, dim % 8 != 0 ");
        }
        expect_file_size = rows * dim / 8 + 2 * sizeof(uint32_t);
    } else {
        expect_file_size = rows * dim * sizeof(T) + 2 * sizeof(uint32_t);
    }
    if (autual_file_size != expect_file_size) {
        throw std::runtime_error("fail to get raw data meta, file size mismatch of raw data file.");
    }
}

template <typename T>
inline void
load_vec_data(const std::string& bin_file, std::unique_ptr<char[]>& data, size_t& npts, size_t& dim) {
    std::ifstream file(bin_file, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("fail to open file: " + bin_file);
    }
    size_t autual_file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    uint32_t n, d;
    file.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    npts = n;
    dim = d;
    size_t expect_file_size = 0;
    // check data dim and size
    if constexpr (std::is_same_v<T, bin1>) {
        if (dim % 8 != 0) {
            throw std::runtime_error("fail to load binary vector base file, dim % 8 != 0 ");
        }
        expect_file_size = npts * dim / 8 + 2 * sizeof(uint32_t);
    } else {
        expect_file_size = npts * dim * sizeof(T) + 2 * sizeof(uint32_t);
    }
    if (autual_file_size != expect_file_size) {
        throw std::runtime_error("fail to load raw data, file size mismatch of raw data file.");
    }
    uint64_t total_size = dim * npts / 8;
    data = std::make_unique<char[]>(total_size);
    file.read(reinterpret_cast<char*>(data.get()), total_size);
}

// taken from
// https://github.com/Microsoft/BLAS-on-flash/blob/master/include/utils.h
// round up X to the nearest multiple of Y
#define ROUND_UP(X, Y) ((((uint64_t)(X) / (Y)) + ((uint64_t)(X) % (Y) != 0)) * (Y))

#define DIV_ROUND_UP(X, Y) (((uint64_t)(X) / (Y)) + ((uint64_t)(X) % (Y) != 0))

// round down X to the nearest multiple of Y
#define ROUND_DOWN(X, Y) (((uint64_t)(X) / (Y)) * (Y))

}  // namespace knowhere
