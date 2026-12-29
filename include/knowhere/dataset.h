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

#ifndef DATASET_H
#define DATASET_H

#include <any>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

#include "comp/index_param.h"
#include "knowhere/comp/cluster_data.h"
#include "knowhere/comp/emb_list_data.h"
#include "knowhere/comp/search_hint.h"
#include "knowhere/range_util.h"
#include "knowhere/sparse_utils.h"

namespace knowhere {

// Non-owning input view for nullable id-map build/add data.
class IdMapData {
 public:
    // PACKED_BITMAP and BOOL_ARRAY carry public-id validity. IDS carries an
    // already compact internal-id -> public-id array plus its public-id domain
    // size.
    enum class Format {
        NONE,
        PACKED_BITMAP,
        BOOL_ARRAY,
        IDS,
    };

    static IdMapData
    FromValidBitmap(const uint8_t* valid_bitmap, size_t out_count) {
        return {Format::PACKED_BITMAP, valid_bitmap, nullptr, nullptr, 0, out_count};
    }

    static IdMapData
    FromValidData(const bool* valid_data, size_t out_count) {
        return {Format::BOOL_ARRAY, nullptr, valid_data, nullptr, 0, out_count};
    }

    static IdMapData
    FromIds(const int32_t* out_ids, size_t in_count, size_t out_count) {
        return {Format::IDS, nullptr, nullptr, out_ids, in_count, out_count};
    }

    bool
    HasValue() const {
        return format != Format::NONE;
    }

    static constexpr const char* DATASET_KEY = "__knowhere_id_map_data";

    Format format = Format::NONE;
    const uint8_t* valid_bitmap = nullptr;
    const bool* valid_data = nullptr;
    const int32_t* out_ids = nullptr;
    size_t in_count = 0;
    size_t out_count = 0;
};

class DataSet : public std::enable_shared_from_this<const DataSet> {
    struct TypedTensor {
        const void* data;
        void (*delete_array)(const void*, int64_t) noexcept;
        int64_t chunk_count = 0;

        void
        Destroy() const noexcept {
            delete_array(data, chunk_count);
        }
    };

 public:
    struct FreeTensor {
        void
        operator()(uint8_t* data) const noexcept {
            std::free(data);
        }
    };
    using TensorPtr = std::unique_ptr<uint8_t, FreeTensor>;

#ifndef SWIG
    static TensorPtr
    AllocateTensor(size_t bytes) {
        void* data = nullptr;
        if (posix_memalign(&data, 64, bytes ? bytes : 1) != 0) {
            throw std::bad_alloc();
        }
        return TensorPtr(static_cast<uint8_t*>(data));
    }
#endif

    using Var = std::variant<const float*, const size_t*, const int64_t*, const void*, int64_t, std::string, std::any,
                             TensorPtr, TypedTensor>;
    DataSet() = default;
    void
    SetClusterData(ClusterData clusters) {
        auto owned = std::make_shared<const ClusterData>(std::move(clusters));
        std::unique_lock lock(mutex_);
        data_[kClusterDataField] = Var(std::in_place_type<std::any>, std::move(owned));
    }
    std::shared_ptr<const ClusterData>
    GetClusterData() const {
        std::shared_lock lock(mutex_);
        auto it = data_.find(kClusterDataField);
        if (it == data_.end())
            return nullptr;
        auto holder = std::get_if<std::any>(&it->second);
        auto value = std::any_cast<std::shared_ptr<const ClusterData>>(holder);
        if (!value)
            throw std::invalid_argument("invalid typed cluster data");
        return *value;
    }
    void
    ClearClusterData() {
        std::unique_lock lock(mutex_);
        data_.erase(kClusterDataField);
    }

    // Borrowed row-major FP32 vectors, one per compact document or query list.
    // The caller keeps the data alive until Build or Search completes.
    struct EmbListDenseVectors {
        // First coordinate of the caller-owned FP32 matrix.
        const float* data = nullptr;

        // Number of compact documents at build time or query lists at search time.
        int64_t rows = 0;

        // Number of coordinates in each row.
        int64_t dim = 0;
    };

    void
    SetEmbListDenseVectors(const float* data, int64_t rows, int64_t dim) {
        Set(kEmbListDenseVectorsField, EmbListDenseVectors{data, rows, dim});
    }

    std::optional<EmbListDenseVectors>
    GetEmbListDenseVectors() const {
        std::shared_lock lock(mutex_);
        auto it = data_.find(kEmbListDenseVectorsField);
        if (it == data_.end()) {
            return std::nullopt;
        }

        auto ptr = std::any_cast<EmbListDenseVectors>(std::get_if<std::any>(&it->second));
        if (ptr == nullptr) {
            throw std::invalid_argument("invalid EmbList dense vector field");
        }

        return *ptr;
    }

    void
    SetEmbListCandidates(EmbListCandidates candidates) {
        auto owned = std::make_shared<const EmbListCandidates>(std::move(candidates));
        std::unique_lock lock(mutex_);
        data_[kEmbListCandidatesField] = Var(std::in_place_type<std::any>, std::move(owned));
    }

    std::shared_ptr<const EmbListCandidates>
    GetEmbListCandidates() const {
        std::shared_lock lock(mutex_);
        auto it = data_.find(kEmbListCandidatesField);
        if (it == data_.end()) {
            return nullptr;
        }

        auto holder = std::get_if<std::any>(&it->second);
        auto candidates = std::any_cast<std::shared_ptr<const EmbListCandidates>>(holder);
        if (candidates == nullptr) {
            throw std::invalid_argument("invalid ranked document candidates");
        }

        return *candidates;
    }

    void
    ClearEmbListCandidates() {
        std::unique_lock lock(mutex_);
        data_.erase(kEmbListCandidatesField);
    }

    void
    SetSearchHints(BatchSearchHints hints) {
        auto owned = std::make_shared<const BatchSearchHints>(std::move(hints));
        std::unique_lock lock(mutex_);
        data_[kSearchHintsField] = Var(std::in_place_type<std::any>, std::move(owned));
    }

    std::shared_ptr<const BatchSearchHints>
    GetSearchHints() const {
        std::shared_lock lock(mutex_);
        auto it = data_.find(kSearchHintsField);
        if (it == data_.end())
            return nullptr;
        auto holder = std::get_if<std::any>(&it->second);
        auto hints = std::any_cast<std::shared_ptr<const BatchSearchHints>>(holder);
        if (hints == nullptr)
            throw std::invalid_argument("invalid typed search hints");
        return *hints;
    }

    void
    ClearSearchHints() {
        std::unique_lock lock(mutex_);
        data_.erase(kSearchHintsField);
    }
    ~DataSet() {
        if (!is_owner) {
            return;
        }
        for (auto&& x : this->data_) {
            {
                auto ptr = std::get_if<0>(&x.second);
                if (ptr != nullptr) {
                    delete[] * ptr;
                }
            }
            {
                auto ptr = std::get_if<1>(&x.second);
                if (ptr != nullptr) {
                    delete[] * ptr;
                }
            }
            {
                auto ptr = std::get_if<2>(&x.second);
                if (ptr != nullptr) {
                    delete[] * ptr;
                }
            }
            {
                auto ptr = std::get_if<3>(&x.second);
                if (ptr != nullptr && *ptr != nullptr) {
                    if (is_sparse) {
                        delete[](sparse::SparseRow<float>*)(*ptr);
                    } else if (is_chunk) {
                        for (auto i = 0; i < num_chunk; i += 1) {
                            delete[]((char**)(*ptr))[i];
                        }
                        delete[](char**)(*ptr);
                    } else {
                        delete[](char*)(*ptr);
                    }
                }
            }
            if (auto typed = std::get_if<TypedTensor>(&x.second)) {
                typed->Destroy();
            }
            {
                auto any_ptr = std::get_if<6>(&x.second);
                if (any_ptr != nullptr) {
                    try {
                        auto ptr = std::any_cast<size_t*>(*any_ptr);
                        if (ptr != nullptr) {
                            delete[] ptr;
                        }
                    } catch (const std::bad_any_cast&) {
                        try {
                            // handle knowhere::meta::EMB_LIST_OFFSET (const size_t*)
                            auto const_ptr = std::any_cast<const size_t*>(*any_ptr);
                            if (const_ptr != nullptr) {
                                delete[] const_ptr;
                            }
                        } catch (const std::bad_any_cast&) {
                            // Not a size_t* or const size_t*, ignore
                        }
                    }
                }
            }
        }
    }

    void
    SetDistance(const float* dis) {
        std::unique_lock lock(mutex_);
        this->data_[meta::DISTANCE] = Var(std::in_place_index<0>, dis);
    }

    void
    SetDistance(std::unique_ptr<float[]>&& dis) {
        std::unique_lock lock(mutex_);
        this->data_[meta::DISTANCE] = Var(std::in_place_index<0>, dis.release());
    }

    void
    SetLims(const size_t* lims) {
        std::unique_lock lock(mutex_);
        this->data_[meta::LIMS] = Var(std::in_place_index<1>, lims);
    }

    void
    SetLims(std::unique_ptr<size_t[]>&& lims) {
        std::unique_lock lock(mutex_);
        this->data_[meta::LIMS] = Var(std::in_place_index<1>, lims.release());
    }

    void
    SetIds(const int64_t* ids) {
        std::unique_lock lock(mutex_);
        this->data_[meta::IDS] = Var(std::in_place_index<2>, ids);
    }

    void
    SetIds(std::unique_ptr<long int[]>&& ids) {
        static_assert(sizeof(long int) == sizeof(int64_t));

        std::unique_lock lock(mutex_);
        this->data_[meta::IDS] = Var(std::in_place_index<2>, reinterpret_cast<int64_t*>(ids.release()));
    }

    void
    SetIds(std::unique_ptr<long long int[]>&& ids) {
        static_assert(sizeof(long long int) == sizeof(int64_t));

        std::unique_lock lock(mutex_);
        this->data_[meta::IDS] = Var(std::in_place_index<2>, reinterpret_cast<int64_t*>(ids.release()));
    }

    /**
     * For dense float vector, tensor is a rows * dim float array
     * For sparse float vector, tensor is pointer to sparse::Sparse<float>*
     * and values in each row should be sorted by column id.
     */
    void
    SetTensor(const void* tensor) {
        std::unique_lock lock(mutex_);
        SetTensorLocked({tensor, nullptr}, true);
    }

#ifndef SWIG
    // Sealed builds can transfer the rows. Borrowing engines use GetTensor();
    // consuming engines take the allocation exactly once.
    void
    SetTensor(TensorPtr tensor) {
        std::unique_lock lock(mutex_);
        auto& slot = data_[meta::TENSOR];
        if (auto old = std::get_if<TypedTensor>(&slot); is_owner && old && old->data != tensor.get()) {
            old->Destroy();
        }
        slot = std::move(tensor);
    }

    TensorPtr
    TakeBuildTensor() {
        std::unique_lock lock(mutex_);
        auto it = data_.find(meta::TENSOR);
        if (it != data_.end()) {
            if (auto* owned = std::get_if<TensorPtr>(&it->second)) {
                return std::move(*owned);
            }
        }
        return {};
    }
#endif

    template <typename T>
    void
    SetTensor(std::unique_ptr<T[]>&& tensor) {
        std::unique_lock lock(mutex_);
        if constexpr (std::is_pointer_v<T>) {
            // Only an explicitly configured chunk table owns its child arrays.
            // Snapshot the count before metadata can change for a replacement.
            if (is_chunk && tensor) {
                SetTensorLocked({tensor.get(),
                                 [](const void* data, int64_t count) noexcept {
                                     auto* table = static_cast<const T*>(data);
                                     for (int64_t i = 0; i < count; ++i) {
                                         delete[] table[i];
                                     }
                                     delete[] table;
                                 },
                                 num_chunk},
                                false);
            } else {
                // Legacy callers can provide the table before setting chunk metadata.
                SetTensorLocked({tensor.get(), nullptr}, false);
            }
        } else {
            SetTensorLocked(
                {tensor.get(), [](const void* data, int64_t) noexcept { delete[] static_cast<const T*>(data); }},
                false);
        }
        tensor.release();  // The map operation succeeded and the DataSet now holds the array.
    }

    void
    SetRows(const int64_t rows) {
        std::unique_lock lock(mutex_);
        this->data_[meta::ROWS] = Var(std::in_place_index<4>, rows);
    }

    void
    SetDim(const int64_t dim) {
        std::unique_lock lock(mutex_);
        this->data_[meta::DIM] = Var(std::in_place_index<4>, dim);
    }

    void
    SetTensorBeginId(const int64_t offset) {
        std::unique_lock lock(mutex_);
        this->data_[meta::INPUT_BEG_ID] = Var(std::in_place_index<4>, offset);
    }

    void
    SetJsonInfo(const std::string& info) {
        std::unique_lock lock(mutex_);
        this->data_[meta::JSON_INFO] = Var(std::in_place_index<5>, info);
    }

    void
    SetJsonIdSet(const std::string& idset) {
        std::unique_lock lock(mutex_);
        this->data_[meta::JSON_ID_SET] = Var(std::in_place_index<5>, idset);
    }

    void
    SetIdMapData(const IdMapData& id_map_data) {
        // The pointed-to buffers must outlive the Build/Add call.
        std::unique_lock lock(mutex_);
        this->data_[IdMapData::DATASET_KEY] = Var(std::in_place_type<std::any>, id_map_data);
    }

    IdMapData
    GetIdMapData() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(IdMapData::DATASET_KEY);
        if (it == this->data_.end()) {
            return {};
        }

        auto any_ptr = std::get_if<std::any>(&it->second);
        if (any_ptr == nullptr) {
            return {};
        }

        auto id_map_data = std::any_cast<IdMapData>(any_ptr);
        return id_map_data == nullptr ? IdMapData{} : *id_map_data;
    }

    bool
    HasIdMapData() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(IdMapData::DATASET_KEY);
        if (it == this->data_.end()) {
            return false;
        }

        auto any_ptr = std::get_if<std::any>(&it->second);
        if (any_ptr == nullptr) {
            return false;
        }

        auto id_map_data = std::any_cast<IdMapData>(any_ptr);
        return id_map_data != nullptr && id_map_data->HasValue();
    }

    void
    ClearIdMapData() {
        std::unique_lock lock(mutex_);
        this->data_.erase(IdMapData::DATASET_KEY);
    }

    const float*
    GetDistance() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::DISTANCE);
        if (it != this->data_.end()) {
            const float* res = *std::get_if<0>(&it->second);
            return res;
        }
        return nullptr;
    }

    const size_t*
    GetLims() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::LIMS);
        if (it != this->data_.end()) {
            const size_t* res = *std::get_if<1>(&it->second);
            return res;
        }
        return nullptr;
    }

    const int64_t*
    GetIds() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::IDS);
        if (it != this->data_.end()) {
            const int64_t* res = *std::get_if<2>(&it->second);
            return res;
        }
        return nullptr;
    }

    const void*
    GetTensor() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::TENSOR);
        if (it != this->data_.end()) {
            if (auto* owned = std::get_if<TensorPtr>(&it->second)) {
                return owned->get();
            }
            if (auto raw = std::get_if<const void*>(&it->second)) {
                return *raw;
            }
            if (auto typed = std::get_if<TypedTensor>(&it->second)) {
                return typed->data;
            }
        }
        return nullptr;
    }

    int64_t
    GetRows() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::ROWS);
        if (it != this->data_.end()) {
            int64_t res = *std::get_if<4>(&it->second);
            return res;
        }
        return 0;
    }

    int64_t
    GetDim() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::DIM);
        if (it != this->data_.end()) {
            int64_t res = *std::get_if<4>(&it->second);
            return res;
        }
        return 0;
    }

    std::string
    GetJsonInfo() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::JSON_INFO);
        if (it != this->data_.end()) {
            std::string res = *std::get_if<5>(&it->second);
            return res;
        }
        return "";
    }

    std::string
    GetJsonIdSet() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::JSON_ID_SET);
        if (it != this->data_.end()) {
            std::string res = *std::get_if<5>(&it->second);
            return res;
        }
        return "";
    }

    // SetIsOwner(false) keeps a borrowed view of the live array. Before freeing
    // it externally, call SetTensor(nullptr) to discard the pointer and its
    // deleter. A raw reset to the same address denotes the same live array.
    void
    SetIsOwner(bool is_owner) {
        std::unique_lock lock(mutex_);
        this->is_owner = is_owner;
    }

    bool
    GetIsSparse() const {
        std::unique_lock lock(mutex_);
        return this->is_sparse;
    }

    void
    SetIsSparse(bool is_sparse) {
        std::unique_lock lock(mutex_);
        this->is_sparse = is_sparse;
    }

    bool
    GetIsChunk() const {
        std::unique_lock lock(mutex_);
        return this->is_chunk;
    }

    void
    SetIsChunk(bool is_chunk) {
        std::unique_lock lock(mutex_);
        this->is_chunk = is_chunk;
    }

    int64_t
    GetNumChunk() const {
        std::unique_lock lock(mutex_);
        return this->num_chunk;
    }

    void
    SetNumChunk(int64_t num_chunk) {
        std::unique_lock lock(mutex_);
        this->num_chunk = num_chunk;
    }

    int64_t
    GetTensorBeginId() const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(meta::INPUT_BEG_ID);
        if (it != this->data_.end()) {
            int64_t res = *std::get_if<4>(&it->second);
            return res;
        }
        return 0;
    }

    // deprecated API
    template <typename T>
    void
    Set(const std::string& k, T&& v) {
        std::unique_lock lock(mutex_);
        Var replacement(std::in_place_type<std::any>, std::forward<T>(v));
        const void* owned_any_ptr = nullptr;
        if (const auto* any_val = std::get_if<std::any>(&replacement)) {
            if (const auto* p = std::any_cast<size_t*>(any_val)) {
                owned_any_ptr = *p;
            } else if (const auto* cp = std::any_cast<const size_t*>(any_val)) {
                owned_any_ptr = *cp;
            }
        }
        auto& slot = data_[k];
        if (auto typed = std::get_if<TypedTensor>(&slot); is_owner && typed && owned_any_ptr != typed->data) {
            typed->Destroy();
        }
        slot = std::move(replacement);
    }

    template <typename T>
    T
    Get(const std::string& k) const {
        std::shared_lock lock(mutex_);
        auto it = this->data_.find(k);
        if (it != this->data_.end()) {
            return *std::any_cast<T>(std::get_if<std::any>(&it->second));
        }
        return T();
    }

 private:
    void
    SetTensorLocked(TypedTensor next, bool from_raw) {
        auto& slot = data_[meta::TENSOR];
#ifndef SWIG
        if (auto* owned_ptr = std::get_if<TensorPtr>(&slot); from_raw && owned_ptr && owned_ptr->get() == next.data) {
            return;  // Keep TensorPtr ownership when resetting the same address via raw pointer.
        }
#endif
        if (auto old = std::get_if<TypedTensor>(&slot)) {
            if (from_raw && old->data == next.data) {
                // Disowning an array changes who frees it, not the element type of a live array.
                return;
            }
            if (is_owner && old->data != next.data) {
                old->Destroy();
            }
        }
        if (next.delete_array) {
            slot.emplace<TypedTensor>(next);
        } else {
            slot.emplace<const void*>(next.data);
        }
    }

    mutable std::shared_mutex mutex_;
    std::map<std::string, Var> data_;
    bool is_owner = true;
    bool is_sparse = false;
    bool is_chunk = false;
    int64_t num_chunk = 1;
};
using DataSetPtr = std::shared_ptr<DataSet>;

inline DataSetPtr
GenDataSet(const int64_t nb, const int64_t dim, const void* xb, const int64_t beg_id = 0) {
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(nb);
    ret_ds->SetDim(dim);
    ret_ds->SetTensor(xb);
    ret_ds->SetIsOwner(false);
    ret_ds->SetTensorBeginId(beg_id);
    return ret_ds;
}

#ifndef SWIG
inline DataSetPtr
GenDataSet(const int64_t nb, const int64_t dim, DataSet::TensorPtr tensor) {
    auto dataset = GenDataSet(nb, dim, nullptr);
    dataset->SetTensor(std::move(tensor));
    return dataset;
}
#endif

// swig won't compile when using int64_t* or size_t* as parameter
inline DataSetPtr
#ifdef NOT_COMPILE_FOR_SWIG
GenIdsDataSet(const int64_t rows, const int64_t* ids) {
#else
GenIdsDataSet(const int64_t rows, const void* ids) {
#endif
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(rows);
    ret_ds->SetIds((const int64_t*)ids);
    ret_ds->SetIsOwner(false);
    return ret_ds;
}

inline DataSetPtr
GenResultDataSet(const int64_t rows, const int64_t dim, const void* tensor) {
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(rows);
    ret_ds->SetDim(dim);
    ret_ds->SetTensor(tensor);
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

template <typename T>
inline DataSetPtr
GenResultDataSet(const int64_t rows, const int64_t dim, std::unique_ptr<T[]>&& tensor) {
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(rows);
    ret_ds->SetDim(dim);
    ret_ds->SetTensor(std::move(tensor));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

inline DataSetPtr
#ifdef NOT_COMPILE_FOR_SWIG
GenResultDataSet(const int64_t nq, const int64_t topk, const int64_t* ids, const float* distance) {
#else
GenResultDataSet(const int64_t nq, const int64_t topk, const void* ids, const float* distance) {
#endif
    static_assert(sizeof(int64_t) == sizeof(long long int));

    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(nq);
    ret_ds->SetDim(topk);
    ret_ds->SetIds((const int64_t*)ids);
    ret_ds->SetDistance(distance);
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

inline DataSetPtr
GenResultDataSet(const int64_t nq, const int64_t topk, std::unique_ptr<long int[]>&& ids,
                 std::unique_ptr<float[]>&& distance) {
    static_assert(sizeof(int64_t) == sizeof(long int));

    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(nq);
    ret_ds->SetDim(topk);
    ret_ds->SetIds(std::move(ids));
    ret_ds->SetDistance(std::move(distance));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

inline DataSetPtr
GenResultDataSet(const int64_t nq, const int64_t topk, std::unique_ptr<long long int[]>&& ids,
                 std::unique_ptr<float[]>&& distance) {
    static_assert(sizeof(int64_t) == sizeof(long long int));

    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(nq);
    ret_ds->SetDim(topk);
    ret_ds->SetIds(std::move(ids));
    ret_ds->SetDistance(std::move(distance));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

inline DataSetPtr
#ifdef NOT_COMPILE_FOR_SWIG
GenResultDataSet(const int64_t nq, const int64_t* ids, const float* distance, const size_t* lims) {
#else
GenResultDataSet(const int64_t nq, const void* ids, const float* distance, const void* lims) {
#endif
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(nq);
    ret_ds->SetIds((const int64_t*)ids);
    ret_ds->SetDistance(distance);
    ret_ds->SetLims((const size_t*)lims);
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

inline DataSetPtr
GenResultDataSet(const int64_t nq, RangeSearchResult&& range_search_result) {
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetRows(nq);
    ret_ds->SetIds(std::move(range_search_result.labels));
    ret_ds->SetDistance(std::move(range_search_result.distances));
    ret_ds->SetLims(std::move(range_search_result.lims));
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

inline DataSetPtr
GenResultDataSet(const std::string& json_info, const std::string& json_id_set) {
    auto ret_ds = std::make_shared<DataSet>();
    ret_ds->SetJsonInfo(json_info);
    ret_ds->SetJsonIdSet(json_id_set);
    ret_ds->SetIsOwner(true);
    return ret_ds;
}

}  // namespace knowhere
#endif /* DATASET_H */
