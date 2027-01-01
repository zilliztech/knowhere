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

#ifndef INDEX_NODE_DATA_MOCK_WRAPPER_H
#define INDEX_NODE_DATA_MOCK_WRAPPER_H

#include "knowhere/index/index_node.h"
#include "knowhere/utils.h"
namespace knowhere {

template <typename DataType>
class IndexNodeDataMockWrapper : public IndexNode {
 public:
    IndexNodeDataMockWrapper(std::unique_ptr<IndexNode> index_node) : index_node_(std::move(index_node)) {
        if constexpr (!std::is_same_v<DataType, typename MockData<DataType>::type>) {
            LOG_KNOWHERE_INFO_ << "replace index " << (GetKey<DataType>(this->Type())) << " with "
                               << (GetKey<typename MockData<DataType>::type>(this->Type()));
        }
    }

    BuildInputOptions
    GetBuildInputOptions() const override {
        return index_node_->GetBuildInputOptions();
    }

    expected<bool>
    TryReserveBuild(const DataSetPtr dataset, std::shared_ptr<Config> cfg) override {
        // Shape is unchanged by conversion; the wrapped node budgets for its own data type.
        return index_node_->TryReserveBuild(dataset, std::move(cfg));
    }

    void
    ReleaseBuildReservation() noexcept override {
        index_node_->ReleaseBuildReservation();
    }

    Status
    Build(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool,
          milvus::OpContext* op_context) override;

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;

    Status
    AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
               bool use_knowhere_build_pool) override;

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override;

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override;

    expected<std::vector<IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override;

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override;

    expected<std::shared_ptr<const EmbListOffset>>
    GetEmbListOffsets() const override {
        if (index_node_ != nullptr) {
            auto res = index_node_->GetEmbListOffsets();
            if (res.has_value() || res.error() != Status::not_implemented) {
                return res;
            }
        }
        return IndexNode::GetEmbListOffsets();
    }

    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override;
    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        auto dim = dataset->GetDim();
        if constexpr (std::is_same_v<DataType, knowhere::fp32>) {
            return 4 * dim;
        } else if constexpr (std::is_same_v<DataType, knowhere::fp16>) {
            return 2 * dim;
        } else if constexpr (std::is_same_v<DataType, knowhere::bf16>) {
            return 2 * dim;
        }
        LOG_KNOWHERE_ERROR_ << "Unsupported data type";
        return std::nullopt;
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        return index_node_->HasRawData(metric_type);
    }

    bool
    IsIndexRefineEnabled() const override {
        return index_node_->IsIndexRefineEnabled();
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        return index_node_->GetIndexMeta(std::move(cfg));
    }

    Status
    Serialize(BinarySet& binset) const override {
        return index_node_->Serialize(binset);
    }

    expected<LoadRequirements>
    InspectLoadRequirements(const BinarySet& binset, std::shared_ptr<Config> cfg) override {
        return index_node_->InspectLoadRequirements(binset, std::move(cfg));
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg, milvus::OpContext* op_context) override {
        return index_node_->Deserialize(binset, std::move(cfg), op_context);
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg,
                        milvus::OpContext* op_context) override {
        return index_node_->DeserializeFromFile(filename, std::move(cfg), op_context);
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return index_node_->CreateConfig();
    }

    int64_t
    Dim() const override {
        return index_node_->Dim();
    }

    int64_t
    Size() const override {
        return index_node_->Size();
    }

    int64_t
    Count() const override {
        return index_node_->Count();
    }

    bool
    NeedBitsetExactCount() const override {
        return index_node_->NeedBitsetExactCount();
    }

    IdMap&
    GetIdMap() override {
        return index_node_->GetIdMap();
    }

    const IdMap&
    GetIdMap() const override {
        return index_node_->GetIdMap();
    }

    void
    SetIdMapType(IdMap::Type type) override {
        index_node_->SetIdMapType(type);
    }

    int64_t
    MapOutToIn(int64_t out_id) const override {
        return index_node_->MapOutToIn(out_id);
    }

    Status
    CompactOutToIn(const int64_t* out_ids, size_t count, std::vector<int64_t>& compact_ids) const override {
        return index_node_->CompactOutToIn(out_ids, count, compact_ids);
    }

    expected<PreparedBitset>
    PrepareBitset(BitsetView bitset) const override {
        return index_node_->PrepareBitset(bitset);
    }

    Status
    FinalizeIdMap() override {
        return index_node_->FinalizeIdMap();
    }

    std::string
    Type() const override {
        return index_node_->Type();
    }

 private:
    std::unique_ptr<IndexNode> index_node_;
};

}  // namespace knowhere

#endif /* INDEX_NODE_DATA_MOCK_WRAPPER_H */
