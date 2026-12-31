// Copyright (C) 2019-2024 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#include <faiss/IndexPreTransform.h>
#include <faiss/IndexRaBitQ.h>
#include <faiss/cppcontrib/knowhere/IndexBinaryScalarQuantizer.h>
#include <faiss/cppcontrib/knowhere/IndexCosine.h>
#include <faiss/cppcontrib/knowhere/IndexFlat.h>
#include <faiss/cppcontrib/knowhere/IndexHNSWBinary.h>
#include <faiss/cppcontrib/knowhere/IndexHNSWRaBitQ.h>
#include <faiss/cppcontrib/knowhere/IndexSQ4Uniform.h>
#include <faiss/cppcontrib/knowhere/MetricType.h>
#include <faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h>
#include <faiss/cppcontrib/knowhere/impl/HnswSearcher.h>
#include <faiss/cppcontrib/knowhere/impl/RaBitQBuildUtils.h>
#include <faiss/cppcontrib/knowhere/impl/additional_io.h>
#include <faiss/cppcontrib/knowhere/utils/Bitset.h>
#include <faiss/utils/Heap.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/metric.h"
#include "faiss/cppcontrib/knowhere/IndexHNSW.h"
#include "faiss/cppcontrib/knowhere/IndexRefine.h"
#include "faiss/cppcontrib/knowhere/index_io.h"
#include "faiss/impl/mapped_io.h"
#include "index/clustering_config.h"
#include "index/hnsw/faiss_hnsw_config.h"
#include "index/hnsw/hnsw.h"
#include "index/hnsw/impl/DummyVisitor.h"
#include "index/hnsw/impl/FederVisitor.h"
#include "index/hnsw/impl/IndexBruteForceWrapper.h"
#include "index/hnsw/impl/IndexConditionalWrapper.h"
#include "index/hnsw/impl/IndexHNSWWrapper.h"
#include "index/hnsw/impl/IndexWrapperCosine.h"
#include "index/hnsw/impl/RaBitQSearchParameters.h"
#include "index/refine/refine_utils.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/task.h"
#include "knowhere/comp/time_recorder.h"
#include "knowhere/config.h"
#include "knowhere/context.h"
#include "knowhere/expected.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/log.h"
#include "knowhere/range_util.h"
#include "knowhere/utils.h"

#if defined(NOT_COMPILE_FOR_SWIG) && !defined(KNOWHERE_WITH_LIGHT)
#include "knowhere/prometheus_client.h"
#endif

namespace knowhere {

//
class BaseFaissIndexNode : public IndexNode {
 public:
    BaseFaissIndexNode(const int32_t& version, const Object& object) : IndexNode(version) {
        build_pool = ThreadPool::GetGlobalBuildThreadPool();
        search_pool = ThreadPool::GetGlobalSearchThreadPool();
    }

    bool
    IsAdditionalScalarSupported(bool is_mv_only) const override {
        if (is_mv_only) {
            return true;
        }
        return false;
    }

    bool
    NeedBitsetExactCount() const override {
        return true;
    }

    //
    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        // config
        const BaseConfig& base_cfg = static_cast<const FaissHnswConfig&>(*cfg);

        // use build_pool_ to make sure the OMP threads spawned by index_->train etc
        // can inherit the low nice value of threads in build_pool_.
        auto tryObj =
            build_pool
                ->push([&] {
                    std::unique_ptr<ThreadPool::ScopedBuildOmpSetter> setter;
                    if (base_cfg.num_build_thread.has_value()) {
                        setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>(base_cfg.num_build_thread.value());
                    } else {
                        setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>();
                    }
                    return TrainInternal(dataset, *cfg);
                })
                .getTry();

        if (!tryObj.hasValue()) {
            LOG_KNOWHERE_WARNING_ << "faiss internal error: " << tryObj.exception().what();
            return Status::faiss_inner_error;
        }

        return tryObj.value();
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        const BaseConfig& base_cfg = static_cast<const FaissHnswConfig&>(*cfg);

        // use build_pool_ to make sure the OMP threads spawned by index_->train etc
        // can inherit the low nice value of threads in build_pool_.
        auto tryObj =
            build_pool
                ->push([&] {
                    std::unique_ptr<ThreadPool::ScopedBuildOmpSetter> setter;
                    if (base_cfg.num_build_thread.has_value()) {
                        setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>(base_cfg.num_build_thread.value());
                    } else {
                        setter = std::make_unique<ThreadPool::ScopedBuildOmpSetter>();
                    }
                    return AddInternal(dataset, *cfg);
                })
                .getTry();

        if (!tryObj.hasValue()) {
            LOG_KNOWHERE_WARNING_ << "faiss internal error: " << tryObj.exception().what();
            return Status::faiss_inner_error;
        }

        return tryObj.value();
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        // todo
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not implemented");
    }

 protected:
    std::shared_ptr<ThreadPool> build_pool;
    std::shared_ptr<ThreadPool> search_pool;

    // train impl
    virtual Status
    TrainInternal(const DataSetPtr dataset, const Config& cfg) = 0;

    // add impl
    virtual Status
    AddInternal(const DataSetPtr dataset, const Config& cfg) = 0;
};

// returns true if the text of FaissException is about non-recognizing fourcc
static inline bool
is_faiss_fourcc_error(const char* what) {
    if (what == nullptr) {
        return false;
    }

    std::string error_msg(what);

    // check if this is fourCC problem
    return (error_msg.find("Index type") != std::string::npos) &&
           (error_msg.find("not recognized") != std::string::npos);
}

//
class BaseFaissRegularIndexNode : public BaseFaissIndexNode {
 public:
    BaseFaissRegularIndexNode(const int32_t& version, const Object& object)
        : BaseFaissIndexNode(version, object), indexes(1, nullptr) {
    }

    Status
    Serialize(BinarySet& binset) const override {
        if (isIndexEmpty()) {
            return Status::empty_index;
        }

        try {
            MemoryIOWriter writer;
            if (indexes.size() > 1) {
                // this is a hack for compatibility, faiss index has 4-byte header to indicate index category
                // create a new one to distinguish MV faiss hnsw from faiss hnsw
                faiss::cppcontrib::knowhere::write_mv(&writer);
                writeHeader(&writer);
                for (const auto& index : indexes) {
                    faiss::cppcontrib::knowhere::write_index(index.get(), &writer);
                }

                std::shared_ptr<uint8_t[]> data(writer.data());
                binset.Append(Type(), data, writer.tellg());
            } else {
                faiss::cppcontrib::knowhere::write_index(indexes[0].get(), &writer);
                std::shared_ptr<uint8_t[]> data(writer.data());
                binset.Append(Type(), data, writer.tellg());
            }
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> config, milvus::OpContext* op_context) override {
        auto binary = binset.GetByName(Type());
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
            return Status::invalid_binary_set;
        }

        MemoryIOReader reader(binary->data.get(), binary->size);
        try {
            // this is a hack for compatibility, faiss index has 4-byte header to indicate index category
            // create a new one to distinguish MV faiss hnsw from faiss hnsw
            bool is_mv = faiss::cppcontrib::knowhere::read_is_mv(&reader);
            if (is_mv) {
                LOG_KNOWHERE_INFO_ << "start to load index by mv";
                uint32_t v = readHeader(&reader);
                indexes.resize(v);
                LOG_KNOWHERE_INFO_ << "read " << v << " mvs";
                for (uint32_t i = 0; i < v; ++i) {
                    auto read_index = std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(&reader));
                    indexes[i].reset(read_index.release());
                }
            } else {
                reader.reset();
                auto read_index = std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(&reader));
                indexes[0].reset(read_index.release());
            }
        } catch (const std::exception& e) {
            if (is_faiss_fourcc_error(e.what())) {
                LOG_KNOWHERE_WARNING_ << "faiss does not recognize the input index: " << e.what();
                return Status::invalid_serialized_index_type;
            } else {
                LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
                return Status::faiss_inner_error;
            }
        }

        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> config,
                        milvus::OpContext* op_context) override {
        auto cfg = static_cast<const knowhere::BaseConfig&>(*config);

        int io_flags = 0;
        if (cfg.enable_mmap.value()) {
            io_flags |= faiss::cppcontrib::knowhere::IO_FLAG_MMAP_IFC;
        }

        try {
            // this is a hack for compatibility, faiss index has 4-byte header to indicate index category
            // create a new one to distinguish MV faiss hnsw from faiss hnsw
            bool is_mv = faiss::cppcontrib::knowhere::read_is_mv(filename.data());
            if (is_mv) {
                auto read_index = [&](faiss::IOReader* r) {
                    LOG_KNOWHERE_INFO_ << "start to load index by mv";
                    faiss::cppcontrib::knowhere::read_is_mv(r);
                    uint32_t v = readHeader(r);
                    LOG_KNOWHERE_INFO_ << "read " << v << " mvs";
                    indexes.resize(v);
                    for (uint32_t i = 0; i < v; ++i) {
                        auto read_index =
                            std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(r, io_flags));
                        indexes[i].reset(read_index.release());
                    }
                };
                if ((io_flags & faiss::cppcontrib::knowhere::IO_FLAG_MMAP_IFC) ==
                    faiss::cppcontrib::knowhere::IO_FLAG_MMAP_IFC) {
                    // enable mmap-supporting IOReader
                    auto owner = std::make_shared<faiss::MmappedFileMappingOwner>(filename.data());
                    faiss::MappedFileIOReader reader(owner);
                    read_index(&reader);
                } else {
                    faiss::FileIOReader reader(filename.data());
                    read_index(&reader);
                }
            } else {
                auto read_index =
                    std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(filename.data(), io_flags));
                indexes[0].reset(read_index.release());
            }
        } catch (const std::exception& e) {
            if (is_faiss_fourcc_error(e.what())) {
                LOG_KNOWHERE_WARNING_ << "faiss does not recognize the input index: " << e.what();
                return Status::invalid_serialized_index_type;
            } else {
                LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
                return Status::faiss_inner_error;
            }
        }

        return Status::success;
    }

    //
    int64_t
    Dim() const override {
        if (isIndexEmpty()) {
            return -1;
        }

        return indexes[0]->d;
    }

    int64_t
    Count() const override {
        if (isIndexEmpty()) {
            return -1;
        }
        int64_t count = 0;
        for (const auto& index : indexes) {
            count += index->ntotal;
        }

        // total number of indexed vectors
        return count;
    }

    int64_t
    Size() const override {
        if (isIndexEmpty()) {
            return 0;
        }

        // a temporary yet expensive workaround
        faiss::cppcontrib::knowhere::CountSizeIOWriter writer;
        for (const auto& index : indexes) {
            faiss::cppcontrib::knowhere::write_index(index.get(), &writer);
        }

        // todo
        return writer.total_size;
    }

    Status
    FinalizeIdMap() override {
        auto status = IndexNode::FinalizeIdMap();
        if (status != Status::success) {
            return status;
        }
        BuildBitsetOutIds();
        return Status::success;
    }

 protected:
    int64_t
    MapLocalIdToSearchResultId(size_t index_id, int64_t local_id) const {
        if (local_id < 0) {
            return local_id;
        }
        if (!labels.empty()) {
            return labels[index_id]->operator[](local_id);
        }
        return local_id;
    }

    void
    BuildBitsetOutIds() {
        // Multi-index HNSW selectors see local FAISS ids; filters use public ids.
        bitset_out_ids_.clear();
        if (labels.size() <= 1) {
            return;
        }
        const auto use_ebl_map =
            emb_list_offset_ != nullptr && emb_list_strategy_ != nullptr && emb_list_strategy_->NeedsBaseIndexIDMap();
        const auto& id_map = GetIdMap();
        const auto& in_to_out_ebl_ids = id_map.InToOutIds(IdMap::Domain::EMB_LIST);
        const auto& in_to_out_ids = id_map.InToOutIds();

        bitset_out_ids_.resize(labels.size());
        for (size_t index_id = 0; index_id < labels.size(); ++index_id) {
            const auto& local_labels = *labels[index_id];
            std::vector<int32_t> mapped_out_ids;
            mapped_out_ids.reserve(local_labels.size());
            for (const auto in_id : local_labels) {
                int64_t out_id = in_id;
                if (use_ebl_map && !in_to_out_ebl_ids.empty()) {
                    out_id = in_to_out_ebl_ids[in_id];
                } else if (!use_ebl_map && !in_to_out_ids.empty()) {
                    out_id = in_to_out_ids[in_id];
                }
                mapped_out_ids.push_back(static_cast<int32_t>(out_id));
            }

            IdArray out_ids;
            out_ids.SetType(IdArray::Type::ARRAY);
            if (!mapped_out_ids.empty()) {
                out_ids.Set(mapped_out_ids.data(), mapped_out_ids.size());
            }
            bitset_out_ids_[index_id] = std::move(out_ids);
        }
    }

    void
    PrepareBitsetForSubIndex(BitsetView& bitset, size_t index_id) const {
        const auto& out_ids = bitset_out_ids_[index_id];
        // The prepared count is global; only selector id translation changes.
        const auto valid_count = bitset.size() - bitset.count();

        bitset.set_id_offset(0);
        bitset.set_out_ids(out_ids, out_ids.size());
        bitset.set_vector_count(out_ids.size());
        bitset.set_filter_count(out_ids.size() - valid_count);
    }

 protected:
    // it is std::shared_ptr, not std::unique_ptr, because it can be
    //    shared with FaissHnswIterator
    std::vector<std::shared_ptr<faiss::Index>> indexes;
    // Local FAISS id -> global vector id labels for each sub-index.
    std::vector<std::shared_ptr<std::vector<uint32_t>>> labels;
    // Local FAISS id -> public id for multi-index selectors.
    std::vector<IdArray> bitset_out_ids_;

    // Prefix sums of sub-index row counts.
    std::vector<uint32_t> index_rows_sum;
    // Global vector id -> internal offset in multi-index storage.
    std::vector<uint32_t> label_to_internal_offset;

    int
    getIndexToSearchByScalarInfo(const BitsetView& bitset) const {
        if (indexes.size() == 1) {
            return 0;
        }
        if (bitset.empty()) {
            LOG_KNOWHERE_WARNING_ << "partition key value not correctly set";
            return -1;
        }
        size_t first_valid_index = bitset.get_first_valid_index();
        if (first_valid_index >= label_to_internal_offset.size()) {
            return 0;
        }
        first_valid_index = label_to_internal_offset[first_valid_index];
        auto it = std::upper_bound(index_rows_sum.begin(), index_rows_sum.end(), first_valid_index);

        if (it == index_rows_sum.end()) {
            LOG_KNOWHERE_WARNING_ << "can not find vector of offset " << first_valid_index;
            return -1;
        }
        return std::distance(index_rows_sum.begin(), it) - 1;
    }

    void
    writeHeader(faiss::IOWriter* f) const {
        uint32_t version = 0;
        faiss::cppcontrib::knowhere::write_value(version, f);
        uint32_t size = indexes.size();
        faiss::cppcontrib::knowhere::write_value(size, f);
        uint32_t cluster_size = labels.size();
        faiss::cppcontrib::knowhere::write_value(cluster_size, f);
        for (const auto& label : labels) {
            faiss::cppcontrib::knowhere::write_vector(*label, f);
        }
        faiss::cppcontrib::knowhere::write_vector(index_rows_sum, f);
        faiss::cppcontrib::knowhere::write_vector(label_to_internal_offset, f);
    }

    uint32_t
    readHeader(faiss::IOReader* f) {
        [[maybe_unused]] uint32_t version = faiss::cppcontrib::knowhere::read_value(f);
        const uint32_t size = faiss::cppcontrib::knowhere::read_value(f);
        const uint32_t cluster_size = faiss::cppcontrib::knowhere::read_value(f);
        labels.resize(cluster_size);

        for (uint32_t j = 0; j < cluster_size; ++j) {
            labels[j] = std::make_shared<std::vector<uint32_t>>();
            faiss::cppcontrib::knowhere::read_vector(*labels[j], f);
        }
        faiss::cppcontrib::knowhere::read_vector(index_rows_sum, f);
        faiss::cppcontrib::knowhere::read_vector(label_to_internal_offset, f);
        return size;
    }

    bool
    isIndexEmpty() const {
        if (indexes.empty()) {
            return true;
        }
        for (const auto& index : indexes) {
            if (index == nullptr) {
                return true;
            }
        }
        return false;
    }
};

namespace {

bool
convert_rows_to_fp32(const void* const __restrict src_in, float* const __restrict dst,
                     const DataFormatEnum src_data_format, const uint32_t* const __restrict offsets, const size_t nrows,
                     const size_t dim) {
    if (src_data_format == DataFormatEnum::fp16) {
        const knowhere::fp16* const src = reinterpret_cast<const knowhere::fp16*>(src_in);
        for (size_t i = 0; i < nrows; i++) {
            for (size_t j = 0; j < dim; ++j) {
                dst[i * dim + j] = static_cast<float>(src[offsets[i] * dim + j]);
            }
        }
        return true;
    } else if (src_data_format == DataFormatEnum::bf16) {
        const knowhere::bf16* const src = reinterpret_cast<const knowhere::bf16*>(src_in);
        for (size_t i = 0; i < nrows; i++) {
            for (size_t j = 0; j < dim; ++j) {
                dst[i * dim + j] = static_cast<float>(src[offsets[i] * dim + j]);
            }
        }
        return true;
    } else if (src_data_format == DataFormatEnum::fp32) {
        const knowhere::fp32* const src = reinterpret_cast<const knowhere::fp32*>(src_in);
        for (size_t i = 0; i < nrows; i++) {
            for (size_t j = 0; j < dim; ++j) {
                dst[i * dim + j] = src[offsets[i] * dim + j];
            }
        }
        return true;
    } else if (src_data_format == DataFormatEnum::int8) {
        const knowhere::int8* const src = reinterpret_cast<const knowhere::int8*>(src_in);
        for (size_t i = 0; i < nrows; i++) {
            for (size_t j = 0; j < dim; ++j) {
                dst[i * dim + j] = static_cast<float>(src[offsets[i] * dim + j]);
            }
        }
        return true;
    } else if (src_data_format == DataFormatEnum::bin1) {
        const knowhere::bin1* const src = reinterpret_cast<const knowhere::bin1*>(src_in);
        auto uint8_dim = (dim + 7) / 8;
        for (size_t i = 0; i < nrows; i++) {
            for (size_t j = 0; j < uint8_dim; ++j) {
                dst[i * dim + j] = static_cast<float>(src[offsets[i] * uint8_dim + j]);
            }
        }
        return true;
    } else {
        // unknown
        return false;
    }
}

bool
convert_rows_to_fp32(const void* const __restrict src_in, float* const __restrict dst,
                     const DataFormatEnum src_data_format, const size_t start_row, const size_t nrows,
                     const size_t dim) {
    if (src_data_format == DataFormatEnum::fp16) {
        const knowhere::fp16* const src = reinterpret_cast<const knowhere::fp16*>(src_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i] = static_cast<float>(src[i + start_row * dim]);
        }
        return true;
    } else if (src_data_format == DataFormatEnum::bf16) {
        const knowhere::bf16* const src = reinterpret_cast<const knowhere::bf16*>(src_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i] = static_cast<float>(src[i + start_row * dim]);
        }
        return true;
    } else if (src_data_format == DataFormatEnum::fp32) {
        const knowhere::fp32* const src = reinterpret_cast<const knowhere::fp32*>(src_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i] = src[i + start_row * dim];
        }
        return true;
    } else if (src_data_format == DataFormatEnum::int8) {
        const knowhere::int8* const src = reinterpret_cast<const knowhere::int8*>(src_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i] = static_cast<float>(src[i + start_row * dim]);
        }
        return true;
    } else if (src_data_format == DataFormatEnum::bin1) {
        // NOTE: This is a little bit weird conversion. The source (`src_in`) is a uint8_t byte stream,
        // where each query_row has ((dim + 7) / 8) * 8 bits, and the total is nrows * ((dim + 7) / 8) * 8 bits.
        // But the final format required is nrows * dim * 32 bits (float).
        // There are actually two conversions happening here:
        // 1. Each uint8_t value must be converted to float (in `BinaryFlatCodesDC::set_query` inside
        //    IndexBinaryScalarQuantizer, it will be converted back to uint8_t). [same as int8]
        // 2. Each row must occupy dim * 32 bits of space, even if not all bits are filled;
        //    this is required by the convention set by IndexBinaryScalarQuantizer::sa_encode.
        const knowhere::bin1* const src = reinterpret_cast<const knowhere::bin1*>(src_in);
        auto uint8_dim = (dim + 7) / 8;
        for (size_t i = 0; i < nrows; i++) {
            for (size_t j = 0; j < uint8_dim; j++) {
                dst[i * dim + j] = static_cast<float>(src[(start_row + i) * uint8_dim + j]);
            }
        }
        return true;
    } else {
        // unknown
        return false;
    }
}

bool
convert_rows_from_fp32(const float* const __restrict src, void* const __restrict dst_in,
                       const DataFormatEnum dst_data_format, const size_t start_row, const size_t nrows,
                       const size_t dim) {
    if (dst_data_format == DataFormatEnum::fp16) {
        knowhere::fp16* const dst = reinterpret_cast<knowhere::fp16*>(dst_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i + start_row * dim] = static_cast<knowhere::fp16>(src[i]);
        }
        return true;
    } else if (dst_data_format == DataFormatEnum::bf16) {
        knowhere::bf16* const dst = reinterpret_cast<knowhere::bf16*>(dst_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i + start_row * dim] = static_cast<knowhere::bf16>(src[i]);
        }
        return true;
    } else if (dst_data_format == DataFormatEnum::fp32) {
        knowhere::fp32* const dst = reinterpret_cast<knowhere::fp32*>(dst_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            dst[i + start_row * dim] = src[i];
        }
        return true;
    } else if (dst_data_format == DataFormatEnum::int8) {
        knowhere::int8* const dst = reinterpret_cast<knowhere::int8*>(dst_in);
        for (size_t i = 0; i < nrows * dim; i++) {
            KNOWHERE_THROW_IF_NOT_MSG(src[i] >= std::numeric_limits<knowhere::int8>::min() &&
                                          src[i] <= std::numeric_limits<knowhere::int8>::max(),
                                      "convert float to int8_t overflow");
            dst[i + start_row * dim] = static_cast<knowhere::int8>(src[i]);
        }
        return true;
    } else if (dst_data_format == DataFormatEnum::bin1) {
        knowhere::bin1* const dst = reinterpret_cast<knowhere::bin1*>(dst_in);
        auto uint8_dim = (dim + 7) / 8;
        for (size_t i = 0; i < nrows * uint8_dim; i++) {
            KNOWHERE_THROW_IF_NOT_MSG(src[i] >= std::numeric_limits<knowhere::bin1>::min() &&
                                          src[i] <= std::numeric_limits<knowhere::bin1>::max(),
                                      "convert float to bin1(uint8_t) overflow");
            dst[i + start_row * uint8_dim] = static_cast<knowhere::bin1>(src[i]);
        }
        return true;
    } else {
        // unknown
        return false;
    }
}

//
DataSetPtr
convert_ds_to_float(const DataSetPtr& src, DataFormatEnum data_format) {
    if (data_format == DataFormatEnum::fp32) {
        return src;
    } else if (data_format == DataFormatEnum::fp16) {
        return ConvertFromDataTypeIfNeeded<knowhere::fp16>(src);
    } else if (data_format == DataFormatEnum::bf16) {
        return ConvertFromDataTypeIfNeeded<knowhere::bf16>(src);
    } else if (data_format == DataFormatEnum::int8) {
        return ConvertFromDataTypeIfNeeded<knowhere::int8>(src);
    } else if (data_format == DataFormatEnum::bin1) {
        return ConvertFromDataTypeIfNeeded<knowhere::bin1>(src);
    }
    return nullptr;
}

Status
add_to_index(faiss::Index* const __restrict index, const DataSetPtr& dataset, const DataFormatEnum data_format) {
    const auto* data = dataset->GetTensor();
    const auto rows = dataset->GetRows();
    const auto dim = dataset->GetDim();

    if (data_format == DataFormatEnum::fp32) {
        // add as is
        index->add(rows, reinterpret_cast<const float*>(data));
    } else {
        // convert data into float in pieces and add to the index
        constexpr int64_t n_tmp_rows = 4096;
        std::unique_ptr<float[]> tmp = std::make_unique<float[]>(n_tmp_rows * dim);

        for (int64_t irow = 0; irow < rows; irow += n_tmp_rows) {
            const int64_t start_row = irow;
            const int64_t end_row = std::min(rows, start_row + n_tmp_rows);
            const int64_t count_rows = end_row - start_row;

            if (!convert_rows_to_fp32(data, tmp.get(), data_format, start_row, count_rows, dim)) {
                LOG_KNOWHERE_ERROR_ << "Unsupported data format";
                return Status::invalid_args;
            }

            // add
            index->add(count_rows, tmp.get());
        }
    }

    return Status::success;
}

Status
add_partial_dataset_to_index(faiss::Index* const __restrict index, const DataSetPtr& dataset,
                             const DataFormatEnum data_format, const std::vector<uint32_t>& ids) {
    const auto* data = dataset->GetTensor();

    if (ids.size() > dataset->GetRows()) {
        LOG_KNOWHERE_ERROR_ << "partial ids size larger than whole dataset size";
        return Status::invalid_args;
    }
    const int64_t rows = ids.size();
    const auto dim = dataset->GetDim();

    // convert data into float in pieces and add to the index
    constexpr int64_t n_tmp_rows = 4096;
    std::unique_ptr<float[]> tmp = std::make_unique<float[]>(n_tmp_rows * dim);

    for (int64_t irow = 0; irow < rows; irow += n_tmp_rows) {
        const int64_t start_row = irow;
        const int64_t end_row = std::min(rows, start_row + n_tmp_rows);
        const int64_t count_rows = end_row - start_row;

        if (!convert_rows_to_fp32(data, tmp.get(), data_format, ids.data() + start_row, count_rows, dim)) {
            LOG_KNOWHERE_ERROR_ << "Unsupported data format";
            return Status::invalid_args;
        }

        // add
        index->add(count_rows, tmp.get());
    }

    return Status::success;
}

// IndexFlat and IndexFlatCosine contain raw fp32 data
// IndexScalarQuantizer and IndexScalarQuantizerCosine may contain rar bf16 and fp16 data
//
// returns nullopt if an input index does not contain raw bf16, fp16 or fp32 data
std::optional<DataFormatEnum>
get_index_data_format(const faiss::Index* index) {
    // empty
    if (index == nullptr) {
        return std::nullopt;
    }

    // is it flat?
    // note: IndexFlatCosine preserves the original data, no cosine norm is applied.
    // Cast to baseline ::faiss::IndexFlat so this catches both the knowhere
    // Jaccard-aware subclass (fresh build path) and baseline variants produced
    // by the IxFI/IxF2 deserialization factory.
    auto index_flat = dynamic_cast<const ::faiss::IndexFlat*>(index);
    if (index_flat != nullptr) {
        return DataFormatEnum::fp32;
    }

    // is it binary (1-bit-direct)? Routed through
    // IndexBinaryScalarQuantizer, which replaces the legacy
    // IndexScalarQuantizer(QT_1bit_direct) path.
    if (dynamic_cast<const faiss::cppcontrib::knowhere::IndexBinaryScalarQuantizer*>(index) != nullptr) {
        return DataFormatEnum::bin1;
    }

    // is it sq? All SQ storage produced by knowhere now inherits from
    // baseline faiss::IndexScalarQuantizer (Cosine/SQ4U wrappers,
    // plain IndexHNSWSQ, and refine).
    if (auto* index_sq = dynamic_cast<const faiss::IndexScalarQuantizer*>(index)) {
        switch (index_sq->sq.qtype) {
            case faiss::ScalarQuantizer::QT_bf16:
                return DataFormatEnum::bf16;
            case faiss::ScalarQuantizer::QT_fp16:
                return DataFormatEnum::fp16;
            case faiss::ScalarQuantizer::QT_8bit_direct_signed:
                return DataFormatEnum::int8;
            default:
                return std::nullopt;
        }
    }

    // some other index
    return std::nullopt;
}

// there are chances that each partition split by scalar distribution is too small that we could not even train pq on it
// bcz 256 points are needed for a 8-bit pq training in faiss
// combine some small partitions to get a bigger one
// for example: scalar_info= {{1,2}, {3,4,5}, {1}}, base_rows = 3
// we will get {{2, 0}, {1}}, which means we combine the scalar id 0 and 2 together
std::vector<std::vector<int>>
combine_partitions(const std::vector<std::vector<uint32_t>>& scalar_info, const int64_t base_rows,
                   const bool preserve_large_groups = false) {
    auto scalar_size = scalar_info.size();
    std::vector<int> indices(scalar_size);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<int> sizes;
    sizes.reserve(scalar_size);
    for (const auto& id_list : scalar_info) {
        sizes.emplace_back(id_list.size());
    }
    std::sort(indices.begin(), indices.end(), [&sizes](size_t i1, size_t i2) { return sizes[i1] < sizes[i2]; });
    std::vector<std::vector<int>> res;
    std::vector<int> cur;
    int64_t cur_size = 0;
    auto append_tail = [&] {
        if (!cur.empty()) {
            if (res.empty()) {
                res.push_back(cur);
            } else {
                res.back().insert(res.back().end(), cur.begin(), cur.end());
            }
            cur.clear();
            cur_size = 0;
        }
    };
    for (auto i : indices) {
        if (preserve_large_groups && sizes[i] == 0) {
            continue;
        }
        if (preserve_large_groups && sizes[i] >= base_rows) {
            // Sorted sizes put all small groups first: finish their tail before preserving large groups.
            append_tail();
            res.push_back({i});
            continue;
        }
        cur_size += sizes[i];
        cur.push_back(i);
        if (cur_size >= base_rows) {
            res.push_back(cur);
            cur.clear();
            cur_size = 0;
        }
    }
    append_tail();
    return res;
}

}  // namespace

// Contains an iterator state
struct FaissHnswIteratorWorkspace {
    // hnsw.
    // this pointer is not owned.
    const faiss::cppcontrib::knowhere::HNSW* hnsw = nullptr;

    // nodes that we've already visited
    faiss::cppcontrib::knowhere::Bitset visited_nodes;

    // Computes distances.
    //   This needs to be wrapped with a sign change.
    std::unique_ptr<faiss::DistanceComputer> qdis;
    // Computes refine distances (if refine is available).
    //   This DOES NOT need to be wrapped with a sign change
    std::unique_ptr<faiss::DistanceComputer> qdis_refine;

    // for filtering out nodes
    BitsetView bitset;

    // accumulated alpha
    float accumulated_alpha = 0;

    // visitor
    DummyVisitor graph_visitor;

    // faiss hnsw search params (such as ef)
    faiss::cppcontrib::knowhere::SearchParametersHNSW search_params;

    // the query
    std::unique_ptr<float[]> query;

    // whether the initial search is done or not.
    // basically, upon initialization, we need to traverse to the largest
    //   hnsw layer.
    bool initial_search_done = false;

    // whether to scan the unfiltered points instead of traversing the graph.
    //   At high filter ratios the graph traversal visits almost every node while
    //   looking for the few unfiltered ones, so a sequential scan over the
    //   unfiltered points is much cheaper (kHnswSearchIteratorBFFilterThreshold).
    bool use_brute_force = false;

    // accumulated elements
    std::vector<DistId> dists;

    // TODO test for memory usage of this heap and add a metric monitoring it.
    faiss::cppcontrib::knowhere::IteratorMinHeap to_visit;
};

// Contains an iterator logic
class FaissHnswIterator : public IndexIterator {
 public:
    FaissHnswIterator(const std::shared_ptr<faiss::Index>& index_in,
                      const std::shared_ptr<std::vector<uint32_t>>& labels_in, std::unique_ptr<float[]>&& query_in,
                      const BitsetView& bitset_in, const int32_t ef_in, bool larger_is_closer,
                      const float refine_ratio = 0.5f, const std::vector<uint32_t>& label_to_internal_offset_in = {},
                      const uint32_t mv_base_offset_in = 0, bool use_knowhere_search_pool = true,
                      const SearchParametersHNSWWrapper* storage_params = nullptr)
        : IndexIterator(larger_is_closer, use_knowhere_search_pool, refine_ratio),
          index{index_in},
          labels{labels_in},
          label_to_internal_offset(label_to_internal_offset_in),
          mv_base_offset(mv_base_offset_in) {
        const bool high_filter_ratio =
            (bitset_in.count() >= (index->ntotal * HnswSearchThresholds::kHnswSearchKnnBFFilterThreshold));
        workspace.accumulated_alpha = high_filter_ratio ? std::numeric_limits<float>::max() : 1.0f;
        workspace.use_brute_force =
            (bitset_in.count() >= (index->ntotal * HnswSearchThresholds::kHnswSearchIteratorBFFilterThreshold));

        // set up a visitor
        workspace.graph_visitor = DummyVisitor();

        // A note about the sign of the result.
        // Our infra is build on structures that track elements with min distance.
        //   So, we multiply distances to (-1) if we need to track max distance,
        //   such as COSINE or IP distances. And, of course, we'll need to multiply
        //   to (-1) again after we're done.

        // TODO: upgrade to refine options && cosine
        const faiss::cppcontrib::knowhere::IndexRefine* index_refine =
            dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(index.get());
        if (index_refine != nullptr) {
            const faiss::cppcontrib::knowhere::IndexHNSW* index_hnsw =
                dynamic_cast<const faiss::cppcontrib::knowhere::IndexHNSW*>(index_refine->base_index);
            if (index_hnsw == nullptr) {
                // todo: turn constructor into a factory method
                KNOWHERE_THROW_MSG("FaissHnswIterator: refine base index is not an IndexHNSW");
            }

            workspace.hnsw = &index_hnsw->hnsw;

            // wrap a sign, if needed
            workspace.qdis.reset(storage_params ? storage_params->storage_distance_computer(index_hnsw)
                                                : index_hnsw->get_distance_computer());
            if (larger_is_closer) {
                auto negated = std::make_unique<faiss::NegativeDistanceComputer>(workspace.qdis.get());
                workspace.qdis.release();
                workspace.qdis = std::move(negated);
            }

            if (refine_ratio != 0) {
                // the refine is needed

                // a tricky point here.
                // Basically, if out hnsw index's storage is HasInverseL2Norms, then
                //   this is a cosine index. But because refine always keeps original
                //   data, then we need to use a wrapper over a distance computer
                const faiss::cppcontrib::knowhere::HasInverseL2Norms* has_l2_norms =
                    dynamic_cast<const faiss::cppcontrib::knowhere::HasInverseL2Norms*>(index_hnsw->storage);
                if (has_l2_norms != nullptr) {
                    // add a cosine wrapper over it
                    // DO NOT WRAP A SIGN, by design
                    workspace.qdis_refine = std::unique_ptr<faiss::DistanceComputer>(
                        new faiss::cppcontrib::knowhere::WithCosineNormDistanceComputer(
                            has_l2_norms->get_inverse_l2_norms(), index->d,
                            std::unique_ptr<faiss::DistanceComputer>(
                                index_refine->refine_index->get_distance_computer())));
                } else {
                    // use it as is
                    // DO NOT WRAP A SIGN, by design
                    workspace.qdis_refine =
                        std::unique_ptr<faiss::DistanceComputer>(index_refine->refine_index->get_distance_computer());
                }
            } else {
                // the refine is not needed
                workspace.qdis_refine = nullptr;
            }
        } else {
            const faiss::cppcontrib::knowhere::IndexHNSW* index_hnsw =
                dynamic_cast<const faiss::cppcontrib::knowhere::IndexHNSW*>(index.get());
            if (index_hnsw == nullptr) {
                // todo: turn constructor into a factory method
                KNOWHERE_THROW_MSG("FaissHnswIterator: index is not an IndexHNSW");
            }

            workspace.hnsw = &index_hnsw->hnsw;

            // wrap a sign, if needed
            workspace.qdis.reset(storage_params ? storage_params->storage_distance_computer(index_hnsw)
                                                : index_hnsw->get_distance_computer());
            if (larger_is_closer) {
                auto negated = std::make_unique<faiss::NegativeDistanceComputer>(workspace.qdis.get());
                workspace.qdis.release();
                workspace.qdis = std::move(negated);
            }
        }

        // set query
        workspace.qdis->set_query(query_in.get());

        if (workspace.qdis_refine != nullptr) {
            workspace.qdis_refine->set_query(query_in.get());
        }

        // set up a buffer that tracks visited points
        workspace.visited_nodes = faiss::cppcontrib::knowhere::Bitset::create_cleared(index->ntotal);

        workspace.search_params.efSearch = ef_in;
        // no need to set this one, use bitsetview directly
        workspace.search_params.sel = nullptr;

        // set up a bitset for filtering database points that we traverse
        workspace.bitset = bitset_in;

        // initial search starts as 'not done'
        workspace.initial_search_done = false;

        // save a query
        workspace.query = std::move(query_in);
    }

 protected:
    // Computes distances to every unfiltered point and stores them into workspace.dists.
    //   The stored values follow the sign convention of workspace.qdis (negated for similarity
    //   metrics), so the post-processing in next_batch() applies unchanged. If a refine index is
    //   available, its exact distances are used, the same as the brute-force kNN Search does.
    template <typename FilterT>
    void
    brute_force_scan(FilterT& filter) {
        // workspace.qdis is already sign-wrapped; workspace.qdis_refine is not.
        const bool use_refine = (workspace.qdis_refine != nullptr);
        auto& qdis = use_refine ? *workspace.qdis_refine : *workspace.qdis;
        const float sign =
            (use_refine && faiss::cppcontrib::knowhere::is_similarity_metric(index->metric_type)) ? -1.0f : 1.0f;
        const faiss::idx_t ntotal = index->ntotal;

        faiss::idx_t ids[4];
        size_t n_ids = 0;
        for (faiss::idx_t i = 0; i < ntotal; i++) {
            if (!filter.is_member(i)) {
                continue;
            }
            ids[n_ids++] = i;
            if (n_ids == 4) {
                float dis[4];
                qdis.distances_batch_4(ids[0], ids[1], ids[2], ids[3], dis[0], dis[1], dis[2], dis[3]);
                for (size_t j = 0; j < 4; j++) {
                    workspace.dists.emplace_back(ids[j], sign * dis[j]);
                }
                n_ids = 0;
            }
        }
        for (size_t j = 0; j < n_ids; j++) {
            workspace.dists.emplace_back(ids[j], sign * qdis(ids[j]));
        }
    }

    template <typename FilterT>
    void
    next_batch(std::function<void(const std::vector<DistId>&)> batch_handler, FilterT& filter) {
        //
        using searcher_type =
            faiss::cppcontrib::knowhere::v2_hnsw_searcher<faiss::DistanceComputer, DummyVisitor,
                                                          faiss::cppcontrib::knowhere::Bitset, FilterT>;

        using storage_idx_t = typename searcher_type::storage_idx_t;
        using idx_t = typename searcher_type::idx_t;

        searcher_type searcher(*workspace.hnsw, *workspace.qdis, workspace.graph_visitor, workspace.visited_nodes,
                               filter, 1.0f, &workspace.search_params);

        // whether to track hnsw stats
        constexpr bool track_hnsw_stats = true;

        if (workspace.use_brute_force) {
            // emit every unfiltered point in a single batch; the base class keeps
            //   them in a heap and returns them in order.
            if (!workspace.initial_search_done) {
                brute_force_scan(filter);
                workspace.initial_search_done = true;
            }
        } else if (!workspace.initial_search_done) {
            // accumulate elements for a new batch
            faiss::cppcontrib::knowhere::HNSWStats stats;

            // is the graph empty?
            if (searcher.hnsw.entry_point != -1) {
                // not empty

                // perform a search starting from the initial point
                storage_idx_t nearest = searcher.hnsw.entry_point;
                float d_nearest = searcher.qdis(nearest);

                // iterate through upper levels
                faiss::cppcontrib::knowhere::HNSWStats bottom_levels_stats =
                    searcher.greedy_search_top_levels(nearest, d_nearest);

                // update stats
                if (track_hnsw_stats) {
                    stats.combine(bottom_levels_stats);
                }

                //
                searcher.graph_visitor.visit_level(0);

                // initialize the container for candidates
                const idx_t n_candidates = workspace.search_params.efSearch;
                faiss::cppcontrib::knowhere::NeighborSetDoublePopList retset(n_candidates);

                // initialize retset with a single 'nearest' point
                {
                    if (!searcher.filter.is_member(nearest)) {
                        retset.insert(faiss::cppcontrib::knowhere::Neighbor(
                            nearest, d_nearest, faiss::cppcontrib::knowhere::Neighbor::kInvalid));
                    } else {
                        retset.insert(faiss::cppcontrib::knowhere::Neighbor(
                            nearest, d_nearest, faiss::cppcontrib::knowhere::Neighbor::kValid));
                    }

                    searcher.visited_nodes[nearest] = true;
                }

                // perform the search of the level 0.
                faiss::cppcontrib::knowhere::HNSWStats local_stats =
                    searcher.search_on_a_level(retset, 0, &workspace.to_visit, workspace.accumulated_alpha);
                if (track_hnsw_stats) {
                    stats.combine(local_stats);
                }

                // populate the result
                workspace.dists.reserve(retset.size());
                for (size_t i = 0; i < retset.size(); i++) {
                    workspace.dists.emplace_back(retset[i].id, retset[i].distance);
                }
            }

            workspace.initial_search_done = true;
        } else {
            // the initial batch is accumulated

            workspace.dists.clear();

            // TODO: currently each time iterator.Next() is called, we return 1 result but adds more than 1 results to
            // to_visit. Consider limit the size of visit by searching 1 step only after several Next() calls. Careful:
            // how does such strategy affect the correctness of the search?
            faiss::cppcontrib::knowhere::IteratorMinHeap* to_visit_ptr = &workspace.to_visit;

            while (!to_visit_ptr->empty()) {
                auto top = to_visit_ptr->top();
                to_visit_ptr->pop();

                auto add_search_candidate = [to_visit_ptr](auto neighbor) {
                    to_visit_ptr->push(neighbor);
                    return true;
                };

                searcher.evaluate_single_node(top.id, 0, workspace.accumulated_alpha, add_search_candidate);

                if (searcher.filter.is_member(top.id)) {
                    workspace.dists.emplace_back(top.id, top.distance);
                    break;
                }
            }
        }

        // Multiply distances to (-1) in case of IP and COSINE distances,
        //   because workspace.qdis() does so.
        // We need to ensure that we pass positive distances into batch_handler(),
        //   thus we need to negate the sign from workspace.qdis().
        if (faiss::cppcontrib::knowhere::is_similarity_metric(index->metric_type)) {
            for (auto& p : workspace.dists) {
                p.val = -p.val;
            }
        }

        if (labels != nullptr) {
            for (auto& p : workspace.dists) {
                p.id = p.id < 0 ? p.id : labels->operator[](p.id);
            }
        }

        // pass back to the handler
        batch_handler(workspace.dists);

        // clear the current batch of processed elements
        workspace.dists.clear();
    }

    void
    next_batch(std::function<void(const std::vector<DistId>&)> batch_handler) override {
        if (workspace.bitset.empty()) {
            using filter_type = faiss::IDSelectorAll;
            filter_type sel;

            next_batch(batch_handler, sel);
        } else {
            using filter_type = knowhere::BitsetViewIDSelector;
            filter_type sel(workspace.bitset);

            next_batch(batch_handler, sel);
        }
    }

    float
    raw_distance(int64_t id) override {
        if (label_to_internal_offset.empty()) {
            return workspace.qdis_refine->operator()(id);
        }
        // todo: Currently, next-batch returns quant results that have already been mapped to labels (external_id),
        // but refine requires the internal offset within the mv-index, so we need to map them back.
        // This reverse mapping is actually quite wasteful.
        // The best solution is to detect if need refine in next-batch, and directly return the internal offset of the
        // mv-index. After refine computation, convert it back to the label (external_id).
        // This involves changing the iterator interface in the base class in index_node.h, which will take some time.
        auto mv_internal_offset = label_to_internal_offset[id] - mv_base_offset;
        return workspace.qdis_refine->operator()(mv_internal_offset);
    }

 private:
    std::shared_ptr<faiss::Index> index;
    std::shared_ptr<std::vector<uint32_t>> labels;
    const std::vector<uint32_t>& label_to_internal_offset;  // internal_offset = label_to_internal_offset[label_id];
    const uint32_t mv_base_offset;                          // mv_internal_offset = internal_offset - mv_base_offset;

    FaissHnswIteratorWorkspace workspace;
};

//
class BaseFaissRegularIndexHNSWNode : public BaseFaissRegularIndexNode {
 public:
    virtual std::unique_ptr<knowhere::SearchParametersHNSWWrapper>
    CreateSearchParameters(const FaissHnswConfig&) const {
        return std::make_unique<knowhere::SearchParametersHNSWWrapper>();
    }

    BaseFaissRegularIndexHNSWNode(const int32_t& version, const Object& object, DataFormatEnum data_format_in)
        : BaseFaissRegularIndexNode(version, object), data_format{data_format_in} {
    }

    bool
    SupportsFilterStrategy(FilterStrategy strategy) const override {
        if (strategy == FilterStrategy::Pre) {
            return true;
        }
        if (strategy == FilterStrategy::In) {
            return indexes.size() <= 1 && label_to_internal_offset.empty() && CanPrepareDeferredFilter();
        }
        return false;
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        if (indexes.empty()) {
            return false;
        }

        // check whether there is an index to reconstruct a raw data from
        // only check one is enough
        return (GetIndexToReconstructRawDataFrom(0) != nullptr);
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        if (dataset == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "GetVectorByIds dataset is null");
        }
        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();
        std::vector<int64_t> in_ids;
        auto status = this->CompactOutToIn(ids, rows, in_ids);
        if (status != Status::success) {
            return expected<DataSetPtr>::Err(status, "GetVectorByIds failed to map ids");
        }
        ids = in_ids.data();
        rows = static_cast<int64_t>(in_ids.size());
        if (rows == 0) {
            // Public-id retrieve may compact missing nullable ids to an empty
            // storage-id set. Return an empty vector result without touching
            // backend storage.
            return GenResultDataSet(0, Dim(), nullptr);
        }
        auto storage_ds = GenIdsDataSet(rows, ids);
        return GetVectorByStorageIds(storage_ds, op_context);
    }

 protected:
    expected<DataSetPtr>
    GetVectorByStorageIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        if (indexes.empty()) {
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }
        for (const auto& index : indexes) {
            if (index == nullptr) {
                return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
            }
            if (!index->is_trained) {
                return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
            }
        }

        // an index that is used for reconstruction
        std::vector<const faiss::Index*> indexes_to_reconstruct_from(indexes.size());
        for (auto i = 0; i < indexes.size(); ++i) {
            const faiss::Index* index_to_reconstruct_from = GetIndexToReconstructRawDataFrom(i);

            // check whether raw data is available
            if (index_to_reconstruct_from == nullptr) {
                return expected<DataSetPtr>::Err(
                    Status::invalid_index_error,
                    "The index does not contain a raw data, cannot proceed with GetVectorByIds");
            }
            indexes_to_reconstruct_from[i] = index_to_reconstruct_from;
        }

        // perform reconstruction
        auto dim = Dim();
        auto rows = dataset->GetRows();
        auto ids = dataset->GetIds();

        auto get_internal_offset = [&](int64_t id) -> int64_t {
            if (indexes.size() == 1) {
                return id;
            }
            return label_to_internal_offset[static_cast<size_t>(id)];
        };

        auto get_vector = [&](int64_t id, float* result) -> bool {
            auto offset = get_internal_offset(id);
            if (indexes.size() == 1) {
                indexes_to_reconstruct_from[0]->reconstruct(offset, result);
                return true;
            }
            auto it = std::lower_bound(index_rows_sum.begin(), index_rows_sum.end(), offset + 1);
            if (it == index_rows_sum.end()) {
                return false;
            }
            auto index_id = std::distance(index_rows_sum.begin(), it) - 1;
            indexes_to_reconstruct_from[index_id]->reconstruct(offset - index_rows_sum[index_id], result);
            return true;
        };

        try {
            // limit the parallel of reconstruction
            ThreadPool::ScopedSearchOmpSetter setter(1);

            if (data_format == DataFormatEnum::fp32) {
                // perform a direct reconstruction for fp32 data
                auto data = std::make_unique<float[]>(dim * rows);
                for (int64_t i = 0; i < rows; i++) {
                    const int64_t id = ids[i];
                    if (!get_vector(id, data.get() + i * dim)) {
                        return expected<DataSetPtr>::Err(Status::invalid_index_error,
                                                         "index inner error, cannot proceed with GetVectorByIds");
                    }
                }
                return GenResultDataSet(rows, dim, std::move(data));
            } else if (data_format == DataFormatEnum::fp16) {
                auto data = std::make_unique<knowhere::fp16[]>(dim * rows);
                // faiss produces fp32 data format, we need some other format.
                // Let's create a temporary fp32 buffer for this.
                auto tmp = std::make_unique<float[]>(dim);
                for (int64_t i = 0; i < rows; i++) {
                    const int64_t id = ids[i];
                    if (!get_vector(id, tmp.get())) {
                        return expected<DataSetPtr>::Err(Status::invalid_index_error,
                                                         "index inner error, cannot proceed with GetVectorByIds");
                    }
                    if (!convert_rows_from_fp32(tmp.get(), data.get(), data_format, i, 1, dim)) {
                        return expected<DataSetPtr>::Err(Status::invalid_args, "Unsupported data format");
                    }
                }
                return GenResultDataSet(rows, dim, std::move(data));
            } else if (data_format == DataFormatEnum::bf16) {
                auto data = std::make_unique<knowhere::bf16[]>(dim * rows);
                // faiss produces fp32 data format, we need some other format.
                // Let's create a temporary fp32 buffer for this.
                auto tmp = std::make_unique<float[]>(dim);
                for (int64_t i = 0; i < rows; i++) {
                    const int64_t id = ids[i];
                    if (!get_vector(id, tmp.get())) {
                        return expected<DataSetPtr>::Err(Status::invalid_index_error,
                                                         "index inner error, cannot proceed with GetVectorByIds");
                    }
                    if (!convert_rows_from_fp32(tmp.get(), data.get(), data_format, i, 1, dim)) {
                        return expected<DataSetPtr>::Err(Status::invalid_args, "Unsupported data format");
                    }
                }
                return GenResultDataSet(rows, dim, std::move(data));
            } else if (data_format == DataFormatEnum::int8) {
                auto data = std::make_unique<knowhere::int8[]>(dim * rows);
                // faiss produces fp32 data format, we need some other format.
                // Let's create a temporary fp32 buffer for this.
                auto tmp = std::make_unique<float[]>(dim);
                for (int64_t i = 0; i < rows; i++) {
                    const int64_t id = ids[i];
                    if (!get_vector(id, tmp.get())) {
                        return expected<DataSetPtr>::Err(Status::invalid_index_error,
                                                         "index inner error, cannot proceed with GetVectorByIds");
                    }
                    if (!convert_rows_from_fp32(tmp.get(), data.get(), data_format, i, 1, dim)) {
                        return expected<DataSetPtr>::Err(Status::invalid_args, "Unsupported data format");
                    }
                }
                return GenResultDataSet(rows, dim, std::move(data));
            } else if (data_format == DataFormatEnum::bin1) {
                auto uint8_dim = (dim + 7) / 8;
                auto data = std::make_unique<knowhere::bin1[]>(uint8_dim * rows);
                // faiss produces fp32 data format, we need some other format.
                // Let's create a temporary fp32 buffer for this.
                auto tmp = std::make_unique<float[]>(uint8_dim);
                for (int64_t i = 0; i < rows; i++) {
                    const int64_t id = ids[i];
                    if (!get_vector(id, tmp.get())) {
                        return expected<DataSetPtr>::Err(Status::invalid_index_error,
                                                         "index inner error, cannot proceed with GetVectorByIds");
                    }
                    if (!convert_rows_from_fp32(tmp.get(), data.get(), data_format, i, 1, dim)) {
                        return expected<DataSetPtr>::Err(Status::invalid_args, "Unsupported data format");
                    }
                }
                return GenResultDataSet(rows, dim, std::move(data));
            } else {
                return expected<DataSetPtr>::Err(Status::invalid_args, "Unsupported data format");
            }
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }
    }

 public:
    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset_,
           milvus::OpContext* op_context) const override {
        if (this->indexes.empty()) {
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }
        for (const auto& index : indexes) {
            if (index == nullptr) {
                return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
            }
            if (!index->is_trained) {
                return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
            }
        }

        const auto dim = dataset->GetDim();
        const auto rows = dataset->GetRows();
        const auto* data = dataset->GetTensor();

        const auto& hnsw_cfg = static_cast<const FaissHnswConfig&>(*cfg);
        const auto k = hnsw_cfg.k.value();

        BitsetView bitset(bitset_);
        if (!bitset.is_bitmap() && (indexes.size() != 1 || !label_to_internal_offset.empty())) {
            return expected<DataSetPtr>::Err(Status::not_implemented,
                                             "Deferred filter is not supported on multi-subindex HNSW");
        }
        auto index_id = getIndexToSearchByScalarInfo(bitset);
        if (index_id < 0) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "partition key value not correctly set");
        }
        if (indexes.size() > 1) {
            PrepareBitsetForSubIndex(bitset, index_id);
        }
        // An absent bitset means no filtering, but has zero size and count.
        // Use the selected index's population unless the prepared view filters it.
        const size_t eligible_count =
            !bitset.is_bitmap()
                ? static_cast<size_t>(indexes[index_id]->ntotal)
                : (bitset.empty() ? static_cast<size_t>(indexes[index_id]->ntotal) : bitset.size() - bitset.count());

        feder::hnsw::FederResultUniq feder_result;
        if (hnsw_cfg.trace_visit.value()) {
            if (rows != 1) {
                return expected<DataSetPtr>::Err(Status::invalid_args, "a single query vector is required");
            }
            feder_result = std::make_unique<feder::hnsw::FederResult>();
        }

        // check for brute-force search
        auto whether_bf_search = WhetherPerformBruteForceSearch(indexes[index_id].get(), hnsw_cfg, bitset);

        if (!whether_bf_search.has_value()) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "k parameter is missing");
        }

        // whether a user wants a refine
        const bool whether_to_enable_refine = hnsw_cfg.refine_k.has_value();

        auto search_parameters = CreateSearchParameters(hnsw_cfg);
        // set up an index wrapper
        auto [index_wrapper, is_refined] =
            create_conditional_hnsw_wrapper(indexes[index_id].get(), hnsw_cfg, whether_bf_search.value_or(false),
                                            whether_to_enable_refine, search_parameters.get());

        if (index_wrapper == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "an input index seems to be unrelated to HNSW");
        }

        // set up a bf wrapper as fallback (disabled in Fusing In-Filter mode so
        // rare predicates matching < topk rows never trigger a full-segment scan)
        std::unique_ptr<faiss::Index> bf_index_wrapper = nullptr;
        faiss::Index* bf_index_wrapper_ptr = nullptr;
        if (bitset.is_bitmap() && !whether_bf_search.value_or(false)) {
            std::tie(bf_index_wrapper, is_refined) =
                create_conditional_hnsw_wrapper(indexes[index_id].get(), hnsw_cfg, true, whether_to_enable_refine);
            if (bf_index_wrapper == nullptr) {
                return expected<DataSetPtr>::Err(Status::invalid_args, "an input index seems to be unrelated to HNSW");
            }
            bf_index_wrapper_ptr = bf_index_wrapper.get();
        }

        faiss::Index* index_wrapper_ptr = index_wrapper.get();

        // set up faiss search parameters
        auto& hnsw_search_params = *search_parameters;
        if (hnsw_cfg.ef.has_value()) {
            hnsw_search_params.efSearch = hnsw_cfg.ef.value();
        }

        // do not collect HNSW stats
        hnsw_search_params.hnsw_stats = nullptr;
        // set up feder
        hnsw_search_params.feder = feder_result.get();
        // set up kAlpha (in Fusing In-Filter mode, bitset only carries mandatory
        // MVCC exclusions, so use estimated_filter_ratio for bridge-hopping)
        float effective_filter_ratio = 0.0f;
        if (!bitset.is_bitmap()) {
            const float mandatory_ratio = bitset.has_known_count() ? bitset.filter_ratio() : 0.0f;
            const float est = bitset.candidate_evaluator()->estimated_filter_ratio;
            const float deferred_ratio = (est >= 0.0f && est <= 1.0f) ? est : 0.5f;
            effective_filter_ratio = std::max(mandatory_ratio, deferred_ratio);
        } else {
            effective_filter_ratio = bitset.filter_ratio();
        }
        hnsw_search_params.kAlpha = effective_filter_ratio * 0.7f;

        // set up a shared bitmap selector (Fusing In-Filter uses task-private selectors below)
        BitsetViewIDSelector bw_idselector(bitset);
        faiss::IDSelector* id_selector = (bitset.is_bitmap() && !bitset.empty()) ? &bw_idselector : nullptr;
        hnsw_search_params.sel = id_selector;

        // run
        auto ids = std::make_unique<faiss::idx_t[]>(rows * k);
        auto distances = std::make_unique<float[]>(rows * k);

        try {
            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(rows);

            for (int64_t i = 0; i < rows; ++i) {
                futs.emplace_back(search_pool->push([&, idx = i, is_refined = is_refined,
                                                     index_wrapper_ptr = index_wrapper_ptr,
                                                     bf_index_wrapper_ptr = bf_index_wrapper_ptr]() {
                    knowhere::checkCancellation(op_context);
                    // 1 thread per element
                    ThreadPool::ScopedSearchOmpSetter setter(1);

                    // set up a query
                    const float* cur_query = nullptr;

                    std::vector<float> cur_query_tmp(dim);
                    if (data_format == DataFormatEnum::fp32) {
                        cur_query = static_cast<const float*>(data) + idx * dim;
                    } else {
                        convert_rows_to_fp32(data, cur_query_tmp.data(), data_format, idx, 1, dim);
                        cur_query = cur_query_tmp.data();
                    }

                    // set up local results
                    faiss::idx_t* const __restrict local_ids = ids.get() + k * idx;
                    float* const __restrict local_distances = distances.get() + k * idx;

                    // check if we need to perform a brute-force search bcz of the lack of results
                    auto bf_search_needed = [&]() -> bool {
                        size_t real_topk = 0;
                        for (int j = 0; j < k; ++j) {
                            if (local_ids[j] < 0) {
                                continue;
                            }
                            real_topk++;
                        }
                        if (std::cmp_less(real_topk, k) && real_topk < eligible_count &&
                            bf_index_wrapper_ptr != nullptr && !hnsw_cfg.disable_fallback_brute_force.value()) {
                            LOG_KNOWHERE_WARNING_ << "required topk: " << k
                                                  << ", but the actual num of results got from hnsw: " << real_topk
                                                  << ", trigger brute force search as fallback for hnsw search";
                            return true;
                        }
                        return false;
                    };

                    // perform the search
                    std::unique_ptr<FusingBitsetIDSelector> fusing_selector;
                    std::unique_ptr<SearchParametersHNSWWrapper> fusing_params;
                    SearchParametersHNSWWrapper* active_hnsw_params = &hnsw_search_params;
                    if (!bitset.is_bitmap()) {
                        try {
                            fusing_selector = std::make_unique<FusingBitsetIDSelector>(bitset);
                        } catch (...) {
                            knowhere::checkCancellation(op_context);
                            throw;
                        }
                        fusing_params = CreateSearchParameters(hnsw_cfg);
                        if (hnsw_cfg.ef.has_value()) {
                            fusing_params->efSearch = hnsw_cfg.ef.value();
                        }
                        fusing_params->hnsw_stats = nullptr;
                        fusing_params->feder = feder_result.get();
                        fusing_params->kAlpha = hnsw_search_params.kAlpha;
                        fusing_params->sel = fusing_selector.get();
                        active_hnsw_params = fusing_params.get();
                    }

                    try {
                        if (is_refined) {
                            faiss::IndexRefineSearchParameters refine_params;
                            refine_params.k_factor = hnsw_cfg.refine_k.value_or(1);
                            // a refine procedure itself does not need to care about filtering
                            refine_params.sel = nullptr;
                            refine_params.base_index_params = active_hnsw_params;

                            index_wrapper_ptr->search(1, cur_query, k, local_distances, local_ids, &refine_params);
                            if (bf_search_needed()) {
                                bf_index_wrapper_ptr->search(1, cur_query, k, local_distances, local_ids,
                                                             &refine_params);
                            }
                        } else {
                            index_wrapper_ptr->search(1, cur_query, k, local_distances, local_ids, active_hnsw_params);
                            if (bf_search_needed()) {
                                bf_index_wrapper_ptr->search(1, cur_query, k, local_distances, local_ids,
                                                             active_hnsw_params);
                            }
                        }
                    } catch (...) {
                        knowhere::checkCancellation(op_context);
                        throw;
                    }

                    for (int j = 0; j < k; ++j) {
                        local_ids[j] = MapLocalIdToSearchResultId(index_id, local_ids[j]);
                    }
                }));
            }

            // wait for the completion
            WaitAllSuccess(futs);
        } catch (const folly::FutureCancellation& e) {
            LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        auto res = GenResultDataSet(rows, k, std::move(ids), std::move(distances));
        MapSearchResultIdsToOutIds(res);

        // set visit_info json string into result dataset
        if (feder_result != nullptr) {
            Json json_visit_info, json_id_set;
            nlohmann::to_json(json_visit_info, feder_result->visit_info_);
            nlohmann::to_json(json_id_set, feder_result->id_set_);
            res->SetJsonInfo(json_visit_info.dump());
            res->SetJsonIdSet(json_id_set.dump());
        }

        return res;
    }

    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        auto dim = dataset->GetDim();
        switch (data_format) {
            case DataFormatEnum::fp32:
                return dim * 4;
            case DataFormatEnum::fp16:
            case DataFormatEnum::bf16:
                return dim * 2;
            case DataFormatEnum::int8:
                return dim;
            case DataFormatEnum::bin1:
                return (dim + 7) / 8;
            default:
                LOG_KNOWHERE_ERROR_ << "Unsupported data format";
                return std::nullopt;
        }
    }

    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset_, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override {
        // When emb_list_raw_index_ exists (MUVERA/LEMUR), use it for exact distance computation
        if (emb_list_raw_index_) {
            return CalcDistByRawIndex(dataset, labels, labels_len, is_cosine, search_pool, op_context);
        }

        if (this->indexes.empty()) {
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }
        for (const auto& index : indexes) {
            if (index == nullptr) {
                return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
            }
            if (!index->is_trained) {
                return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
            }
        }
        const auto dim = dataset->GetDim();
        const auto rows = dataset->GetRows();
        const float* data = static_cast<const float*>(dataset->GetTensor());
        auto distances = std::make_unique<float[]>(rows * labels_len);
        // CalcDistByStorageIds is a refine/rerank primitive: labels are already in the
        // backend compact id domain. Do not apply nullable public-id mapping here.
        const int64_t* labels_to_calc = labels;

        BitsetView bitset(bitset_);
        auto index_id = getIndexToSearchByScalarInfo(bitset);
        if (index_id < 0) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "partition key value not correctly set");
        }

        try {
            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(rows);
            for (auto i = 0; i < rows; i++) {
                futs.emplace_back(search_pool->push([&, idx = i, index_id = index_id]() {
                    knowhere::checkCancellation(op_context);
                    // set up a distance computer
                    std::unique_ptr<faiss::DistanceComputer> dist_computer;
                    const faiss::cppcontrib::knowhere::IndexRefine* index_refine =
                        dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(indexes[index_id].get());
                    if (index_refine != nullptr) {
                        const auto* graph =
                            dynamic_cast<const faiss::cppcontrib::knowhere::IndexHNSW*>(index_refine->base_index);
                        const auto* norms =
                            graph ? dynamic_cast<const faiss::cppcontrib::knowhere::HasInverseL2Norms*>(graph->storage)
                                  : nullptr;
                        if (is_cosine && norms) {
                            // Match Search: refine storage holds unnormalized vectors,
                            // while the base storage owns their original inverse norms.
                            IndexWrapperCosine refine_wrapper(index_refine->refine_index,
                                                              norms->get_inverse_l2_norms());
                            dist_computer.reset(refine_wrapper.get_distance_computer());
                        } else {
                            dist_computer.reset(index_refine->refine_index->get_distance_computer());
                        }
                    } else {
                        dist_computer.reset(indexes[index_id]->get_distance_computer());
                    }

                    // set up a query
                    const float* cur_query = nullptr;
                    std::vector<float> cur_query_tmp(dim);
                    if (data_format == DataFormatEnum::fp32) {
                        cur_query = data + idx * dim;
                    } else {
                        convert_rows_to_fp32(data, cur_query_tmp.data(), data_format, idx, 1, dim);
                        cur_query = cur_query_tmp.data();
                    }

                    dist_computer->set_query(cur_query);
                    for (size_t j = 0; j < labels_len; j++) {
                        auto id = labels_to_calc[j];
                        if (indexes.size() > 1) {
                            id = label_to_internal_offset[labels_to_calc[j]] - index_rows_sum[index_id];
                        }
                        distances[idx * labels_len + j] = (*dist_computer)(id);
                    }
                }));
            }
            // wait for the completion
            WaitAllSuccess(futs);
        } catch (const folly::FutureCancellation& e) {
            LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        // ids is not used in this context, so we can directly initialize it as an empty unique_ptr
        std::unique_ptr<faiss::idx_t[]> ids = nullptr;
        return GenResultDataSet(rows, labels_len, std::move(ids), std::move(distances));
    };

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset_,
                milvus::OpContext* op_context) const override {
        // Check brute-force threshold BEFORE iterator path.
        // At high filter ratios (>=97%), brute force is much faster than graph traversal
        // because the iterator visits too many filtered-out nodes.
        if (is_ann_iterator_supported() && !this->indexes.empty() && indexes[0] != nullptr) {
            const auto& hnsw_cfg_check = static_cast<const FaissHnswConfig&>(*cfg);
            BitsetView bitset_check(bitset_);
            auto whether_bf = WhetherPerformBruteForceRangeSearch(indexes[0].get(), hnsw_cfg_check, bitset_check);
            if (!whether_bf.has_value() || !whether_bf.value()) {
                return IndexNode::RangeSearch(dataset, std::move(cfg), bitset_, op_context);
            }
        } else if (is_ann_iterator_supported()) {
            return IndexNode::RangeSearch(dataset, std::move(cfg), bitset_, op_context);
        }

        if (this->indexes.empty()) {
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }
        for (const auto& index : indexes) {
            if (index == nullptr) {
                return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
            }
            if (!index->is_trained) {
                return expected<DataSetPtr>::Err(Status::index_not_trained, "index not trained");
            }
        }

        const auto dim = dataset->GetDim();
        const auto rows = dataset->GetRows();
        const auto* data = dataset->GetTensor();

        const auto& hnsw_cfg = static_cast<const FaissHnswConfig&>(*cfg);
        BitsetView bitset(bitset_);
        auto index_id = getIndexToSearchByScalarInfo(bitset);
        if (index_id < 0) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "partition key value not correctly set");
        }
        if (indexes.size() > 1) {
            PrepareBitsetForSubIndex(bitset, index_id);
        }

        const bool is_similarity_metric =
            faiss::cppcontrib::knowhere::is_similarity_metric(indexes[index_id]->metric_type);

        const float radius = hnsw_cfg.radius.value();
        const float range_filter = hnsw_cfg.range_filter.value();

        feder::hnsw::FederResultUniq feder_result;
        if (hnsw_cfg.trace_visit.value()) {
            if (rows != 1) {
                return expected<DataSetPtr>::Err(Status::invalid_args, "a single query vector is required");
            }
            feder_result = std::make_unique<feder::hnsw::FederResult>();
        }

        // check for brute-force search
        auto whether_bf_search = WhetherPerformBruteForceRangeSearch(indexes[index_id].get(), hnsw_cfg, bitset);

        if (!whether_bf_search.has_value()) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "ef parameter is missing");
        }

        // whether a user wants a refine
        const bool whether_to_enable_refine = true;

        auto search_parameters = CreateSearchParameters(hnsw_cfg);
        // set up an index wrapper
        auto [index_wrapper, is_refined] =
            create_conditional_hnsw_wrapper(indexes[index_id].get(), hnsw_cfg, whether_bf_search.value_or(false),
                                            whether_to_enable_refine, search_parameters.get());

        if (index_wrapper == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args, "an input index seems to be unrelated to HNSW");
        }

        faiss::Index* index_wrapper_ptr = index_wrapper.get();

        // set up faiss search parameters
        auto& hnsw_search_params = *search_parameters;

        if (hnsw_cfg.ef.has_value()) {
            hnsw_search_params.efSearch = hnsw_cfg.ef.value();
        }

        // do not collect HNSW stats
        hnsw_search_params.hnsw_stats = nullptr;
        // set up feder
        hnsw_search_params.feder = feder_result.get();
        // set up kAlpha
        hnsw_search_params.kAlpha = bitset.filter_ratio() * 0.7f;

        // set up a selector
        BitsetViewIDSelector bw_idselector(bitset);
        faiss::IDSelector* id_selector = !bitset.empty() ? &bw_idselector : nullptr;
        hnsw_search_params.sel = id_selector;

        ////////////////////////////////////////////////////////////////
        // run
        std::vector<std::vector<int64_t>> result_id_array(rows);
        std::vector<std::vector<float>> result_dist_array(rows);

        try {
            std::vector<folly::Future<folly::Unit>> futs;
            futs.reserve(rows);

            // a sequential version
            for (int64_t i = 0; i < rows; ++i) {
                // const int64_t idx = i;
                // {

                futs.emplace_back(
                    search_pool->push([&, idx = i, is_refined = is_refined, index_wrapper_ptr = index_wrapper_ptr] {
                        knowhere::checkCancellation(op_context);
                        // 1 thread per element
                        ThreadPool::ScopedSearchOmpSetter setter(1);

                        // set up a query
                        const float* cur_query = nullptr;

                        std::vector<float> cur_query_tmp(dim);
                        if (data_format == DataFormatEnum::fp32) {
                            cur_query = static_cast<const float*>(data) + idx * dim;
                        } else {
                            convert_rows_to_fp32(data, cur_query_tmp.data(), data_format, idx, 1, dim);
                            cur_query = cur_query_tmp.data();
                        }

                        // initialize a buffer
                        faiss::RangeSearchResult res(1);

                        // perform the search
                        if (is_refined) {
                            faiss::IndexRefineSearchParameters refine_params;
                            refine_params.k_factor = hnsw_cfg.refine_k.value_or(1);
                            // a refine procedure itself does not need to care about filtering
                            refine_params.sel = nullptr;
                            refine_params.base_index_params = &hnsw_search_params;

                            index_wrapper_ptr->range_search(1, cur_query, radius, &res, &refine_params);
                        } else {
                            index_wrapper_ptr->range_search(1, cur_query, radius, &res, &hnsw_search_params);
                        }

                        // post-process
                        const size_t elem_cnt = res.lims[1];
                        result_dist_array[idx].resize(elem_cnt);
                        result_id_array[idx].resize(elem_cnt);

                        for (size_t j = 0; j < elem_cnt; j++) {
                            result_dist_array[idx][j] = res.distances[j];
                            result_id_array[idx][j] = MapLocalIdToSearchResultId(index_id, res.labels[j]);
                        }

                        if (hnsw_cfg.range_filter.value() != defaultRangeFilter) {
                            FilterRangeSearchResultForOneNq(result_dist_array[idx], result_id_array[idx],
                                                            is_similarity_metric, radius, range_filter);
                        }
                    }));
            }

            // wait for the completion
            WaitAllSuccess(futs);
        } catch (const folly::FutureCancellation& e) {
            LOG_KNOWHERE_INFO_ << "cancelled by the caller: " << e.what();
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        //
        RangeSearchResult range_search_result =
            GetRangeSearchResult(result_dist_array, result_id_array, is_similarity_metric, rows, radius, range_filter);

        auto res = GenResultDataSet(rows, std::move(range_search_result));
        MapSearchResultIdsToOutIds(res);
        return res;
    }

 protected:
    DataFormatEnum data_format;

    std::vector<std::vector<int>> tmp_combined_scalar_ids;

    Status
    AddInternal(const DataSetPtr dataset, const Config&) override {
        if (isIndexEmpty()) {
            LOG_KNOWHERE_ERROR_ << "Can not add data to an empty index.";
            return Status::empty_index;
        }

        auto rows = dataset->GetRows();

        const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
            try {
                LOG_KNOWHERE_INFO_ << "Adding " << rows << " rows to HNSW Index";

                auto status = add_to_index(indexes[0].get(), dataset, data_format);
                return status;
            } catch (const std::exception& e) {
                LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
                return Status::faiss_inner_error;
            }
        }

        if (scalar_info_map.size() > 1) {
            LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
            return Status::invalid_args;
        }
        LOG_KNOWHERE_INFO_ << "Add data to Index with Scalar Info";

        try {
            for (const auto& [field_id, scalar_info] : scalar_info_map) {
                for (auto i = 0; i < tmp_combined_scalar_ids.size(); ++i) {
                    for (auto j = 0; j < tmp_combined_scalar_ids[i].size(); ++j) {
                        auto id = tmp_combined_scalar_ids[i][j];
                        // hnsw
                        LOG_KNOWHERE_INFO_ << "Adding " << scalar_info[id].size() << " to HNSW Index";

                        auto status =
                            add_partial_dataset_to_index(indexes[i].get(), dataset, data_format, scalar_info[id]);
                        if (status != Status::success) {
                            return status;
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    const faiss::Index*
    GetIndexToReconstructRawDataFrom(int i) const {
        if (indexes.size() <= i) {
            return nullptr;
        }
        if (indexes[i] == nullptr) {
            return nullptr;
        }

        // an index that is used for reconstruction
        const faiss::Index* index_to_reconstruct_from = nullptr;

        // check whether our index uses refine
        auto index_refine = dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(indexes[i].get());
        if (index_refine == nullptr) {
            // non-refined index

            // cast as IndexHNSW
            auto index_hnsw = dynamic_cast<const faiss::cppcontrib::knowhere::IndexHNSW*>(indexes[i].get());
            if (index_hnsw == nullptr) {
                // this is unexpected, we expect IndexHNSW
                return nullptr;
            }

            // storage index is the one that holds the raw data
            auto index_data_format = get_index_data_format(index_hnsw->storage);

            // make sure that its data format matches our input format
            if (index_data_format.has_value() && index_data_format.value() == data_format) {
                index_to_reconstruct_from = index_hnsw->storage;
            }
        } else {
            // refined index

            // refine index holds the raw data
            auto index_data_format = get_index_data_format(index_refine->refine_index);

            // make sure that its data format matches our input format
            if (index_data_format.has_value() && index_data_format.value() == data_format) {
                index_to_reconstruct_from = index_refine->refine_index;
            }
        }

        // done
        return index_to_reconstruct_from;
    }

    Status
    TrainIndexByScalarInfo(std::function<Status(const float* data, const int i, const int64_t rows)> train_index,
                           const std::vector<std::vector<uint32_t>>& scalar_info, const void* data, const int64_t rows,
                           const int64_t dim) {
        label_to_internal_offset.resize(rows);
        index_rows_sum.resize(tmp_combined_scalar_ids.size() + 1);
        labels.resize(tmp_combined_scalar_ids.size());
        indexes.resize(tmp_combined_scalar_ids.size());
        for (auto i = 0; i < tmp_combined_scalar_ids.size(); ++i) {
            size_t partition_size = 0;
            for (int j : tmp_combined_scalar_ids[i]) {
                partition_size += scalar_info[j].size();
            }
            std::unique_ptr<float[]> tmp_data = std::make_unique<float[]>(dim * partition_size);
            labels[i] = std::make_shared<std::vector<uint32_t>>(partition_size);
            index_rows_sum[i + 1] = index_rows_sum[i] + partition_size;
            size_t cur_size = 0;

            for (size_t j = 0; j < tmp_combined_scalar_ids[i].size(); ++j) {
                auto scalar_id = tmp_combined_scalar_ids[i][j];
                if (!convert_rows_to_fp32(data, tmp_data.get() + dim * cur_size, data_format,
                                          scalar_info[scalar_id].data(), scalar_info[scalar_id].size(), dim)) {
                    LOG_KNOWHERE_ERROR_ << "Unsupported data format";
                    return Status::invalid_args;
                }
                for (size_t m = 0; m < scalar_info[scalar_id].size(); ++m) {
                    labels[i]->operator[](cur_size + m) = scalar_info[scalar_id][m];
                    label_to_internal_offset[scalar_info[scalar_id][m]] = index_rows_sum[i] + cur_size + m;
                }
                cur_size += scalar_info[scalar_id].size();
            }

            Status s = train_index(tmp_data.get(), i, partition_size);
            if (s != Status::success) {
                return s;
            }
        }
        return Status::success;
    }

 public:
    bool
    is_ann_iterator_supported() const {
        if (data_format != DataFormatEnum::fp32 && data_format != DataFormatEnum::fp16 &&
            data_format != DataFormatEnum::bf16 && data_format != DataFormatEnum::int8 &&
            data_format != DataFormatEnum::bin1) {
            return false;
        }
        return true;
    }

    expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset_,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override {
        if (isIndexEmpty()) {
            LOG_KNOWHERE_ERROR_ << "creating iterator on empty index";
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::empty_index, "index not loaded");
        }

        if (!is_ann_iterator_supported()) {
            LOG_KNOWHERE_ERROR_ << "Unsupported data format";
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args, "unsupported data format");
        }

        // parse parameters
        const auto dim = dataset->GetDim();
        const auto n_queries = dataset->GetRows();
        const auto data = dataset->GetTensor();

        auto vec = std::vector<IndexNode::IteratorPtr>(n_queries, nullptr);

        const FaissHnswConfig& hnsw_cfg = static_cast<const FaissHnswConfig&>(*cfg);
        BitsetView bitset(bitset_);
        int index_id = getIndexToSearchByScalarInfo(bitset);
        if (index_id < 0) {
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                      "partition key value not correctly set");
        }
        if (indexes.size() > 1) {
            PrepareBitsetForSubIndex(bitset, index_id);
        }
        const bool is_cosine = IsMetricType(hnsw_cfg.metric_type.value(), knowhere::metric::COSINE);
        const bool larger_is_closer = (IsMetricType(hnsw_cfg.metric_type.value(), knowhere::metric::IP) || is_cosine);

        const auto ef = hnsw_cfg.ef.value_or(kIteratorSeedEf);
        const auto storage_search_params = CreateSearchParameters(hnsw_cfg);
        const auto& id_map = GetIdMap();
        const auto* result_id_map = SearchResultIdMap(id_map);

        try {
            for (int64_t i = 0; i < n_queries; i++) {
                // The query data is always cloned
                std::unique_ptr<float[]> cur_query = std::make_unique<float[]>(dim);

                switch (data_format) {
                    case DataFormatEnum::fp32:
                        std::copy_n(reinterpret_cast<const float*>(data) + i * dim, dim, cur_query.get());
                        break;
                    case DataFormatEnum::fp16:
                    case DataFormatEnum::bf16:
                    case DataFormatEnum::int8:
                    case DataFormatEnum::bin1:
                        convert_rows_to_fp32(data, cur_query.get(), data_format, i, 1, dim);
                        break;
                    default:
                        LOG_KNOWHERE_ERROR_ << "unsupported data format: " << static_cast<int>(data_format);
                        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
                            Status::invalid_args,
                            "unsupported data format: " + std::to_string(static_cast<int>(data_format)));
                }

                const bool should_use_refine =
                    (dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(indexes[index_id].get()) != nullptr);

                const float iterator_refine_ratio =
                    should_use_refine ? hnsw_cfg.iterator_refine_ratio.value_or(0.5) : 0;

                // create an iterator and initialize it
                //   refine is not needed for flat
                //   hnsw_cfg.iterator_refine_ratio.value_or(0.5f)

                uint32_t mv_base_offset = index_rows_sum.size() > index_id ? index_rows_sum[index_id] : 0;

                auto it = std::make_shared<FaissHnswIterator>(
                    indexes[index_id], labels.empty() ? nullptr : labels[index_id], std::move(cur_query), bitset, ef,
                    larger_is_closer, iterator_refine_ratio, label_to_internal_offset, mv_base_offset,
                    use_knowhere_search_pool, storage_search_params.get());
                it->SetResultIdMap(result_id_map);
                // store
                vec[i] = it;
            }
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::faiss_inner_error, e.what());
        }
        return vec;
    }
};

//
class BaseFaissRegularIndexHNSWFlatNode : public BaseFaissRegularIndexHNSWNode {
 public:
    BaseFaissRegularIndexHNSWFlatNode(const int32_t& version, const Object& object, DataFormatEnum data_format)
        : BaseFaissRegularIndexHNSWNode(version, object, data_format) {
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissHnswFlatConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_HNSW;
    }

 protected:
    Status
    TrainInternal(const DataSetPtr dataset, const Config& cfg) override {
        // number of rows
        auto rows = dataset->GetRows();
        // dimensionality of the data
        auto dim = dataset->GetDim();
        // data
        auto data = dataset->GetTensor();

        // config
        auto hnsw_cfg = static_cast<const FaissHnswFlatConfig&>(cfg);

        auto metric = Str2FaissMetricType(hnsw_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << hnsw_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }

        // create an index
        const bool is_cosine = IsMetricType(hnsw_cfg.metric_type.value(), metric::COSINE);
        const bool is_binary = data_format == DataFormatEnum::bin1;

        std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> hnsw_index;
        auto train_index = [&](const float* data, const int i, const int64_t rows) {
            if (is_binary) {
                if (metric.value() == faiss::MetricType::METRIC_Hamming ||
                    metric.value() == faiss::MetricType::METRIC_Jaccard) {
                    hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWBinary>(dim, hnsw_cfg.M.value(),
                                                                                                metric.value());
                } else {
                    LOG_KNOWHERE_ERROR_ << "Unsupported metric for binary data: " << hnsw_cfg.metric_type.value();
                    return Status::invalid_metric_type;
                }
            } else {
                if (is_cosine) {
                    if (data_format == DataFormatEnum::fp32) {
                        hnsw_index =
                            std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlatCosine>(dim, hnsw_cfg.M.value());
                    } else if (data_format == DataFormatEnum::fp16) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQCosine>(
                            dim, faiss::ScalarQuantizer::QT_fp16, hnsw_cfg.M.value());
                    } else if (data_format == DataFormatEnum::bf16) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQCosine>(
                            dim, faiss::ScalarQuantizer::QT_bf16, hnsw_cfg.M.value());
                    } else if (data_format == DataFormatEnum::int8) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQCosine>(
                            dim, faiss::ScalarQuantizer::QT_8bit_direct_signed, hnsw_cfg.M.value());
                    } else {
                        LOG_KNOWHERE_ERROR_ << "Unsupported metric type: " << hnsw_cfg.metric_type.value();
                        return Status::invalid_metric_type;
                    }
                } else {
                    if (data_format == DataFormatEnum::fp32) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlat>(
                            dim, hnsw_cfg.M.value(), metric.value());
                    } else if (data_format == DataFormatEnum::fp16) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ>(
                            dim, faiss::ScalarQuantizer::QT_fp16, hnsw_cfg.M.value(), metric.value());
                    } else if (data_format == DataFormatEnum::bf16) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ>(
                            dim, faiss::ScalarQuantizer::QT_bf16, hnsw_cfg.M.value(), metric.value());
                    } else if (data_format == DataFormatEnum::int8) {
                        hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ>(
                            dim, faiss::ScalarQuantizer::QT_8bit_direct_signed, hnsw_cfg.M.value(), metric.value());
                    } else {
                        LOG_KNOWHERE_ERROR_ << "Unsupported metric type: " << hnsw_cfg.metric_type.value();
                        return Status::invalid_metric_type;
                    }
                }
            }

            hnsw_index->hnsw.efConstruction = hnsw_cfg.efConstruction.value();
            // train
            LOG_KNOWHERE_INFO_ << "Training HNSW Index";
            // this function does nothing for the given parameters and indices.
            //   as a result, I'm just keeping it to have is_trained set to true.
            // WARNING: this may cause problems if ->train() performs some action
            //   based on the data in the future. Otherwise, data needs to be
            //   converted into float*.
            hnsw_index->train(rows, data);

            // done
            indexes[i] = std::move(hnsw_index);
            return Status::success;
        };

        const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (scalar_info_map.size() > 1) {
            LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
            return Status::invalid_args;
        }
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            tmp_combined_scalar_ids =
                scalar_info.size() > 1
                    ? combine_partitions(scalar_info, hnsw_cfg.partition_key_isolation_min_rows.value_or(128),
                                         hnsw_cfg.partition_key_isolation_min_rows.has_value())
                    : std::vector<std::vector<int>>();
        }

        // no scalar info or just one partition(after possible combination), build index on whole data
        if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
            return train_index(static_cast<const float*>(data), 0, rows);
        }

        LOG_KNOWHERE_INFO_ << "Train HNSW index with Scalar Info";
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            return TrainIndexByScalarInfo(train_index, scalar_info, data, rows, dim);
        }
        return Status::success;
    }
};

template <typename DataType>
class BaseFaissRegularIndexHNSWFlatNodeTemplate : public BaseFaissRegularIndexHNSWFlatNode {
 public:
    BaseFaissRegularIndexHNSWFlatNodeTemplate(const int32_t& version, const Object& object)
        : BaseFaissRegularIndexHNSWFlatNode(version, object, datatype_v<DataType>) {
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        return true;
    }

    static Status
    StaticConfigCheck(const Config& cfg, PARAM_TYPE paramType, std::string& msg) {
        return HnswIndexNode<DataType, hnswlib::QuantType::None>::StaticConfigCheck(cfg, paramType, msg);
    }
};

// this is a regular node that can be initialized as some existing index type,
//   but a deserialization may override its search behavior.
// It is a concrete implementation's responsibility to initialize BaseIndex and
//   FallbackSearchIndex properly.
class HNSWIndexNodeWithFallback : public IndexNode {
 public:
    HNSWIndexNodeWithFallback(const int32_t& version, const Object& object) : IndexNode(version) {
        constexpr int faiss_hnsw_support_version = 6;
        if (version >= faiss_hnsw_support_version) {
            use_base_index = true;
        } else {
            use_base_index = false;
        }
    }

    bool
    IsAdditionalScalarSupported(bool is_mv_only) const override {
        if (use_base_index) {
            return base_index->IsAdditionalScalarSupported(is_mv_only);
        } else {
            return fallback_search_index->IsAdditionalScalarSupported(is_mv_only);
        }
    }

    bool
    NeedBitsetExactCount() const override {
        if (use_base_index) {
            return base_index->NeedBitsetExactCount();
        } else {
            return fallback_search_index->NeedBitsetExactCount();
        }
    }

    bool
    SupportsFilterStrategy(FilterStrategy strategy) const override {
        if (strategy != FilterStrategy::Pre) {
            if (use_base_index && base_index != nullptr) {
                return base_index->CanPrepareDeferredFilter() && base_index->SupportsFilterStrategy(strategy);
            }
            return false;
        }
        return true;
    }

    Status
    FinalizeIdMap() override {
        if (use_base_index) {
            return base_index->FinalizeIdMap();
        } else {
            return fallback_search_index->FinalizeIdMap();
        }
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        if (use_base_index) {
            return base_index->Train(dataset, cfg, use_knowhere_build_pool);
        } else {
            return fallback_search_index->Train(dataset, cfg, use_knowhere_build_pool);
        }
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        if (use_base_index) {
            return base_index->Add(dataset, cfg, use_knowhere_build_pool);
        } else {
            return fallback_search_index->Add(dataset, cfg, use_knowhere_build_pool);
        }
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        if (use_base_index) {
            return base_index->GetIndexMeta(std::move(cfg));
        } else {
            return fallback_search_index->GetIndexMeta(std::move(cfg));
        }
    }

    Status
    Serialize(BinarySet& binset) const override {
        if (use_base_index) {
            return base_index->Serialize(binset);
        } else {
            return fallback_search_index->Serialize(binset);
        }
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> config, milvus::OpContext* op_context) override {
        if (use_base_index) {
            return base_index->Deserialize(binset, config, op_context);
        } else {
            return fallback_search_index->Deserialize(binset, config, op_context);
        }
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> config,
                        milvus::OpContext* op_context) override {
        if (use_base_index) {
            return base_index->DeserializeFromFile(filename, config, op_context);
        } else {
            return fallback_search_index->DeserializeFromFile(filename, config, op_context);
        }
    }

    int64_t
    Dim() const override {
        if (use_base_index) {
            return base_index->Dim();
        } else {
            return fallback_search_index->Dim();
        }
    }

    int64_t
    Count() const override {
        if (use_base_index) {
            return base_index->Count();
        } else {
            return fallback_search_index->Count();
        }
    }

    IdMap&
    GetIdMap() override {
        if (use_base_index) {
            return base_index->GetIdMap();
        } else {
            return fallback_search_index->GetIdMap();
        }
    }

    const IdMap&
    GetIdMap() const override {
        if (use_base_index) {
            return base_index->GetIdMap();
        } else {
            return fallback_search_index->GetIdMap();
        }
    }

    void
    SetIdMapType(IdMap::Type type) override {
        if (base_index != nullptr) {
            base_index->SetIdMapType(type);
        }
        if (fallback_search_index != nullptr) {
            fallback_search_index->SetIdMapType(type);
        }
    }

    int64_t
    MapOutToIn(int64_t out_id) const override {
        if (use_base_index) {
            return base_index->MapOutToIn(out_id);
        } else {
            return fallback_search_index->MapOutToIn(out_id);
        }
    }

    Status
    CompactOutToIn(const int64_t* out_ids, size_t count, std::vector<int64_t>& compact_ids) const override {
        if (use_base_index) {
            return base_index->CompactOutToIn(out_ids, count, compact_ids);
        } else {
            return fallback_search_index->CompactOutToIn(out_ids, count, compact_ids);
        }
    }

    expected<PreparedBitset>
    PrepareBitset(BitsetView bitset) const override {
        if (use_base_index) {
            return base_index->PrepareBitset(bitset);
        } else {
            return fallback_search_index->PrepareBitset(bitset);
        }
    }

    int64_t
    Size() const override {
        if (use_base_index) {
            return base_index->Size();
        } else {
            return fallback_search_index->Size();
        }
    }

    std::string
    Type() const override {
        if (use_base_index) {
            return base_index->Type();
        } else {
            return fallback_search_index->Type();
        }
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        if (use_base_index) {
            return base_index->HasRawData(metric_type);
        } else {
            return fallback_search_index->HasRawData(metric_type);
        }
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->GetVectorByIds(dataset, op_context);
        } else {
            return fallback_search_index->GetVectorByIds(dataset, op_context);
        }
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->Search(dataset, std::move(cfg), bitset, op_context);
        } else {
            return fallback_search_index->Search(dataset, std::move(cfg), bitset, op_context);
        }
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->RangeSearch(dataset, std::move(cfg), bitset, op_context);
        } else {
            return fallback_search_index->RangeSearch(dataset, std::move(cfg), bitset, op_context);
        }
    }

    expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->AnnIterator(dataset, std::move(cfg), bitset, use_knowhere_search_pool, op_context);
        } else {
            return fallback_search_index->AnnIterator(dataset, std::move(cfg), bitset, use_knowhere_search_pool,
                                                      op_context);
        }
    }

    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        if (use_base_index) {
            return base_index->GetQueryCodeSize(dataset);
        } else {
            return fallback_search_index->GetQueryCodeSize(dataset);
        }
    }

    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->CalcDistByStorageIds(dataset, bitset, labels, labels_len, is_cosine, op_context);
        } else {
            return fallback_search_index->CalcDistByStorageIds(dataset, bitset, labels, labels_len, is_cosine,
                                                               op_context);
        }
    }

    Status
    BuildEmbListIfNeed(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool,
                       milvus::OpContext* op_context) override {
        if (use_base_index) {
            return base_index->BuildEmbListIfNeed(dataset, std::move(cfg), use_knowhere_build_pool, op_context);
        } else {
            return fallback_search_index->BuildEmbListIfNeed(dataset, std::move(cfg), use_knowhere_build_pool,
                                                             op_context);
        }
    }

    Status
    AddEmbListIfNeed(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        if (use_base_index) {
            return base_index->AddEmbListIfNeed(dataset, std::move(cfg), use_knowhere_build_pool);
        } else {
            return fallback_search_index->AddEmbListIfNeed(dataset, std::move(cfg), use_knowhere_build_pool);
        }
    }

    Status
    BulidAsyncEmbListIfNeed(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const Interrupt* interrupt,
                            milvus::OpContext* op_context) override {
        if (use_base_index) {
            return base_index->BulidAsyncEmbListIfNeed(dataset, std::move(cfg), interrupt, op_context);
        } else {
            return fallback_search_index->BulidAsyncEmbListIfNeed(dataset, std::move(cfg), interrupt, op_context);
        }
    }

    Status
    SerializeEmbListIfNeed(BinarySet& binset) const override {
        if (use_base_index) {
            return base_index->SerializeEmbListIfNeed(binset);
        } else {
            return fallback_search_index->SerializeEmbListIfNeed(binset);
        }
    }

    Status
    DeserializeEmbListIfNeed(const BinarySet& binset, std::shared_ptr<Config> config,
                             milvus::OpContext* op_context) override {
        if (use_base_index) {
            return base_index->DeserializeEmbListIfNeed(binset, std::move(config), op_context);
        } else {
            return fallback_search_index->DeserializeEmbListIfNeed(binset, std::move(config), op_context);
        }
    }

    Status
    DeserializeFromFileIfNeed(const std::string& filename, std::shared_ptr<Config> config,
                              milvus::OpContext* op_context) override {
        if (use_base_index) {
            return base_index->DeserializeFromFileIfNeed(filename, std::move(config), op_context);
        } else {
            return fallback_search_index->DeserializeFromFileIfNeed(filename, std::move(config), op_context);
        }
    }

    expected<DataSetPtr>
    SearchEmbListIfNeed(const DataSetPtr dataset, std::unique_ptr<Config> config, const BitsetView& bitset,
                        milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->SearchEmbListIfNeed(dataset, std::move(config), bitset, op_context);
        } else {
            return fallback_search_index->SearchEmbListIfNeed(dataset, std::move(config), bitset, op_context);
        }
    }

    expected<DataSetPtr>
    RangeSearchEmbListIfNeed(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                             milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->RangeSearchEmbListIfNeed(dataset, std::move(cfg), bitset, op_context);
        } else {
            return fallback_search_index->RangeSearchEmbListIfNeed(dataset, std::move(cfg), bitset, op_context);
        }
    }

    expected<std::vector<IteratorPtr>>
    AnnIteratorEmbListIfNeed(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                             bool use_knowhere_search_pool, milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->AnnIteratorEmbListIfNeed(dataset, std::move(cfg), bitset, use_knowhere_search_pool,
                                                        op_context);
        } else {
            return fallback_search_index->AnnIteratorEmbListIfNeed(dataset, std::move(cfg), bitset,
                                                                   use_knowhere_search_pool, op_context);
        }
    }

    expected<DataSetPtr>
    GetEmbListByIds(const DataSetPtr dataset, const std::string& metric_type,
                    milvus::OpContext* op_context) const override {
        if (use_base_index) {
            return base_index->GetEmbListByIds(dataset, metric_type, op_context);
        } else {
            return fallback_search_index->GetEmbListByIds(dataset, metric_type, op_context);
        }
    }

 protected:
    bool use_base_index = true;
    std::unique_ptr<IndexNode> base_index;
    std::unique_ptr<IndexNode> fallback_search_index;
};

template <typename DataType>
class BaseFaissRegularIndexHNSWFlatNodeTemplateWithSearchFallback : public HNSWIndexNodeWithFallback {
 public:
    BaseFaissRegularIndexHNSWFlatNodeTemplateWithSearchFallback(const int32_t& version, const Object& object)
        : HNSWIndexNodeWithFallback(version, object) {
        // initialize underlying nodes
        base_index = std::make_unique<BaseFaissRegularIndexHNSWFlatNodeTemplate<DataType>>(version, object);
        fallback_search_index = std::make_unique<HnswIndexNode<DataType, hnswlib::QuantType::None>>(version, object);
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        return true;
    }

    static Status
    StaticConfigCheck(const Config& cfg, PARAM_TYPE paramType, std::string& msg) {
        return BaseFaissRegularIndexHNSWFlatNodeTemplate<DataType>::StaticConfigCheck(cfg, paramType, msg);
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissHnswFlatConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }
};

//
class BaseFaissRegularIndexHNSWSQNode : public BaseFaissRegularIndexHNSWNode {
 public:
    BaseFaissRegularIndexHNSWSQNode(const int32_t& version, const Object& object, DataFormatEnum data_format)
        : BaseFaissRegularIndexHNSWNode(version, object, data_format) {
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissHnswSqConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_HNSW_SQ;
    }

 protected:
    Status
    TrainInternal(const DataSetPtr dataset, const Config& cfg) override {
        // number of rows
        auto rows = dataset->GetRows();
        // dimensionality of the data
        auto dim = dataset->GetDim();
        // data
        const void* data = dataset->GetTensor();

        // config
        auto hnsw_cfg = static_cast<const FaissHnswSqConfig&>(cfg);

        auto metric = Str2FaissMetricType(hnsw_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << hnsw_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }

        // parse a ScalarQuantizer type
        auto sq_type = get_sq_quantizer_type(hnsw_cfg.sq_type.value());
        if (!sq_type.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid scalar quantizer type: " << hnsw_cfg.sq_type.value();
            return Status::invalid_args;
        }

        // create an index
        const bool is_cosine = IsMetricType(hnsw_cfg.metric_type.value(), metric::COSINE);
        const bool is_sq4u = sq_type.value() == faiss::ScalarQuantizer::QT_4bit_uniform;

        // should refine be used?
        std::unique_ptr<faiss::Index> final_index;

        auto train_index = [&](const float* data, const int i, const int64_t rows) {
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> hnsw_index;
            if (is_sq4u && is_cosine) {
                // Create IndexHNSWSQ4UniformCosine for COSINE
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ4UniformCosine>(
                    dim, sq_type.value(), hnsw_cfg.M.value());
            } else if (is_sq4u && metric.value() == faiss::METRIC_INNER_PRODUCT) {
                // Create IndexHNSWSQ4UniformIP for IP
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ4UniformIP>(dim, sq_type.value(),
                                                                                                  hnsw_cfg.M.value());
            } else if (is_cosine) {
                // Other quantizers with COSINE
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQCosine>(dim, sq_type.value(),
                                                                                              hnsw_cfg.M.value());
            } else {
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWSQ>(
                    dim, sq_type.value(), hnsw_cfg.M.value(), metric.value());
                // QT_4bit_uniform + L2 benefits from quantile-based range
                // estimation. This used to be hard-coded inside the fork
                // IndexScalarQuantizer ctor; moved here so that ctor is
                // behaviorally equivalent to baseline.
                if (is_sq4u) {
                    auto* idx_sq = dynamic_cast<faiss::IndexScalarQuantizer*>(hnsw_index->storage);
                    if (idx_sq != nullptr) {
                        idx_sq->sq.rangestat = faiss::ScalarQuantizer::RS_quantiles;
                        idx_sq->sq.rangestat_arg = 0.01;
                    }
                }
            }

            hnsw_index->hnsw.efConstruction = hnsw_cfg.efConstruction.value();

            if (hnsw_cfg.refine.value_or(false) && hnsw_cfg.refine_type.has_value()) {
                // yes
                const auto hnsw_d = hnsw_index->storage->d;
                const auto hnsw_metric_type = hnsw_index->storage->metric_type;
                auto final_index_cnd = pick_refine_index(data_format, hnsw_cfg.refine_type, std::move(hnsw_index),
                                                         hnsw_d, hnsw_metric_type);
                if (!final_index_cnd.has_value()) {
                    return Status::invalid_args;
                }

                // assign
                final_index = std::move(final_index_cnd.value());
            } else {
                // no refine

                // assign
                final_index = std::move(hnsw_index);
            }

            // train
            LOG_KNOWHERE_INFO_ << "Training HNSW Index";

            final_index->train(rows, data);

            // done
            indexes[i] = std::move(final_index);
            return Status::success;
        };

        const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (scalar_info_map.size() > 1) {
            LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
            return Status::invalid_args;
        }
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            tmp_combined_scalar_ids =
                scalar_info.size() > 1 ? combine_partitions(scalar_info, 128) : std::vector<std::vector<int>>();
        }
        // no scalar info or just one partition(after possible combination), build index on whole data
        if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
            // we have to convert the data to float, unfortunately, which costs extra RAM
            auto float_ds_ptr = convert_ds_to_float(dataset, data_format);
            if (float_ds_ptr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "Unsupported data format";
                return Status::invalid_args;
            }
            return train_index(reinterpret_cast<const float*>(float_ds_ptr->GetTensor()), 0, rows);
        }
        LOG_KNOWHERE_INFO_ << "Train HNSWSQ Index with Scalar Info";
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            return TrainIndexByScalarInfo(train_index, scalar_info, data, rows, dim);
        }
        return Status::success;
    }
};

template <typename DataType>
class BaseFaissRegularIndexHNSWSQNodeTemplate : public BaseFaissRegularIndexHNSWSQNode {
 public:
    BaseFaissRegularIndexHNSWSQNodeTemplate(const int32_t& version, const Object& object)
        : BaseFaissRegularIndexHNSWSQNode(version, object, datatype_v<DataType>) {
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        auto hnsw_sq_cfg = static_cast<const FaissHnswSqConfig&>(config);

        auto sq_type = get_sq_quantizer_type(hnsw_sq_cfg.sq_type.value());
        if (has_lossless_quant(sq_type, datatype_v<DataType>)) {
            return true;
        }

        return has_lossless_refine_index(hnsw_sq_cfg.refine, hnsw_sq_cfg.refine_type, datatype_v<DataType>);
    }
};

// this index trains PQ and HNSW+FLAT separately, then constructs HNSW+PQ
class BaseFaissRegularIndexHNSWPQNode : public BaseFaissRegularIndexHNSWNode {
 public:
    BaseFaissRegularIndexHNSWPQNode(const int32_t& version, const Object& object, DataFormatEnum data_format)
        : BaseFaissRegularIndexHNSWNode(version, object, data_format) {
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissHnswPqConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_HNSW_PQ;
    }

 protected:
    std::vector<std::unique_ptr<faiss::IndexPQ>> tmp_index_pq;

    Status
    TrainInternal(const DataSetPtr dataset, const Config& cfg) override {
        // number of rows
        auto rows = dataset->GetRows();
        // dimensionality of the data
        auto dim = dataset->GetDim();
        // data
        const void* data = dataset->GetTensor();

        // config
        auto hnsw_cfg = static_cast<const FaissHnswPqConfig&>(cfg);

        if (rows < (1 << hnsw_cfg.nbits.value())) {
            LOG_KNOWHERE_ERROR_ << rows << " rows not enough, needs at least " << (1 << hnsw_cfg.nbits.value())
                                << " rows";
            return Status::faiss_inner_error;
        }

        auto metric = Str2FaissMetricType(hnsw_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << hnsw_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }

        // create an index
        const bool is_cosine = IsMetricType(hnsw_cfg.metric_type.value(), metric::COSINE);

        // HNSW + PQ index yields BAD recall somewhy.
        // Let's build HNSW+FLAT index, then replace FLAT with PQ
        auto train_index = [&](const float* data, const int i, const int64_t rows) {
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> hnsw_index;
            if (is_cosine) {
                hnsw_index =
                    std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlatCosine>(dim, hnsw_cfg.M.value());
            } else {
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlat>(dim, hnsw_cfg.M.value(),
                                                                                          metric.value());
            }

            hnsw_index->hnsw.efConstruction = hnsw_cfg.efConstruction.value();

            // pq
            std::unique_ptr<faiss::IndexPQ> pq_index;
            if (is_cosine) {
                pq_index = std::make_unique<faiss::cppcontrib::knowhere::IndexPQCosine>(dim, hnsw_cfg.m.value(),
                                                                                        hnsw_cfg.nbits.value());
            } else {
                pq_index =
                    std::make_unique<faiss::IndexPQ>(dim, hnsw_cfg.m.value(), hnsw_cfg.nbits.value(), metric.value());
            }

            // should refine be used?
            std::unique_ptr<faiss::Index> final_index;
            if (hnsw_cfg.refine.value_or(false) && hnsw_cfg.refine_type.has_value()) {
                // yes
                const auto hnsw_d = hnsw_index->storage->d;
                const auto hnsw_metric_type = hnsw_index->storage->metric_type;
                auto final_index_cnd = pick_refine_index(data_format, hnsw_cfg.refine_type, std::move(hnsw_index),
                                                         hnsw_d, hnsw_metric_type);
                if (!final_index_cnd.has_value()) {
                    return Status::invalid_args;
                }

                // assign
                final_index = std::move(final_index_cnd.value());
            } else {
                // no refine

                // assign
                final_index = std::move(hnsw_index);
            }

            // train hnswflat
            LOG_KNOWHERE_INFO_ << "Training HNSW Index";

            final_index->train(rows, data);

            // train pq
            LOG_KNOWHERE_INFO_ << "Training PQ Index";

            ApplyClusteringConfig(pq_index->pq.cp);
            pq_index->train(rows, data);
            pq_index->pq.compute_sdc_table();

            // done
            indexes[i] = std::move(final_index);
            tmp_index_pq[i] = std::move(pq_index);
            return Status::success;
        };

        const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (scalar_info_map.size() > 1) {
            LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
            return Status::invalid_args;
        }
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            tmp_combined_scalar_ids = scalar_info.size() > 1
                                          ? combine_partitions(scalar_info, (1 << hnsw_cfg.nbits.value()))
                                          : std::vector<std::vector<int>>();
        }

        // no scalar info or just one partition(after possible combination), build index on whole data
        if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
            tmp_index_pq.resize(1);
            // we have to convert the data to float, unfortunately, which costs extra RAM
            auto float_ds_ptr = convert_ds_to_float(dataset, data_format);
            if (float_ds_ptr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "Unsupported data format";
                return Status::invalid_args;
            }
            return train_index(static_cast<const float*>(float_ds_ptr->GetTensor()), 0, rows);
        }

        LOG_KNOWHERE_INFO_ << "Train HNSWPQ Index with Scalar Info";
        tmp_index_pq.resize(tmp_combined_scalar_ids.size());
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            return TrainIndexByScalarInfo(train_index, scalar_info, data, rows, dim);
        }
        return Status::success;
    }

    Status
    AddInternal(const DataSetPtr dataset, const Config&) override {
        if (isIndexEmpty()) {
            LOG_KNOWHERE_ERROR_ << "Can not add data to an empty index.";
            return Status::empty_index;
        }

        auto rows = dataset->GetRows();

        auto finalize_index = [&](int i) {
            // we're done.
            // throw away flat and replace it with pq

            // check if we have a refine available.
            faiss::cppcontrib::knowhere::IndexHNSW* index_hnsw = nullptr;

            faiss::cppcontrib::knowhere::IndexRefine* const index_refine =
                dynamic_cast<faiss::cppcontrib::knowhere::IndexRefine*>(indexes[i].get());

            if (index_refine != nullptr) {
                index_hnsw = dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(index_refine->base_index);
            } else {
                index_hnsw = dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(indexes[i].get());
            }

            // recreate hnswpq
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> index_hnsw_pq;

            if (faiss::cppcontrib::knowhere::is_cosine_index(index_hnsw->storage)) {
                index_hnsw_pq = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWPQCosine>();
            } else {
                index_hnsw_pq = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWPQ>();
            }

            // C++ slicing.
            // we can't use move, because faiss::cppcontrib::knowhere::IndexHNSW overrides a destructor.
            static_cast<faiss::cppcontrib::knowhere::IndexHNSW&>(*index_hnsw_pq) =
                static_cast<faiss::cppcontrib::knowhere::IndexHNSW&>(*index_hnsw);

            // clear out the storage
            delete index_hnsw->storage;
            index_hnsw->storage = nullptr;
            index_hnsw_pq->storage = nullptr;

            // replace storage
            index_hnsw_pq->storage = tmp_index_pq[i].release();

            // replace if refine
            if (index_refine != nullptr) {
                delete index_refine->base_index;
                index_refine->base_index = index_hnsw_pq.release();
            } else {
                indexes[i] = std::move(index_hnsw_pq);
            }
            return Status::success;
        };
        try {
            const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
                dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);

            if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
                // hnsw
                LOG_KNOWHERE_INFO_ << "Adding " << rows << " to HNSW Index";

                auto status_reg = add_to_index(indexes[0].get(), dataset, data_format);
                if (status_reg != Status::success) {
                    return status_reg;
                }

                // pq
                LOG_KNOWHERE_INFO_ << "Adding " << rows << " to PQ Index";

                auto status_pq = add_to_index(tmp_index_pq[0].get(), dataset, data_format);
                if (status_pq != Status::success) {
                    return status_pq;
                }
                return finalize_index(0);
            }
            if (scalar_info_map.size() > 1) {
                LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
                return Status::invalid_args;
            }
            LOG_KNOWHERE_INFO_ << "Add data to Index with Scalar Info";

            for (const auto& [field_id, scalar_info] : scalar_info_map) {
                for (auto i = 0; i < tmp_combined_scalar_ids.size(); ++i) {
                    for (auto j = 0; j < tmp_combined_scalar_ids[i].size(); ++j) {
                        auto id = tmp_combined_scalar_ids[i][j];
                        // hnsw
                        LOG_KNOWHERE_INFO_ << "Adding " << scalar_info[id].size() << " to HNSW Index";

                        auto status_reg =
                            add_partial_dataset_to_index(indexes[i].get(), dataset, data_format, scalar_info[id]);
                        if (status_reg != Status::success) {
                            return status_reg;
                        }

                        // pq
                        LOG_KNOWHERE_INFO_ << "Adding " << scalar_info[id].size() << " to PQ Index";

                        auto status_pq =
                            add_partial_dataset_to_index(tmp_index_pq[i].get(), dataset, data_format, scalar_info[id]);

                        if (status_pq != Status::success) {
                            return status_pq;
                        }
                    }
                    finalize_index(i);
                }
            }

        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }
};

template <typename DataType>
class BaseFaissRegularIndexHNSWPQNodeTemplate : public BaseFaissRegularIndexHNSWPQNode {
 public:
    BaseFaissRegularIndexHNSWPQNodeTemplate(const int32_t& version, const Object& object)
        : BaseFaissRegularIndexHNSWPQNode(version, object, datatype_v<DataType>) {
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        auto hnsw_cfg = static_cast<const FaissHnswConfig&>(config);
        return has_lossless_refine_index(hnsw_cfg.refine, hnsw_cfg.refine_type, datatype_v<DataType>);
    }
};

// Build an exact HNSW graph with Flat storage, train RaBitQ independently,
// then replace the Flat storage after both indexes have received the data.
// RaBitQ does not currently provide the symmetric code-to-code distance that
// HNSW graph construction requires, so the finalized index is intentionally
// immutable.
class BaseFaissRegularIndexHNSWRaBitQNode : public BaseFaissRegularIndexHNSWNode {
 public:
    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>, milvus::OpContext* op_context) override {
        auto binary = binset.GetByName(Type());
        if (!binary) {
            return Status::invalid_binary_set;
        }
        MemoryIOReader reader(binary->data.get(), binary->size);
        return LoadRaBitQ(reader);
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config>, milvus::OpContext* op_context) override {
        try {
            faiss::FileIOReader reader(filename.c_str());
            return LoadRaBitQ(reader);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "RaBitQ file load failed: " << e.what();
            return Status::faiss_inner_error;
        }
    }

    std::unique_ptr<knowhere::SearchParametersHNSWWrapper>
    CreateSearchParameters(const FaissHnswConfig& config) const override {
        auto params = std::make_unique<knowhere::SearchParametersHNSWRaBitQWrapper>();
        params->storage_params.qb = dynamic_cast<const FaissHnswRaBitQConfig&>(config).rbq_bits_query.value_or(4);
        return params;
    }

    BaseFaissRegularIndexHNSWRaBitQNode(const int32_t& version, const Object& object, DataFormatEnum data_format)
        : BaseFaissRegularIndexHNSWNode(version, object, data_format) {
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissHnswRaBitQConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_HNSW_RABITQ;
    }

    bool
    IsAdditionalScalarSupported(bool) const override {
        return false;
    }

    bool
    IsIndexRefineEnabled() const override {
        return !indexes.empty() && std::all_of(indexes.begin(), indexes.end(), [](const auto& index) {
            return index != nullptr &&
                   dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(index.get()) != nullptr;
        });
    }

 protected:
    std::vector<std::unique_ptr<faiss::IndexPreTransform>> tmp_index_rabitq;

    Status
    LoadRaBitQ(faiss::IOReader& reader) {
        try {
            // Validate before replacing the live index. Other readable Faiss
            // types are not valid HNSW_RABITQ payloads, including MV containers.
            auto loaded = std::unique_ptr<faiss::Index>(faiss::cppcontrib::knowhere::read_index(&reader));
            const auto* refine = dynamic_cast<const faiss::cppcontrib::knowhere::IndexRefine*>(loaded.get());
            const auto* rbq = dynamic_cast<const faiss::cppcontrib::knowhere::IndexHNSWRaBitQ*>(
                refine ? refine->base_index : loaded.get());
            if (!rbq) {
                return Status::invalid_serialized_index_type;
            }
            // read_index already checked the storage and HNSW composition.
            // Only the outer Knowhere type and optional refine relation remain.
            if (refine) {
                const auto* storage = refine->refine_index;
                if (!storage || !refine->is_trained || !storage->is_trained || refine->d != rbq->d ||
                    storage->d != rbq->d || refine->ntotal != rbq->ntotal || storage->ntotal != rbq->ntotal ||
                    refine->metric_type != rbq->metric_type || storage->metric_type != rbq->metric_type) {
                    return Status::invalid_serialized_index_type;
                }
            }
            indexes.assign(1, std::shared_ptr<faiss::Index>(loaded.release()));
            tmp_index_rabitq.clear();
            return Status::success;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "RaBitQ load failed: " << e.what();
            return is_faiss_fourcc_error(e.what()) ? Status::invalid_serialized_index_type : Status::faiss_inner_error;
        }
    }

    Status
    TrainInternal(const DataSetPtr dataset, const Config& cfg) override {
        const auto rows = dataset->GetRows();
        const auto dim = dataset->GetDim();
        const auto& hnsw_cfg = static_cast<const FaissHnswRaBitQConfig&>(cfg);

        auto metric = Str2FaissMetricType(hnsw_cfg.metric_type.value());
        if (!metric.has_value() ||
            (metric.value() != faiss::METRIC_L2 && metric.value() != faiss::METRIC_INNER_PRODUCT)) {
            LOG_KNOWHERE_ERROR_ << "HNSW_RABITQ only supports L2, IP and COSINE metrics";
            return Status::invalid_metric_type;
        }
        const bool is_cosine = IsMetricType(hnsw_cfg.metric_type.value(), metric::COSINE);
        const auto& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (!scalar_info_map.empty()) {
            LOG_KNOWHERE_ERROR_ << "HNSW_RABITQ does not support building with scalar info";
            return Status::invalid_args;
        }

        auto float_ds_ptr = convert_ds_to_float(dataset, data_format);
        if (float_ds_ptr == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Unsupported data format";
            return Status::invalid_args;
        }
        const auto* data = static_cast<const float*>(float_ds_ptr->GetTensor());

        try {
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> hnsw_index;
            if (is_cosine) {
                hnsw_index =
                    std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlatCosine>(dim, hnsw_cfg.M.value());
            } else {
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlat>(dim, hnsw_cfg.M.value(),
                                                                                          metric.value());
            }
            hnsw_index->hnsw.efConstruction = hnsw_cfg.efConstruction.value();

            const auto rbq_bits = static_cast<uint8_t>(hnsw_cfg.rbq_bits.value());
            auto rabitq_index = std::make_unique<faiss::IndexRaBitQ>(dim, metric.value(), rbq_bits);
            // Query quantization accelerates the coarse estimate; full scoring uses FP32.
            rabitq_index->qb = 4;
            rabitq_index->centered = false;
            auto rotation = std::make_unique<faiss::RandomRotationMatrix>(dim, dim);
            std::unique_ptr<faiss::IndexPreTransform> transformed_rabitq;
            if (is_cosine) {
                transformed_rabitq = std::make_unique<faiss::cppcontrib::knowhere::IndexPreTransformRaBitQCosine>(
                    rotation.get(), rabitq_index.get());
            } else {
                transformed_rabitq = std::make_unique<faiss::IndexPreTransform>(rotation.get(), rabitq_index.get());
            }
            transformed_rabitq->own_fields = true;
            rotation.release();
            rabitq_index.release();

            std::unique_ptr<faiss::Index> final_index;
            if (hnsw_cfg.refine.value_or(false) && hnsw_cfg.refine_type.has_value()) {
                const auto hnsw_d = hnsw_index->storage->d;
                const auto hnsw_metric_type = hnsw_index->storage->metric_type;
                auto final_index_cnd = pick_refine_index(data_format, hnsw_cfg.refine_type, std::move(hnsw_index),
                                                         hnsw_d, hnsw_metric_type);
                if (!final_index_cnd.has_value()) {
                    return Status::invalid_args;
                }
                final_index = std::move(final_index_cnd.value());
            } else {
                final_index = std::move(hnsw_index);
            }

            LOG_KNOWHERE_INFO_ << "Training exact HNSW graph storage";
            final_index->train(rows, data);
            LOG_KNOWHERE_INFO_ << "Training RaBitQ storage";
            transformed_rabitq->train(rows, data);

            indexes[0] = std::move(final_index);
            tmp_index_rabitq.clear();
            tmp_index_rabitq.emplace_back(std::move(transformed_rabitq));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    Status
    AddInternal(const DataSetPtr dataset, const Config&) override {
        if (isIndexEmpty()) {
            LOG_KNOWHERE_ERROR_ << "Can not add data to an empty index.";
            return Status::empty_index;
        }
        if (tmp_index_rabitq.size() != indexes.size() || tmp_index_rabitq.empty() || tmp_index_rabitq[0] == nullptr) {
            LOG_KNOWHERE_ERROR_ << "HNSW_RABITQ is immutable after its initial Add";
            return Status::not_implemented;
        }

        const auto& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (!scalar_info_map.empty()) {
            LOG_KNOWHERE_ERROR_ << "HNSW_RABITQ does not support building with scalar info";
            return Status::invalid_args;
        }

        // Consume the pending build before either add can mutate it. On any
        // error (including a partial add or a failed graph copy), local owners
        // destroy both halves and the live index remains empty. A retry must
        // Train/Build again; matching graph/code counts cannot detect duplicate
        // rows from retrying a partially completed Add.
        auto pending_index = std::move(indexes[0]);
        auto pending_rabitq = std::move(tmp_index_rabitq[0]);
        try {
            LOG_KNOWHERE_INFO_ << "Adding " << dataset->GetRows() << " rows to exact HNSW graph";
            auto status = add_to_index(pending_index.get(), dataset, data_format);
            if (status != Status::success) {
                return status;
            }

            LOG_KNOWHERE_INFO_ << "Adding " << dataset->GetRows() << " rows to RaBitQ storage";
            // Bound the rotation buffer only while populating RBQ storage;
            // leave graph/refine construction and the common add API unchanged.
            if (data_format == DataFormatEnum::fp32) {
                faiss::cppcontrib::knowhere::rabitq_build::add_in_blocks(
                    *pending_rabitq, dataset->GetRows(), static_cast<const float*>(dataset->GetTensor()));
            } else {
                // Non-FP32 conversion already feeds storage in 4096-row blocks.
                status = add_to_index(pending_rabitq.get(), dataset, data_format);
            }
            if (status != Status::success) {
                return status;
            }

            faiss::cppcontrib::knowhere::IndexRefine* index_refine =
                dynamic_cast<faiss::cppcontrib::knowhere::IndexRefine*>(pending_index.get());
            auto* index_hnsw = index_refine != nullptr
                                   ? dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(index_refine->base_index)
                                   : dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(pending_index.get());
            if (index_hnsw == nullptr) {
                LOG_KNOWHERE_ERROR_ << "HNSW_RABITQ build produced an unexpected base index";
                return Status::invalid_index_error;
            }

            const bool is_cosine = faiss::cppcontrib::knowhere::is_cosine_index(index_hnsw->storage);
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSWRaBitQ> index_hnsw_rabitq;
            if (is_cosine) {
                index_hnsw_rabitq = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWRaBitQCosine>();
            } else {
                index_hnsw_rabitq = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWRaBitQ>();
            }
            // C++ slicing is intentional: preserve the exact graph while
            // changing only the runtime HNSW type and its vector storage.
            static_cast<faiss::cppcontrib::knowhere::IndexHNSW&>(*index_hnsw_rabitq) =
                static_cast<faiss::cppcontrib::knowhere::IndexHNSW&>(*index_hnsw);

            // Validate the replacement before relinquishing either owner so a
            // malformed storage cannot leave the exact graph half-finalized.
            auto* flat_storage = index_hnsw->storage;
            index_hnsw_rabitq->storage = pending_rabitq.get();
            index_hnsw_rabitq->own_fields = false;
            if (is_cosine) {
                dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSWRaBitQCosine*>(index_hnsw_rabitq.get())
                    ->check_cosine_storage_compatibility();
            } else {
                index_hnsw_rabitq->check_storage_compatibility();
            }
            index_hnsw_rabitq->own_fields = true;
            pending_rabitq.release();
            index_hnsw->storage = nullptr;
            delete flat_storage;

            if (index_refine != nullptr) {
                delete index_refine->base_index;
                index_refine->base_index = index_hnsw_rabitq.release();
                indexes[0] = std::move(pending_index);
            } else {
                indexes[0] = std::move(index_hnsw_rabitq);
            }
            tmp_index_rabitq.clear();
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }
};

template <typename DataType>
class BaseFaissRegularIndexHNSWRaBitQNodeTemplate : public BaseFaissRegularIndexHNSWRaBitQNode {
 public:
    BaseFaissRegularIndexHNSWRaBitQNodeTemplate(const int32_t& version, const Object& object)
        : BaseFaissRegularIndexHNSWRaBitQNode(version, object, datatype_v<DataType>) {
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        const auto& hnsw_cfg = static_cast<const FaissHnswRaBitQConfig&>(config);
        return has_lossless_refine_index(hnsw_cfg.refine, hnsw_cfg.refine_type, datatype_v<DataType>);
    }
};

// this index trains PRQ and HNSW+FLAT separately, then constructs HNSW+PRQ
class BaseFaissRegularIndexHNSWPRQNode : public BaseFaissRegularIndexHNSWNode {
 public:
    BaseFaissRegularIndexHNSWPRQNode(const int32_t& version, const Object& object, DataFormatEnum data_format)
        : BaseFaissRegularIndexHNSWNode(version, object, data_format) {
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<FaissHnswPrqConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_HNSW_PRQ;
    }

 protected:
    std::vector<std::unique_ptr<faiss::IndexProductResidualQuantizer>> tmp_index_prq;

    Status
    TrainInternal(const DataSetPtr dataset, const Config& cfg) override {
        // number of rows
        auto rows = dataset->GetRows();
        // dimensionality of the data
        auto dim = dataset->GetDim();
        // data
        const void* data = dataset->GetTensor();

        // config
        auto hnsw_cfg = static_cast<const FaissHnswPrqConfig&>(cfg);

        if (rows < (1 << hnsw_cfg.nbits.value())) {
            LOG_KNOWHERE_ERROR_ << rows << " rows not enough, needs at least " << (1 << hnsw_cfg.nbits.value())
                                << " rows";
            return Status::faiss_inner_error;
        }

        auto metric = Str2FaissMetricType(hnsw_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "Invalid metric type: " << hnsw_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }

        // create an index
        const bool is_cosine = IsMetricType(hnsw_cfg.metric_type.value(), metric::COSINE);

        // HNSW + PRQ index yields BAD recall somewhy.
        // Let's build HNSW+FLAT index, then replace FLAT with PRQ
        auto train_index = [&](const float* data, const int i, const int64_t rows) {
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> hnsw_index;
            if (is_cosine) {
                hnsw_index =
                    std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlatCosine>(dim, hnsw_cfg.M.value());
            } else {
                hnsw_index = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWFlat>(dim, hnsw_cfg.M.value(),
                                                                                          metric.value());
            }

            hnsw_index->hnsw.efConstruction = hnsw_cfg.efConstruction.value();

            // prq
            faiss::AdditiveQuantizer::Search_type_t prq_search_type =
                (metric.value() == faiss::MetricType::METRIC_INNER_PRODUCT)
                    ? faiss::AdditiveQuantizer::Search_type_t::ST_LUT_nonorm
                    : faiss::AdditiveQuantizer::Search_type_t::ST_norm_float;

            std::unique_ptr<faiss::IndexProductResidualQuantizer> prq_index;
            if (is_cosine) {
                prq_index = std::make_unique<faiss::cppcontrib::knowhere::IndexProductResidualQuantizerCosine>(
                    dim, hnsw_cfg.m.value(), hnsw_cfg.nrq.value(), hnsw_cfg.nbits.value(), prq_search_type);
            } else {
                prq_index = std::make_unique<faiss::IndexProductResidualQuantizer>(
                    dim, hnsw_cfg.m.value(), hnsw_cfg.nrq.value(), hnsw_cfg.nbits.value(), metric.value(),
                    prq_search_type);
            }

            // should refine be used?
            std::unique_ptr<faiss::Index> final_index;
            if (hnsw_cfg.refine.value_or(false) && hnsw_cfg.refine_type.has_value()) {
                // yes
                const auto hnsw_d = hnsw_index->storage->d;
                const auto hnsw_metric_type = hnsw_index->storage->metric_type;
                auto final_index_cnd = pick_refine_index(data_format, hnsw_cfg.refine_type, std::move(hnsw_index),
                                                         hnsw_d, hnsw_metric_type);
                if (!final_index_cnd.has_value()) {
                    return Status::invalid_args;
                }

                // assign
                final_index = std::move(final_index_cnd.value());
            } else {
                // no refine

                // assign
                final_index = std::move(hnsw_index);
            }

            // train hnswflat
            LOG_KNOWHERE_INFO_ << "Training HNSW Index";

            final_index->train(rows, data);

            // train prq
            LOG_KNOWHERE_INFO_ << "Training ProductResidualQuantizer Index";

            prq_index->train(rows, data);

            // done
            indexes[i] = std::move(final_index);
            tmp_index_prq[i] = std::move(prq_index);

            return Status::success;
        };
        const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
            dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);
        if (scalar_info_map.size() > 1) {
            LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
            return Status::invalid_args;
        }
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            tmp_combined_scalar_ids = scalar_info.size() > 1
                                          ? combine_partitions(scalar_info, (1 << hnsw_cfg.nbits.value()))
                                          : std::vector<std::vector<int>>();
        }

        // no scalar info or just one partition(after possible combination), build index on whole data
        if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
            tmp_index_prq.resize(1);
            // we have to convert the data to float, unfortunately, which costs extra RAM
            auto float_ds_ptr = convert_ds_to_float(dataset, data_format);

            if (float_ds_ptr == nullptr) {
                LOG_KNOWHERE_ERROR_ << "Unsupported data format";
                return Status::invalid_args;
            }
            return train_index(static_cast<const float*>(float_ds_ptr->GetTensor()), 0, rows);
        }

        LOG_KNOWHERE_INFO_ << "Train HNSWPRQ Index with Scalar Info";
        tmp_index_prq.resize(tmp_combined_scalar_ids.size());
        for (const auto& [field_id, scalar_info] : scalar_info_map) {
            return TrainIndexByScalarInfo(train_index, scalar_info, data, rows, dim);
        }
        return Status::success;
    }

    Status
    AddInternal(const DataSetPtr dataset, const Config&) override {
        if (isIndexEmpty()) {
            LOG_KNOWHERE_ERROR_ << "Can not add data to an empty index.";
            return Status::empty_index;
        }

        auto rows = dataset->GetRows();

        auto finalize_index = [&](int i) {
            // we're done.
            // throw away flat and replace it with prq

            // check if we have a refine available.
            faiss::cppcontrib::knowhere::IndexHNSW* index_hnsw = nullptr;

            faiss::cppcontrib::knowhere::IndexRefine* const index_refine =
                dynamic_cast<faiss::cppcontrib::knowhere::IndexRefine*>(indexes[i].get());

            if (index_refine != nullptr) {
                index_hnsw = dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(index_refine->base_index);
            } else {
                index_hnsw = dynamic_cast<faiss::cppcontrib::knowhere::IndexHNSW*>(indexes[i].get());
            }

            // recreate hnswprq
            std::unique_ptr<faiss::cppcontrib::knowhere::IndexHNSW> index_hnsw_prq;

            if (faiss::cppcontrib::knowhere::is_cosine_index(index_hnsw->storage)) {
                index_hnsw_prq =
                    std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWProductResidualQuantizerCosine>();
            } else {
                index_hnsw_prq = std::make_unique<faiss::cppcontrib::knowhere::IndexHNSWProductResidualQuantizer>();
            }

            // C++ slicing
            // we can't use move, because faiss::IndexHNSW overrides a destructor.
            static_cast<faiss::cppcontrib::knowhere::IndexHNSW&>(*index_hnsw_prq) =
                static_cast<faiss::cppcontrib::knowhere::IndexHNSW&>(*index_hnsw);

            // clear out the storage
            delete index_hnsw->storage;
            index_hnsw->storage = nullptr;
            index_hnsw_prq->storage = nullptr;

            // replace storage
            index_hnsw_prq->storage = tmp_index_prq[i].release();

            // replace if refine
            if (index_refine != nullptr) {
                delete index_refine->base_index;
                index_refine->base_index = index_hnsw_prq.release();
            } else {
                indexes[i] = std::move(index_hnsw_prq);
            }
            return Status::success;
        };
        try {
            const std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>& scalar_info_map =
                dataset->Get<std::unordered_map<int64_t, std::vector<std::vector<uint32_t>>>>(meta::SCALAR_INFO);

            if (scalar_info_map.empty() || tmp_combined_scalar_ids.size() <= 1) {
                // hnsw
                LOG_KNOWHERE_INFO_ << "Adding " << rows << " to HNSW Index";

                auto status_reg = add_to_index(indexes[0].get(), dataset, data_format);
                if (status_reg != Status::success) {
                    return status_reg;
                }

                // prq
                LOG_KNOWHERE_INFO_ << "Adding " << rows << " to ProductResidualQuantizer Index";

                auto status_prq = add_to_index(tmp_index_prq[0].get(), dataset, data_format);
                if (status_prq != Status::success) {
                    return status_prq;
                }
                return finalize_index(0);
            }

            if (scalar_info_map.size() > 1) {
                LOG_KNOWHERE_WARNING_ << "vector index build with multiple scalar info is not supported";
                return Status::invalid_args;
            }
            LOG_KNOWHERE_INFO_ << "Add data to Index with Scalar Info";

            for (const auto& [field_id, scalar_info] : scalar_info_map) {
                for (auto i = 0; i < tmp_combined_scalar_ids.size(); ++i) {
                    for (auto j = 0; j < tmp_combined_scalar_ids[i].size(); ++j) {
                        auto id = tmp_combined_scalar_ids[i][j];
                        // hnsw
                        LOG_KNOWHERE_INFO_ << "Adding " << scalar_info[id].size() << " to HNSW Index";

                        auto status_reg =
                            add_partial_dataset_to_index(indexes[i].get(), dataset, data_format, scalar_info[id]);
                        if (status_reg != Status::success) {
                            return status_reg;
                        }

                        // prq
                        LOG_KNOWHERE_INFO_ << "Adding " << scalar_info[id].size() << " to PQ Index";

                        auto status_prq =
                            add_partial_dataset_to_index(tmp_index_prq[i].get(), dataset, data_format, scalar_info[id]);

                        if (status_prq != Status::success) {
                            return status_prq;
                        }
                    }
                    finalize_index(i);
                }
            }

        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "faiss inner error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }
};

template <typename DataType>
class BaseFaissRegularIndexHNSWPRQNodeTemplate : public BaseFaissRegularIndexHNSWPRQNode {
 public:
    BaseFaissRegularIndexHNSWPRQNodeTemplate(const int32_t& version, const Object& object)
        : BaseFaissRegularIndexHNSWPRQNode(version, object, datatype_v<DataType>) {
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        auto hnsw_cfg = static_cast<const FaissHnswConfig&>(config);
        return has_lossless_refine_index(hnsw_cfg.refine, hnsw_cfg.refine_type, datatype_v<DataType>);
    }
};

#ifdef KNOWHERE_WITH_CARDINAL
KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(HNSW_DEPRECATED,
                                                BaseFaissRegularIndexHNSWFlatNodeTemplateWithSearchFallback,
                                                knowhere::feature::MMAP | knowhere::feature::MV |
                                                    knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_INT_GLOBAL(HNSW_DEPRECATED, BaseFaissRegularIndexHNSWFlatNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_BIN_GLOBAL(HNSW_DEPRECATED, BaseFaissRegularIndexHNSWFlatNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
#else
KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(HNSW, BaseFaissRegularIndexHNSWFlatNodeTemplateWithSearchFallback,
                                                knowhere::feature::MMAP | knowhere::feature::MV |
                                                    knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_INT_GLOBAL(HNSW, BaseFaissRegularIndexHNSWFlatNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_BIN_GLOBAL(HNSW, BaseFaissRegularIndexHNSWFlatNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
#endif

KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(HNSW_SQ, BaseFaissRegularIndexHNSWSQNodeTemplate,
                                                knowhere::feature::MMAP | knowhere::feature::MV |
                                                    knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_INT_GLOBAL(HNSW_SQ, BaseFaissRegularIndexHNSWSQNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(HNSW_PQ, BaseFaissRegularIndexHNSWPQNodeTemplate,
                                                knowhere::feature::MMAP | knowhere::feature::MV |
                                                    knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_INT_GLOBAL(HNSW_PQ, BaseFaissRegularIndexHNSWPQNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(HNSW_PRQ, BaseFaissRegularIndexHNSWPRQNodeTemplate,
                                                knowhere::feature::MMAP | knowhere::feature::MV |
                                                    knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_INT_GLOBAL(HNSW_PRQ, BaseFaissRegularIndexHNSWPRQNodeTemplate,
                                          knowhere::feature::MMAP | knowhere::feature::MV | knowhere::feature::EMB_LIST)
KNOWHERE_SIMPLE_REGISTER_DENSE_FLOAT_ALL_GLOBAL(HNSW_RABITQ, BaseFaissRegularIndexHNSWRaBitQNodeTemplate,
                                                knowhere::feature::NONE)

}  // namespace knowhere
