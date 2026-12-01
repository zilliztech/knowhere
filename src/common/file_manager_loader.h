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

#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include "filemanager/FileManager.h"
#include "filemanager/InputStream.h"
#include "knowhere/binaryset.h"
#include "knowhere/context.h"
#include "knowhere/index/index_node.h"
#include "knowhere/object.h"

namespace knowhere {

inline std::shared_ptr<milvus::FileManager>
ExtractFileManager(const Object& object) {
    if (typeid(object) == typeid(Pack<std::shared_ptr<milvus::FileManager>>)) {
        const auto* pack = dynamic_cast<const Pack<std::shared_ptr<milvus::FileManager>>*>(&object);
        if (pack != nullptr) {
            return pack->GetPack();
        }
    }
    return nullptr;
}

inline BinarySet
LoadBinarySetFromFileManager(const std::shared_ptr<milvus::FileManager>& file_manager,
                             const IndexNode::LoadContext& load_ctx) {
    BinarySet binset;
    if (!file_manager) {
        return binset;
    }
    for (const auto& file : load_ctx.engine_files) {
        knowhere::checkCancellation(load_ctx.op_context);
        auto stream = file_manager->OpenInputStream(file);
        if (!stream) {
            throw std::runtime_error("FileManager failed to open stream: " + file);
        }
        const size_t size = stream->Size();
        std::shared_ptr<uint8_t[]> data(new uint8_t[size]);
        if (size > 0) {
            const size_t read_bytes = stream->Read(data.get(), size);
            if (read_bytes != size) {
                throw std::runtime_error("FileManager short read on: " + file);
            }
        }
        binset.Append(file, std::move(data), static_cast<int64_t>(size));
    }
    return binset;
}

inline const BinarySet&
ResolveBinarySet(const BinarySet& binset, const std::shared_ptr<milvus::FileManager>& file_manager,
                 const IndexNode::LoadContext& load_ctx, BinarySet& loaded_storage) {
    if (binset.Size() == 0 && file_manager != nullptr && !load_ctx.engine_files.empty()) {
        loaded_storage = LoadBinarySetFromFileManager(file_manager, load_ctx);
        return loaded_storage;
    }
    return binset;
}

}  // namespace knowhere
