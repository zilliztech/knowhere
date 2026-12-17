// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

// IndexIVFTieredQ serialization: a header, the coarse quantizer as faiss::write_index bytes, the TieredQ codec, its
// block format per manifold and each list's manifold, then every list's ids, block and fine rows as stored. Native byte
// order (little endian on supported platforms); the block formats make another CPU family scan the blocks with
// TieredQ's portable scorer.
//   magic u32 | version u32 | d u64 | nlist u64 | metric u32 | code_bits u32 | ntotal u64
//   quantizer (faiss::write_index) | codec: bytes u64, data | manifolds u32 | formats u32[manifolds]
//   list manifolds u8[nlist] | wide ids u32
//   per list: count u64, capacity u64, ids (u32 or, when wide, i64)[count], block u8[block_bytes],
//             fine rows u8[count * fine_bytes of the list's manifold]
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>

#include <memory>
#include <vector>

#include "index/ivf/tieredq/index_ivf_tieredq.h"

namespace knowhere::ivf_tieredq {

namespace {
constexpr uint32_t format_magic = 0x4B465154;  // "TQFK"
constexpr uint32_t format_version = 3;

void
write_bytes(faiss::IOWriter* writer, const void* data, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG((*writer)(data, 1, bytes) == bytes, "IndexIVFTieredQ write failed");
}

void
read_bytes(faiss::IOReader* reader, void* data, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG((*reader)(data, 1, bytes) == bytes, "truncated IndexIVFTieredQ data");
}

template <class T>
void
put(faiss::IOWriter* writer, T value) {
    write_bytes(writer, &value, sizeof(value));
}

template <class T>
T
get(faiss::IOReader* reader) {
    T value;
    read_bytes(reader, &value, sizeof(value));
    return value;
}
}  // namespace

void
write_index_tieredq(const IndexIVFTieredQ& index, faiss::IOWriter* writer) {
    const auto& lists = index.lists();
    put(writer, format_magic);
    put(writer, format_version);
    put<uint64_t>(writer, index.d);
    put<uint64_t>(writer, index.nlist);
    put<uint32_t>(writer, index.metric_type);
    put(writer, index.code_bits);
    put<uint64_t>(writer, index.ntotal);
    faiss::write_index(index.quantizer, writer);
    const auto codec = index.codec().serialize();
    put<uint64_t>(writer, codec.size());
    write_bytes(writer, codec.data(), codec.size());
    const auto formats = index.blocks().formats();
    put<uint32_t>(writer, uint32_t(formats.size()));
    write_bytes(writer, formats.data(), formats.size() * sizeof(uint32_t));
    const auto list_manifolds = lists.manifolds();
    write_bytes(writer, list_manifolds.data(), list_manifolds.size());
    put<uint32_t>(writer, lists.wide_ids());
    for (size_t list = 0; list < index.nlist; ++list) {
        const auto& stored = lists.lists[list];
        put<uint64_t>(writer, lists.list_size(list));
        put<uint64_t>(writer, stored.capacity);
        if (lists.wide_ids()) {
            write_bytes(writer, stored.wide_ids.data(), stored.wide_ids.size() * sizeof(idx_t));
        } else {
            write_bytes(writer, stored.narrow_ids.data(), stored.narrow_ids.size() * sizeof(uint32_t));
        }
        write_bytes(writer, stored.block.data(), stored.block.nbytes());
        write_bytes(writer, stored.fine.data(), lists.list_size(list) * index.blocks().fine_bytes(stored.manifold));
    }
}

std::unique_ptr<IndexIVFTieredQ>
read_index_tieredq(faiss::IOReader* reader) {
    FAISS_THROW_IF_NOT_MSG(get<uint32_t>(reader) == format_magic, "not an IndexIVFTieredQ");
    FAISS_THROW_IF_NOT_MSG(get<uint32_t>(reader) == format_version, "unsupported IndexIVFTieredQ version");
    const auto d = get<uint64_t>(reader);
    const auto nlist = get<uint64_t>(reader);
    const auto metric = faiss::MetricType(get<uint32_t>(reader));
    const auto code_bits = get<uint32_t>(reader);
    const auto ntotal = idx_t(get<uint64_t>(reader));
    std::unique_ptr<faiss::Index> quantizer(faiss::read_index(reader));
    FAISS_THROW_IF_NOT_MSG(quantizer->d == idx_t(d) && quantizer->ntotal == idx_t(nlist),
                           "quantizer does not fit the index");
    std::vector<uint8_t> codec_bytes(get<uint64_t>(reader));
    read_bytes(reader, codec_bytes.data(), codec_bytes.size());
    const auto codec = tq::TieredQ::deserialize(codec_bytes);
    std::vector<uint32_t> formats(get<uint32_t>(reader));
    FAISS_THROW_IF_NOT_MSG(formats.size() == codec.manifolds(), "block formats do not fit the codec");
    read_bytes(reader, formats.data(), formats.size() * sizeof(uint32_t));
    std::vector<uint8_t> list_manifolds(nlist);
    read_bytes(reader, list_manifolds.data(), list_manifolds.size());

    auto index = std::make_unique<IndexIVFTieredQ>(quantizer.get(), d, nlist, code_bits, metric);
    index->own_fields = true;
    quantizer.release();
    index->set_codec(codec, formats, list_manifolds);
    auto& lists = index->lists();
    if (get<uint32_t>(reader) != 0) {
        lists.use_wide_ids();
    }
    for (size_t list = 0; list < nlist; ++list) {
        const auto count = get<uint64_t>(reader);
        const auto capacity = get<uint64_t>(reader);
        FAISS_THROW_IF_NOT_MSG(count <= capacity && capacity % TieredQInvertedLists::capacity_granularity == 0,
                               "invalid IndexIVFTieredQ list");
        lists.set_capacity(list, capacity);
        auto& stored = lists.lists[list];
        if (lists.wide_ids()) {
            stored.wide_ids.resize(count);
            read_bytes(reader, stored.wide_ids.data(), count * sizeof(idx_t));
        } else {
            stored.narrow_ids.resize(count);
            read_bytes(reader, stored.narrow_ids.data(), count * sizeof(uint32_t));
        }
        read_bytes(reader, stored.block.data(), stored.block.nbytes());
        read_bytes(reader, stored.fine.data(), count * index->blocks().fine_bytes(stored.manifold));
    }
    index->ntotal = ntotal;
    return index;
}

}  // namespace knowhere::ivf_tieredq
