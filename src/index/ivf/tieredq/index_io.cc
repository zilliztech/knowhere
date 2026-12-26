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

// IndexIVFTieredQ serialization (v4): a header, the coarse quantizer as faiss::write_index bytes, the TieredQ codec,
// its block format per manifold, each list's manifold and (count, capacity) directory, followed by three aligned
// contiguous bulk sections (ids, 64-byte-aligned blocks, and fine rows with fine_read_slack trailing bytes).
// Reading through a faiss::MappedFileIOReader binds TieredQInvertedLists directly to zero-copy views into the
// mapping; any other faiss::IOReader loads the sections into memory.
//   magic u32 | version u32 (4) | d u64 | nlist u64 | metric u32 | code_bits u32 | ntotal u64
//   quantizer (faiss::write_index) | codec: bytes u64, data | manifolds u32 | formats u32[manifolds]
//   list manifolds u8[nlist] | wide ids u32 | per-list (count u64, capacity u64)[nlist]
//   [pad to 8] ids: (u32 or, when wide, i64)[sum(count)]
//   [pad to 64] per list with block_bytes > 0: [pad to 64] block u8[block_bytes]
//   if any manifold has fine_bytes > 0:
//     [pad to 8] fine rows u8[sum(count * fine_bytes)] | zero slack u8[fine_read_slack]
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/io.h>
#include <faiss/impl/mapped_io.h>
#include <faiss/index_io.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "index/ivf/tieredq/index_ivf_tieredq.h"

namespace knowhere::ivf_tieredq {

namespace {
constexpr uint32_t format_magic = 0x4B465154;  // "TQFK"
constexpr uint32_t format_version = 4;
constexpr size_t ids_alignment = alignof(idx_t);
constexpr size_t block_alignment = tq::TieredQFastBlocks::alignment;
constexpr size_t fine_alignment = alignof(uint64_t);

struct CountingIOWriter final : faiss::IOWriter {
    faiss::IOWriter* inner;
    size_t bytes_written = 0;

    explicit CountingIOWriter(faiss::IOWriter* inner_in) : inner(inner_in) {
    }

    size_t
    operator()(const void* ptr, size_t size, size_t nitems) override {
        const size_t n = (*inner)(ptr, size, nitems);
        bytes_written += n * size;
        return n;
    }

    int
    filedescriptor() override {
        return inner->filedescriptor();
    }
};

struct CountingIOReader final : faiss::IOReader {
    faiss::IOReader* inner;
    size_t bytes_read = 0;

    explicit CountingIOReader(faiss::IOReader* inner_in) : inner(inner_in) {
    }

    size_t
    operator()(void* ptr, size_t size, size_t nitems) override {
        const size_t n = (*inner)(ptr, size, nitems);
        bytes_read += n * size;
        return n;
    }

    int
    filedescriptor() override {
        return inner->filedescriptor();
    }
};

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

void
pad_writer(CountingIOWriter& out, size_t alignment) {
    const size_t rem = out.bytes_written % alignment;
    if (rem == 0) {
        return;
    }
    const size_t pad = alignment - rem;
    std::array<uint8_t, block_alignment> zeros{};
    FAISS_THROW_IF_NOT(pad <= zeros.size());
    write_bytes(&out, zeros.data(), pad);
}

void
skip_pad(faiss::IOReader* reader, size_t stream_pos, size_t alignment) {
    const size_t rem = stream_pos % alignment;
    if (rem == 0) {
        return;
    }
    const size_t pad = alignment - rem;
    std::array<uint8_t, block_alignment> scratch{};
    FAISS_THROW_IF_NOT(pad <= scratch.size());
    read_bytes(reader, scratch.data(), pad);
}

const uint8_t*
mmap_bytes(faiss::MappedFileIOReader* mapped, size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    FAISS_THROW_IF_NOT_MSG(
        mapped->pos <= mapped->mmap_owner->size() && bytes <= mapped->mmap_owner->size() - mapped->pos,
        "truncated IndexIVFTieredQ mmap data");
    void* ptr = nullptr;
    FAISS_THROW_IF_NOT_MSG(mapped->mmap(&ptr, 1, bytes) == bytes, "truncated IndexIVFTieredQ mmap data");
    return static_cast<const uint8_t*>(ptr);
}
}  // namespace

void
write_index_tieredq(const IndexIVFTieredQ& index, faiss::IOWriter* writer) {
    const auto& lists = index.lists();
    CountingIOWriter out(writer);

    put(&out, format_magic);
    put(&out, format_version);
    put<uint64_t>(&out, index.d);
    put<uint64_t>(&out, index.nlist);
    put<uint32_t>(&out, index.metric_type);
    put(&out, index.code_bits);
    put<uint64_t>(&out, index.ntotal);
    faiss::write_index(index.quantizer, &out);
    const auto codec = index.codec().serialize();
    put<uint64_t>(&out, codec.size());
    write_bytes(&out, codec.data(), codec.size());
    const auto formats = index.blocks().formats();
    put<uint32_t>(&out, uint32_t(formats.size()));
    write_bytes(&out, formats.data(), formats.size() * sizeof(uint32_t));
    const auto list_manifolds = lists.manifolds();
    write_bytes(&out, list_manifolds.data(), list_manifolds.size());
    put<uint32_t>(&out, lists.wide_ids());

    for (size_t list = 0; list < index.nlist; ++list) {
        put<uint64_t>(&out, lists.list_size(list));
        put<uint64_t>(&out, lists.capacity(list));
    }

    // Section 1: contiguous IDs.
    pad_writer(out, ids_alignment);
    for (size_t list = 0; list < index.nlist; ++list) {
        const size_t count = lists.list_size(list);
        if (count == 0) {
            continue;
        }
        if (lists.wide_ids()) {
            write_bytes(&out, lists.wide_ids_data(list), count * sizeof(idx_t));
        } else {
            write_bytes(&out, lists.narrow_ids_data(list), count * sizeof(uint32_t));
        }
    }

    // Section 2: 64-byte-aligned fast-scan blocks.
    pad_writer(out, block_alignment);
    for (size_t list = 0; list < index.nlist; ++list) {
        const size_t nbytes = lists.block_nbytes(list);
        if (nbytes == 0) {
            continue;
        }
        pad_writer(out, block_alignment);
        write_bytes(&out, lists.block_data(list), nbytes);
    }

    // Section 3: contiguous fine rows with trailing read slack for score_fine.
    if (index.fine_tiers()) {
        pad_writer(out, fine_alignment);
        for (size_t list = 0; list < index.nlist; ++list) {
            const size_t fine_bytes = lists.list_size(list) * index.blocks().fine_bytes(lists.manifold(list));
            write_bytes(&out, lists.fine_data(list), fine_bytes);
        }
        std::array<uint8_t, tq::TieredQFastBlocks::fine_read_slack> slack{};
        write_bytes(&out, slack.data(), slack.size());
    }
}

std::unique_ptr<IndexIVFTieredQ>
read_index_tieredq(faiss::IOReader* reader) {
    auto* mapped = dynamic_cast<faiss::MappedFileIOReader*>(reader);
    const size_t mapped_start = mapped != nullptr ? mapped->pos : 0;
    CountingIOReader counting(reader);
    faiss::IOReader* in = mapped != nullptr ? static_cast<faiss::IOReader*>(mapped) : &counting;
    const auto stream_pos = [&]() -> size_t {
        return mapped != nullptr ? (mapped->pos - mapped_start) : counting.bytes_read;
    };

    FAISS_THROW_IF_NOT_MSG(get<uint32_t>(in) == format_magic, "not an IndexIVFTieredQ");
    FAISS_THROW_IF_NOT_MSG(get<uint32_t>(in) == format_version, "unsupported IndexIVFTieredQ version");
    const auto d = get<uint64_t>(in);
    const auto nlist = get<uint64_t>(in);
    const auto metric = faiss::MetricType(get<uint32_t>(in));
    const auto code_bits = get<uint32_t>(in);
    const auto ntotal = idx_t(get<uint64_t>(in));
    std::unique_ptr<faiss::Index> quantizer(faiss::read_index(in));
    FAISS_THROW_IF_NOT_MSG(quantizer->d == idx_t(d) && quantizer->ntotal == idx_t(nlist),
                           "quantizer does not fit the index");
    std::vector<uint8_t> codec_bytes(get<uint64_t>(in));
    read_bytes(in, codec_bytes.data(), codec_bytes.size());
    const auto codec = tq::TieredQ::deserialize(codec_bytes);
    std::vector<uint32_t> formats(get<uint32_t>(in));
    FAISS_THROW_IF_NOT_MSG(formats.size() == codec.manifolds(), "block formats do not fit the codec");
    read_bytes(in, formats.data(), formats.size() * sizeof(uint32_t));
    std::vector<uint8_t> list_manifolds(nlist);
    read_bytes(in, list_manifolds.data(), list_manifolds.size());

    auto index = std::make_unique<IndexIVFTieredQ>(quantizer.get(), d, nlist, code_bits, metric);
    index->own_fields = true;
    quantizer.release();
    index->set_codec(codec, formats, list_manifolds);
    auto& lists = index->lists();
    const bool wide_ids = get<uint32_t>(in) != 0;

    std::vector<size_t> counts(nlist);
    std::vector<size_t> capacities(nlist);
    size_t total_ids = 0;
    for (size_t list = 0; list < nlist; ++list) {
        counts[list] = size_t(get<uint64_t>(in));
        capacities[list] = size_t(get<uint64_t>(in));
        FAISS_THROW_IF_NOT_MSG(
            counts[list] <= capacities[list] && capacities[list] % TieredQInvertedLists::capacity_granularity == 0,
            "invalid IndexIVFTieredQ list");
        total_ids += counts[list];
    }

    if (mapped != nullptr) {
        lists.attach_mmap(mapped->mmap_owner, wide_ids);

        // Section 1: zero-copy IDs slice.
        skip_pad(in, stream_pos(), ids_alignment);
        const size_t id_stride = wide_ids ? sizeof(idx_t) : sizeof(uint32_t);
        const uint8_t* ids_base = mmap_bytes(mapped, total_ids * id_stride);
        size_t id_offset = 0;
        for (size_t list = 0; list < nlist; ++list) {
            auto& stored = lists.lists[list];
            stored.mmap_count = counts[list];
            stored.capacity = capacities[list];
            if (counts[list] == 0) {
                continue;
            }
            const uint8_t* ptr = ids_base + id_offset * id_stride;
            if (wide_ids) {
                stored.mmap_wide_ids = reinterpret_cast<const idx_t*>(ptr);
            } else {
                stored.mmap_narrow_ids = reinterpret_cast<const uint32_t*>(ptr);
            }
            id_offset += counts[list];
        }

        // Section 2: zero-copy 64-byte-aligned blocks.
        skip_pad(in, stream_pos(), block_alignment);
        for (size_t list = 0; list < nlist; ++list) {
            auto& stored = lists.lists[list];
            const size_t nbytes = index->blocks().blocks(stored.manifold).block_bytes(capacities[list]);
            if (nbytes == 0) {
                continue;
            }
            skip_pad(in, stream_pos(), block_alignment);
            stored.mmap_block = mmap_bytes(mapped, nbytes);
            stored.mmap_block_nbytes = nbytes;
        }

        // Section 3: zero-copy fine rows (with trailing slack guaranteed readable inside mapping).
        if (index->fine_tiers()) {
            skip_pad(in, stream_pos(), fine_alignment);
            size_t total_fine_bytes = 0;
            for (size_t list = 0; list < nlist; ++list) {
                total_fine_bytes += counts[list] * index->blocks().fine_bytes(lists.manifold(list));
            }
            const uint8_t* fine_base = mmap_bytes(mapped, total_fine_bytes + tq::TieredQFastBlocks::fine_read_slack);
            size_t fine_offset = 0;
            for (size_t list = 0; list < nlist; ++list) {
                auto& stored = lists.lists[list];
                const size_t fine_bytes = counts[list] * index->blocks().fine_bytes(stored.manifold);
                if (fine_bytes > 0) {
                    stored.mmap_fine = fine_base + fine_offset;
                    fine_offset += fine_bytes;
                }
            }
        }

        index->ntotal = ntotal;
        return index;
    }

    if (wide_ids) {
        lists.use_wide_ids();
    }
    for (size_t list = 0; list < nlist; ++list) {
        lists.set_capacity(list, capacities[list]);
    }

    // Section 1: IDs.
    skip_pad(in, stream_pos(), ids_alignment);
    for (size_t list = 0; list < nlist; ++list) {
        auto& stored = lists.lists[list];
        const size_t count = counts[list];
        if (wide_ids) {
            stored.wide_ids.resize(count);
            read_bytes(in, stored.wide_ids.data(), count * sizeof(idx_t));
        } else {
            stored.narrow_ids.resize(count);
            read_bytes(in, stored.narrow_ids.data(), count * sizeof(uint32_t));
        }
    }

    // Section 2: blocks.
    skip_pad(in, stream_pos(), block_alignment);
    for (size_t list = 0; list < nlist; ++list) {
        auto& stored = lists.lists[list];
        if (stored.block.nbytes() == 0) {
            continue;
        }
        skip_pad(in, stream_pos(), block_alignment);
        read_bytes(in, stored.block.data(), stored.block.nbytes());
    }

    // Section 3: fine rows + trailing read slack.
    if (index->fine_tiers()) {
        skip_pad(in, stream_pos(), fine_alignment);
        for (size_t list = 0; list < nlist; ++list) {
            auto& stored = lists.lists[list];
            read_bytes(in, stored.fine.data(), counts[list] * index->blocks().fine_bytes(stored.manifold));
        }
        std::array<uint8_t, tq::TieredQFastBlocks::fine_read_slack> slack{};
        read_bytes(in, slack.data(), slack.size());
    }

    index->ntotal = ntotal;
    return index;
}

}  // namespace knowhere::ivf_tieredq
