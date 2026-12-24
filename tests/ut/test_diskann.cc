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

#include <sys/resource.h>

#include <atomic>
#include <future>
#include <string>
#include <thread>

#include "../DiskANN/include/diskann/defaults.h"
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "diskann/aisaq_pq_reader.h"
#include "diskann/aux_utils.h"
#include "diskann/diskann_gpu.h"
#include "diskann/linux_aligned_file_reader.h"
#include "diskann/pq_flash_aisaq_index.h"
#include "diskann/pq_flash_index.h"
#include "diskann/utils.h"
#include "filemanager/FileManager.h"
#include "filemanager/impl/LocalFileManager.h"
#include "folly/ScopeGuard.h"
#include "index/diskann/diskann_config.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/context.h"
#include "knowhere/expected.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/utils.h"
#include "knowhere/version.h"
#include "utils.h"

#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
error "Missing the <filesystem> header."
#endif
#include <fstream>

namespace {
std::string kDir = fs::current_path().string() + "/diskann_test";
std::string kRawDataPath = kDir + "/raw_data";
std::string kL2IndexDir = kDir + "/l2_index";
std::string kIPIndexDir = kDir + "/ip_index";
std::string kCOSINEIndexDir = kDir + "/cosine_index";
std::string kL2IndexPrefix = kL2IndexDir + "/l2";
std::string kIPIndexPrefix = kIPIndexDir + "/ip";
std::string kCOSINEIndexPrefix = kCOSINEIndexDir + "/cosine";

std::string kEmbListL2IndexDir = kDir + "/emb_list_l2_index";
std::string kEmbListIPIndexDir = kDir + "/emb_list_ip_index";
std::string kEmbListCOSINEIndexDir = kDir + "/emb_list_cosine_index";
std::string kEmbListL2IndexPrefix = kEmbListL2IndexDir + "/max_sim_l2";
std::string kEmbListIPIndexPrefix = kEmbListIPIndexDir + "/max_sim_ip";
std::string kEmbListCOSINEIndexPrefix = kEmbListCOSINEIndexDir + "/max_sim_cosine";
std::string kEmbListOffsetPath = kDir + "/emb_list_offset.bin";

constexpr uint32_t kNumRows = 1000;
constexpr uint32_t kNumQueries = 10;
constexpr uint32_t kDim = 128;
constexpr uint32_t kLargeDim = 256;
constexpr uint32_t kK = 10;
#ifdef KNOWHERE_WITH_CUVS
// This test is expected to run on a GPU with at least 2 GB of RAM
constexpr uint32_t defaultMaxDegree = 64;
constexpr uint32_t defaultSearchListSize = 64;
#else
constexpr uint32_t defaultMaxDegree = 56;
constexpr uint32_t defaultSearchListSize = 36;
#endif
constexpr float kKnnRecall = 0.9;
constexpr float kEmbListKnnRecall = 0.75;
constexpr float AiSAQKnnRecall = 0.01;
constexpr float kL2RangeAp = 0.9;
constexpr float kIpRangeAp = 0.9;
constexpr float kCosineRangeAp = 0.9;
}  // namespace
TEST_CASE("AiSAQ drains pending reads on detach and rejects truncated PQ codes", "[diskann][scratch]") {
    const auto path = (fs::current_path() / "aisaq_scratch_test.bin").string();
    auto cleanup = folly::makeGuard([&] { fs::remove(path); });
    std::vector<uint8_t> codes(24, 42);
    diskann::save_bin<uint8_t>(path, codes.data(), 3, 8);
    std::unique_ptr<diskann::AisaqPQReader> reader(
        diskann::AisaqPQReader::create_reader(diskann::aisaq_pq_io_engine_aio, path.c_str(), false));
    REQUIRE(reader);
    auto pool = AioContextPool::GetGlobalAioPool();
    auto handle = pool->pop();
    auto put = folly::makeGuard([&] { pool->push(handle); });
    auto* ctx = reader->create_context(1);
    REQUIRE(ctx);
    auto destroy = folly::makeGuard([&] { diskann::AisaqPQReader::destroy_context(*ctx); });
    reader->set_io_ctx(*ctx, &handle);
    uint32_t id = 2, count = 0, pos = 0;
    uint8_t* code = nullptr;
    REQUIRE(reader->read_pq_vectors_submit(*ctx, &id, 1, count) == 0);
    REQUIRE(count == 1);
    reader->set_io_ctx(*ctx, nullptr);
    io_event event;
    timespec timeout{};
    REQUIRE(io_getevents(handle, 0, 1, &event, &timeout) == 0);

    // The final unpadded block is valid, but losing one code byte is not.
    reader->set_io_ctx(*ctx, &handle);
    REQUIRE(reader->read_pq_vectors_submit(*ctx, &id, 1, count) == 0);
    REQUIRE(reader->read_pq_vectors_wait_completion(*ctx, &pos, &code, 1, 1, count) == 0);
    REQUIRE(count == 1);
    REQUIRE(code[7] == 42);
    reader->read_pq_vectors_done(*ctx);
    reader->set_io_ctx(*ctx, nullptr);

    // A worker can outlive its index. Use another inode with the same page numbers.
    reader.reset();
    fs::remove(path);
    std::fill(codes.begin(), codes.end(), 17);
    diskann::save_bin<uint8_t>(path, codes.data(), 3, 8);
    reader.reset(diskann::AisaqPQReader::create_reader(diskann::aisaq_pq_io_engine_aio, path.c_str(), false));
    REQUIRE(reader);
    REQUIRE(reader->compatible_context(*ctx, 1));
    REQUIRE_FALSE(reader->compatible_context(*ctx, 2));
    reader->set_io_ctx(*ctx, &handle);
    REQUIRE(reader->read_pq_vectors_submit(*ctx, &id, 1, count) == 0);
    REQUIRE(reader->read_pq_vectors_wait_completion(*ctx, &pos, &code, 1, 1, count) == 0);
    REQUIRE(count == 1);
    REQUIRE(code[7] == 17);
    reader->read_pq_vectors_done(*ctx);

    fs::resize_file(path, fs::file_size(path) - 1);
    REQUIRE(reader->read_pq_vectors_submit(*ctx, &id, 1, count) == 0);
    REQUIRE(reader->read_pq_vectors_wait_completion(*ctx, &pos, &code, 1, 1, count) != 0);
    reader->set_io_ctx(*ctx, nullptr);
}

TEST_CASE("AiSAQ detaching a worker invalidates real rearranged cache hits", "[diskann][scratch]") {
    const auto path = fs::current_path() / "aisaq_rearranged_scratch.bin";
    auto cleanup = folly::makeGuard([&] { fs::remove(path); });
    auto pool = AioContextPool::GetGlobalAioPool();
    auto io = pool->pop();
    auto put = folly::makeGuard([&] { pool->push(io); });
    diskann::AisaqPQReaderContext* ctx = nullptr;
    auto destroy = folly::makeGuard([&] {
        if (ctx) {
            diskann::AisaqPQReader::destroy_context(*ctx);
        }
    });
    for (uint8_t value : {42, 17, 42}) {
        constexpr uint32_t page = diskann::defaults::SECTOR_LEN;
        std::vector<uint8_t> bytes(2 * page, value);
        const uint32_t meta[] = {3, 8, page};
        std::memcpy(bytes.data(), meta, sizeof(meta));
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        std::unique_ptr<diskann::AisaqPQReader> reader(
            diskann::AisaqPQReader::create_reader(diskann::aisaq_pq_io_engine_aio, path.c_str(), true));
        REQUIRE(reader);
        if (!ctx) {
            ctx = reader->create_context(1);
        }
        REQUIRE(ctx);
        REQUIRE(reader->compatible_context(*ctx, 1));
        reader->bind_for_search(*ctx, io);
        REQUIRE(reader->set_page_cache_size(*ctx, page));
        for (uint32_t expected_ios : {1, 0}) {
            uint32_t id = 2, count = 0, pos = 0;
            uint8_t* code = nullptr;
            REQUIRE(reader->read_pq_vectors_submit(*ctx, &id, 1, count) == 0);
            REQUIRE(count == expected_ios);
            REQUIRE(reader->read_pq_vectors_wait_completion(*ctx, &pos, &code, 1, 1, count) == 0);
            REQUIRE(count == 1);
            REQUIRE(code[7] == value);
            reader->read_pq_vectors_done(*ctx);
        }
        reader->set_io_ctx(*ctx, nullptr);
        reader.reset();
        fs::remove(path);
    }
}

// Isolate quota injection from the process-wide pool used by the other tests.
struct AioContextPoolTest {
    inline static int failures = 0;
    inline static int retired = 0;
    inline static char handle;
    inline static std::atomic<bool> cancel{false};
    inline static bool cancel_on_setup = false;

    static int
    Setup(int, io_context_t* ctx) {
        if (failures > 0) {
            --failures;
            return -EAGAIN;
        }
        if (cancel_on_setup) {
            cancel_on_setup = false;
            cancel = true;
        }
        *ctx = reinterpret_cast<io_context_t>(&handle);
        return 0;
    }

    static int
    Destroy(io_context_t) {
        ++retired;
        return 0;
    }

    static AioContextPool
    Single() {
        return AioContextPool(1, 1, Setup, Destroy);
    }
};

TEST_CASE("DiskANN retries after the last AIO replacement failed", "[diskann][scratch]") {
    AioContextPoolTest::retired = 0;
    AioContextPoolTest::failures = 0;
    {
        auto pool = AioContextPoolTest::Single();
        auto ctx = pool.pop();
        REQUIRE(pool.pop(false) == nullptr);
        AioContextPoolTest::failures = 3;
        pool.discard(ctx);
        REQUIRE(ctx == nullptr);
        REQUIRE(AioContextPoolTest::retired == 1);
        REQUIRE_THROWS_AS(pool.pop(), diskann::ANNException);
        REQUIRE(AioContextPoolTest::failures == 0);
        // Cancel while the replacement is being created outside the lock.
        AioContextPoolTest::cancel = false;
        AioContextPoolTest::cancel_on_setup = true;
        {
            AioContextPool::CancellableWait wait(AioContextPoolTest::cancel);
            REQUIRE_THROWS_AS(pool.pop(), diskann::ANNException);
            REQUIRE(AioContextPoolTest::cancel.load());
            // Cancellation must also win when a handle is already queued.
            REQUIRE_THROWS_AS(pool.pop(false), diskann::ANNException);
        }
        ctx = pool.pop(false);
        REQUIRE(ctx != nullptr);
        pool.push(ctx);
        REQUIRE(pool.pop(false) == ctx);
        REQUIRE(pool.pop(false) == nullptr);
        pool.push(ctx);
    }
    REQUIRE(AioContextPoolTest::retired == 2);
}

TEST_CASE("DiskANN nested readers never block on their caller's handle", "[diskann][scratch]") {
    struct Reader : LinuxAlignedFileReader {
        IOContext
        try_get_ctx() override {
            ++tries;
            return nullptr;
        }
        int tries = 0;
    } first, second;
    {
        AlignedFileReader::ScopedContext outer(first);
        REQUIRE_THROWS_AS(AlignedFileReader::ScopedContext{second}, diskann::ANNException);
        REQUIRE(second.tries == 1);
    }
    AlignedFileReader::ScopedContext next(second);
    REQUIRE(next.get() != nullptr);
}

TEST_CASE("AiSAQ filtered refinement respects the disk layout and rejects short codes", "[diskann][scratch]") {
    constexpr uint32_t rows = 1000, dim = 32, chunks = 8;
    const auto dir = fs::current_path() / "aisaq_filter_scratch";
    REQUIRE(fs::create_directory(dir));
    auto cleanup = folly::makeGuard([&] { fs::remove_all(dir); });
    const auto prefix = (dir / "index").string();
    auto dataset = GenDataSet(rows, dim, 741);
    const auto* data = static_cast<const float*>(dataset->GetTensor());
    diskann::BuildConfig config;
    config.data_file_path = (dir / "source.bin").string();
    config.index_file_path = prefix;
    config.max_degree = 16;
    config.search_list_size = 64;
    config.index_mem_gb = 1;
    const auto metric = GENERATE(diskann::Metric::L2, diskann::Metric::INNER_PRODUCT, diskann::Metric::COSINE);
    config.compare_metric = metric;
    config.disk_pq_dims = metric == diskann::Metric::COSINE ? 0 : chunks;
    const bool physical = GENERATE(false, true);
    config.rearrange = physical;
    config.inline_pq = 1;
    config.aisaq_mode = true;
    config.num_entry_points = 10;
    diskann::save_bin<const float>(config.data_file_path, data, rows, dim);
    constexpr double budget = (rows * chunks) / 1073741824.0;
    config.pq_code_size_gb = budget;
    REQUIRE(diskann::build_disk_index<float>(config) == 0);
    const auto codes = prefix + (physical ? "_pq_compressed_rearranged.bin" : "_pq_compressed.bin");
    auto pq_fds = [&] {
        size_t count = 0;
        for (const auto& fd : fs::directory_iterator("/proc/self/fd")) {
            std::error_code ec;
            if (fs::equivalent(fd.path(), codes, ec)) {
                ++count;
            }
        }
        return count;
    };
    const auto initial = pq_fds();
    struct GatedReader : LinuxAlignedFileReader {
        std::atomic_bool armed{false};
        std::atomic_bool signal_borrow{false};
        std::promise<void> borrowing;
        IOContext
        get_ctx() override {
            if (signal_borrow.exchange(false)) {
                borrowing.set_value();
            }
            return LinuxAlignedFileReader::get_ctx();
        }
        int reads_until_failure = 0;
        IOContext
        try_get_ctx() override {
            return nullptr;
        }
        std::promise<void> entered;
        std::promise<void> resume;
        std::atomic_bool resumed{false};
        std::atomic_bool drained{false};
        void
        read(std::vector<AlignedRead>& reqs, IOContext& ctx, bool async = false) override {
            if (reads_until_failure && --reads_until_failure == 0) {
                throw diskann::ANNException("injected cache read error", -1);
            }
            if (!reqs.empty() && armed.exchange(false)) {
                // Pause after the kernel accepts the batch, before collecting
                // any completions. Stop must wait for the actual drain.
                auto ready = resume.get_future();
                submit_req(ctx, reqs);
                entered.set_value();
                resumed = ready.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
                // Even a failed test must retire the outstanding reads.
                get_submitted_req(ctx, reqs.size());
                drained = true;
                return;
            }
            LinuxAlignedFileReader::read(reqs, ctx, async);
        }
    };
    struct Index : diskann::PQFlashAisaqIndex<float> {
        using PQFlashAisaqIndex::PQFlashAisaqIndex;

        float
        DecodedIP(uint32_t id, const float* q) {
            std::vector<float> storage(aligned_dim);
            std::vector<float*> coordinates{storage.data()};
            std::vector<std::pair<uint32_t, uint32_t*>> neighbors{{0, nullptr}};
            const auto result = read_nodes({id}, coordinates, neighbors);
            REQUIRE(result.at(0));
            std::vector<float> decoded(aligned_dim);
            disk_pq_table.inflate_vector(reinterpret_cast<uint8_t*>(storage.data()), decoded.data());
            float ip = 0;
            for (size_t j = 0; j + 1 < data_dim; ++j) {
                ip += decoded[j] * q[j];
            }
            return ip * max_base_norm;
        }

        auto
        Controller() {
            return state_controller;
        }
    };
    {
        auto reader = std::make_shared<GatedReader>();
        Index index(reader, metric);
        REQUIRE(index.aisaq_load(1, prefix.c_str()) == 0);
        REQUIRE(index.get_rearranged_index() == physical);
        {
            AlignedFileReader::ScopedContext outer(*reader);
            REQUIRE_THROWS_AS(index.aisaq_init(diskann::aisaq_pq_io_engine_aio, prefix.c_str()), diskann::ANNException);
        }
        REQUIRE(pq_fds() == initial);
        // Fail after opening the PQ file, then retry on the same native object.
        const auto entries = prefix + "_disk.index_entry_points.bin";
        fs::rename(entries, entries + ".original");
        uint32_t invalid = rows;
        diskann::save_bin<uint32_t>(entries, &invalid, 1, 1);
        REQUIRE(index.aisaq_init(diskann::aisaq_pq_io_engine_aio, prefix.c_str()) != 0);
        REQUIRE(pq_fds() == initial);
        REQUIRE_FALSE(index._aisaq_pq_vectors_reader);
        REQUIRE_FALSE(index._aisaq_medoids_pq_vectors_buff);
        fs::rename(entries + ".original", entries);
        REQUIRE(index.aisaq_init(diskann::aisaq_pq_io_engine_aio, prefix.c_str()) == 0);

        REQUIRE(pq_fds() == initial + 1);
        {
            auto* active = index._aisaq_pq_vectors_reader.get();
            AlignedFileReader::ScopedContext outer(*reader);
            REQUIRE(index.aisaq_init(diskann::aisaq_pq_io_engine_aio, prefix.c_str()) != 0);
            REQUIRE(index._aisaq_pq_vectors_reader.get() == active);
        }
        // The single FIFO worker cannot reach the second job until we
        // release the first job's synchronous graph read.
        if (metric == diskann::Metric::L2 && !physical) {
            using Status = diskann::ThreadSafeStateController::Status;
            auto state = index.Controller();
            // The worker has left the queue but cannot borrow a context.
            // Stop must finish before the caller returns any handles.
            auto pool = AioContextPool::GetGlobalAioPool();
            std::vector<io_context_t> held;
            auto release = folly::makeGuard([&] {
                for (auto handle : held) {
                    pool->push(handle);
                }
            });
            while (auto handle = pool->pop(false)) {
                held.push_back(handle);
            }
            REQUIRE_FALSE(held.empty());
            reader->signal_borrow = true;
            index.aisaq_async_generate_cache_list_from_sample_queries(config.data_file_path, 16, 4, 4);
            REQUIRE(reader->borrowing.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
            REQUIRE(state->status == Status::DOING);
            auto cancel = std::async(std::launch::async, [&] { index.destroy_cache_async_task(); });
            auto stopped = cancel.wait_for(std::chrono::seconds(3));
            for (auto handle : held) {
                pool->push(handle);
            }
            release.dismiss();
            cancel.get();
            REQUIRE(stopped == std::future_status::ready);
            REQUIRE(state->status == Status::DONE);

            auto queued = std::make_unique<Index>(std::make_shared<LinuxAlignedFileReader>(), metric);
            auto cancelled = queued->Controller();
            queued->aisaq_async_generate_cache_list_from_sample_queries(prefix + ".missing", 16, 4, 4);
            {
                std::unique_lock<std::mutex> lock(cancelled->status_mtx);
                REQUIRE(cancelled->cond.wait_for(lock, std::chrono::seconds(5),
                                                 [&] { return cancelled->status == Status::DONE; }));
            }
            reader->armed = true;
            index.aisaq_async_generate_cache_list_from_sample_queries(config.data_file_path, 16, 4, 4);
            REQUIRE(reader->entered.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
            queued->aisaq_async_generate_cache_list_from_sample_queries(config.data_file_path, 16, 4, 4);
            REQUIRE(cancelled->status == Status::QUEUED);
            REQUIRE_THROWS_AS(
                queued->aisaq_async_generate_cache_list_from_sample_queries(config.data_file_path, 16, 4, 4),
                diskann::ANNException);
            queued.reset();
            REQUIRE(cancelled->status == Status::KILLED);
            auto stop = std::async(std::launch::async, [&] {
                index.destroy_cache_async_task();
                return reader->drained.load();
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (state->status == Status::DOING && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            const bool waiting = state->status == Status::STOPPING && state->cancel_io.load() &&
                                 stop.wait_for(std::chrono::seconds(0)) == std::future_status::timeout;
            const bool pending = !reader->drained;
            reader->resume.set_value();
            const bool drained_at_stop = stop.get();
            REQUIRE(waiting);
            REQUIRE(pending);
            REQUIRE(reader->resumed.load());
            REQUIRE(drained_at_stop);
            REQUIRE(state->status == Status::DONE);
            std::unique_lock<std::mutex> lock(cancelled->status_mtx);
            REQUIRE(cancelled->cond.wait_for(lock, std::chrono::seconds(5),
                                             [&] { return cancelled->status == Status::DONE; }));
        }
        int64_t id = -1, filtered = -1;
        float distance = -1, filtered_distance = -1;
        index.aisaq_cached_beam_search(data, 1, 64, &id, &distance, 8);
        REQUIRE(id >= 0);
        REQUIRE(id < rows);
        REQUIRE(std::isfinite(distance));
        std::vector<uint8_t> mask(rows / 8, 0xff);
        mask[id / 8] &= ~(1U << (id % 8));
        auto search = [&] {
            index.aisaq_cached_beam_search(data, 1, 64, &filtered, &filtered_distance, 8, false, nullptr, nullptr,
                                           knowhere::BitsetView(mask.data(), rows, rows - 1), 0.5f);
        };
        search();
        REQUIRE(filtered == id);
        REQUIRE(filtered_distance == distance);
        uint32_t graph_id = id;
        if (physical) {
            graph_id = 0;
            while (graph_id < rows && index._aisaq_rearranged_vectors_map[graph_id] != id) {
                ++graph_id;
            }
            REQUIRE(graph_id < rows);
        }
        if (metric == diskann::Metric::INNER_PRODUCT) {
            REQUIRE(distance == Catch::Approx(index.DecodedIP(graph_id, data)).epsilon(1e-5).margin(1e-4));
        }
        float by_id = 0;
        index.calc_dist_by_ids(data, &id, 1, &by_id);
        REQUIRE(by_id == distance);
        if (metric == diskann::Metric::COSINE) {
            float dot = 0, q2 = 0, b2 = 0;
            for (size_t j = 0; j < dim; ++j) {
                const float a = data[j], b = data[id * dim + j];
                dot += a * b;
                q2 += a * a;
                b2 += b * b;
            }
            REQUIRE(b2 > 1);
            REQUIRE(distance == Catch::Approx(dot / std::sqrt(q2 * b2)).margin(1e-5));
            float stored[dim];
            index.aisaq_get_vector_by_ids(&id, 1, stored);
            for (size_t j = 0; j < dim; ++j) {
                REQUIRE(stored[j] == Catch::Approx(data[id * dim + j] / std::sqrt(b2)).margin(1e-5));
            }
        }
        std::vector<uint32_t> batch{0, 1, 2, 3, 4, 5, 6, 7, 8};
        for (int fail_at : {1, 2}) {
            reader->reads_until_failure = fail_at;
            REQUIRE_THROWS_AS(index.load_cache_list(batch), diskann::ANNException);
            REQUIRE(reader->reads_until_failure == 0);
        }
        std::vector<uint32_t> cache_ids{graph_id};
        index.load_cache_list(cache_ids);
        cache_ids.push_back((graph_id + 1) % rows);
        REQUIRE_THROWS_AS(index.load_cache_list(cache_ids), diskann::ANNException);
        search();
        REQUIRE(filtered == id);
        REQUIRE(filtered_distance == distance);
        by_id = 0;
        index.calc_dist_by_ids(data, &id, 1, &by_id);
        REQUIRE(by_id == distance);
        if (!physical) {
            index.aisaq_load_pq_cache(codes, chunks * 2, diskann::aisaq_pq_cache_policy_direct);
            auto first = index.aisaq_pq_cache_lookup(1);
            REQUIRE(first);
            uint8_t saved[chunks];
            std::memcpy(saved, first.get(), chunks);
            index.aisaq_load_pq_cache(codes, chunks, diskann::aisaq_pq_cache_policy_direct);
            REQUIRE_FALSE(index.aisaq_pq_cache_lookup(1));
            REQUIRE(index.aisaq_pq_cache_lookup(0));
            index.aisaq_load_pq_cache(codes, 1, diskann::aisaq_pq_cache_policy_direct);
            REQUIRE_FALSE(index.aisaq_pq_cache_lookup(0));
            REQUIRE(index._aisaq_pq_vectors_cache_buf == nullptr);
            REQUIRE(index._aisaq_pq_vectors_cache_count == 0);
            REQUIRE(index._aisaq_pq_vectors_cache_map.empty());
            REQUIRE(std::memcmp(saved, first.get(), chunks) == 0);
        }
        // Lose one byte in the final page and select the final code.
        std::fill(mask.begin(), mask.end(), 0xff);
        const auto target = physical ? index._aisaq_rearranged_vectors_map[rows - 1] : rows - 1;
        mask[target / 8] &= ~(1U << (target % 8));
        fs::resize_file(codes, fs::file_size(codes) - 1);
        REQUIRE_THROWS_AS(search(), diskann::ANNException);
        index.destroy_cache_async_task();
        index.destroy_cache_async_task();
        REQUIRE(index.Controller()->status != diskann::ThreadSafeStateController::Status::DOING);
    }
    REQUIRE(pq_fds() == initial);
}

TEST_CASE("DiskANN iterator preserves tiny disk PQ inner products in the last batch", "[diskann][scratch]") {
    constexpr float scale = 67108864.0f;
    const float q[2] = {1, 0};
    diskann::IteratorWorkspace<float> workspace(q, diskann::Metric::INNER_PRODUCT, 8, 2, 0, 1, 1, 0, scale, {});
    workspace.disk_pq = true;
    workspace.insert_to_full(42, -1.0f / scale);
    workspace.move_last_full_retset_to_backup();
    REQUIRE(workspace.backup_res.size() == 1);
    REQUIRE(workspace.backup_res.front().val == -1.0f);
}

TEST_CASE("DiskANN restores disk PQ from registered files and reports the layout", "[diskann][scratch]") {
    const auto type = GENERATE("DISKANN", "AISAQ");
    constexpr size_t rows = 512, dim = 16;
    const auto dir = fs::current_path() / "disk_pq_registration";
    REQUIRE(fs::create_directory(dir));
    auto cleanup = folly::makeGuard([&] { fs::remove_all(dir); });
    const auto source = (dir / "base.bin").string();
    const auto prefix = (dir / "index").string();
    auto base = GenDataSet(rows, dim, 123);
    diskann::save_bin<const float>(source, static_cast<const float*>(base->GetTensor()), rows, dim);
    knowhere::Json build = {{"metric_type", "L2"},
                            {"dim", dim},
                            {"data_path", source},
                            {"index_prefix", prefix},
                            {"max_degree", 16},
                            {"search_list_size", 64},
                            {"build_dram_budget_gb", 1.0},
                            {"disk_pq_dims", 4},
                            {"search_cache_budget_gb", 0.0},
                            {"pq_code_budget_gb", double(rows * 4) / (1 << 30)}};
    const int layout = std::string(type) == "AISAQ" ? GENERATE(0, 1, 2, 3) : 0;
    const bool reordered = layout != 0;
    if (layout >= 2) {
        build["inline_pq"] = build["max_degree"];
    }
    if (std::string(type) == "AISAQ") {
        build["rearrange"] = reordered;
        build["num_entry_points"] = (layout == 1 || layout == 2) ? 10 : 0;
    }
    auto manager = std::make_shared<milvus::LocalFileManager>();
    auto pack = knowhere::Pack(std::shared_ptr<milvus::FileManager>(manager));
    const auto version = GenTestVersionList();
    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(type, version, pack).value();
    if (std::string(type) != "AISAQ") {
        auto invalid = build;
        invalid["disk_pq_dims"] = -1;
        REQUIRE(index.Build(nullptr, invalid) == knowhere::Status::out_of_range_in_json);
        REQUIRE_FALSE(knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(type, version, invalid));
    }
    REQUIRE(index.Build(nullptr, build) == knowhere::Status::success);
    REQUIRE_FALSE(index.HasRawData(knowhere::metric::L2));
    REQUIRE_FALSE(knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(type, version, build));

    const auto dest = dir / "reloaded";
    REQUIRE(fs::create_directory(dest));
    // The destination starts empty. Only LoadFile materializes registered files.
    struct ColdFileManager : milvus::LocalFileManager {
        bool
        LoadFile(const std::string& name) override {
            const fs::path target(name);
            if (!IsExisted(name).value_or(false)) {
                return false;
            }
            return fs::exists(target) || fs::copy_file(target.parent_path().parent_path() / target.filename(), target);
        }
    };
    auto restored = std::make_shared<ColdFileManager>();
    for (const auto& file : fs::directory_iterator(dir)) {
        if (file.is_regular_file() && manager->IsExisted(file.path().string()).value_or(false)) {
            const auto copy = dest / file.path().filename();
            REQUIRE(restored->AddFile(copy.string()));
        }
    }
    REQUIRE(fs::is_empty(dest));
    if (layout >= 2) {
        REQUIRE_FALSE(manager->IsExisted(diskann::get_index_rearranged_filename(prefix)).value());
        REQUIRE(manager->IsExisted(diskann::get_pq_compressed_filename(prefix)).value());
    }
    auto restored_pack = knowhere::Pack(std::shared_ptr<milvus::FileManager>(restored));
    auto fresh = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(type, version, restored_pack).value();
    knowhere::Json load = {{"metric_type", "L2"},
                           {"index_prefix", (dest / "index").string()},
                           {"search_cache_budget_gb", 0.0},
                           {"warm_up", false}};
    if (std::string(type) == "AISAQ") {
        load["rearrange"] = reordered;
        if (layout != 3) {
            load["num_entry_points"] = build["num_entry_points"];
        }
    }
    REQUIRE(fresh.Deserialize({}, load) == knowhere::Status::success);
    REQUIRE_FALSE(fresh.HasRawData(knowhere::metric::L2));
    if (std::string(type) == "AISAQ") {
        REQUIRE(fs::exists(diskann::get_index_entry_points_filename((dest / "index").string())) ==
                (build["num_entry_points"] != 0));
    }
}

TEST_CASE("DiskANN cache workers finish when the sample file is missing", "[diskann][scratch]") {
    struct Index : diskann::PQFlashAisaqIndex<float> {
        Index() : PQFlashAisaqIndex(std::make_shared<LinuxAlignedFileReader>(), diskann::Metric::L2) {
            num_points = 1;
            max_degree = 1;
            aligned_dim = 8;
        }
        auto
        Controller() {
            return state_controller;
        }
    } index;
    const auto state = index.Controller();
    const auto missing = (fs::current_path() / "missing-sample.bin").string();
    REQUIRE_FALSE(fs::exists(missing));
    if (GENERATE(false, true)) {
        index.aisaq_async_generate_cache_list_from_sample_queries(missing, 1, 1, 1);
    } else {
        index.async_generate_cache_list_from_sample_queries(missing, 1, 1, 1);
    }
    std::unique_lock<std::mutex> lock(state->status_mtx);
    REQUIRE(state->cond.wait_for(lock, std::chrono::seconds(5), [&] {
        return state->status.load() == diskann::ThreadSafeStateController::Status::DONE;
    }));
}

TEST_CASE("DiskANN rejects disk PQ before copying raw coordinates", "[diskann][scratch]") {
    struct CompressedIndex : diskann::PQFlashIndex<float> {
        CompressedIndex() : PQFlashIndex(std::make_shared<LinuxAlignedFileReader>(), diskann::Metric::L2) {
            use_disk_index_pq = true;
        }
    } index;
    int64_t id = 0;
    float out = -1;
    REQUIRE_THROWS_AS(index.get_vector_by_ids(&id, 1, &out), diskann::ANNException);
    REQUIRE(out == -1);
}

TEST_CASE("DiskANN scratch is isolated while borrowed and reset on reuse", "[diskann][scratch]") {
    constexpr auto sector = diskann::defaults::SECTOR_LEN;
    char* buffer = nullptr;
    {
        diskann::ScratchGuard<float> first(128, sector);
        auto& scratch = first.scratch;
        buffer = scratch.sector_scratch;
        scratch.sector_idx = 1;
        scratch.visited.insert(42);
        // A following 121-dimensional query will not write the last seven lanes.
        scratch.aligned_query_T[127] = 1;
        scratch.aligned_query_float[127] = 2;
        scratch.coord_scratch[127] = 3;
        {
            diskann::ScratchGuard<float> nested(256, 2 * sector);
            REQUIRE(nested.scratch.sector_scratch != buffer);
        }
        bool isolated = false;
        std::thread other([&] {
            diskann::ScratchGuard<float> guard(128, sector);
            isolated = guard.scratch.sector_scratch != buffer && guard.scratch.visited.empty();
        });
        other.join();
        REQUIRE(isolated);
        REQUIRE(scratch.visited.count(42) == 1);
        REQUIRE(scratch.aligned_query_T[127] == 1);
    }
    {
        diskann::ScratchGuard<float> next(128, sector);
        REQUIRE(next.scratch.sector_scratch == buffer);
        REQUIRE(next.scratch.sector_idx == 0);
        REQUIRE(next.scratch.visited.empty());
        REQUIRE(next.scratch.aligned_query_T[127] == 0);
        REQUIRE(next.scratch.aligned_query_float[127] == 0);
        REQUIRE(next.scratch.coord_scratch[127] == 0);
        next.scratch.visited.reserve(100000);
    }
    {
        diskann::ScratchGuard<float> larger(256, 2 * sector);
        REQUIRE(larger.scratch.visited.bucket_count() < 100000);
        REQUIRE(larger.scratch.aligned_query_T[255] == 0);
        REQUIRE(reinterpret_cast<uintptr_t>(larger.scratch.sector_scratch) % sector == 0);
        buffer = larger.scratch.sector_scratch;
        buffer[2 * sector * diskann::defaults::MAX_N_SECTOR_READS - 1] = 1;
    }
    diskann::ScratchGuard<float> smaller(64, sector);
    REQUIRE(smaller.scratch.sector_scratch == buffer);
}

TEST_CASE("Valid diskann build params test", "[diskann]") {
    int rows_num = 1000000;
    auto version = GenTestVersionList();

    auto ratio = GENERATE(as<float>{}, 0.01, 0.1, 0.125);

    float pq_code_budget_gb = sizeof(float) * kDim * rows_num * 0.125 / (1024 * 1024 * 1024);
    float search_cache_budget_gb = sizeof(float) * kDim * rows_num * 0.05 / (1024 * 1024 * 1024);

    auto test_gen = [&]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = "L2";
        json["k"] = 100;
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 24;
        json["search_list_size"] = 64;
        json["vec_field_size_gb"] = 1.0;
        json["pq_code_budget_gb_ratio"] = ratio;
        json["pq_code_budget_gb"] = pq_code_budget_gb;
        json["build_dram_budget_gb"] = 32.0;
        json["search_cache_budget_gb_ratio"] = ratio;
        json["search_cache_budget_gb"] = search_cache_budget_gb;
        json["beamwidth"] = 8;
        json["min_k"] = 10;
        json["max_k"] = 8000;
        return json;
    };

    SECTION("Dynamic param check") {
        knowhere::Json test_json = test_gen();

        auto cfg = knowhere::IndexStaticFaced<float>::CreateConfig(knowhere::IndexEnum::INDEX_DISKANN, version);
        knowhere::Json json_(test_json);
        std::string msg;
        auto res = knowhere::Config::FormatAndCheck(*cfg, json_, &msg);
        REQUIRE(res == knowhere::Status::success);
        res = knowhere::Config::Load(*cfg, json_, knowhere::PARAM_TYPE::TRAIN, &msg);
        REQUIRE(res == knowhere::Status::success);

        knowhere::DiskANNConfig diskCfg = static_cast<const knowhere::DiskANNConfig&>(*cfg);
        REQUIRE(diskCfg.pq_code_budget_gb == std::max(pq_code_budget_gb, 1.0f * ratio));
        REQUIRE(diskCfg.search_cache_budget_gb == std::max(search_cache_budget_gb, 1.0f * ratio));
    }
}

TEST_CASE("Invalid diskann params test", "[diskann]") {
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    int rows_num = kNumRows;
    auto version = GenTestVersionList();
    auto test_gen = [rows_num]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = "L2";
        json["k"] = 100;
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 32;
        json["search_list_size"] = 64;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * rows_num * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        json["search_cache_budget_gb"] = sizeof(float) * kDim * rows_num * 0.05 / (1024 * 1024 * 1024);
        json["beamwidth"] = 8;
        json["min_k"] = 10;
        json["max_k"] = 8000;
        return json;
    };
    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    auto base_ds = GenDataSet(rows_num, kDim, 30);
    auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
    WriteRawDataToDisk<float>(kRawDataPath, base_ptr, rows_num, kDim);
    // build process
    SECTION("Invalid build params test") {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("DISKANN", version, diskann_index_pack).value();
        knowhere::Json test_json;
        knowhere::Status test_stat;
        // invalid metric type
        test_json = test_gen();
        test_json["metric_type"] = knowhere::metric::JACCARD;
        test_stat = diskann.Build(ds_ptr, test_json);
        REQUIRE(test_stat == knowhere::Status::invalid_metric_type);
        // raw data path not exist
        test_json = test_gen();
        test_json["data_path"] = kL2IndexPrefix + ".temp";
        test_stat = diskann.Build(ds_ptr, test_json);
        REQUIRE(test_stat == knowhere::Status::disk_file_error);
    }

    SECTION("Invalid search params test") {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto binarySet = knowhere::BinarySet();
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("DISKANN", version, diskann_index_pack).value();
        diskann.Build(ds_ptr, test_gen());
        diskann.Serialize(binarySet);
        diskann.Deserialize(binarySet, test_gen());

        knowhere::Json test_json;
        auto query_ds = GenDataSet(kNumQueries, kDim, 42);

#ifndef KNOWHERE_WITH_CARDINAL
        // search list size < topk
        {
            test_json = test_gen();
            test_json["search_list_size"] = 1;
            auto res = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE_FALSE(res.has_value());
            REQUIRE(res.error() == knowhere::Status::out_of_range_in_json);
        }
#endif
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

template <typename DataType>
inline void
base_search() {
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::L2, knowhere::metric::IP, knowhere::metric::COSINE);
    auto version = GenTestVersionList();
    int max_degree = 56;
    int knn_search_list_size = 36;

#ifdef KNOWHERE_WITH_CUVS
    if (is_gpu_available()) {
        max_degree = defaultMaxDegree;
        knn_search_list_size = defaultSearchListSize;
    }
#endif

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map, max_degree]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = max_degree;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map, knn_search_list_size]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = knn_search_list_size;
        json["beamwidth"] = 8;
        return json;
    };

    auto range_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["beamwidth"] = 8;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();
        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }

    SECTION("Test search and range search") {
        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);
        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
        knowhere::BinarySet binset;

        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        // build process
        {
            knowhere::DataSetPtr ds_ptr = nullptr;
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
            diskann.Build(ds_ptr, json);
            diskann.Serialize(binset);
        }
        {
            // knn search
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
            diskann.Deserialize(binset, deserialize_json);
            REQUIRE(diskann.HasRawData(metric_str) ==
                    knowhere::IndexStaticFaced<DataType>::HasRawData("DISKANN", version, json));

            auto knn_search_json = knn_search_gen().dump();
            knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
            auto res = diskann.Search(query_ds, knn_json, nullptr);
            REQUIRE(res.has_value());
            auto knn_recall = GetKNNRecall(*knn_gt_ptr, *res.value());
            CAPTURE(knn_json.dump());
            REQUIRE(knn_recall > kKnnRecall);
            // knn search without cache file
            {
                std::string cached_nodes_file_path =
                    std::string(build_gen()["index_prefix"]) + std::string("_cached_nodes.bin");
                if (fs::exists(cached_nodes_file_path)) {
                    fs::remove(cached_nodes_file_path);
                }
                auto diskann_tmp =
                    knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
                diskann_tmp.Deserialize(binset, deserialize_json);
                auto knn_search_json = knn_search_gen().dump();
                knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
                auto res = diskann_tmp.Search(query_ds, knn_json, nullptr);
                REQUIRE(res.has_value());
                REQUIRE(GetKNNRecall(*knn_gt_ptr, *res.value()) >= kKnnRecall);
            }
            // knn search with bitset
            std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
            const auto bitset_percentages = {0.4f, 0.98f};
            const auto bitset_thresholds = {-1.0f, 0.9f};
            for (const float threshold : bitset_thresholds) {
                knn_json["filter_threshold"] = threshold;
                for (const float percentage : bitset_percentages) {
                    for (const auto& gen_func : gen_bitset_funcs) {
                        auto bitset_data = gen_func(kNumRows, percentage * kNumRows);
                        knowhere::BitsetView bitset(bitset_data.data(), kNumRows);
                        auto results = diskann.Search(query_ds, knn_json, bitset);
                        auto gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, knn_json, bitset);
                        float recall = GetKNNRecall(*gt.value(), *results.value());
                        if (percentage == 0.98f) {
                            REQUIRE(recall >= 0.9f);
                        } else {
                            REQUIRE(recall >= kKnnRecall);
                        }
                    }
                }
            }

            // range search process
            auto range_search_json = range_search_gen().dump();
            knowhere::Json range_json = knowhere::Json::parse(range_search_json);
            auto range_search_res = diskann.RangeSearch(query_ds, range_json, nullptr);
            REQUIRE(range_search_res.has_value());
            auto ap = GetRangeSearchRecall(*range_search_gt_ptr, *range_search_res.value());
            float standard_ap = metric_range_ap_map[metric_str];
            REQUIRE(ap > standard_ap);
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test DiskANNIndexNode.", "[diskann]") {
    base_search<knowhere::fp32>();
}

TEST_CASE("Test DiskANN CalcDistByIDs with all vectors cached", "[diskann]") {
    fs::remove_all(kDir);
    REQUIRE_NOTHROW(fs::create_directories(kCOSINEIndexDir));

#ifdef KNOWHERE_WITH_CARDINAL
    // This case verifies native DiskANN's cached-node file contract.
    // Cardinal-backed DISKANN keeps its cache inside Cardinal storage instead.
    constexpr const char* diskann_type = "DISKANN_DEPRECATED";
#else
    constexpr const char* diskann_type = "DISKANN";
#endif

    auto version = GenTestVersionList();
    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp16>(GenDataSet(kNumRows, kDim, 30));
    auto base_ptr = static_cast<const knowhere::fp16*>(base_ds->GetTensor());
    WriteRawDataToDisk<knowhere::fp16>(kRawDataPath, base_ptr, kNumRows, kDim);

    knowhere::Json build_json;
    build_json["dim"] = kDim;
    build_json["metric_type"] = knowhere::metric::COSINE;
    build_json["index_prefix"] = kCOSINEIndexPrefix;
    build_json["data_path"] = kRawDataPath;
    build_json["max_degree"] = 56;
    build_json["search_list_size"] = 128;
    build_json["pq_code_budget_gb"] = sizeof(knowhere::fp16) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
    build_json["search_cache_budget_gb"] = sizeof(knowhere::fp16) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
    build_json["build_dram_budget_gb"] = 32.0;

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    auto diskann =
        knowhere::IndexFactory::Instance().Create<knowhere::fp16>(diskann_type, version, diskann_index_pack).value();
    REQUIRE(diskann.Build(nullptr, build_json) == knowhere::Status::success);

    knowhere::BinarySet binset;
    REQUIRE(diskann.Serialize(binset) == knowhere::Status::success);

    knowhere::Json deserialize_json;
    deserialize_json["dim"] = kDim;
    deserialize_json["metric_type"] = knowhere::metric::COSINE;
    deserialize_json["index_prefix"] = kCOSINEIndexPrefix;
    deserialize_json["search_cache_budget_gb"] = build_json["search_cache_budget_gb"];

    auto loaded_diskann =
        knowhere::IndexFactory::Instance().Create<knowhere::fp16>(diskann_type, version, diskann_index_pack).value();
    REQUIRE(loaded_diskann.Deserialize(binset, deserialize_json) == knowhere::Status::success);

    std::unique_ptr<uint32_t[]> cached_ids;
    size_t num_cached_ids = 0;
    size_t cached_id_dim = 0;
    diskann::load_bin<uint32_t>(diskann::get_cached_nodes_file(kCOSINEIndexPrefix), cached_ids, num_cached_ids,
                                cached_id_dim);
    REQUIRE(num_cached_ids > 0);
    REQUIRE(cached_id_dim == 1);

    const int64_t cached_id = cached_ids[0];
    auto query_ds = knowhere::GenDataSet(1, kDim, base_ptr + cached_id * kDim);
    auto result = loaded_diskann.Node()->CalcDistByIDs(query_ds, knowhere::BitsetView(), &cached_id, 1, true);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDistance()[0] == Catch::Approx(1.0f).margin(0.001f));

    // The same on-disk index must have the same footprint for different worker counts.
    {
        using Index = diskann::PQFlashIndex<knowhere::fp16>;
        struct CountingReader : LinuxAlignedFileReader {
            io_context_t
            get_ctx() override {
                ++borrowed;
                return LinuxAlignedFileReader::get_ctx();
            }
            void
            put_ctx(io_context_t ctx) override {
                --borrowed;
                LinuxAlignedFileReader::put_ctx(ctx);
            }
            int borrowed = 0;
        };
        auto reader = std::make_shared<CountingReader>();
        Index one(reader, diskann::Metric::COSINE);
        Index many(std::make_shared<LinuxAlignedFileReader>(), diskann::Metric::COSINE);
        REQUIRE(one.load(1, kCOSINEIndexPrefix.c_str()) == 0);
        REQUIRE(many.load(8, kCOSINEIndexPrefix.c_str()) == 0);
        REQUIRE(one.cal_size() == many.cal_size());

        // Early return on a fully filtered search must leave the worker reusable.
        auto mask = GenerateBitsetWithFirstTbitsSet(kNumRows, kNumRows);
        int64_t id = 0;
        float distance = 0;
        one.cached_beam_search(base_ptr, 1, 32, &id, &distance, 4, false, nullptr, nullptr,
                               knowhere::BitsetView(mask.data(), kNumRows, kNumRows));
        REQUIRE(id == -1);
        REQUIRE(reader->borrowed == 0);
        one.cached_beam_search(base_ptr, 1, 32, &id, &distance, 4);
        REQUIRE(id >= 0);
        const auto expected = id;
        many.cached_beam_search(base_ptr, 1, 32, &id, &distance, 4);
        REQUIRE(id == expected);

        fs::resize_file(diskann::get_disk_index_filename(kCOSINEIndexPrefix), diskann::defaults::SECTOR_LEN);
        REQUIRE_THROWS_AS(one.cached_beam_search(base_ptr, 1, 32, &id, &distance, 4), diskann::ANNException);
        REQUIRE(reader->borrowed == 0);
        std::vector<knowhere::fp16> output(kDim);
        REQUIRE_THROWS_AS(one.get_vector_by_ids(&cached_id, 1, output.data()), diskann::ANNException);
        REQUIRE(reader->borrowed == 0);
    }

    fs::remove_all(kDir);
}

#ifdef KNOWHERE_WITH_CUVS
TEST_CASE("Test DiskANN Build Index", "[diskann]") {
    auto version = GenTestVersionList();
    knowhere::Status test_stat;
    if (is_gpu_available()) {
        for (const uint32_t dim : {kDim}) {
            fs::remove_all(kDir);
            fs::remove(kDir);
            REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));

            auto base_gen = [=] {
                knowhere::Json json;
                json["dim"] = dim;
                json["metric_type"] = knowhere::metric::L2;
                json["k"] = kK;
                return json;
            };

            auto build_gen = [=]() {
                knowhere::Json json = base_gen();
                json["index_prefix"] = kL2IndexPrefix;
                json["data_path"] = kRawDataPath;
                json["max_degree"] = 64;
                json["search_list_size"] = 128;
                json["pq_code_budget_gb"] = sizeof(float) * dim * kNumRows * 0.03125 / (1024 * 1024 * 1024);
                json["build_dram_budget_gb"] = 0.4;
                return json;
            };

            auto base_ds = GenDataSet(kNumRows, dim, 30);
            auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
            WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, dim);

            std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
            auto diskann_index_pack = knowhere::Pack(file_manager);

            knowhere::DataSetPtr ds_ptr = nullptr;
            auto diskann = knowhere::IndexFactory::Instance()
                               .Create<knowhere::fp32>("DISKANN", version, diskann_index_pack)
                               .value();
            auto build_json = build_gen().dump();
            knowhere::Json json = knowhere::Json::parse(build_json);
            diskann.Build(ds_ptr, json);

            SECTION("Invalid build params for GPU test") {
                json["max_degree"] = 56;
                json["index_prefix"] = kL2IndexDir + "/l2a";
                test_stat = diskann.Build(ds_ptr, json);
                REQUIRE(test_stat == knowhere::Status::success);
                json["max_degree"] = 64;
                json["search_list_size"] = kK;
                json["index_prefix"] = kL2IndexDir + "/l2b";
                test_stat = diskann.Build(ds_ptr, json);
                REQUIRE(test_stat == knowhere::Status::success);
                json["max_degree"] = 64;
                json["search_list_size"] = 100;
                json["index_prefix"] = kL2IndexDir + "/l2c";
                test_stat = diskann.Build(ds_ptr, json);
                REQUIRE(test_stat == knowhere::Status::success);
            }
        }
        fs::remove_all(kDir);
        fs::remove(kDir);
    }
}
#endif

template <typename DataType>
inline void
emb_list_search() {
    auto version = GenTestEmbListVersionList();
    int max_degree = 56;
    int knn_search_list_size = 36;

#ifdef KNOWHERE_WITH_CUVS
    if (is_gpu_available()) {
        max_degree = defaultMaxDegree;
        knn_search_list_size = defaultSearchListSize;
    }
#endif

    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kEmbListL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kEmbListIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kEmbListCOSINEIndexDir));

    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::MAX_SIM_COSINE, knowhere::metric::MAX_SIM_IP,
                               knowhere::metric::MAX_SIM_L2);

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::MAX_SIM_L2, kEmbListL2IndexPrefix},
        {knowhere::metric::MAX_SIM_IP, kEmbListIPIndexPrefix},
        {knowhere::metric::MAX_SIM_COSINE, kEmbListCOSINEIndexPrefix},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map, max_degree]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["emb_list_offset_file_path"] = kEmbListOffsetPath;
        json["max_degree"] = max_degree;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map, knn_search_list_size]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = knn_search_list_size;
        json["beamwidth"] = 8;
        json["retrieval_ann_ratio"] = 3.0f;
        return json;
    };

    int each_el_len = 10;
    int num_el = int((kNumRows + each_el_len - 1) / each_el_len);
    auto fp32_query_ds = GenQueryEmbListDataSet(kNumQueries, kDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    auto fp32_base_ds = GenEmbListDataSet(kNumRows, kDim, 42, each_el_len);
    auto emb_list_offset = GenEmbListOffset(kNumRows, each_el_len);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kDim);
        WriteEmbListOffsetToDisk(kEmbListOffsetPath, emb_list_offset.data(), emb_list_offset.size());
        // generate the gt of knn search
        auto base_json = base_gen();
        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
    }

    SECTION("Test EmbList knn search") {
        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);
        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
        knowhere::BinarySet binset;

        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        // build process
        {
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
            diskann.Build(nullptr, json);
            diskann.Serialize(binset);
        }
        {
            // knn search
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
            diskann.Deserialize(binset, deserialize_json);
            REQUIRE(diskann.HasRawData(metric_str) ==
                    knowhere::IndexStaticFaced<DataType>::HasRawData("DISKANN", version, json));

            auto knn_search_json = knn_search_gen().dump();
            knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
            auto res = diskann.Search(query_ds, knn_json, nullptr);
            REQUIRE(res.has_value());
            auto knn_recall = GetKNNRecall(*knn_gt_ptr, *res.value());
            CAPTURE(knn_json.dump());
            REQUIRE(knn_recall > kEmbListKnnRecall);
            // knn search without cache file
            {
                std::string cached_nodes_file_path =
                    std::string(build_gen()["index_prefix"]) + std::string("_cached_nodes.bin");
                if (fs::exists(cached_nodes_file_path)) {
                    fs::remove(cached_nodes_file_path);
                }
                auto diskann_tmp =
                    knowhere::IndexFactory::Instance().Create<DataType>("DISKANN", version, diskann_index_pack).value();
                diskann_tmp.Deserialize(binset, deserialize_json);
                auto knn_search_json = knn_search_gen().dump();
                knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
                auto res = diskann_tmp.Search(query_ds, knn_json, nullptr);
                REQUIRE(res.has_value());
                REQUIRE(GetKNNRecall(*knn_gt_ptr, *res.value()) >= kEmbListKnnRecall);
            }
            // knn search with bitset
            std::vector<std::function<std::vector<uint8_t>(size_t, float, size_t)>> gen_bitset_funcs = {
                GenerateBitsetByPartition};
            const auto bitset_percentages = {0.1f, 0.5f, 0.9f, 0.98f};
            for (const float percentage : bitset_percentages) {
                for (const auto& gen_func : gen_bitset_funcs) {
                    auto bitset_data = gen_func(num_el, 1 - percentage, 1);
                    knowhere::BitsetView bitset(bitset_data.data(), num_el);
                    auto results = diskann.Search(query_ds, knn_json, bitset);
                    auto gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, knn_json, bitset);
                    float recall = GetKNNRecall(*gt.value(), *results.value());
                    REQUIRE(recall >= kEmbListKnnRecall);
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test DISKANN for EmbList", "[diskann]") {
    emb_list_search<knowhere::fp32>();
}

// This test case only check L2
TEST_CASE("Test DiskANN GetVectorByIds", "[diskann]") {
    auto version = GenTestVersionList();
    for (const uint32_t dim : {kDim, kLargeDim}) {
        fs::remove_all(kDir);
        fs::remove(kDir);
        REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));

        auto base_gen = [=] {
            knowhere::Json json;
            json["dim"] = dim;
            json["metric_type"] = knowhere::metric::L2;
            json["k"] = kK;
            return json;
        };

        auto build_gen = [=]() {
            knowhere::Json json = base_gen();
            json["index_prefix"] = kL2IndexPrefix;
            json["data_path"] = kRawDataPath;
            json["max_degree"] = 32;
            json["search_list_size"] = kK;
            json["pq_code_budget_gb"] = sizeof(float) * dim * kNumRows * 0.03125 / (1024 * 1024 * 1024);
            json["build_dram_budget_gb"] = 32.0;
            return json;
        };

        auto query_ds = GenDataSet(kNumQueries, dim, 42);
        auto base_ds = GenDataSet(kNumRows, dim, 30);
        auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
        WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, dim);

        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);

        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("DISKANN", version, diskann_index_pack).value();
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        diskann.Build(ds_ptr, json);
        knowhere::BinarySet binset;
        diskann.Serialize(binset);
        {
            std::vector<double> cache_sizes = {0, 1.0f * sizeof(float) * dim * kNumRows * 0.125 / (1024 * 1024 * 1024)};
            for (const auto cache_size : cache_sizes) {
                auto deserialize_gen = [&base_gen, cache = cache_size]() {
                    knowhere::Json json = base_gen();
                    json["index_prefix"] = kL2IndexPrefix;
                    json["search_cache_budget_gb"] = cache;
                    return json;
                };
                knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                auto index = knowhere::IndexFactory::Instance()
                                 .Create<knowhere::fp32>("DISKANN", version, diskann_index_pack)
                                 .value();
                auto ret = index.Deserialize(binset, deserialize_json);
                REQUIRE(ret == knowhere::Status::success);

                REQUIRE(diskann.HasRawData(knowhere::metric::L2) ==
                        knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData("DISKANN", version, json));

                if (!diskann.HasRawData(knowhere::metric::L2)) {
                    continue;
                }

                std::vector<double> ids_sizes = {1, kNumRows * 0.2, kNumRows * 0.7, kNumRows};
                for (const auto ids_size : ids_sizes) {
                    LOG_KNOWHERE_DEBUG_ << "Testing dim = " << dim << ", cache_size = " << cache_size
                                        << ", ids_size = " << ids_size;
                    auto ids_ds = GenIdsDataSet(ids_size, ids_size);
                    auto results = index.GetVectorByIds(ids_ds);
                    REQUIRE(results.has_value());
                    auto xb = (float*)base_ds->GetTensor();
                    auto data = (float*)results.value()->GetTensor();
                    for (size_t i = 0; i < ids_size; ++i) {
                        auto id = ids_ds->GetIds()[i];
                        for (size_t j = 0; j < dim; ++j) {
                            REQUIRE(data[i * dim + j] == xb[id * dim + j]);
                        }
                    }
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_dynamic_cache", "[diskann]") {
    std::string index_type = "AISAQ";
    constexpr uint32_t kNumRowsTest = 10000;
    constexpr uint32_t kNumQueriesTest = 10;
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));
    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRowsTest * 0.125 * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = 0;
        json["build_dram_budget_gb"] = 16.0;
        json["rearrange"] = true;
        json["inline_pq"] = 0;
        json["pq_cache_size"] = 0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = 0;
        json["pq_cache_size"] = 0;
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = defaultSearchListSize;
        json["beamwidth"] = 4;
        json["vectors_beamwidth"] = 4;
        return json;
    };

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    auto fp32_base_ds = GenDataSet(kNumRowsTest, kLargeDim, 30);
    auto fp32_query_ds = GenDataSet(kNumQueriesTest, kLargeDim, 42);

    knowhere::BinarySet binset;
    auto build_json = build_gen().dump();
    knowhere::Json json = knowhere::Json::parse(build_json);
    knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp32>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<knowhere::fp32>(fp32_query_ds);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;

    {
        auto base_ptr = static_cast<const knowhere::fp32*>(base_ds->GetTensor());
        WriteRawDataToDisk<knowhere::fp32>(kRawDataPath, base_ptr, kNumRowsTest, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<knowhere::fp32>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<knowhere::fp32>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }
    // build process
    {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();

        diskann.Build(ds_ptr, json);
        diskann.Serialize(binset);
    }
    {
        auto knn_search_json = knn_search_gen().dump();
        knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_json);

        knn_json["pq_read_page_cache_size"] = 0;
        auto start = std::chrono::high_resolution_clock::now();
        auto results = diskann.Search(query_ds, knn_json, nullptr);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "*********************** First Run time: " << duration.count() << " ms"
                  << " read_page_cache_size: 0 KiB" << std::endl;
        uint32_t read_page_cache_size_limit = /*diskann::defaults::MAX_PQ_READ_PAGE_CACHE_SIZE*/ 204800;
        for (uint32_t read_page_cache_size = 0; read_page_cache_size < read_page_cache_size_limit;
             read_page_cache_size += 4096) {
            knn_json["pq_read_page_cache_size"] = read_page_cache_size;
            auto start = std::chrono::high_resolution_clock::now();
            diskann.Search(query_ds, knn_json, nullptr);
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            std::cout << "*********************** Run time: " << duration.count() << " ms"
                      << " read_page_cache_size: " << read_page_cache_size / 1024 << " KiB" << std::endl;
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}
// This test case only check L2
TEST_CASE("Test_AiSAQ_GetVectorByIds", "[diskann]") {
    auto version = GenTestVersionList();
    for (const uint32_t dim : {kDim, kLargeDim}) {
        fs::remove_all(kDir);
        fs::remove(kDir);
        REQUIRE_NOTHROW(fs::create_directories(kL2IndexDir));

        auto base_gen = [&] {
            knowhere::Json json;
            json[knowhere::meta::RETRIEVE_FRIENDLY] = true;
            json["dim"] = dim;
            json["metric_type"] = knowhere::metric::L2;
            json["k"] = kK;
            return json;
        };

        auto build_gen = [&]() {
            knowhere::Json json = base_gen();
            json["index_prefix"] = kL2IndexPrefix;
            json["data_path"] = kRawDataPath;
            json["max_degree"] = 32;
            json["search_list_size"] = kK;
            json["pq_code_budget_gb"] = sizeof(float) * dim * kNumRows * 0.03125 / (1024 * 1024 * 1024);
            json["build_dram_budget_gb"] = 32.0;
            json["rearrange"] = false;
            return json;
        };

        auto query_ds = GenDataSet(kNumQueries, dim, 42);
        auto base_ds = GenDataSet(kNumRows, dim, 30);
        auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
        WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, dim);

        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);

        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>("AISAQ", version, diskann_index_pack).value();
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        diskann.Build(ds_ptr, json);
        knowhere::BinarySet binset;
        diskann.Serialize(binset);

        // The same worker must be able to query a new index after the previous one is unloaded.
        auto load_and_search = [&](uint32_t workers) {
            diskann::PQFlashAisaqIndex<float> index(std::make_shared<LinuxAlignedFileReader>(), diskann::Metric::L2);
            REQUIRE(index.aisaq_load(workers, kL2IndexPrefix.c_str()) == 0);
            REQUIRE(index.aisaq_init(diskann::aisaq_pq_io_engine_aio, kL2IndexPrefix.c_str()) == 0);
            int64_t id = -1;
            float distance = -1;
            index.aisaq_cached_beam_search(base_ptr, 1, 32, &id, &distance, 4);
            REQUIRE(id >= 0);
            return std::make_tuple(index.aisaq_cal_size(), id, distance);
        };
        const auto one = load_and_search(1);
        REQUIRE(one == load_and_search(8));

        {
            std::vector<double> cache_sizes = {0};
            for (const auto cache_size : cache_sizes) {
                auto deserialize_gen = [&base_gen, cache = cache_size]() {
                    knowhere::Json json = base_gen();
                    json["index_prefix"] = kL2IndexPrefix;
                    json["search_cache_budget_gb"] = cache;
                    json["pq_cache_size"] = 1024;
                    json["pq_read_page_cache_size"] = 0;
                    return json;
                };
                knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                auto index = knowhere::IndexFactory::Instance()
                                 .Create<knowhere::fp32>("AISAQ", version, diskann_index_pack)
                                 .value();
                auto ret = index.Deserialize(binset, deserialize_json);
                REQUIRE(ret == knowhere::Status::success);

                REQUIRE(diskann.HasRawData(knowhere::metric::L2) ==
                        knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData("AISAQ", version, json));

                std::vector<double> ids_sizes = {1, kNumRows * 0.2, kNumRows * 0.7, kNumRows};
                for (const auto ids_size : ids_sizes) {
                    LOG_KNOWHERE_DEBUG_ << "Testing dim = " << dim << ", cache_size = " << cache_size
                                        << ", ids_size = " << ids_size;
                    auto ids_ds = GenIdsDataSet(ids_size, ids_size);
                    auto results = index.GetVectorByIds(ids_ds);
                    REQUIRE(results.has_value());
                    auto xb = (float*)base_ds->GetTensor();
                    auto data = (float*)results.value()->GetTensor();
                    for (size_t i = 0; i < ids_size; ++i) {
                        auto id = ids_ds->GetIds()[i];
                        for (size_t j = 0; j < dim; ++j) {
                            REQUIRE(data[i * dim + j] == xb[id * dim + j]);
                        }
                    }
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

template <typename DataType>
inline void
base_AiSAQ_param_test() {
    std::string index_type = "AISAQ";
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = knowhere::metric::L2;
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 16.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_list_size"] = defaultSearchListSize;
        json["beamwidth"] = 4;
        json["vectors_beamwidth"] = 4;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }

    SECTION("Test search and range search") {
        std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
        auto diskann_index_pack = knowhere::Pack(file_manager);
        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
        knowhere::BinarySet binset;
        auto build_json = build_gen().dump();
        knowhere::Json json = knowhere::Json::parse(build_json);
        LOG_KNOWHERE_DEBUG_ << "========== build_json =================";
        LOG_KNOWHERE_DEBUG_ << json.dump();
        LOG_KNOWHERE_DEBUG_ << "===========================";
        LOG_KNOWHERE_DEBUG_ << "========== deserialize_json =================";
        LOG_KNOWHERE_DEBUG_ << deserialize_json.dump();
        LOG_KNOWHERE_DEBUG_ << "===========================";
        knowhere::Status test_stat;
        knowhere::Json test_json;
        // build process
        {
            knowhere::DataSetPtr ds_ptr = GenDataSet(kNumRows, kDim, 30);
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, diskann_index_pack).value();
            LOG_KNOWHERE_INFO_ << "Test invalid metric_type parameter";
            test_json = build_gen();
            test_json["metric_type"] = knowhere::metric::JACCARD;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::invalid_metric_type);
            // raw data path not exist
            LOG_KNOWHERE_INFO_ << "Test data path not exist";
            test_json = build_gen();
            test_json["data_path"] = kL2IndexPrefix + ".temp";
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::disk_file_error);
            LOG_KNOWHERE_INFO_ << "Test pq_cache_size parameter value more than maximum";
            test_json = build_gen();
            test_json["pq_cache_size"] = diskann::defaults::MAX_PQ_CACHE_SIZE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_cache_size parameter value less than minimum";
            test_json = build_gen();
            test_json["pq_cache_size"] = -1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test num_entry_points parameter value more than maximum";
            test_json = build_gen();
            test_json["num_entry_points"] = diskann::defaults::MAX_NUM_ENTRY_POINTS + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test num_entry_points parameter value less than minimum";
            test_json = build_gen();
            test_json["num_entry_points"] = -1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test inline_pq parameter value less than minimum";
            test_json = build_gen();
            test_json["inline_pq"] = -2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test disk_pq_dims parameter value less than minimum";
            test_json = build_gen();
            test_json["disk_pq_dims"] = -2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test disk_pq_dims parameter value more than maximum";
            test_json = build_gen();
            test_json["disk_pq_dims"] = kDim + 2;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test inline_pq parameter value more than max_degree";
            test_json = build_gen();
            test_json["inline_pq"] = 68;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);
            LOG_KNOWHERE_INFO_ << "Test max_degree parameter value more than maximum";
            test_json = build_gen();
            test_json["max_degree"] = diskann::defaults::MAX_AISAQ_MAX_DEGREE + 1;
            test_stat = diskann.Build(ds_ptr, test_json);
            REQUIRE(test_stat == knowhere::Status::aisaq_error);

            diskann.Build(ds_ptr, json);
            diskann.Serialize(binset);
        }
        {
            // knn search
            auto diskann =
                knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, diskann_index_pack).value();
            diskann.Deserialize(binset, deserialize_json);

            REQUIRE(diskann.HasRawData(metric_str) ==
                    knowhere::IndexStaticFaced<DataType>::HasRawData(index_type, version, json));

            LOG_KNOWHERE_INFO_ << "Test vectors_beamwidth parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["vectors_beamwidth"] = 0;
            auto search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_read_page_cache_size parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["pq_read_page_cache_size"] = -1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test pq_read_page_cache_size parameter value more than maximum";
            test_json = knn_search_gen();
            test_json["pq_read_page_cache_size"] = diskann::defaults::MAX_PQ_READ_PAGE_CACHE_SIZE + 1024;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value less than minimum";
            test_json = knn_search_gen();
            test_json["beamwidth"] = 0;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::out_of_range_in_json);
            LOG_KNOWHERE_INFO_ << "Test beamwidth parameter value more than maximum";
            test_json = knn_search_gen();
            test_json["beamwidth"] = diskann::defaults::MAX_AISAQ_BEAMWIDTH + 1;
            search_stat = diskann.Search(query_ds, test_json, nullptr);
            REQUIRE(search_stat.error() == knowhere::Status::aisaq_error);
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_Params", "[diskann]") {
    base_AiSAQ_param_test<knowhere::fp32>();
}

template <typename DataType>
inline void
base_AiSAQ_search() {
    std::string index_type = "AISAQ";
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kIPIndexDir));
    REQUIRE_NOTHROW(fs::create_directory(kCOSINEIndexDir));

    auto metric_str = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto version = GenTestVersionList();

    std::unordered_map<knowhere::MetricType, std::string> metric_dir_map = {
        {knowhere::metric::L2, kL2IndexPrefix},
        {knowhere::metric::IP, kIPIndexPrefix},
        {knowhere::metric::COSINE, kCOSINEIndexPrefix},
    };
    std::unordered_map<knowhere::MetricType, float> metric_range_ap_map = {
        {knowhere::metric::L2, kL2RangeAp},
        {knowhere::metric::IP, kIpRangeAp},
        {knowhere::metric::COSINE, kCosineRangeAp},
    };

    auto base_gen = [&metric_str]() {
        knowhere::Json json;
        json["dim"] = kLargeDim;
        json["metric_type"] = metric_str;
        json["k"] = kK;
        if (metric_str == knowhere::metric::L2) {
            json["radius"] = CFG_FLOAT::value_type(200000);
            json["range_filter"] = CFG_FLOAT::value_type(0);
        } else if (metric_str == knowhere::metric::IP) {
            json["radius"] = CFG_FLOAT::value_type(350000);
            json["range_filter"] = std::numeric_limits<CFG_FLOAT::value_type>::max();
        } else {
            json["radius"] = 0.75f;
            json["range_filter"] = 1.0f;
        }
        return json;
    };

    auto build_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 64;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kLargeDim * kNumRows * 0.5 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = 0;
        json["disk_pq_dims"] = kLargeDim;
        json["build_dram_budget_gb"] = 16.0;
        return json;
    };

    auto deserialize_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["search_cache_budget_gb"] = 0;
        return json;
    };

    auto knn_search_gen = [&base_gen, &metric_str, &metric_dir_map]() {
        knowhere::Json json = base_gen();
        json["index_prefix"] = metric_dir_map[metric_str];
        json["beamwidth"] = 4;
        json["vectors_beamwidth"] = 4;
        return json;
    };

    auto fp32_query_ds = GenDataSet(kNumQueries, kLargeDim, 42);
    knowhere::DataSetPtr knn_gt_ptr = nullptr;
    knowhere::DataSetPtr range_search_gt_ptr = nullptr;
    auto fp32_base_ds = GenDataSet(kNumRows, kLargeDim, 30);

    auto base_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_base_ds);
    auto query_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(fp32_query_ds);

    {
        auto base_ptr = static_cast<const DataType*>(base_ds->GetTensor());
        WriteRawDataToDisk<DataType>(kRawDataPath, base_ptr, kNumRows, kLargeDim);

        // generate the gt of knn search and range search
        auto base_json = base_gen();

        auto result_knn = knowhere::BruteForce::Search<DataType>(base_ds, query_ds, base_json, nullptr);
        knn_gt_ptr = result_knn.value();
        auto result_range = knowhere::BruteForce::RangeSearch<DataType>(base_ds, query_ds, base_json, nullptr);
        range_search_gt_ptr = result_range.value();
    }
    const auto rearrange_list = {true, false};
    const auto inline_pq_list = {0, -1, 10};
    const auto pq_cache_size_list = {0, 4096};
    const auto num_entry_points_list = {0, 100};
    const auto bitset_percentages = {0.05f, 0.20f, 0.40f, 0.60f, 0.80f, 0.9f};
    const auto bitset_thresholds = {0.9f};
    const auto l_search_dict = {128};
    const auto pq_read_page_cache_size_list = {0, 1048576};
    SECTION("Test search and range search") {
        for (const bool rearrange : rearrange_list) {
            for (const int inline_pq : inline_pq_list) {
                for (const int pq_cache_size : pq_cache_size_list) {
                    for (const int num_entry_points : num_entry_points_list) {
                        std::shared_ptr<milvus::FileManager> file_manager =
                            std::make_shared<milvus::LocalFileManager>();
                        auto diskann_index_pack = knowhere::Pack(file_manager);
                        knowhere::Json deserialize_json = knowhere::Json::parse(deserialize_gen().dump());
                        knowhere::BinarySet binset;
                        auto build_json = build_gen().dump();
                        knowhere::Json json = knowhere::Json::parse(build_json);
                        json["rearrange"] = rearrange;
                        json["inline_pq"] = inline_pq;
                        json["pq_cache_size"] = pq_cache_size;
                        json["num_entry_points"] = num_entry_points;
                        LOG_KNOWHERE_DEBUG_ << "========== build_json =================";
                        LOG_KNOWHERE_DEBUG_ << json.dump();
                        LOG_KNOWHERE_DEBUG_ << "===========================";
                        LOG_KNOWHERE_DEBUG_ << "========== deserialize_json =================";
                        LOG_KNOWHERE_DEBUG_ << deserialize_json.dump();
                        LOG_KNOWHERE_DEBUG_ << "===========================";

                        // build process
                        knowhere::DataSetPtr ds_ptr = nullptr;
                        auto diskann = knowhere::IndexFactory::Instance()
                                           .Create<DataType>(index_type, version, diskann_index_pack)
                                           .value();

                        diskann.Build(ds_ptr, json);
                        diskann.Serialize(binset);
                        // knn search;
                        diskann.Deserialize(binset, deserialize_json);

                        REQUIRE(diskann.HasRawData(metric_str) ==
                                knowhere::IndexStaticFaced<DataType>::HasRawData(index_type, version, json));

                        auto knn_search_json = knn_search_gen().dump();
                        knowhere::Json knn_json = knowhere::Json::parse(knn_search_json);

                        // knn search with bitset
                        std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                            GenerateBitsetWithRandomTbitsSet};
                        for (const int pq_read_page_cache_size : pq_read_page_cache_size_list) {
                            for (const int l_search : l_search_dict) {
                                knn_json["search_list_size"] = l_search;
                                knn_json["pq_read_page_cache_size"] = pq_read_page_cache_size;
                                std::cout << " Test parameters: "
                                          << "metric type: " << metric_str << " rearrange: " << rearrange
                                          << " node cache size: " << deserialize_json["search_cache_budget_gb"] << " Gb"
                                          << " inline_pq: " << inline_pq << " pq_cache_size: " << pq_cache_size
                                          << " pq_read_page_cache_size: " << pq_read_page_cache_size
                                          << " num_entry_points: " << num_entry_points << " vectors_beamwidth: 4"
                                          << " search_list_size: " << l_search << std::endl;
                                for (const float threshold : bitset_thresholds) {
                                    knn_json["filter_threshold"] = threshold;
                                    for (const float percentage : bitset_percentages) {
                                        for (const auto& gen_func : gen_bitset_funcs) {
                                            auto bitset_data = gen_func(kNumRows, percentage * kNumRows);
                                            knowhere::BitsetView bitset(bitset_data.data(), kNumRows);
                                            auto results = diskann.Search(query_ds, knn_json, bitset);
                                            auto gt = knowhere::BruteForce::Search<DataType>(base_ds, query_ds,
                                                                                             knn_json, bitset);
                                            float recall = GetKNNRecall(*gt.value(), *results.value());
                                            std::cout << " Test the map is " << percentage * 100
                                                      << "% full -  Recall :" << recall * 100
                                                      << "%; threshold: " << threshold << " l_search: " << l_search
                                                      << std::endl;
                                            if (percentage == 0.98f) {
                                                REQUIRE(recall >= 0.9f);
                                            } else {
                                                REQUIRE(recall >= AiSAQKnnRecall);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    fs::remove_all(kDir);
    fs::remove(kDir);
}

TEST_CASE("Test_AiSAQ_IndexNode", "[diskann]") {
    base_AiSAQ_search<knowhere::fp32>();
}

TEST_CASE("Test DiskANN Search Cancellation", "[diskann][cancellation]") {
    fs::remove_all(kDir);
    fs::remove(kDir);
    REQUIRE_NOTHROW(fs::create_directory(kDir));
    REQUIRE_NOTHROW(fs::create_directory(kL2IndexDir));

    auto version = GenTestVersionList();
    auto index_type = GENERATE(as<std::string>{}, "DISKANN", "AISAQ");

    auto build_gen = [&index_type]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        json["index_prefix"] = kL2IndexPrefix;
        json["data_path"] = kRawDataPath;
        json["max_degree"] = 32;
        json["search_list_size"] = 128;
        json["pq_code_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        json["build_dram_budget_gb"] = 32.0;
        if (index_type == "AISAQ") {
            json["rearrange"] = true;
            json["inline_pq"] = 0;
            json["pq_cache_size"] = 0;
            json["num_entry_points"] = 100;
        }
        return json;
    };

    auto deserialize_gen = [&index_type]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        json["index_prefix"] = kL2IndexPrefix;
        json["search_cache_budget_gb"] = sizeof(float) * kDim * kNumRows * 0.125 / (1024 * 1024 * 1024);
        if (index_type == "AISAQ") {
            json["pq_cache_size"] = 0;
        }
        return json;
    };

    auto search_gen = [&index_type]() {
        knowhere::Json json;
        json["dim"] = kDim;
        json["metric_type"] = knowhere::metric::L2;
        json["k"] = kK;
        json["index_prefix"] = kL2IndexPrefix;
        json["search_list_size"] = defaultSearchListSize;
        json["beamwidth"] = 8;
        if (index_type == "AISAQ") {
            json["vectors_beamwidth"] = 4;
        }
        return json;
    };

    // Prepare data and build index
    auto base_ds = GenDataSet(kNumRows, kDim, 30);
    auto query_ds = GenDataSet(kNumQueries, kDim, 42);
    auto base_ptr = static_cast<const float*>(base_ds->GetTensor());
    WriteRawDataToDisk<float>(kRawDataPath, base_ptr, kNumRows, kDim);

    std::shared_ptr<milvus::FileManager> file_manager = std::make_shared<milvus::LocalFileManager>();
    auto diskann_index_pack = knowhere::Pack(file_manager);
    knowhere::BinarySet binset;

    // Build index
    {
        knowhere::DataSetPtr ds_ptr = nullptr;
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Build(ds_ptr, build_gen());
        diskann.Serialize(binset);
    }

    SECTION("Test Search with cancellation from another thread") {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_gen());

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        std::atomic<bool> search_started{false};
        std::atomic<bool> search_finished{false};

        std::thread search_thread([&]() {
            search_started = true;
            auto results = diskann.Search(query_ds, search_gen(), nullptr, &op_context);
            search_finished = true;
            (void)results;
        });

        while (!search_started) {
            std::this_thread::yield();
        }

        cs.requestCancellation();
        search_thread.join();

        REQUIRE(search_finished);
    }

    SECTION("Test Search with pre-cancelled context should return error") {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_gen());

        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());

        cs.requestCancellation();
        bool is_cancelled = op_context.cancellation_token.isCancellationRequested();
        REQUIRE(is_cancelled);

        auto results = diskann.Search(query_ds, search_gen(), nullptr, &op_context);
        REQUIRE(!results.has_value());
        // DISKANN returns diskann_inner_error, AISAQ returns aisaq_error
        auto expected_error =
            (index_type == "AISAQ") ? knowhere::Status::aisaq_error : knowhere::Status::diskann_inner_error;
        REQUIRE((results.error() == expected_error || results.error() == knowhere::Status::cardinal_inner_error));
    }

    SECTION("Test Search without cancellation should succeed") {
        auto diskann =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, diskann_index_pack).value();
        diskann.Deserialize(binset, deserialize_gen());

        // Search without OpContext should succeed
        auto results = diskann.Search(query_ds, search_gen(), nullptr);
        REQUIRE(results.has_value());

        // Search with non-cancelled OpContext should also succeed∏
        folly::CancellationSource cs;
        milvus::OpContext op_context(cs.getToken());
        auto results2 = diskann.Search(query_ds, search_gen(), nullptr, &op_context);
        REQUIRE(results2.has_value());
    }

    fs::remove_all(kDir);
    fs::remove(kDir);
}
