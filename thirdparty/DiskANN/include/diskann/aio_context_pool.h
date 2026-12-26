#pragma once

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>
#include <thread>
#include <chrono>
#include <libaio.h>
#include <condition_variable>
#include "utils.h"
#include "concurrent_queue.h"
#include "aux_utils.h"
#include "diskann/ann_exception.h"
#include "diskann/defaults.h"
#include <iostream>
#include <fstream>
#include <string>

constexpr size_t default_max_nr = 65536;
constexpr size_t default_max_events = diskann::defaults::MAX_N_SECTOR_READS / 2;
constexpr size_t default_pool_size = default_max_nr / default_max_events;

struct AioInfo {
    long aio_nr = 0;
    long aio_max_nr = 0;
};

static AioInfo readAioInfo() {
    AioInfo info{0, 0};

    std::ifstream nrFile("/proc/sys/fs/aio-nr");
    std::ifstream maxFile("/proc/sys/fs/aio-max-nr");

    if (!nrFile.is_open()) {
        throw std::runtime_error("Failed to open /proc/sys/fs/aio-nr");
    }
    if (!maxFile.is_open()) {
        throw std::runtime_error("Failed to open /proc/sys/fs/aio-max-nr");
    }

    nrFile >> info.aio_nr;
    maxFile >> info.aio_max_nr;

    return info;
}

class AioContextPool {
 public:
  AioContextPool(const AioContextPool&) = delete;

  AioContextPool& operator=(const AioContextPool&) = delete;

  AioContextPool(AioContextPool&&) noexcept = delete;

  AioContextPool& operator==(AioContextPool&&) noexcept = delete;

  size_t max_events_per_ctx() {
    return max_events_;
  }

  // A failed completion syscall leaves the number of pending reads unknown.
  // Retire the exclusive borrower before its buffers can be released. Neither
  // waiting for kernel I/O nor creating a replacement holds the queue lock.
  void discard(io_context_t &ctx) {
    if (!ctx)
      return;
    auto old = ctx;
    ctx = nullptr;
    {
      std::scoped_lock lk(ctx_mtx_);
      auto it = std::find(ctx_bak_.begin(), ctx_bak_.end(), old);
      assert(it != ctx_bak_.end());
      ctx_bak_.erase(it);
      ++replacing_;
    }
    while (destroy_(old) == -EINTR) {
    }
    {
      std::scoped_lock lk(ctx_mtx_);
      --replacing_;
    }
    // A future borrower can recreate the missing slot. A temporary
    // system-wide quota shortage must never shut down this process's pool.
    ctx_cv_.notify_all();
  }

  void push(io_context_t ctx) {
    if (!ctx)
      return;
    {
      std::scoped_lock lk(ctx_mtx_);
      ctx_q_.push_back(ctx);
    }
    ctx_cv_.notify_one();
  }

  // Only cache workers opt in. A foreground thread may own the last
  // context while it is stopping that worker, including during destruction.
  class CancellableWait {
   public:
    explicit CancellableWait(const std::atomic<bool> &cancelled) : previous_(cancelled_) {
      cancelled_ = &cancelled;
    }
    ~CancellableWait() { cancelled_ = previous_; }
    CancellableWait(const CancellableWait &) = delete;
    CancellableWait &operator=(const CancellableWait &) = delete;

   private:
    const std::atomic<bool> *previous_;
  };

  void wake_waiters() {
    // Synchronize with the check before wait() so a stop cannot be missed.
    std::lock_guard<std::mutex> lock(ctx_mtx_);
    ctx_cv_.notify_all();
  }

  io_context_t pop(bool wait = true) {
    std::unique_lock lk(ctx_mtx_);
    while (ctx_q_.empty() && !stop_) {
      if (cancelled_ && cancelled_->load())
        throw diskann::ANNException("Cache read cancelled", -1);
      if (ctx_bak_.size() + replacing_ < num_ctx_) {
        ++replacing_;
        lk.unlock();
        auto replacement = create_context();
        lk.lock();
        --replacing_;
        if (replacement) {
          ctx_bak_.push_back(replacement);
          ctx_q_.push_back(replacement);
          if (ctx_bak_.size() + replacing_ < num_ctx_)
            ctx_cv_.notify_one();
          break;
        }
        if (!ctx_q_.empty() || stop_)
          break;
        if (ctx_bak_.empty()) {
          ctx_cv_.notify_all();
          throw diskann::ANNException("Cannot replace AIO context", -1);
        }
        // Other contexts are checked out. Wait for a return instead of
        // repeatedly calling io_setup under sustained quota pressure.
      }
      if (!wait)
        return nullptr;
      // create_context may have released the lock during cancellation.
      if (cancelled_ && cancelled_->load())
        throw diskann::ANNException("Cache read cancelled", -1);
      ctx_cv_.wait(lk);
    }
    if (stop_)
      throw diskann::ANNException("No available AIO contexts", -1);
    // A returned or newly created handle can race with a stop. Keep it
    // queued and pass the wakeup on to another borrower in that case.
    if (cancelled_ && cancelled_->load()) {
      ctx_cv_.notify_one();
      throw diskann::ANNException("Cache read cancelled", -1);
    }
    auto ret = ctx_q_.back();
    ctx_q_.pop_back();
    return ret;
  }

  static bool InitGlobalAioPool(size_t num_ctx, size_t max_events) {
    if (num_ctx <= 0) {
      LOG(ERROR) << "num_ctx should be bigger than 0";
      return false;
    }
    if (max_events == 0 || max_events > default_max_events) {
      LOG(ERROR) << "max_events " << max_events << " should not be larger than " << default_max_events;
      return false;
    }
    std::scoped_lock lk(global_aio_pool_mut);
    if (global_aio_pool_size == 0) {
      global_aio_pool_size = num_ctx;
      global_aio_max_events = max_events;
    } else {
      LOG(WARNING) << "Global AioContextPool already initialized with "
                   << global_aio_pool_size << " contexts";
    }
    return true;
  }

  static std::shared_ptr<AioContextPool> GetGlobalAioPool() {
    static auto pool = [] {
      std::scoped_lock lk(global_aio_pool_mut);
      if (global_aio_pool_size == 0) {
        global_aio_pool_size = default_pool_size;
        global_aio_max_events = default_max_events;
      }
      auto max_events = global_aio_max_events;
      const auto info = readAioInfo();
      const size_t available = std::max(0L, info.aio_max_nr - info.aio_nr);
      if (available == 0)
        throw diskann::ANNException("Insufficient AIO quota", -1);
      max_events = std::min(max_events, std::max<size_t>(1, available / global_aio_pool_size));
      return std::shared_ptr<AioContextPool>(
          new AioContextPool(global_aio_pool_size, max_events));
    }();
    return pool;
  }

  ~AioContextPool() {
    {
      std::scoped_lock lk(ctx_mtx_);
      stop_ = true;
    }
    for (auto ctx : ctx_bak_) {
      destroy_(ctx);
    }
    ctx_cv_.notify_all();
  }

 private:
  inline static thread_local const std::atomic<bool> *cancelled_ = nullptr;
  friend struct AioContextPoolTest;
  decltype(&io_setup) setup_;
  decltype(&io_destroy) destroy_;
  std::vector<io_context_t> ctx_bak_;
  std::vector<io_context_t> ctx_q_;
  std::mutex                ctx_mtx_;
  std::condition_variable   ctx_cv_;
  bool                      stop_ = false;
  size_t                    replacing_ = 0;
  size_t                    num_ctx_;
  size_t                    max_events_;
  inline static size_t           global_aio_pool_size = 0;
  inline static size_t           global_aio_max_events = 0;
  inline static std::mutex       global_aio_pool_mut;

  io_context_t create_context() const {
    for (int attempt = 0; attempt < 3; ++attempt) {
      io_context_t ctx = nullptr;
      int rc;
      do {
        rc = setup_(max_events_, &ctx);
      } while (rc == -EINTR);
      if (rc == 0)
        return ctx;
      if (rc != -EAGAIN)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return nullptr;
  }

  AioContextPool(size_t num_ctx, size_t max_events,
                 decltype(&io_setup) setup = io_setup,
                 decltype(&io_destroy) destroy = io_destroy)
      : setup_(setup), destroy_(destroy), num_ctx_(num_ctx), max_events_(max_events) {
    // No allocations when a scope guard returns a handle.
    ctx_bak_.reserve(num_ctx_);
    ctx_q_.reserve(num_ctx_);
    for (size_t i = 0; i < num_ctx_; ++i) {
      auto ctx = create_context();
      if (!ctx)
        break;
      ctx_q_.push_back(ctx);
      ctx_bak_.push_back(ctx);
    }
    if (ctx_q_.empty())
      throw diskann::ANNException("Cannot initialize AIO context pool", -1);
  }
};
