// Lightweight C++20 thread pool and parallel loop primitives replacing OpenMP.
// Each worker owns a dedicated cache-line-aligned slot so shrinking/growing active worker counts never races with
// idle workers. Workers spin briefly before parking to keep wake-up latency low, nested regions run inline to prevent
// deadlocks and oversubscription, and worker exceptions propagate back to the caller. Forked children start with a
// fresh pool, because worker threads do not survive fork().
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define TQ_HAVE_ATFORK 1
#endif

namespace tq::tieredq_detail {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

inline size_t env_default_threads() {
  for (const char* name : {"TIEREDQ_NUM_THREADS", "OMP_NUM_THREADS"}) {
    const char* value = std::getenv(name);
    if (!value || !*value) continue;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end != value && parsed > 0) return size_t(parsed);
  }
  const unsigned hw = std::thread::hardware_concurrency();
  return hw > 0 ? size_t(hw) : 1;
}

inline std::atomic<size_t>& configured_thread_count() {
  static std::atomic<size_t> count{0};
  return count;
}

inline bool& thread_in_parallel() {
  static thread_local bool active = false;
  return active;
}

inline bool in_parallel() noexcept { return thread_in_parallel(); }

inline size_t max_threads() {
  const size_t configured = configured_thread_count().load(std::memory_order_relaxed);
  if (configured > 0) return configured;
  static const size_t fallback = env_default_threads();
  return fallback;
}

inline void set_max_threads(size_t threads) {
  configured_thread_count().store(threads, std::memory_order_relaxed);
}

class ScopedParallelFlag {
 public:
  ScopedParallelFlag() : previous_(thread_in_parallel()) { thread_in_parallel() = true; }
  ~ScopedParallelFlag() { thread_in_parallel() = previous_; }
  ScopedParallelFlag(const ScopedParallelFlag&) = delete;
  ScopedParallelFlag& operator=(const ScopedParallelFlag&) = delete;
 private:
  bool previous_;
};

class ScopedNumThreads {
 public:
  explicit ScopedNumThreads(size_t threads)
      : previous_(configured_thread_count().exchange(threads, std::memory_order_relaxed)) {}
  ~ScopedNumThreads() { configured_thread_count().store(previous_, std::memory_order_relaxed); }
  ScopedNumThreads(const ScopedNumThreads&) = delete;
  ScopedNumThreads& operator=(const ScopedNumThreads&) = delete;
 private:
  size_t previous_;
};

class ThreadPool {
 public:
  static ThreadPool& instance() { return *owner(); }

  ~ThreadPool() {
    std::lock_guard<std::mutex> lock(dispatch_mutex_);
    stop_.store(true, std::memory_order_seq_cst);
    for (auto& slot : slots_) {
      std::lock_guard<std::mutex> wl(slot->wake_mutex);
      slot->wake_cv.notify_one();
    }
    for (auto& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  template <class Fn>
  void run(size_t workers, Fn&& fn) {
    if (workers <= 1 || in_parallel()) {
      const ScopedParallelFlag flag;
      fn(size_t(0), size_t(1));
      return;
    }
    std::unique_lock<std::mutex> lock(dispatch_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      // Another external caller already owns the pool: run inline to avoid blocking or oversubscription.
      const ScopedParallelFlag flag;
      fn(size_t(0), size_t(1));
      return;
    }
    const size_t bg = workers - 1;
    ensure_workers(bg);

    auto invoke = [](void* ctx, size_t wid, size_t total) { (*static_cast<Fn*>(ctx))(wid, total); };
    first_exception_ = nullptr;
    remaining_.store(bg, std::memory_order_relaxed);
    caller_waiting_.store(false, std::memory_order_relaxed);

    for (size_t i = 0; i < bg; ++i) {
      WorkerSlot& slot = *slots_[i];
      slot.fn = invoke;
      slot.ctx = static_cast<void*>(&fn);
      slot.total = workers;
      slot.epoch.fetch_add(1, std::memory_order_seq_cst);
      if (slot.sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> wl(slot.wake_mutex);
        slot.wake_cv.notify_one();
      }
    }

    {
      const ScopedParallelFlag flag;
      try {
        fn(size_t(0), workers);
      } catch (...) {
        capture_exception();
      }
    }

    constexpr unsigned wait_spins = 512;
    for (unsigned spin = 0; spin < wait_spins && remaining_.load(std::memory_order_acquire) > 0; ++spin) {
      cpu_relax();
    }
    if (remaining_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> dl(done_mutex_);
      caller_waiting_.store(true, std::memory_order_seq_cst);
      done_cv_.wait(dl, [&] { return remaining_.load(std::memory_order_seq_cst) == 0; });
      caller_waiting_.store(false, std::memory_order_relaxed);
    }

    std::exception_ptr ex = first_exception_;
    first_exception_ = nullptr;
    lock.unlock();
    if (ex) std::rethrow_exception(ex);
  }

 private:
  struct alignas(64) WorkerSlot {
    void (*fn)(void*, size_t, size_t) = nullptr;
    void* ctx = nullptr;
    size_t total = 1;
    std::atomic<uint64_t> epoch{0};
    std::atomic<bool> sleeping{false};
    std::mutex wake_mutex;
    std::condition_variable wake_cv;
  };

  static std::unique_ptr<ThreadPool>& owner() {
    static std::unique_ptr<ThreadPool> pool = [] {
#ifdef TQ_HAVE_ATFORK
      pthread_atfork(nullptr, nullptr, &replace_after_fork);
#endif
      return std::unique_ptr<ThreadPool>(new ThreadPool);
    }();
    return pool;
  }

  // The parent's pool is leaked in the child: its threads are gone and its mutexes may be held.
  static void replace_after_fork() {
    static_cast<void>(owner().release());
    owner().reset(new ThreadPool);
  }

  ThreadPool() = default;
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  void ensure_workers(size_t needed) {
    while (workers_.size() < needed) {
      const size_t worker_id = workers_.size() + 1;
      auto slot = std::make_unique<WorkerSlot>();
      WorkerSlot* raw = slot.get();
      slots_.push_back(std::move(slot));
      workers_.emplace_back([this, worker_id, raw] { worker_loop(worker_id, *raw); });
    }
  }

  void capture_exception() {
    std::lock_guard<std::mutex> lock(exception_mutex_);
    if (!first_exception_) first_exception_ = std::current_exception();
  }

  void worker_loop(size_t worker_id, WorkerSlot& slot) {
    // Skylake+ PAUSE is ~140 cycles: 1024 spins (~60 us) keeps tight batches hot without prolonged 1q burn.
    constexpr unsigned spin_limit = 1024;
    uint64_t seen_epoch = 0;
    while (true) {
      uint64_t current = slot.epoch.load(std::memory_order_acquire);
      if (current == seen_epoch) {
        for (unsigned spin = 0; spin < spin_limit; ++spin) {
          cpu_relax();
          current = slot.epoch.load(std::memory_order_acquire);
          if (current != seen_epoch || stop_.load(std::memory_order_acquire)) break;
        }
      }
      if (stop_.load(std::memory_order_acquire)) return;
      if (current == seen_epoch) {
        std::unique_lock<std::mutex> wl(slot.wake_mutex);
        slot.sleeping.store(true, std::memory_order_seq_cst);
        slot.wake_cv.wait(wl, [&] {
          return stop_.load(std::memory_order_seq_cst) ||
                 slot.epoch.load(std::memory_order_seq_cst) != seen_epoch;
        });
        slot.sleeping.store(false, std::memory_order_relaxed);
        if (stop_.load(std::memory_order_acquire)) return;
        current = slot.epoch.load(std::memory_order_acquire);
      }
      seen_epoch = current;

      void (*fn)(void*, size_t, size_t) = slot.fn;
      void* ctx = slot.ctx;
      const size_t total = slot.total;
      {
        const ScopedParallelFlag flag;
        try {
          fn(ctx, worker_id, total);
        } catch (...) {
          capture_exception();
        }
      }
      if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
        if (caller_waiting_.load(std::memory_order_seq_cst)) {
          std::lock_guard<std::mutex> dl(done_mutex_);
          done_cv_.notify_one();
        }
      }
    }
  }

  std::mutex dispatch_mutex_;
  std::vector<std::unique_ptr<WorkerSlot>> slots_;
  std::vector<std::thread> workers_;

  alignas(64) std::atomic<size_t> remaining_{0};
  alignas(64) std::atomic<bool> caller_waiting_{false};
  alignas(64) std::atomic<bool> stop_{false};

  std::mutex done_mutex_;
  std::condition_variable done_cv_;
  std::mutex exception_mutex_;
  std::exception_ptr first_exception_;
};

// Choose worker count for `items` units of work, respecting `max_workers` (0: max_threads()).
inline size_t choose_workers(size_t items, size_t max_workers = 0) {
  if (items <= 1 || in_parallel()) return 1;
  const size_t limit = max_workers > 0 ? std::min(max_workers, max_threads()) : max_threads();
  return std::max<size_t>(1, std::min(items, limit));
}

// Run fn(worker_id) on up to `workers` threads. Only worker 0 is guaranteed to run (nested regions and a busy pool run
// inline), so fn must claim work from a shared counter. To split work by index, use parallel_for or its variants.
template <class Fn>
void parallel_workers(size_t workers, Fn&& fn) {
  const size_t actual = choose_workers(workers, workers);
  ThreadPool::instance().run(actual, [&](size_t wid, size_t) { fn(wid); });
}

// Static contiguous partitioning over [0, count): calls fn(begin, end, worker_id) once per worker.
template <class Fn>
void parallel_for_chunks(size_t count, Fn&& fn, size_t max_workers = 0) {
  if (!count) return;
  const size_t workers = choose_workers(count, max_workers);
  if (workers <= 1) {
    const ScopedParallelFlag flag;
    fn(size_t(0), count, size_t(0));
    return;
  }
  ThreadPool::instance().run(workers, [&](size_t wid, size_t total) {
    const size_t begin = (count * wid) / total;
    const size_t end = (count * (wid + 1)) / total;
    if (begin < end) fn(begin, end, wid);
  });
}

// Static partitioning over [0, count): calls fn(i) for each i in [0, count).
template <class Fn>
void parallel_for(size_t count, Fn&& fn, size_t max_workers = 0) {
  if (!count) return;
  const size_t workers = choose_workers(count, max_workers);
  if (workers <= 1) {
    const ScopedParallelFlag flag;
    for (size_t i = 0; i < count; ++i) fn(i);
    return;
  }
  ThreadPool::instance().run(workers, [&](size_t wid, size_t total) {
    const size_t begin = (count * wid) / total;
    const size_t end = (count * (wid + 1)) / total;
    for (size_t i = begin; i < end; ++i) fn(i);
  });
}

// Dynamic scheduling over [0, count) in batches of `chunk`: calls fn(i).
template <class Fn>
void parallel_for_dynamic(size_t count, size_t chunk, Fn&& fn, size_t max_workers = 0) {
  if (!count) return;
  const size_t step = std::max<size_t>(1, chunk);
  const size_t tasks = (count + step - 1) / step;
  const size_t workers = choose_workers(tasks, max_workers);
  if (workers <= 1) {
    const ScopedParallelFlag flag;
    for (size_t i = 0; i < count; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  ThreadPool::instance().run(workers, [&](size_t, size_t) {
    while (true) {
      const size_t begin = next.fetch_add(step, std::memory_order_relaxed);
      if (begin >= count) break;
      const size_t end = std::min(count, begin + step);
      for (size_t i = begin; i < end; ++i) fn(i);
    }
  });
}

}  // namespace tq::tieredq_detail
