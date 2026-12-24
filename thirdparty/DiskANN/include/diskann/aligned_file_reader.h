// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#define MAX_IO_DEPTH 128

#include <vector>
#include <atomic>
#include <fcntl.h>
#include <libaio.h>
#include <unistd.h>

#include <malloc.h>
#include <cstdio>
#include <mutex>
#include <thread>
#include "tsl/robin_map.h"
#include "ann_exception.h"
#include "utils.h"

typedef io_context_t IOContext;

// NOTE :: all 3 fields must be 512-aligned
struct AlignedRead {
  uint64_t offset;  // where to read from
  uint64_t len;     // how much to read
  void*    buf;     // where to read into

  AlignedRead() : offset(0), len(0), buf(nullptr) {
  }

  AlignedRead(uint64_t offset, uint64_t len, void* buf)
      : offset(offset), len(len), buf(buf) {
    assert(IS_512_ALIGNED(offset));
    assert(IS_512_ALIGNED(len));
    assert(IS_512_ALIGNED(buf));
    // assert(malloc_usable_size(buf) >= len);
  }
};

class AlignedFileReader {
 protected:
  tsl::robin_map<std::thread::id, IOContext> ctx_map;
  std::mutex                                 ctx_mut;

 public:
  virtual ~AlignedFileReader(){};

  virtual IOContext get_ctx() = 0;
  // Synchronous callbacks must not wait for the outer query's own handle.
  virtual IOContext try_get_ctx() { return nullptr; }

  virtual void put_ctx(IOContext) = 0;
  virtual void wake_waiters() {}

  // Graph, iterator and AiSAQ reads share a pool. A synchronous callback
  // must never wait on a context held by its caller on the same thread.
  class ScopedContext {
   public:
    explicit ScopedContext(AlignedFileReader &reader)
        : reader_(reader), ctx_(depth_ ? reader.try_get_ctx() : reader.get_ctx()) {
      if (!ctx_)
        throw diskann::ANNException("No spare AIO context for nested read", -1);
      ++depth_;
    }
    ScopedContext(const ScopedContext &) = delete;
    ScopedContext &operator=(const ScopedContext &) = delete;
    ~ScopedContext() {
      if (ctx_)
        reader_.put_ctx(ctx_);
      --depth_;
    }
    IOContext &get() { return ctx_; }

   private:
    AlignedFileReader &reader_;
    IOContext ctx_;
    inline static thread_local unsigned depth_ = 0;
  };

  // Open & close ops
  // Blocking calls
  virtual void open(const std::string& fname) = 0;
  virtual void close() = 0;

  // process batch of aligned requests in parallel
  // NOTE :: blocking call
  virtual void read(std::vector<AlignedRead>& read_reqs, IOContext& ctx,
                    bool async = false) = 0;

  // async reads
  virtual void get_submitted_req(io_context_t &ctx, size_t n_ops) = 0;
  virtual void submit_req( io_context_t &ctx, std::vector<AlignedRead> &read_reqs) = 0;
};
