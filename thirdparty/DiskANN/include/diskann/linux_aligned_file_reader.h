// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include "aligned_file_reader.h"
#include "aio_context_pool.h"

class LinuxAlignedFileReader : public AlignedFileReader {
 private:
  uint64_t     file_sz;
  FileHandle   file_desc;
  io_context_t bad_ctx = (io_context_t) -1;
  std::shared_ptr<AioContextPool> ctx_pool_;
  std::string file_name;
 public:
  LinuxAlignedFileReader();
  ~LinuxAlignedFileReader();

  io_context_t get_ctx() override {
    return ctx_pool_->pop();
  }

  io_context_t try_get_ctx() override {
    return ctx_pool_->pop(false);
  }

  void wake_waiters() override {
    ctx_pool_->wake_waiters();
  }

  void put_ctx(io_context_t ctx) override {
    ctx_pool_->push(ctx);
  }

  // Open & close ops
  // Blocking calls
  void open(const std::string &fname) override;
  void close() override;

  // process batch of aligned requests in parallel
  // NOTE :: blocking call
  void read(std::vector<AlignedRead> &read_reqs, IOContext &ctx,
            bool async = false) override;

  // async reads
  void get_submitted_req (io_context_t &ctx, size_t n_ops) override;
  void submit_req(io_context_t &ctx, std::vector<AlignedRead> &read_reqs) override;
};
