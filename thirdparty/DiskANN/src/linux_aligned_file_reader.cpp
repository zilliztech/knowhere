// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "diskann/linux_aligned_file_reader.h"
#include <libaio.h>

#include <cassert>
#include <span>
#include <vector>
#include <cstdio>
#include <iostream>
#include <sstream>
#include "tsl/robin_map.h"
#include "diskann/utils.h"

namespace {
  static constexpr uint64_t n_retries = 10;

  typedef struct io_event io_event_t;
  typedef struct iocb     iocb_t;

  // Once a read has been submitted, its destination cannot be released or
  // borrowed by another index until the entire batch has completed.
  void finish_reads(io_context_t &ctx, size_t count) {
    // Do not allocate after submission. The pool caps batches at this size.
    io_event_t events[default_max_events];
    size_t done = 0;
    while (done < count) {
      const auto left = count - done;
      const int ret = io_getevents(ctx, left, left, events + done, nullptr);
      if (ret == -EINTR)
        continue;
      if (ret <= 0) {
        AioContextPool::GetGlobalAioPool()->discard(ctx);
        throw diskann::ANNException(
            std::string("io_getevents failed: ") + strerror(-ret), -ret);
      }
      done += ret;
    }
    for (size_t i = 0; i < count; ++i) {
      const auto &event = events[i];
      const auto expected = reinterpret_cast<uintptr_t>(event.data);
      if (event.res2 != 0 || event.res != expected) {
        std::stringstream err;
        err << "DiskANN sector read returned " << static_cast<int64_t>(event.res)
            << " bytes, expected " << expected << ", res2 " << event.res2;
        throw diskann::ANNException(err.str(), -1);
      }
    }
  }

  void submit_reads(io_context_t &ctx, int fd,
                    std::span<const AlignedRead> requests) {
    std::vector<iocb_t> cb(requests.size());
    std::vector<iocb_t *> cbs(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
      const auto &req = requests[i];
      assert(IS_ALIGNED(req.len, 512));
      assert(IS_ALIGNED(req.offset, 512));
      assert(IS_ALIGNED(req.buf, 512));
      io_prep_pread(&cb[i], fd, req.buf, req.len, req.offset);
      // Events may be out of order and the iocb array is local to this call.
      cb[i].data = reinterpret_cast<void *>(req.len);
      cbs[i] = &cb[i];
    }

    size_t submitted = 0, retries = 0;
    while (submitted < requests.size()) {
      int ret = io_submit(ctx, requests.size() - submitted,
                          cbs.data() + submitted);
      if (ret == -EINTR)
        continue;
      if (ret >= 0)
        submitted += ret;
      if (ret < 0 || (submitted < requests.size() && ++retries > n_retries)) {
        finish_reads(ctx, submitted);
        const auto error = ret < 0 ? -ret : EAGAIN;
        throw diskann::ANNException(
            std::string("io_submit failed: ") + strerror(error), error);
      }
    }
  }
}  // namespace

LinuxAlignedFileReader::LinuxAlignedFileReader() {
  this->file_desc = -1;
  this->ctx_pool_ = AioContextPool::GetGlobalAioPool();
}

LinuxAlignedFileReader::~LinuxAlignedFileReader() {
  int64_t ret;
  // check to make sure file_desc is closed
  ret = ::fcntl(this->file_desc, F_GETFD);
  if (ret == -1) {
    if (errno != EBADF) {
      std::cerr << "close() not called" << std::endl;
      // close file desc
      ret = ::close(this->file_desc);
      // error checks
      if (ret == -1) {
        std::cerr << "close() failed; returned " << ret << ", errno=" << errno
                  << ":" << ::strerror(errno) << std::endl;
      }
    }
  }
}

void LinuxAlignedFileReader::open(const std::string &fname) {
  int flags = O_DIRECT | O_RDONLY | O_LARGEFILE;
  this->file_desc = ::open(fname.c_str(), flags);
  // error checks
  assert(this->file_desc != -1);
  LOG_KNOWHERE_DEBUG_ << "Opened file : " << fname;
  file_name = fname;
}

void LinuxAlignedFileReader::close() {
  //  int64_t ret;

  // check to make sure file_desc is closed
  ::fcntl(this->file_desc, F_GETFD);
  //  assert(ret != -1);

  ::close(this->file_desc);
  //  assert(ret != -1);
}

void LinuxAlignedFileReader::read(std::vector<AlignedRead> &read_reqs,
                                  io_context_t &ctx, bool async) {
  if (async == true) {
    diskann::cout << "Async currently not supported in linux." << std::endl;
  }
  assert(this->file_desc != -1);

  std::span<const AlignedRead> remaining(read_reqs);
  while (!remaining.empty()) {
    auto n = std::min(remaining.size(), ctx_pool_->max_events_per_ctx());
    submit_reads(ctx, file_desc, remaining.first(n));
    finish_reads(ctx, n);
    remaining = remaining.subspan(n);
  }
}

void LinuxAlignedFileReader::submit_req(io_context_t             &ctx,
                                        std::vector<AlignedRead> &read_reqs) {
  const auto maxnr = this->ctx_pool_->max_events_per_ctx();
  if (read_reqs.size() > maxnr) {
    std::stringstream err;
    err << "Async does not support number of read requests ("
        << read_reqs.size() << ") exceeds max number of events per context ("
        << maxnr << ")";
    throw diskann::ANNException(err.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
  }
  submit_reads(ctx, file_desc, read_reqs);
}

void LinuxAlignedFileReader::get_submitted_req(io_context_t &ctx, size_t n_ops) {
  if (n_ops > this->ctx_pool_->max_events_per_ctx()) {
    std::stringstream err;
    err << "Async does not support getting number of read requests (" << n_ops
        << ") exceeds max number of events per context ("
        << this->ctx_pool_->max_events_per_ctx() << ")";
    throw diskann::ANNException(err.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
  }

  finish_reads(ctx, n_ops);
}
