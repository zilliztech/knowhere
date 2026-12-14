// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace knowhere::test {

// Apple's std::latch requires macOS 11. These tests also target macOS 10.15.
class CountdownLatch {
 public:
    explicit CountdownLatch(std::size_t count) : remaining_(count) {
    }

    void
    count_down() {
        std::lock_guard lock(mutex_);
        if (--remaining_ == 0) {
            ready_.notify_all();
        }
    }

    void
    wait() {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return remaining_ == 0; });
    }

    void
    arrive_and_wait() {
        count_down();
        wait();
    }

 private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::size_t remaining_;
};

}  // namespace knowhere::test
