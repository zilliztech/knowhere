//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.
#ifndef KNOWHERE_KNOWHERE_H
#define KNOWHERE_KNOWHERE_H
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <utility>
#include <vector>

#include "io/memory_io.h"
#include "knowhere/bitsetview.h"
#include "knowhere/utils.h"
namespace knowhere {
// add() is safe to call concurrently; contains() must not run concurrently with add().
template <typename T>
class BloomFilter {
 public:
    explicit BloomFilter(size_t expected_elements, double false_positive_prob)
        : n(expected_elements), p(false_positive_prob) {
        const double ln2 = std::log(2.0);
        const double n_d = static_cast<double>(std::max<size_t>(n, 1));
        m = std::max<size_t>(static_cast<size_t>(-(n_d * std::log(p)) / (ln2 * ln2)), 1);
        k = std::max(static_cast<int>(std::round(static_cast<double>(m) / n_d * ln2)), 1);
        bits.resize((m + 63) / 64, 0);
    }

    void
    add(const T& element) {
        auto [h1, h2] = hash(element);
        // atomic RMWs serialize cache misses, so fetch all probed words first
        for (int i = 0; i < k; ++i) {
            __builtin_prefetch(&bits[reduce(h1 + i * h2) / 64], 1);
        }
        for (int i = 0; i < k; ++i, h1 += h2) {
            size_t pos = reduce(h1);
            std::atomic_ref<uint64_t> word(bits[pos / 64]);
            const uint64_t mask = uint64_t{1} << (pos % 64);
            if (!(word.load(std::memory_order_relaxed) & mask)) {
                word.fetch_or(mask, std::memory_order_relaxed);
            }
        }
    }

    bool
    contains(const T& element) const {
        auto [h1, h2] = hash(element);
        for (int i = 0; i < k; ++i, h1 += h2) {
            size_t pos = reduce(h1);
            if (!((bits[pos / 64] >> (pos % 64)) & 1)) {
                return false;
            }
        }
        return true;
    }

    void
    save(MemoryIOWriter& writer) const {
        writeBinaryPOD(writer, m);
        writeBinaryPOD(writer, k);
        writeBinaryPOD(writer, n);
        writeBinaryPOD(writer, p);
        auto bytes_num = (m + 8 - 1) / 8;
        std::vector<char> buffer(bytes_num, 0);
        for (size_t i = 0; i < m; ++i) {
            if ((bits[i / 64] >> (i % 64)) & 1) {
                buffer[i / 8] |= (1 << (i % 8));
            }
        }
        writer.write(buffer.data(), buffer.size());
    }

    void
    load(MemoryIOReader& reader) {
        readBinaryPOD(reader, m);
        readBinaryPOD(reader, k);
        readBinaryPOD(reader, n);
        readBinaryPOD(reader, p);
        bits.assign((m + 63) / 64, 0);
        auto bytes_num = (m + 8 - 1) / 8;
        std::vector<char> buffer(bytes_num);
        reader.read(buffer.data(), bytes_num);
        for (size_t i = 0; i < m; ++i) {
            if ((buffer[i / 8] >> (i % 8)) & 1) {
                bits[i / 64] |= uint64_t{1} << (i % 64);
            }
        }
    }
    size_t
    size() const {
        return n;
    }
    double
    false_positive_rate() const {
        return p;
    }
    size_t
    memory_usage() const {
        return m / 8;
    }

 private:
    std::vector<uint64_t> bits;
    size_t n = 0;
    double p = 0.0;
    size_t m = 0;
    int k = 0;

    static uint64_t
    mix(uint64_t x) {
        // splitmix64 finalizer
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // maps a 64-bit hash to [0, m) with a multiply instead of a division
    size_t
    reduce(uint64_t h) const {
        return static_cast<size_t>((static_cast<unsigned __int128>(h) * m) >> 64);
    }

    // Kirsch-Mitzenmacher double hashing: probe i is at reduce(h1 + i * h2).
    static std::pair<uint64_t, uint64_t>
    hash(const T& element) {
        const uint64_t h = std::hash<T>{}(element);
        return {mix(h), mix(h + 0x9e3779b97f4a7c15ULL) | 1};
    }
};
}  // namespace knowhere
#endif
