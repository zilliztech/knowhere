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

// Offline fixture exporter. Compile with the authors' pinned RaBitQ-Library headers and Eigen on x86.
// The production library and the ordinary benchmark have no dependency on these headers.
#include <fstream>
#include <iostream>

#include "rabitqlib/index/lut.hpp"
#include "rabitqlib/quantization/rabitq.hpp"
#include "siftmax_fixture.h"

namespace {

void
ExportSignDots(const siftmax_benchmark::Fixture& fixture, const char* path) {
    constexpr size_t dim = siftmax_benchmark::Fixture::kDim;
    constexpr size_t lanes = rabitqlib::fastscan::kBatchSize;
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const uint64_t fingerprint = fixture.Fingerprint();
    out.write(reinterpret_cast<const char*>(&fingerprint), sizeof(fingerprint));

    // Encode the same logical signs used by Faiss, in the reference packer's MSB-first convention.
    std::vector<uint8_t> signs(fixture.offsets.back() * dim / 8);
    for (size_t token = 0; token < fixture.offsets.back(); ++token) {
        const float* row = fixture.tokens.data() + token * dim;
        const float* center = fixture.centers.data() + fixture.assignments[token] * dim;
        for (size_t j = 0; j < dim; ++j) {
            if (row[j] > center[j]) {
                signs[token * (dim / 8) + j / 8] |= 1u << (7 - j % 8);
            }
        }
    }

    std::array<std::uint8_t, lanes * dim / 8> block;
    for (size_t q = 0; q < fixture.queries.size(); q += dim) {
        const float* row = fixture.queries.data() + q;
        const float sum = std::accumulate(row, row + dim, 0.f);
        const rabitqlib::Lut<float> lut(row, dim, true);
        // Maximum nearest-integer error for 32 lookup rows, in +/-1 sign units.
        const float slack = (dim / 4) * lut.delta();
        out.write(reinterpret_cast<const char*>(&slack), sizeof(slack));
        for (size_t doc = 0; doc + 1 < fixture.offsets.size(); ++doc) {
            for (size_t i = fixture.offsets[doc]; i < fixture.offsets[doc + 1]; i += lanes) {
                const size_t count = std::min(lanes, fixture.offsets[doc + 1] - i);
                rabitqlib::fastscan::pack_codes(dim, signs.data() + i * (dim / 8), count, block.data());
                std::array<int32_t, lanes> accu;
                rabitqlib::fastscan::accumulate_hacc(block.data(), lut.lut(), accu.data(), dim);
                for (size_t lane = 0; lane < count; ++lane) {
                    const float dot = 2 * (accu[lane] * lut.delta() + lut.sum_vl()) - sum;
                    out.write(reinterpret_cast<const char*>(&dot), sizeof(dot));
                }
            }
        }
    }
    out.close();
}
}  // namespace

int
main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: siftmax_export_reference OUTPUT [SIGN_DOTS]\n";
        return 1;
    }
    const siftmax_benchmark::Fixture fixture;
    constexpr size_t dim = siftmax_benchmark::Fixture::kDim;
    const auto config = rabitqlib::quant::faster_config(dim, 4);
    std::ofstream output(argv[1], std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    const uint64_t fingerprint = fixture.Fingerprint();
    output.write(reinterpret_cast<const char*>(&fingerprint), sizeof(fingerprint));

    for (size_t i = 0; i < fixture.assignments.size(); ++i) {
        std::array<uint8_t, dim> code{};
        float add = 0;
        float scale = 0;
        float error = 0;
        rabitqlib::quant::quantize_full_single(fixture.tokens.data() + i * dim,
                                               fixture.centers.data() + fixture.assignments[i] * dim, dim, 4,
                                               code.data(), add, scale, error, rabitqlib::METRIC_IP, config);
        output.write(reinterpret_cast<const char*>(code.data()), code.size());
        output.write(reinterpret_cast<const char*>(&add), sizeof(add));
        output.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
    }
    output.close();
    if (argc == 3) {
        ExportSignDots(fixture, argv[2]);
    }
    return 0;
}
