// Copyright (C) 2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

// In-process bridge for timing the released Python scorer with Knowhere's vendored Faiss.
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <omp.h>

#include <cstdlib>
#include <iostream>

#include "knowhere/comp/knowhere_config.h"

extern "C" void
openblas_set_num_threads(int);
extern "C" int
openblas_get_num_threads();

extern "C" faiss::Index*
science_open_dense(const char* path) {
    try {
        knowhere::KnowhereConfig::SetSimdType(knowhere::KnowhereConfig::SimdType::AUTO);
        auto index = faiss::read_index_up(path);
        if (dynamic_cast<faiss::IndexFlat*>(index.get()) == nullptr ||
            index->metric_type != faiss::METRIC_INNER_PRODUCT || index->d != 384 || index->ntotal != 343642) {
            throw std::invalid_argument("Expected the Science 384D MiniLM FlatIP index");
        }
        return index.release();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return nullptr;
    }
}

extern "C" int
science_search_dense(const faiss::Index* index, int threads, int queries, const float* vectors, int k, float* scores,
                     int64_t* labels) {
    try {
        omp_set_num_threads(threads);
        const char* budget = std::getenv("OPENBLAS_NUM_THREADS");
        if (!budget) {
            throw std::invalid_argument("Set OPENBLAS_NUM_THREADS for the shared dense stage");
        }
        const int threads_blas = std::stoi(budget);
        openblas_set_num_threads(threads_blas);
        if (openblas_get_num_threads() != threads_blas) {
            throw std::runtime_error("Could not set dense BLAS thread count");
        }
        index->search(queries, vectors, k, scores, labels);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

extern "C" void
science_close_dense(faiss::Index* index) {
    delete index;
}
