# Copyright (C) 2019-2023 Zilliz. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under the License

include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/include)

find_package(HDF5 REQUIRED)
include_directories(${HDF5_INCLUDE_DIRS})

find_package(GTest REQUIRED)
set(unittest_libs
        GTest::gtest
        GTest::gtest_main)

set(depend_libs
        knowhere
        ${HDF5_LIBRARIES}
        )

if(WITH_PROFILER)
    set(depend_libs
        ${depend_libs}
        tcmalloc_and_profiler
    )
endif()

#==============================================================================
macro(benchmark_test target file)
    set(FILE_SRCS ${file})
    add_executable(${target} ${FILE_SRCS})
    target_link_libraries(${target} ${depend_libs} ${unittest_libs})

    # this is needed for clang in Debug compilation mode
    if(NOT APPLE)
        target_link_libraries(${target} atomic)
    endif()

    install(TARGETS ${target} DESTINATION unittest)
endmacro()

benchmark_test(benchmark_binary                hdf5/benchmark_binary.cpp)
benchmark_test(benchmark_binary_range          hdf5/benchmark_binary_range.cpp)
benchmark_test(benchmark_float                 hdf5/benchmark_float.cpp)
benchmark_test(benchmark_float_bitset          hdf5/benchmark_float_bitset.cpp)
benchmark_test(benchmark_float_qps             hdf5/benchmark_float_qps.cpp)
benchmark_test(benchmark_ivf_quantized         hdf5/benchmark_ivf_quantized.cpp)
benchmark_test(benchmark_float_range           hdf5/benchmark_float_range.cpp)
benchmark_test(benchmark_float_range_bitset    hdf5/benchmark_float_range_bitset.cpp)
benchmark_test(benchmark_simd_qps              hdf5/benchmark_simd_qps.cpp)
benchmark_test(benchmark_siftmax               benchmark_siftmax.cpp)
target_link_libraries(benchmark_siftmax milvus-common)
if(UNIX AND NOT APPLE)
    # Resolve gRPC through milvus-common before its transitive static libraries.
    target_link_options(benchmark_siftmax PRIVATE "LINKER:--no-as-needed")
endif()

if(UNIX)
    add_executable(benchmark_lemur benchmark_lemur.cpp)
    target_link_libraries(benchmark_lemur PRIVATE knowhere milvus-common)
    if(NOT APPLE)
        # Keep milvus-common ahead of the transitive static gRPC libraries.
        target_link_options(benchmark_lemur PRIVATE "LINKER:--no-as-needed")
    endif()
    install(TARGETS benchmark_lemur DESTINATION unittest)
endif()

# Float benchmarks use milvus::LocalFileManager directly
target_link_libraries(benchmark_float milvus-common)
target_link_libraries(benchmark_float_bitset milvus-common)
target_link_libraries(benchmark_float_qps milvus-common)
target_link_libraries(benchmark_float_range milvus-common)
target_link_libraries(benchmark_float_range_bitset milvus-common)

if(WITH_SVS)
  benchmark_test(benchmark_svs_float_qps          hdf5/benchmark_svs_float_qps.cpp)
  benchmark_test(benchmark_svs_vamana_float_qps   hdf5/benchmark_svs_vamana_float_qps.cpp)
endif()

benchmark_test(gen_hdf5_file hdf5/gen_hdf5_file.cpp)
benchmark_test(gen_fbin_file hdf5/gen_fbin_file.cpp)

# Sparse SIMD benchmark (x86_64 only, standalone, no HDF5 required)
# Only build on x86_64/AMD64, skip on ARM/aarch64/arm64
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|X86_64)$")
    message(STATUS "Building sparse SIMD benchmark for ${CMAKE_SYSTEM_PROCESSOR}")
    add_executable(benchmark_sparse_simd benchmark_sparse_simd.cpp)
    target_link_libraries(benchmark_sparse_simd knowhere knowhere_utils
        -Wl,--no-as-needed -laio -Wl,--as-needed)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(benchmark_sparse_simd PRIVATE -mavx512f -mavx512dq)
    endif()
    install(TARGETS benchmark_sparse_simd DESTINATION unittest)
else()
    message(STATUS "Skipping sparse SIMD benchmark on ${CMAKE_SYSTEM_PROCESSOR} (x86_64 only)")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|x86_64|AMD64|amd64|X86_64)$")
add_subdirectory(siftmax_lotte_science)

add_executable(benchmark_siftmax_cache benchmark_siftmax_cache.cpp)
target_link_libraries(benchmark_siftmax_cache PRIVATE knowhere milvus-common)
target_link_options(benchmark_siftmax_cache PRIVATE "LINKER:--no-as-needed")
install(TARGETS benchmark_siftmax_cache DESTINATION unittest)

# Sparse CSR baseline/refinement experiment; all scoring uses the Knowhere API.
add_executable(benchmark_sparse benchmark_sparse.cpp)
# Source snapshots can supply the revision explicitly when .git is absent.
if(NOT DEFINED sparse_benchmark_revision)
    execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE sparse_benchmark_revision OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE sparse_revision_status ERROR_QUIET)
    if(NOT sparse_revision_status EQUAL 0)
        set(sparse_benchmark_revision "unknown")
    endif()
endif()
target_compile_definitions(benchmark_sparse PRIVATE KNOWHERE_SPARSE_BENCHMARK_REVISION="${sparse_benchmark_revision}")
target_link_libraries(benchmark_sparse knowhere milvus-common ${CMAKE_DL_LIBS})
add_executable(benchmark_sparse_bm25_compact benchmark_sparse_bm25_compact.cpp)
target_compile_definitions(benchmark_sparse_bm25_compact PRIVATE KNOWHERE_SPARSE_BENCHMARK_REVISION="${sparse_benchmark_revision}")
target_link_libraries(benchmark_sparse_bm25_compact knowhere milvus-common ${CMAKE_DL_LIBS})
if(NOT APPLE)
    target_link_options(benchmark_sparse PRIVATE "LINKER:--no-as-needed")
    target_link_libraries(benchmark_sparse atomic)
    target_link_options(benchmark_sparse_bm25_compact PRIVATE "LINKER:--no-as-needed")
    target_link_libraries(benchmark_sparse_bm25_compact atomic)
endif()
endif()
