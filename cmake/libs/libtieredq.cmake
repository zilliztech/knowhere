# TieredQ (thirdparty/tieredq): the codec and fast-scan block kernels behind IVF_TIEREDQ.
# Kernels pick their instruction set at run time, so the library builds with the baseline flags on every target.
# Training's LAPACK/BLAS routines come from the same BLAS libfaiss.cmake selects (OpenBLAS, or Accelerate on macOS).
set(TIEREDQ_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/tieredq)

set(TIEREDQ_SOURCES
    ${TIEREDQ_DIR}/src/tieredq.cpp
    ${TIEREDQ_DIR}/src/tieredq_decode.cpp
    ${TIEREDQ_DIR}/src/tieredq_index.cpp
    ${TIEREDQ_DIR}/src/tieredq_index_io.cpp
    ${TIEREDQ_DIR}/src/tieredq_ivf.cpp
    ${TIEREDQ_DIR}/src/tieredq_ivf_router.cpp
    ${TIEREDQ_DIR}/src/tieredq_ivf_flat.cpp
    ${TIEREDQ_DIR}/src/tieredq_elias_fano.cpp
    ${TIEREDQ_DIR}/src/tieredq_refinement.cpp
    ${TIEREDQ_DIR}/src/tieredq_ivf_rows.cpp
    ${TIEREDQ_DIR}/src/tieredq_nested.cpp
    ${TIEREDQ_DIR}/src/tieredq_nested_build.cpp
    ${TIEREDQ_DIR}/src/tieredq_nested_flat.cpp
    ${TIEREDQ_DIR}/src/tieredq_blocks.cpp
    ${TIEREDQ_DIR}/src/tieredq_manifolds.cpp
    ${TIEREDQ_DIR}/src/ivf_graph_build.cpp
    ${TIEREDQ_DIR}/src/ivf_graph_encode.cpp
    ${TIEREDQ_DIR}/src/ivf_graph_engine.cpp
    ${TIEREDQ_DIR}/src/ivf_graph_rng.cpp
    ${TIEREDQ_DIR}/src/ivf_graph_index.cpp)

add_library(tieredq STATIC ${TIEREDQ_SOURCES})
set_target_properties(tieredq PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(tieredq PUBLIC ${TIEREDQ_DIR}/include)
# Upstream's flags: fused multiply-adds would change trained models between compilers.
target_compile_options(tieredq PRIVATE -Wno-misleading-indentation -ffp-contract=off)
target_link_libraries(tieredq PUBLIC ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES} OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})

list(APPEND KNOWHERE_PRIVATE_LIBS tieredq)
