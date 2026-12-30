# TieredQ (thirdparty/tieredq): the codec and fast-scan kernels behind IVF_TIEREDQ.
# Kernels pick their instruction set at run time, so the library builds with the baseline flags on every target.
# It has its own linear algebra and thread pool: no BLAS, LAPACK or OpenMP.
set(TIEREDQ_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/tieredq)

# Knowhere's list storage uses TieredQ's private headers and kernels, so it is compiled here with TieredQ's flags.
set(TIEREDQ_LIST_BLOCKS ${CMAKE_CURRENT_SOURCE_DIR}/src/index/ivf/tieredq/list_blocks.cc)
list(REMOVE_ITEM KNOWHERE_SRCS ${TIEREDQ_LIST_BLOCKS})

file(GLOB TIEREDQ_SOURCES CONFIGURE_DEPENDS ${TIEREDQ_DIR}/src/*.cpp)

find_package(Threads REQUIRED)
add_library(tieredq STATIC ${TIEREDQ_SOURCES} ${TIEREDQ_LIST_BLOCKS})
set_target_properties(tieredq PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(
  tieredq
  PUBLIC ${TIEREDQ_DIR}/include
  PRIVATE ${TIEREDQ_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src)
# Upstream's flags: fused multiply-adds would change trained models between compilers.
target_compile_options(tieredq PRIVATE -O3 -Wno-misleading-indentation -ffp-contract=off)
target_link_libraries(tieredq PUBLIC Threads::Threads)

list(APPEND KNOWHERE_PRIVATE_LIBS tieredq)
