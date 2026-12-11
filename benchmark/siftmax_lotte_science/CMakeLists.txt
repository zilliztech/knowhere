add_executable(benchmark_siftmax_lotte_batch batch.cpp)
target_link_libraries(benchmark_siftmax_lotte_batch PRIVATE knowhere milvus-common)
target_link_options(benchmark_siftmax_lotte_batch PRIVATE "LINKER:--no-as-needed")
install(TARGETS benchmark_siftmax_lotte_batch DESTINATION unittest)

add_library(science_dense_current SHARED dense_backend.cpp)
target_link_libraries(science_dense_current PRIVATE knowhere)
