include(FetchContent)

if(NOT TARGET milvus-common)
    set(MILVUS_COMMON_VERSION 60f998e4494ad1630ef5ce58a06cc26565ed5bc1)
    set(GIT_REPOSITORY "https://github.com/zilliztech/milvus-common.git")

    message(STATUS "milvus-common repo: ${GIT_REPOSITORY}")
    message(STATUS "milvus-common version: ${MILVUS_COMMON_VERSION}")
    message(STATUS "Building milvus-common-${MILVUS_COMMON_VERSION} from source")

    FetchContent_Declare(
            milvus-common
            GIT_REPOSITORY  ${GIT_REPOSITORY}
            GIT_TAG         ${MILVUS_COMMON_VERSION}
            SOURCE_DIR      ${CMAKE_CURRENT_BINARY_DIR}/milvus-common-src
            BINARY_DIR      ${CMAKE_CURRENT_BINARY_DIR}/milvus-common-build)

    FetchContent_GetProperties(milvus-common)
    FetchContent_MakeAvailable(milvus-common)
    # Place the shared library next to libknowhere.so in Knowhere's build
    # directory; FetchContent targets would otherwise land inside their own
    # subdirectory, breaking the wheel's -L/-rpath (python/setup.py).
    set_target_properties(milvus-common PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    set(MILVUS_COMMON_INCLUDE_DIR ${milvus-common_SOURCE_DIR}/include CACHE INTERNAL "Path to milvus-common include directory")

    # The source-built target does not carry interface include directories (its own
    # CMakeLists uses directory-level include_directories), but every consumer of
    # the target needs them to resolve milvus-common's public headers. Dependency
    # header paths (fmt, glog, ...) keep flowing through the target's PUBLIC
    # linkage, matching what the Conan config exposed via transitive_headers.
    # SYSTEM suppresses warnings from milvus-common headers for linking targets,
    # without leaking the path into non-linking targets via directory scope.
    target_include_directories(milvus-common SYSTEM INTERFACE ${MILVUS_COMMON_INCLUDE_DIR})

    # Compatibility shim: vendored cardinal adapters (e.g. cardinal v3.0.13's
    # know/libcardinal.cmake under WITH_CARDINAL=ON) still call
    # find_package(milvus-common) and link milvus-common::milvus-common, which the
    # Conan CMakeDeps config used to provide. Route those lookups to the
    # source-built target instead.
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/milvus-common-compat")
    configure_file("${CMAKE_CURRENT_LIST_DIR}/milvus-commonConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/milvus-common-compat/milvus-commonConfig.cmake" @ONLY)
    set(milvus-common_DIR "${CMAKE_CURRENT_BINARY_DIR}/milvus-common-compat" CACHE PATH
        "Compat config for the source-built milvus-common" FORCE)
endif()

# libatomic is a separate library only on Linux (needed for 64-bit atomics on
# some architectures with GCC). On macOS, atomic operations are part of the
# standard library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(milvus-common PUBLIC atomic)
endif()

# Eagerly materialize milvus-common::milvus-common as IMPORTED GLOBAL before
# vendored cardinalv1 runs, preventing cardinalv1 from creating a read-only ALIAS
# that breaks cardinalv2 under Linux + Clang.
if(NOT TARGET milvus-common::milvus-common)
    block(SCOPE_FOR VARIABLES)
        set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL ON)
        find_package(milvus-common CONFIG REQUIRED)
    endblock()
endif()
