#!/usr/bin/env bash
#
# Licensed to the LF AI & Data foundation under one
# or more contributor license agreements. See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership. The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Source this script (do not execute it) to resolve WITH_COMPILER into the
# compiler toolchain environment for the whole build. When WITH_COMPILER is
# set (e.g. gcc-15, clang-19), it exports CC, CXX, CUDAHOSTCXX, CONAN_EXTRA,
# NVCC_APPEND_FLAGS, CXXFLAGS and CFLAGS so both the conan dependency graph
# (conan install) and the C++ core build (conan build) compile with the
# requested compiler instead of the system default:
#
#   make WITH_COMPILER=gcc-15
#   make WITH_COMPILER=clang-19
#
# Supported forms: gcc-<major>, clang-<major>.
#
# The compiler binaries must be installed and reachable under their versioned
# names (gcc-N/g++-N, clang-N/clang++-N on Linux; llvm@N via Homebrew on
# macOS). CONAN_EXTRA pins the compiler in Conan settings for both the host and
# build contexts (-s:a) and hands the exact executables to the CMake toolchain
# via tools.build:compiler_executables (-c), so cmake uses the requested
# compiler rather than the first gcc/clang on PATH. compiler.libcxx is deliberately not set here: the Makefile already
# passes -s compiler.libcxx=$(LIBCXX) before ${CONAN_EXTRA}, so a user-supplied
# LIBCXX=... stays in effect (Conan applies the last -s on the command line).
# CUDAHOSTCXX is exported so nvcc uses the same host compiler for GPU builds;
# otherwise nvcc host translation units can get an ABI-mismatched libstdc++.
# NVCC_APPEND_FLAGS is consumed by nvcc itself (appended to every nvcc
# invocation, including CMake-driven cuVS/Cardinal .cu compiles). When
# WITH_COMPILER is unset this script is a no-op.

if [[ -z "${WITH_COMPILER:-}" ]]; then
    # Make sure a stale CONAN_EXTRA from the caller's environment is not
    # injected into the conan install/build command lines.
    unset CONAN_EXTRA
    return 0
fi

case "${WITH_COMPILER}" in
    gcc-*) WITH_COMPILER_TYPE="gcc" ;;
    clang-*) WITH_COMPILER_TYPE="clang" ;;
    *)
        echo "ERROR: WITH_COMPILER must be of the form gcc-<version> or clang-<version>, got '${WITH_COMPILER}'" >&2
        return 1
        ;;
esac
WITH_COMPILER_VERSION="${WITH_COMPILER#${WITH_COMPILER_TYPE}-}"
if [[ ! "${WITH_COMPILER_VERSION}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: WITH_COMPILER version must be numeric, got '${WITH_COMPILER_VERSION}'" >&2
    return 1
fi

resolve_tool() {
    local name="$1"
    local path
    path="$(command -v "${name}" 2>/dev/null || true)"
    if [[ -z "${path}" && -x "/usr/bin/${name}" ]]; then
        path="/usr/bin/${name}"
    fi
    printf '%s' "${path}"
}

# Keep the JSON value free of spaces so it survives shell word-splitting after
# the Makefile expands ${CONAN_EXTRA}; quotes are not re-interpreted then.
case "${WITH_COMPILER_TYPE}" in
    gcc)
        if [[ "$(uname -s)" == "Darwin" ]]; then
            echo "ERROR: WITH_COMPILER=gcc is not supported on macOS: the C++ build requires the Homebrew LLVM/clang toolchain; use WITH_COMPILER=clang-<version>." >&2
            return 1
        fi
        CC="$(resolve_tool "gcc-${WITH_COMPILER_VERSION}")"
        CXX="$(resolve_tool "g++-${WITH_COMPILER_VERSION}")"
        # -s:a pins compiler/version for BOTH the host and build contexts; plain
        # -s would only set the host profile, leaving build tools (cmake/grpc
        # plugins, etc.) on the default profile's compiler.
        CONAN_EXTRA="-s:a compiler=gcc -s:a compiler.version=${WITH_COMPILER_VERSION} -c tools.build:compiler_executables={\"c\":\"gcc-${WITH_COMPILER_VERSION}\",\"cpp\":\"g++-${WITH_COMPILER_VERSION}\"}"
        # nvcc-hosted translation units compiled with newer GCC promote
        # -Wformat-truncation to an error; nvcc appends NVCC_APPEND_FLAGS to
        # every invocation itself, so -Xcompiler here reaches the host
        # compiler for all GPU .cu builds (mirrors the milvus workaround).
        # cuVS/raft compile CUDA with -Werror, so also suppress the CCCL
        # deprecation of <cuda/stream_ref> (its CMake only downgrades
        # -Wno-error=deprecated-declarations, which does not cover this
        # message).
        NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:+${NVCC_APPEND_FLAGS} }-Xcompiler=-Wno-error=format-truncation -DCCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER"
        # cuVS/raft also compile plain .cpp host sources with -Wall -Werror
        # (ConfigureCUDA.cmake), so raft/core/error.hpp's snprintf would fail
        # there too. gcc honors a specific -Wno-error=format-truncation even
        # when it precedes the later global -Werror, so exporting CXXFLAGS/
        # CFLAGS (CMake's initial flags) downgrades it across the whole graph.
        CXXFLAGS="${CXXFLAGS:+${CXXFLAGS} }-Wno-error=format-truncation"
        CFLAGS="${CFLAGS:+${CFLAGS} }-Wno-error=format-truncation"
        ;;
    clang)
        if [[ "$(uname -s)" == "Darwin" ]]; then
            local llvm_prefix
            llvm_prefix="$(brew --prefix "llvm@${WITH_COMPILER_VERSION}" 2>/dev/null || true)"
            if [[ -z "${llvm_prefix}" ]]; then
                echo "ERROR: WITH_COMPILER=clang-${WITH_COMPILER_VERSION} requires llvm@${WITH_COMPILER_VERSION} (brew install llvm@${WITH_COMPILER_VERSION})" >&2
                return 1
            fi
            CC="${llvm_prefix}/bin/clang"
            CXX="${llvm_prefix}/bin/clang++"
            CONAN_EXTRA="-s:a compiler=clang -s:a compiler.version=${WITH_COMPILER_VERSION} -c tools.build:compiler_executables={\"c\":\"${CC}\",\"cpp\":\"${CXX}\"}"
        else
            CC="$(resolve_tool "clang-${WITH_COMPILER_VERSION}")"
            CXX="$(resolve_tool "clang++-${WITH_COMPILER_VERSION}")"
            CONAN_EXTRA="-s:a compiler=clang -s:a compiler.version=${WITH_COMPILER_VERSION} -c tools.build:compiler_executables={\"c\":\"clang-${WITH_COMPILER_VERSION}\",\"cpp\":\"clang++-${WITH_COMPILER_VERSION}\"}"
        fi
        ;;
esac

if [[ -z "${CC}" || -z "${CXX}" ]]; then
    echo "ERROR: WITH_COMPILER=${WITH_COMPILER}: ${WITH_COMPILER_TYPE}-${WITH_COMPILER_VERSION} compiler binaries not found on PATH (looked for ${WITH_COMPILER_TYPE}-${WITH_COMPILER_VERSION})" >&2
    return 1
fi
if [[ ! -x "${CC}" || ! -x "${CXX}" ]]; then
    echo "ERROR: WITH_COMPILER=${WITH_COMPILER}: '${CC}' / '${CXX}' not executable" >&2
    return 1
fi

# nvcc must use the same host compiler, or GPU host translation units get an
# ABI-mismatched libstdc++ (see thirdparty/faiss/pyproject-gpu.toml).
CUDAHOSTCXX="${CXX}"

export CC CXX CUDAHOSTCXX CONAN_EXTRA NVCC_APPEND_FLAGS CXXFLAGS CFLAGS
echo "WITH_COMPILER=${WITH_COMPILER}: CC=${CC} CXX=${CXX}"
echo "CUDAHOSTCXX=${CUDAHOSTCXX}"
echo "NVCC_APPEND_FLAGS=${NVCC_APPEND_FLAGS}"
echo "CXXFLAGS=${CXXFLAGS}"
echo "CFLAGS=${CFLAGS}"
echo "CONAN_EXTRA=${CONAN_EXTRA}"
return 0
