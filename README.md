<p>
    <img src="static/knowhere-logo.png" alt="Knowhere Logo"/>
</p>

This document will help you to build the Knowhere repository from source code and to run unit tests. Please [file an issue](https://github.com/zilliztech/knowhere/issues/new) if there's a problem.

## Introduction

Knowhere is written in C++. It is an independent project that act as Milvus's internal core.

## Building Knowhere Within Milvus

If you wish to only use Knowhere within Milvus without changing any of the Knowhere source code, we suggest that you move to the [Milvus main project](https://github.com/milvus-io/milvus) and build Milvus directly, where Knowhere is then built implicitly during Milvus build.

## System Requirements

All Linux distributions are available for Knowhere development. However, a majority of our contributor worked with Ubuntu or CentOS systems, with a small portion of Mac (both x86_64 and Apple Silicon) contributors. If you would like Knowhere to build and run on other distributions, you are more than welcome to file an issue and contribute!

Here's a list of verified OS types where Knowhere can successfully build and run:

- Ubuntu 22.04 x86_64
- Ubuntu 22.04 Aarch64
- Ubuntu 20.04 x86_64 / Aarch64 (EOL by April 2025 and kept for legacy reasons; see `scripts/install_deps.sh` for details)
- MacOS (x86_64, light build only with `-DWITH_LIGHT=ON`)
- MacOS (Apple Silicon)

## Building Knowhere From Source Code

#### Install Dependencies

`scripts/install_deps.sh` install all dependencies for building, testing, and shipping the knowhere library. If you don't need the full pipeline, please refer to the file and modify it for a more fine-grained dependency control.

```bash
$ bash scripts/install_deps.sh
```

#### Build From Source Code

A top-level `Makefile` provides a unified build interface. Run `make help` to see all targets and flags.

GPU support is disabled by default, including with `WITH_CARDINAL=True`.
Set `WITH_GPU=True` to enable Cardinal GPU support with Cardinal, or cuVS otherwise.
`WITH_CUVS=True` explicitly enables cuVS, including alongside Cardinal, independently of `WITH_GPU`.

GPU builds use CUDA 13.2 for both cuVS and Cardinal. CMake prepares the toolkit before enabling CUDA,
including when Knowhere is built through `add_subdirectory`. An existing toolkit at `/usr/local/cuda-13.2`
is reused; otherwise, `scripts/install_cuda.sh` installs it on Ubuntu 22.04/24.04 (x86_64 or aarch64),
requiring root or passwordless sudo. Other systems must prepare the toolkit at that path beforehand.
No GPU device or driver is needed to compile. Reconfigure the build when switching CUDA versions.
CPU builds do not invoke the CUDA installer.

```bash
# CPU release (default)
$ make

# GPU release (cuVS)
$ make WITH_GPU=True

# GPU release (Cardinal)
$ make WITH_CARDINAL=True WITH_GPU=True

# CPU with unit tests
$ make WITH_UT=True

# CPU UT + AddressSanitizer
$ make WITH_UT=True WITH_ASAN=True

# GPU with unit tests
$ make WITH_GPU=True WITH_UT=True

# Debug build
$ make WITH_DEBUG=True

# C ABI and Java JNI bindings with the C tests (see java/README.md)
$ make WITH_JNI=True WITH_C_API_TESTS=True

# Custom compiler via Conan profile (e.g. clang, gcc-15)
$ make CONAN_PROFILE=clang14
```

##### Building with a different compiler

`make` builds with whatever compiler `conan profile detect` finds by default.
The project is verified to build with:

- gcc 12, 13, 14, 15, 16
- clang 19, 20, 21, 22, 23

clang-17 and clang-18 are not supported: they fail to compile Knowhere's own
sources (e.g. the MinHash implementation) with libc++, so they are excluded
from the supported matrix.

To build with a specific compiler, install it and make both Conan and the
build tools use it.

**Option 1: a custom Conan profile (recommended).** A profile selects the
compiler and, via `tools.build:compiler_executables`, pins the exact compiler
binaries. `CONAN_PROFILE` is passed to Conan as `-pr:h`/`-pr:b` (host and
build), so one profile controls both contexts:

```bash
# profiles/gcc15
[settings]
os=Linux
arch=x86_64
compiler=gcc
compiler.version=15
compiler.libcxx=libstdc++11

[conf]
tools.build:compiler_executables={"c": "/usr/bin/gcc-15", "cpp": "/usr/bin/g++-15"}
```

```bash
$ make clean && make CONAN_PROFILE=gcc15
```

**Option 2: edit the default profile.** Instead of a named profile, point
`conan profile detect` at the desired compiler and let the Makefile use the
default profile:

```bash
$ CC=gcc-15 CXX=g++-15 conan profile detect --force
$ printf '\n[conf]\ntools.build:compiler_executables={"c":"gcc-15","cpp":"g++-15"}\n' \
    >> "$(conan profile path default)"
$ make
```

Notes:

- Conan settings only *describe* the compiler; the binaries CMake and the
  dependency recipes actually invoke come from `CC/CXX`/`PATH` or
  `tools.build:compiler_executables`. Without the latter, Conan can fall back
  to the system default compiler while the profile claims another one.
- On macOS, Homebrew `llvm@N`/`gcc@N` are keg-only, so put their `bin`
  directory on `PATH` (or set `CC/CXX`) and export `SDKROOT` if the compiler
  cannot auto-detect the SDK. OpenMP requires `libomp` (Apple Clang's
  `-fopenmp` is a `-Xpreprocessor` flag).
- gcc-15/16 are not packaged by Ubuntu apt or the toolchain PPA.
  Homebrew-on-Linux's `gcc@15`/`gcc@16` work on ubuntu-24.04 (its bundled
  glibc 2.39 matches the system), but not on ubuntu-22.04 (glibc 2.35).
- Building with the newer clang/libc++ requires the folly recipe revision
  pinned in `conanfile.py`: it carries the missing-include fixes for the
  clang-23 libc++ (conanfiles#252/#253) and requires the patched
  `libsodium@milvus/dev` (conanfiles#281, upstream libsodium #1321) that
  lets libsodium build on Apple Silicon under clang-17.
- The `.github/workflows/try-build.yaml` workflow automates all of the above:
  pick a runner and compiler, and it installs the toolchain, generates the
  profile, and runs a clean cold build for you.

#### Running Unit Tests

```bash
# requires a prior build with WITH_UT=True
$ make test
```

#### Clean up

```bash
$ make clean
```

#### SiftMax document retrieval

Create the native `siftmax` index with Knowhere index version 11 or later (`kEmbListMetaV2MinVersion`).
Build it with `MAX_SIM_IP`, unit-normalized FP32 ColBERT token rows, and document offsets.
To build a first-stage Flat index, supply one FP32 MiniLM vector per document with `SetEmbListDenseVectors()`.
The C++ helper `assign_external_dense_index_for_siftmax()` can also attach an inner-product Flat index after build or reload.

SiftMax loads its token store and optional Flat index into RAM. Leave `enable_mmap` disabled.
For a paired index, pass the combined byte sizes of the EmbList metadata and the Flat file to
`EstimateLoadResource()`. Its file-size estimate excludes derived in-memory tables and temporary load allocations.

For search, supply unit-normalized FP32 query tokens and offsets. To supply explicit candidates, fill
`knowhere::EmbListCandidates::rows` with one ranked row of compact document IDs per query list and pass the struct
to `SetEmbListCandidates()`. These rows take precedence. An empty row selects zero documents. With candidates omitted, a populated
Flat index uses one MiniLM query vector per query to retrieve a shortlist. An attached empty Flat index returns zero
hits. With the Flat index detached, SiftMax searches all eligible documents.

## Python Wheel

Building the Python wheel requires `swig` and Python development headers (`python3-dev` on Ubuntu). These are installed automatically by `scripts/install_deps.sh`.

After building Knowhere with a Release configuration:

```bash
# Build portable manylinux wheel
$ make wheel

# Install
$ pip3 install python/dist/pyknowhere-*-manylinux*.whl
```

For more options (clean build, verbose, custom Python binary), see `python/build_portable_wheel.sh -h`.

## C and Java Bindings

Optional C ABI and Java 11 JNI bindings expose indexes, brute-force search and
named index blobs without a framework dependency. See [java/README.md](java/README.md)
for build options, platform JAR packaging, ownership rules and tests.

## Contributing

### Pre-Commit

Before submitting a pull request, run pre-commit checks locally:

```bash
pip3 install pre-commit
pre-commit install --hook-type pre-commit --hook-type pre-push

# Run all pre-commit hooks
$ make pre-commit

# Or run individually:
$ make format   # clang-format
$ make lint     # clang-tidy (requires a prior build)
```

If clang-format and clang-tidy are not already installed:

```bash
# linux
apt install clang-format clang-tidy
# mac
brew install llvm
ln -s "$(brew --prefix llvm)/bin/clang-format" "/usr/local/bin/clang-format"
ln -s "$(brew --prefix llvm)/bin/clang-tidy" "/usr/local/bin/clang-tidy"
```
