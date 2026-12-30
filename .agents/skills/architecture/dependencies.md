# Third-Party Dependencies

Located in `thirdparty/`, these are forked/customized versions of core algorithm libraries.

## faiss

- **Source**: Meta's similarity search library
- **Location**: `thirdparty/faiss/`
- **Provides**: HNSW, IVF, PQ, and flat index implementations
- **Used by**: HNSW (`src/index/hnsw/faiss_hnsw.cc`), IVF, and Flat indexes
- **Key features**:
  - Vector quantization (PQ, SQ)
  - Clustering (KMeans)
  - SIMD-optimized distance computations

## hnswlib

- **Source**: Header-only HNSW implementation
- **Location**: `thirdparty/hnswlib/`
- **Provides**: Graph-based approximate nearest neighbor search
- **Used by**: Legacy HNSW implementation and CPU adaptation of GPU CAGRA indexes
- **Key features**:
  - Hierarchical graph structure
  - Fast search with configurable accuracy
  - Support for incremental insertions

## DiskANN

- **Source**: Microsoft's disk-based ANN library
- **Location**: `thirdparty/DiskANN/`
- **Provides**: Billion-scale search on SSDs
- **Used by**: DISKANN, AISAQ indexes
- **Key features**:
  - Graph index stored on disk
  - Minimal memory footprint
  - SSD-optimized I/O patterns
- **AISAQ extension**: KIOXIA's enhancement with PQ compression and optimized I/O

## TieredQ

- **Source**: TieredQ vector codec (MIT), a pinned copy of its `include/` and `src/` without the index types Knowhere
  does not use, plus the small `knowhere.patch` (commit and update steps in `VERSION`)
- **Location**: `thirdparty/tieredq/`, built by `cmake/libs/libtieredq.cmake`
- **Provides**: The TieredQ codec and fast-scan kernels; `src/index/ivf/tieredq/list_blocks.cc` is compiled into it
- **Used by**: IVF_TIEREDQ (`src/index/ivf/tieredq/`, a `faiss::IndexIVF` subclass, and `src/index/ivf/ivftq_wrapper.cc`)
- **Key features**:
  - Fractional bit budgets per dimension
  - Kernels chosen at run time (scalar, AVX2, AVX-512, NEON)
  - Own linear algebra and thread pool (no BLAS, LAPACK or OpenMP); builds set its thread count from OpenMP's

## Build Dependencies

Use `conanfile.py` and `cmake/libs/` for the current versions and platform conditions.
The options below use the repository Makefile entry point.

| Dependency | Required For | Build Option |
|------------|--------------|--------------|
| OpenBLAS | CPU BLAS on non-Apple platforms | Selected by the build configuration |
| System BLAS/LAPACK | CPU BLAS on Apple platforms | Selected by the build configuration |
| libaio | DISKANN, AISAQ on Linux | `WITH_DISKANN=True` |
| CUDA | GPU indexes | `WITH_GPU=True` |
