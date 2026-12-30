# SiftMax batch search on LoTTE Science

This benchmark ranks 1,000 MiniLM candidates per query on 343,642 documents (51,727,492 ColBERT tokens). Each pass submits all 538 query lists to one public Knowhere `Index::Search` call with eight search workers. Each list contains 32 query tokens of dimension 128. Recall@10 counts matches against the full-corpus exact MaxSim top ten, out of 5,380 slots. [SiftMax paper](https://arxiv.org/abs/2612.00706)

## Build on Linux x86-64 or AArch64

From the Knowhere repository root, configure a CPU Release build with benchmarks enabled using `make WITH_BENCHMARK=True`. For an existing benchmark-enabled CMake build:

```sh
KH=$PWD
BUILD=$KH/build/Release
SCIENCE=$KH/benchmark/siftmax_lotte_science
BIN=$BUILD/benchmark/siftmax_lotte_science
RUN=$BIN/benchmark_siftmax_lotte_batch
CACHE=$BUILD/benchmark/benchmark_siftmax_cache
cmake --build "$BUILD" --target benchmark_siftmax_lotte_batch benchmark_siftmax_cache science_dense_current
. "$BUILD/generators/conanrun.sh"
"$RUN" --help
```

The same build and token index support all three benchmark policies. Each run uses `siftmax_pair_refinement="reference"` for token-pair scoring.

| Benchmark policy | `siftmax_geometry_alpha` | `siftmax_document_refinement` |
|---|---:|---|
| Stock | 1.0 (default) | `candidate_order` (default) |
| Historical α = 0.19 | 0.19 | `batch64` |
| Historical α = 0.10 | 0.10 | `batch64` |

The parameters can be set independently on each search. Geometry α ranges from 0 to 1. Smaller values can prune more documents during one-bit filtering and reduce recall. During refinement, `candidate_order` visits surviving documents in their first-stage order. The authors’ released `batch64` schedule visits them in descending order of their one-bit upper bounds, fixes the within-document cutoff for each group of 64 documents, and checks between groups whether it can skip the remaining documents.

## Prepare the inputs once

If you already have the prepared query data, MiniLM index and token-only Science store for your bit width, skip to **Run Knowhere**. Set `DATA` to the directory containing `metadata.json`, `queries.f32`, `minilm-queries.f32` and `minilm.faiss`. Set `META` to the corresponding `science-4.meta` or `native-EMB_LIST_META.bin`. Changing search policy, α, or candidate source reuses this store.

For a new dataset export, use the authors’ repository at revision `b96a00a8e18288d850abe541a6f261bcc5c3d23a`. Follow its Quick Start to download Science, generate embeddings with dense retrieval enabled, and extract the released v0.1.0 centroid cache. Run the converters using the authors’ Python environment and the files from that checkout. [Upstream instructions](https://github.com/SimoneZeng/siftmax_repo/tree/b96a00a8e18288d850abe541a6f261bcc5c3d23a#quick-start)

```sh
AUTHORS=/absolute/path/to/siftmax_repo
WORK=/absolute/path/to/science-benchmark
DATA=$WORK/data
EMBED=$AUTHORS/embedding_files/lotte_science
CENTERS=$AUTHORS/indexes/siftmax_lotte_science_b4_iso_squared_build_cache
mkdir -p "$WORK"
(cd "$AUTHORS" && bash scripts/generate_embeddings_gpu.sh)
python "$KH/benchmark/prepare_lemur_data.py" "$EMBED" "$DATA"
python "$SCIENCE/prepare.py" "$DATA" "$EMBED" "$CENTERS"

bits=4  # use 2, 4 or 8 to reproduce the bit-width comparison
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$CACHE" \
    "$DATA/documents.f32" "$DATA/document_offsets.u64" "$WORK/cache-$bits" "$bits" "$DATA"
META=$WORK/cache-$bits/native-EMB_LIST_META.bin
```

The cache command uses the released 16,384 refined centroids, fixed token assignments and seed-42 rotation. Build each width in its own cache directory. The four-bit store occupies 4.39 GiB, compared with 2.85 GiB at two bits and 7.47 GiB at eight bits. The FP32 document export occupies another 24.67 GiB and is only used during encoding. Budget about 45–50 GiB RAM for the initial ColBERT conversion. Search on the saved stores peaked at about 5.8, 8.9 and 15.1 GiB RAM respectively for two, four and eight bits. [ColBERT inputs and conversion](../prepare_lemur_data.py)

## Run Knowhere

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
bits=4
OUT=$WORK/results
"$RUN" "$DATA" "$META" "$bits" - "$OUT" 1 6 --stock-only
```

The fourth argument accepts a file of 538 × 1,000 little-endian uint64 compact document IDs in MiniLM rank order. A dash generates the frozen shortlist once before timing. The final numeric arguments select the Faiss OpenMP threads for shared MiniLM and the number of measured passes. Each configuration gets one additional warm-up. The recorded comparison used one Faiss OpenMP thread and eight BLAS threads for shared retrieval, then one thread per worker for public search.

Omit `--stock-only` to run both historical α settings and the production policy. To replay a saved candidate file:

```sh
"$RUN" "$DATA" "$META" "$bits" "$OUT/$bits-stock-shared/candidates.u64" "$WORK/historical" 1 6
```

- **Frozen** passes one saved candidate list per query into public batch search and times reranking.
- **Shared** times one external MiniLM FlatIP search over all dense queries, candidate handoff, and public batch reranking.
- **Native** times public batch search with MiniLM attached. Each worker retrieves and reranks its own query.

All three timers include materialization of the original document IDs. Use `--shared-only` to measure just shared retrieval and reranking. Each output directory contains `results.json` with per-pass timings, exact hits, Recall@10 and median QPS, plus `rankings.u64` with ordered compact document IDs. Shared mode also saves `candidates.u64`. Four-bit historical runs should recover 4,856 hits at α = 0.19 and 4,794 at α = 0.10. Production four-bit search should recover 4,947 hits.

### Four-bit reference runs

These shared-MiniLM measurements include dense retrieval, public batch reranking and ID materialization. The Xeon Platinum 8488C VM exposed four cores with SMT. Graviton 5 exposed eight physical cores. The authors’ column uses the same Xeon and MiniLM backend as Knowhere.

| Geometry α | Knowhere Recall@10 | Knowhere Xeon QPS | Authors Xeon QPS | Knowhere Graviton 5 QPS |
|---:|---:|---:|---:|---:|
| 0.19 | 90.26% | 342.72 | 294.08 | 467.26 |
| 0.10 | 89.11% | 362.97 | 306.52 | 490.64 |

## Compare with the authors on x86

Build the released RaBitQ extension in the authors’ environment. Use their four-bit packed arrays if available, or run the pack command once. Build the shared MiniLM bridge from this checkout so it uses the same Faiss headers and library as the batch driver. [Upstream extension setup](https://github.com/SimoneZeng/siftmax_repo/tree/b96a00a8e18288d850abe541a6f261bcc5c3d23a#rabitq-library-dependency)

```sh
(cd "$AUTHORS" && bash scripts/setup_siftmax.sh)
export PYTHONPATH="$AUTHORS/src/siftmax:$AUTHORS/src${PYTHONPATH:+:$PYTHONPATH}"
PACKED=$WORK/authors-packed.npz
python "$SCIENCE/authors.py" pack "$DATA" "$PACKED" "$CENTERS"
for alpha in 0.19 0.10; do
    python "$SCIENCE/authors.py" run "$DATA" "$PACKED" "$WORK/authors-$alpha" \
        --alpha "$alpha" --shared-dense "$BIN/libscience_dense_current.so" --dense-omp 1
    cmp "$WORK/authors-$alpha/candidates.u64" "$WORK/historical/4-$alpha-shared/candidates.u64"
done
```

Use the same eight CPUs, environment variables and six measured passes for both implementations. To isolate the released scorer, supply `--frozen CANDIDATES.u64` in place of the shared-dense options.
