# Copyright (C) 2026 Zilliz. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark the authors' released RaBitQ scorer on the same Science inputs as Knowhere."""

import argparse
from contextlib import ExitStack
import ctypes
import json
import logging
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

import faiss
import numpy as np
import torch
from threadpoolctl import threadpool_limits

# The upstream module sets these to 32 at import. Restore the caller's budget before opening either backend.
THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
from dr_siftmax import RaBitQTokenStore  # noqa: E402


def pack(args, offsets):
    store = RaBitQTokenStore(
        dim=128,
        total_bits=4,
        centroid_objective="iso_squared",
        build_cache_dir=str(args.centroids),
    )
    if args.packed.exists():
        raise FileExistsError(args.packed)
    sizes = np.diff(offsets)
    masks = np.arange(256) < sizes[:, None]
    # The released builder rotates its input in-place. A private mapping keeps the source embeddings intact.
    docs = np.memmap(
        args.data / "documents.f32",
        mode="c",
        dtype="<f4",
        shape=(int(offsets[-1]), 128),
    )
    # Supply the same released coordinate system as the Knowhere encoder, independently of LAPACK.
    rotation = np.fromfile(args.data / "rotation.f32", dtype="<f4").reshape(128, 128)
    with patch(
        "dr_siftmax.build_inverse_rotation_matrix",
        return_value=torch.from_numpy(rotation),
    ):
        store.build(docs, masks, logging.getLogger("siftmax"))
    arrays = {
        name: value
        for name, value in vars(store).items()
        if isinstance(value, np.ndarray)
    }
    with NamedTemporaryFile(dir=args.packed.parent) as archive:
        np.savez(archive, **arrays)
        archive.flush()
        os.link(archive.name, args.packed)


def shared_search(path, library, threads, stack):
    bridge = ctypes.CDLL(str(library.resolve()))
    pointer = ctypes.c_void_p
    bridge.science_open_dense.argtypes = [ctypes.c_char_p]
    bridge.science_open_dense.restype = pointer
    bridge.science_search_dense.argtypes = [
        pointer,
        ctypes.c_int,
        ctypes.c_int,
        pointer,
        ctypes.c_int,
        pointer,
        pointer,
    ]
    bridge.science_search_dense.restype = ctypes.c_int
    bridge.science_close_dense.argtypes = [pointer]
    bridge.science_close_dense.restype = None
    handle = bridge.science_open_dense(os.fsencode(path))
    if not handle:
        raise ValueError(f"Could not open {path}")
    stack.callback(bridge.science_close_dense, handle)

    def search(queries, k):
        scores = np.empty((len(queries), k), dtype=np.float32)
        labels = np.empty(scores.shape, dtype=np.int64)
        if bridge.science_search_dense(
            handle,
            threads,
            len(queries),
            queries.ctypes.data,
            k,
            scores.ctypes.data,
            labels.ctypes.data,
        ):
            raise RuntimeError("Knowhere MiniLM search failed")
        return labels

    return search


def run(args, metadata, stack):
    docs = np.asarray(metadata["doc_ids"], dtype=object)
    truth = np.asarray(metadata["exact_top10"], dtype=np.int64)
    queries = np.fromfile(args.data / "queries.f32", dtype="<f4").reshape(538, 32, 128)
    store = RaBitQTokenStore(
        dim=128,
        total_bits=4,
        centroid_objective="iso_squared",
        alpha_geometry=args.alpha,
    )
    with np.load(args.packed, allow_pickle=False) as archive:
        for name, value in vars(store).copy().items():
            if isinstance(value, np.ndarray):
                setattr(store, name, archive[name])
    np.testing.assert_array_equal(store.doc_token_offsets, metadata["doc_offsets"])
    if truth.shape != (538, 10) or len(docs) != 343642:
        raise ValueError("Expected full Science exact top ten")
    args.output.mkdir(parents=True, exist_ok=True)
    mode = "authors-native"
    if args.frozen:
        mode = "authors-frozen"
        candidates = (
            np.fromfile(args.frozen, dtype="<u8")
            .reshape(len(queries), args.budget)
            .astype(np.int64)
        )
        if candidates.min() < 0 or candidates.max() >= len(docs):
            raise ValueError("Invalid candidate ID")
    else:
        dense_queries = np.fromfile(
            args.data / "minilm-queries.f32", dtype="<f4"
        ).reshape(538, 384)
        dense_path = args.data / "minilm.faiss"
        if args.shared_dense:
            mode = "authors-shared"
            search = shared_search(dense_path, args.shared_dense, args.dense_omp, stack)
        else:
            index = faiss.read_index(str(dense_path))
            if (
                index.d != 384
                or index.ntotal != len(docs)
                or index.metric_type != faiss.METRIC_INNER_PRODUCT
            ):
                raise ValueError("Invalid MiniLM index")

            def search(queries, k):
                return index.search(queries, k)[1]

    trials = []
    for iteration in range(args.repeats + 1):
        start = perf_counter()
        if not args.frozen:
            candidates = search(dense_queries, args.budget)
        rerank_start = perf_counter()
        with threadpool_limits(limits=1, user_api="blas"):
            rotated = np.ascontiguousarray(queries @ store.inverse_rotation_matrix)
        ranked = np.empty_like(truth)
        for i, (query, shortlist) in enumerate(zip(rotated, candidates, strict=True)):
            positions, _ = store.rerank_topk(query, shortlist, 10)
            ranked[i] = shortlist[positions]
        document_ids = docs[ranked]
        end = perf_counter()
        if iteration:
            hits = int(np.any(ranked[:, :, None] == truth[:, None, :], axis=2).sum())
            trials.append(
                dict(
                    exact_hits=hits,
                    recall_at_10=hits / truth.size,
                    seconds=end - start,
                    dense_seconds=rerank_start - start if not args.frozen else 0,
                    rerank_seconds=end - rerank_start,
                )
            )
    ranked.astype("<u8").tofile(args.output / "rankings.u64")
    (args.output / "rankings.ids").write_text("\n".join(document_ids.ravel()) + "\n")
    if not args.frozen:
        candidates.astype("<u8").tofile(args.output / "candidates.u64")
    result = dict(
        mode=mode,
        alpha=args.alpha,
        candidates=args.budget,
        queries=len(queries),
        exact_slots=truth.size,
        trials=trials,
        median_rerank_qps=len(queries) / median(t["rerank_seconds"] for t in trials),
    )
    if not args.frozen:
        result["median_online_qps"] = len(queries) / median(
            t["seconds"] for t in trials
        )
    report = json.dumps(result, indent=2)
    (args.output / "results.json").write_text(report + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "pack", help="build a reusable four-bit store using the released code"
    )
    bench = commands.add_parser(
        "run", help="run one warm-up followed by measured passes"
    )
    for command in (build, bench):
        command.add_argument("data", type=Path)
        command.add_argument("packed", type=Path)
    build.add_argument("centroids", type=Path)
    bench.add_argument("output", type=Path)
    bench.add_argument("--alpha", type=float, required=True)
    bench.add_argument("--budget", type=int, default=1000)
    bench.add_argument("--repeats", type=int, default=6)
    bench.add_argument(
        "--dense-omp",
        type=int,
        default=8,
        help="OpenMP threads for the shared MiniLM backend",
    )
    group = bench.add_mutually_exclusive_group()
    group.add_argument("--shared-dense", type=Path, metavar="LIBRARY")
    group.add_argument("--frozen", type=Path, metavar="CANDIDATES")
    args = parser.parse_args()
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(THREADS)
    torch.set_num_threads(THREADS)
    faiss.omp_set_num_threads(THREADS)
    meta = json.loads((args.data / "metadata.json").read_text())
    if args.command == "pack":
        pack(args, np.array(meta["doc_offsets"]))
    else:
        if not (
            0 < args.alpha <= 1
            and 10 <= args.budget <= len(meta["doc_ids"])
            and args.repeats > 0
            and args.dense_omp > 0
        ):
            parser.error(
                "Invalid alpha, candidate budget, repeat count, or thread count"
            )
        with ExitStack() as stack:
            stack.enter_context(threadpool_limits(limits=THREADS))
            run(args, meta, stack)


if __name__ == "__main__":
    main()
