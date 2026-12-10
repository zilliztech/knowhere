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

"""Align the released MiniLM, ColBERT, and centroid caches for the LoTTE Science benchmark."""

import argparse
import filecmp
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np


def read_pickle(path):
    with path.open("rb") as file:
        return pickle.load(file)


def export(data, dense_dir, centroids):
    metadata = json.loads((data / "metadata.json").read_text())
    offsets = np.asarray(metadata["doc_offsets"], dtype="<u8")
    if (
        offsets.shape != (343643,)
        or offsets[0] != 0
        or offsets[-1] != 51727492
        or not np.all(offsets[1:] > offsets[:-1])
        or metadata["dimension"] != 128
        or metadata["query_offsets"] != list(range(0, 539 * 32, 32))
    ):
        raise ValueError("Expected full LoTTE Science dev/search metadata")

    dense = read_pickle(dense_dir / "dense_index_MiniLM_flat_384d_343642docs.pkl")
    queries = read_pickle(
        dense_dir / "dense_query_embeddings_all-MiniLM-L6-v2_384d_538queries.pkl"
    )
    if list(map(str, dense["doc_ids"])) != metadata["doc_ids"]:
        raise ValueError("MiniLM and ColBERT document order differs")
    if list(map(str, queries["query_ids"])) != metadata["query_ids"]:
        raise ValueError("MiniLM and ColBERT query order differs")
    dense_queries = np.asarray(queries["query_embeddings"], dtype="<f4", order="C")
    if dense_queries.shape != (538, 384) or not np.isfinite(dense_queries).all():
        raise ValueError("Invalid MiniLM query matrix")
    encoded = dense["faiss_index"]
    dense_bytes = np.frombuffer(encoded, dtype=np.uint8)

    with np.load(
        centroids / "rabitq_data_kmeans_centers16384_tokens51727492_seed42.npz"
    ) as base:
        ids = base["centroid_ids"]
    centers = np.load(
        centroids
        / "boundaware_centroids_iso_squared_centers16384_tokens51727492_alltokens_seed42.npy"
    )
    if ids.shape != (51727492,) or ids.dtype != np.uint16 or ids.max() >= 16384:
        raise ValueError(
            "Expected one released uint16 centroid assignment per compact ColBERT token"
        )
    if (
        centers.shape != (16384, 128)
        or centers.dtype != np.float32
        or not np.isfinite(centers).all()
    ):
        raise ValueError("Invalid iso_squared center matrix")

    # Different LAPACK builds round the authors' seeded QR slightly differently.
    # Keep the exact FP32 matrix used to encode the historical reference store.
    rotation = np.fromfile(
        Path(__file__).with_name("rotation-128-seed42.f32"), dtype="<f4"
    ).reshape(128, 128)
    arrays = {
        "rotation.f32": rotation,
        "centers.f32": centers.astype("<f4", copy=False),
        "assignments.u16": ids.astype("<u2", copy=False),
        "document_offsets.u64": offsets,
        "minilm-queries.f32": dense_queries,
        "minilm.faiss": dense_bytes,
    }
    # Preserve the cache builder's input identity when preparing the same data again.
    with TemporaryDirectory(dir=data) as tmp:
        for name, array in arrays.items():
            staged = Path(tmp) / name
            array.tofile(staged)
            target = data / name
            if not target.exists() or not filecmp.cmp(target, staged, shallow=False):
                staged.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="output directory of benchmark/prepare_lemur_data.py"
    )
    parser.add_argument(
        "dense_dir", type=Path, help="authors' embedding_files/lotte_science directory"
    )
    parser.add_argument(
        "centroids", type=Path, help="extracted v0.1.0 centroid cache directory"
    )
    args = parser.parse_args()
    export(args.data, args.dense_dir, args.centroids)
