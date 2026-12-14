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

"""Export the SiftMax LoTTE Science embeddings for Knowhere's benchmark_lemur.

Generate the input cache
------------------------
Follow the dataset download and environment setup instructions in the SiftMax
README at https://github.com/SimoneZeng/siftmax_repo#quick-start.
From the SiftMax repository root, with its environment active, run:

    bash scripts/generate_embeddings_gpu.sh --skip-dense

This generates the ColBERTv2 document and query embeddings and the exact
MaxSim top ten for each query. If you already have the cache, start below.

Run the converter
-----------------
From the Knowhere repository root, using Python with NumPy and PyTorch:

    python benchmark/prepare_lemur_data.py /path/to/siftmax_repo/embedding_files/lotte_science lemur_science

The first argument is the cache root. The converter reads these six pickle
files under that directory:

    colbert_official_data_query_emb_tensor/
        colbert_official_index_256vecs_ids.pkl    Ordered document IDs
        colbert_official_index_256vecs_embs.pkl   Padded FP16 document embeddings
        colbert_official_index_256vecs_masks.pkl  Mask identifying valid document tokens
        colbert_official_query_32embs_ids.pkl     Ordered query IDs
        colbert_official_query_32embs_embs.pkl    Query embeddings, 32 vectors per query
    base_rankings/colbert-ir_colbertv2.0/
        topk_10.pkl                               Exact MaxSim top-ten document IDs per query

Use all six files from the same cache so the IDs, tensor rows, masks, and
reference rankings correspond. The second argument names a new output
directory. Pass that directory to benchmark_lemur after conversion.

RAM and disk space
------------------
Allow roughly 45-50 GiB of available RAM for conversion. This is a planning
estimate. The script unpickles the entire padded FP16 document tensor (about
21 GiB), and deserialization can temporarily hold another copy. It then packs
and writes the FP32 output in blocks.

With the input cache already on disk, allow about 25 GiB of additional free
space for the output. Budget roughly 50 GiB total to keep the required input
pickles and the converted files together. Upstream embedding generation may
need additional space for the LoTTE download, models, and checkpoints.

Expected dimensions and output sizes
------------------------------------
The full LoTTE Science dev/search cache contains 343,642 documents and 538
queries. Each ColBERTv2 token vector has 128 coordinates. The padded input
document tensor has shape (343642, 256, 128) and dtype FP16. The query
tensor has shape (538, 32, 128).

documents.f32
    Shape (51727492, 128), exactly 26,484,475,904 bytes (24.67 GiB) for
    the reference cache. The converter drops masked document tokens,
    preserves their order, and widens the retained values to FP32.

queries.f32
    Shape (17216, 128), exactly 8,814,592 bytes (8.41 MiB). All 32 stored
    token vectors are retained for each of the 538 queries.

metadata.json
    Contains dimension (128), doc_ids (343,642 entries), query_ids (538),
    doc_offsets (343,643), query_offsets (539), and exact_top10 (538 rows
    of 10 zero-based positions in doc_ids, in MaxSim rank order).

Both .f32 files are headerless, row-major, little-endian FP32 arrays.
Offsets count vector rows. Document i occupies rows from doc_offsets[i]
up to but excluding doc_offsets[i + 1]. Query offsets work the same way.
To verify either binary, multiply its final offset by 128 coordinates and
4 bytes per coordinate. The result must equal the file size in bytes.
"""

import argparse
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import torch


def load_pickle(path):
    with path.open("rb") as source:
        return pickle.load(source)


def export(embedding_root, output):
    cache = embedding_root / "colbert_official_data_query_emb_tensor"
    doc_ids = [str(doc_id) for doc_id in load_pickle(cache / "colbert_official_index_256vecs_ids.pkl")]
    query_ids = [str(query_id) for query_id in load_pickle(cache / "colbert_official_query_32embs_ids.pkl")]
    masks = torch.as_tensor(load_pickle(cache / "colbert_official_index_256vecs_masks.pkl"))
    queries = torch.as_tensor(load_pickle(cache / "colbert_official_query_32embs_embs.pkl"))
    if (
        len(doc_ids) != 343642
        or len(set(doc_ids)) != len(doc_ids)
        or len(query_ids) != 538
        or len(set(query_ids)) != len(query_ids)
        or tuple(queries.shape) != (len(query_ids), 32, 128)
        or masks.numel() != len(doc_ids) * 256
    ):
        raise ValueError("Expected the full 343,642-document, 538-query LoTTE Science cache")
    masks = masks.reshape(len(doc_ids), 256).bool()
    counts = masks.sum(dim=1, dtype=torch.int64)
    if int(counts.min()) <= 0:
        raise ValueError("Document cache contains an empty embedding list")
    offsets = [0, *counts.cumsum(dim=0).tolist()]

    truth = load_pickle(embedding_root / "base_rankings/colbert-ir_colbertv2.0/topk_10.pkl")
    if "ranked_doc_ids" in truth:
        truth = dict(zip(truth["query_ids"], truth["ranked_doc_ids"], strict=True))
    truth = {str(query_id): row for query_id, row in truth.items()}
    if truth.keys() != set(query_ids):
        raise ValueError("Exact MaxSim query IDs differ from the query cache")
    doc_positions = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    exact_top10 = [[doc_positions[str(doc_id)] for doc_id in truth[query_id]] for query_id in query_ids]
    if any(len(row) != 10 or len(set(row)) != 10 for row in exact_top10):
        raise ValueError("Expected ten distinct reference documents per query")

    # Read only one large pickle. Convert each document block directly into the output file.
    print("Loading the ColBERT document tensor", flush=True)
    docs = torch.as_tensor(load_pickle(cache / "colbert_official_index_256vecs_embs.pkl"))
    if tuple(docs.shape) != (len(doc_ids), 256, 128) or docs.dtype != torch.float16:
        raise ValueError("Unexpected ColBERT document tensor shape or dtype")
    with TemporaryDirectory(prefix=".prepare-lemur-", dir=output.parent) as staging_dir:
        staging = Path(staging_dir) / "data"
        staging.mkdir()
        with (staging / "documents.f32").open("wb") as destination:
            for start in range(0, len(doc_ids), 2048):
                stop = min(start + 2048, len(doc_ids))
                packed = np.asarray(docs[start:stop][masks[start:stop]], dtype="<f4", order="C")
                packed.tofile(destination)
            if destination.tell() != offsets[-1] * 128 * 4:
                raise RuntimeError("Packed document file does not match the document offsets")
        np.asarray(queries, dtype="<f4", order="C").tofile(staging / "queries.f32")
        metadata = {
            "dimension": 128,
            "doc_offsets": offsets,
            "query_offsets": list(range(0, (len(query_ids) + 1) * 32, 32)),
            "doc_ids": doc_ids,
            "query_ids": query_ids,
            "exact_top10": exact_top10,
        }
        (staging / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        staging.rename(output)
    print(f"Exported {offsets[-1]:,} document tokens and {len(query_ids)} queries to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(args.embedding_root, args.output)


if __name__ == "__main__":
    main()
