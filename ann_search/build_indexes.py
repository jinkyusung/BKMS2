"""Build every FAISS index the experiments search, from the exported item vectors.

Indexes (all scored by inner product):
- flat.faiss          exhaustive search over all catalog items (exact)
- ivf_flat.faiss      IVF with NLIST k-means clusters, original vectors in the lists
- ivf_pq{B}.faiss     IVF with the *same* clusters, vectors compressed to B bytes by PQ

IVF-Flat and every IVF-PQ index share one trained coarse quantizer, so each
item sits in the same cluster in all of them (checked below). A quality gap
between IVF-Flat and IVF-PQ at the same nprobe is therefore caused by PQ
compression alone.
"""

from __future__ import annotations

import time

import faiss
import numpy as np

from .common import (ARTIFACTS, INDEX_SEED, LOGGER, NLIST, PQ_BYTES, load_inputs,
                     run_environment, setup_logging, thread_budget, write_json)


def list_sizes(index) -> np.ndarray:
    return np.array([index.invlists.list_size(i) for i in range(index.nlist)])


def save(index, name: str) -> float:
    path = ARTIFACTS / f"{name}.faiss"
    faiss.write_index(index, str(path))
    return path.stat().st_size / 2**20


def main() -> None:
    setup_logging()
    threads = thread_budget()
    vectors = np.ascontiguousarray(load_inputs().item_vectors)
    num_items, dimension = vectors.shape
    report = {"num_items": num_items, "dimension": dimension, "nlist": NLIST,
              "seed": INDEX_SEED, "metric": "inner product", "threads": threads,
              "nlist_guidance": [4 * num_items ** 0.5, 16 * num_items ** 0.5],
              "faiss_version": faiss.__version__, "indexes": {}}

    started = time.monotonic()
    flat = faiss.IndexFlatIP(dimension)
    flat.add(vectors)
    report["indexes"]["flat"] = {"build_seconds": time.monotonic() - started,
                                 "bytes_per_item": dimension * 4,
                                 "file_mb": save(flat, "flat")}

    # Coarse quantizer: k-means on all items (25 iterations, FAISS default).
    quantizer = faiss.IndexFlatIP(dimension)
    ivf_flat = faiss.IndexIVFFlat(quantizer, dimension, NLIST, faiss.METRIC_INNER_PRODUCT)
    ivf_flat.cp.seed = INDEX_SEED
    started = time.monotonic()
    ivf_flat.train(vectors)
    train_seconds = time.monotonic() - started
    started = time.monotonic()
    ivf_flat.add(vectors)
    add_seconds = time.monotonic() - started
    sizes = list_sizes(ivf_flat)
    report["indexes"]["ivf_flat"] = {
        "train_seconds": train_seconds, "add_seconds": add_seconds,
        "bytes_per_item": dimension * 4, "file_mb": save(ivf_flat, "ivf_flat"),
        "list_size_min": int(sizes.min()), "list_size_mean": float(sizes.mean()),
        "list_size_max": int(sizes.max()), "empty_lists": int((sizes == 0).sum()),
    }
    LOGGER.info("IVF-Flat built: train %.1fs, add %.1fs", train_seconds, add_seconds)

    for pq_bytes in PQ_BYTES:
        if dimension % pq_bytes:
            raise ValueError(f"{pq_bytes} sub-quantizers must divide dimension {dimension}.")
        # Passing the trained quantizer makes FAISS skip coarse training, so the
        # clusters and the item-to-cluster assignment are those of IVF-Flat.
        # Each item stores the PQ code of its residual (vector minus centroid).
        ivf_pq = faiss.IndexIVFPQ(quantizer, dimension, NLIST, pq_bytes, 8,
                                  faiss.METRIC_INNER_PRODUCT)
        ivf_pq.cp.seed = INDEX_SEED
        ivf_pq.pq.cp.seed = INDEX_SEED
        started = time.monotonic()
        ivf_pq.train(vectors)
        train_seconds = time.monotonic() - started
        started = time.monotonic()
        ivf_pq.add(vectors)
        add_seconds = time.monotonic() - started
        if not np.array_equal(list_sizes(ivf_pq), sizes):
            raise ValueError("IVF-PQ cluster assignment differs from IVF-Flat.")
        name = f"ivf_pq{pq_bytes}"
        report["indexes"][name] = {
            "train_seconds": train_seconds, "add_seconds": add_seconds,
            "bytes_per_item": pq_bytes, "sub_vector_dims": dimension // pq_bytes,
            "file_mb": save(ivf_pq, name), "same_clusters_as_ivf_flat": True,
        }
        LOGGER.info("%s built: train %.1fs, add %.1fs", name, train_seconds, add_seconds)

    report["environment"] = run_environment()
    write_json(ARTIFACTS / "build_indexes.json", report)


if __name__ == "__main__":
    main()
