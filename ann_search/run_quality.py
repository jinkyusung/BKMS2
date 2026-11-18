"""Search quality of every method for every test user.

Users are searched in batches (FAISS parallelises a batch over the CPUs of the
job). Batching does not change any result: each user's top-10 follows the
retrieval rule in search_methods.py; run_timing.py re-checks this against the
one-query-at-a-time path.

For each method, per user, this stores
- `kept`: which of the exact top-10 items are also in the method's top-10
- `target_position`: 1..10 if the held-out item is in the method's top-10, else 0
in artifacts/quality/<method>.npz. All metrics and all review-count analyses
are computed from these files by analyze.py.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .common import (ARTIFACTS, LOGGER, TOP_K, load_inputs, run_environment, setup_logging,
                     thread_budget, write_json)
from .search_methods import IndexCache, experiment_grid, search_batch

OUT = ARTIFACTS / "quality"


def batch_size(method) -> int:
    # Rerank gathers [batch, rerank, dim] float32 vectors; keep that near 200 MB.
    return 4096 if not method.rerank else max(256, min(4096, 200_000 // method.rerank))


def gather_csr(flat: np.ndarray, offsets: np.ndarray, users: np.ndarray):
    """Seen rows of `users`, as (flat, offsets) in the order of `users`."""
    counts = offsets[users + 1] - offsets[users]
    new_offsets = np.concatenate([[0], np.cumsum(counts)])
    index = np.arange(new_offsets[-1]) - np.repeat(new_offsets[:-1] - offsets[users], counts)
    return flat[index], new_offsets


def outcomes(top: np.ndarray, exact_top: np.ndarray, target_rows: np.ndarray):
    kept = (exact_top[:, :, None] == top[:, None, :]).any(axis=2)
    match = top == target_rows[:, None]
    position = np.where(match.any(axis=1), match.argmax(axis=1) + 1, 0).astype(np.int8)
    return kept, position


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Run only these method names.")
    args = parser.parse_args()
    setup_logging()
    threads = thread_budget()

    inputs = load_inputs()
    exact = np.load(ARTIFACTS / "exact_topk.npz")
    exact_top, exact_ranks = exact["top_rows"], exact["ranks"]
    flat_seen, seen_offsets = inputs.seen_rows_csr()
    num_seen = np.diff(seen_offsets)
    # Group users with similar history length so each batch asks for few extra candidates.
    order = np.argsort(num_seen, kind="stable")

    OUT.mkdir(parents=True, exist_ok=True)
    # Exact itself, so every method is read the same way later.
    exact_position = np.where(exact_ranks <= TOP_K, exact_ranks, 0).astype(np.int8)
    np.savez(OUT / "exact.npz", kept=np.packbits(np.ones_like(exact_top, dtype=bool), axis=1),
             target_position=exact_position)

    cache = IndexCache()
    summary = {}
    for method in experiment_grid():
        if method.family == "exact" or (args.only and method.name not in args.only):
            continue
        index = cache.get(method)
        size = batch_size(method)
        kept = np.empty(exact_top.shape, dtype=bool)
        position = np.empty(inputs.num_users, dtype=np.int8)
        started = time.monotonic()
        for start in range(0, inputs.num_users, size):
            users = order[start:start + size]
            seen = gather_csr(flat_seen, seen_offsets, users)
            top = search_batch(method, index, inputs.item_vectors, inputs.queries[users], seen)
            kept[users], position[users] = outcomes(top, exact_top[users], inputs.target_rows[users])
        elapsed = time.monotonic() - started
        np.savez(OUT / f"{method.name}.npz", kept=np.packbits(kept, axis=1),
                 target_position=position)
        summary[method.name] = {"seconds": elapsed, "ann_recall10": float(kept.mean()),
                                "hr10": float((position > 0).mean())}
        LOGGER.info("%-24s recall=%.4f hr=%.5f (%.0fs)", method.name,
                    summary[method.name]["ann_recall10"], summary[method.name]["hr10"], elapsed)

    write_json(ARTIFACTS / "run_quality.json", {
        "num_users": inputs.num_users, "threads": threads, "methods": summary,
        "environment": run_environment()})


if __name__ == "__main__":
    main()
