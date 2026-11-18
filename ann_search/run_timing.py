"""Per-query latency of every method, measured the way a serving system runs.

- 10,000 test users drawn once with a fixed seed, the same users for every method
- one query at a time, one CPU thread (the job requests a single CPU)
- each method gets a short untimed warm-up, then the 10,000 timed queries
- three rounds, methods interleaved within each round; the reported value is
  the median over rounds, so a short disturbance on the node affects one round
- two timings per query: the FAISS search call alone, and the full answer
  (search + removing seen items + rerank + ordering)

Correctness check: in the first round each answer is compared with what
run_quality.py stored for the same user (batched search). Any difference is
counted and reported.
"""

from __future__ import annotations

import time

import numpy as np

from .common import (ARTIFACTS, LOGGER, TIMING_ROUNDS, TIMING_SEED, TIMING_USERS, TOP_K,
                     load_inputs, run_environment, setup_logging, thread_budget, write_json)
from .run_quality import OUT as QUALITY_DIR
from .run_quality import outcomes
from .search_methods import IndexCache, experiment_grid, search_one

WARMUP_QUERIES = 200


class Timer:
    clock = staticmethod(time.perf_counter_ns)

    def __init__(self) -> None:
        self.search_ns = 0


def main() -> None:
    setup_logging()
    threads = thread_budget()
    if threads != 1:
        raise ValueError("Latency must be measured with exactly one thread.")

    inputs = load_inputs()
    exact_top = np.load(ARTIFACTS / "exact_topk.npz")["top_rows"]
    flat_seen, seen_offsets = inputs.seen_rows_csr()
    users = np.sort(np.random.default_rng(TIMING_SEED).choice(
        inputs.num_users, size=TIMING_USERS, replace=False))
    queries = [inputs.queries[u:u + 1] for u in users]
    seen = [flat_seen[seen_offsets[u]:seen_offsets[u + 1]] for u in users]

    grid = experiment_grid()
    cache = IndexCache()
    rounds = {method.name: [] for method in grid}
    mismatches = {}
    for round_number in range(1, TIMING_ROUNDS + 1):
        for method in grid:
            index = cache.get(method)
            for i in range(WARMUP_QUERIES):
                search_one(method, index, inputs.item_vectors, queries[i], seen[i])
            timer = Timer()
            per_query = np.empty(len(users), dtype=np.int64)
            tops = np.empty((len(users), TOP_K), dtype=np.int64)
            for i in range(len(users)):
                started = time.perf_counter_ns()
                tops[i] = search_one(method, index, inputs.item_vectors, queries[i], seen[i], timer)
                per_query[i] = time.perf_counter_ns() - started
            rounds[method.name].append({
                "mean_ms": per_query.mean() / 1e6,
                "p50_ms": float(np.percentile(per_query, 50)) / 1e6,
                "p95_ms": float(np.percentile(per_query, 95)) / 1e6,
                "search_only_mean_ms": timer.search_ns / len(users) / 1e6,
            })
            if round_number == 1:
                stored = np.load(QUALITY_DIR / f"{method.name}.npz")
                kept, position = outcomes(tops, exact_top[users], inputs.target_rows[users])
                stored_kept = np.unpackbits(stored["kept"], axis=1, count=TOP_K).astype(bool)[users]
                mismatches[method.name] = int(
                    ((kept != stored_kept).any(axis=1)
                     | (position != stored["target_position"][users])).sum())
            LOGGER.info("round %s %-24s %.4f ms/query", round_number, method.name,
                        rounds[method.name][-1]["mean_ms"])

    summary = {}
    for name, values in rounds.items():
        summary[name] = {key: float(np.median([v[key] for v in values])) for key in values[0]}
        summary[name]["rounds"] = values
        summary[name]["users_differing_from_batched_quality"] = mismatches[name]
    write_json(ARTIFACTS / "run_timing.json", {
        "users": TIMING_USERS, "seed": TIMING_SEED, "rounds": TIMING_ROUNDS,
        "warmup_queries": WARMUP_QUERIES, "threads": threads, "methods": summary,
        "environment": run_environment()})


if __name__ == "__main__":
    main()
