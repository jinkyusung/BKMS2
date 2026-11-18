"""The search methods under comparison and the retrieval rule they share.

Retrieval rule, identical for every method:
1. the method scores candidate items (Exact: all items; IVF: items in the
   `nprobe` clusters closest to the query; IVF-PQ: with compressed vectors);
2. items the user reviewed before the test item are removed (the held-out
   target itself is never removed), exactly as in the team's evaluate.py;
3. the 10 best remaining items are returned, equal scores ordered by the
   smaller item ID.

IVF-PQ + rerank: after step 2, the `rerank` best remaining candidates by
compressed score are rescored with the original (uncompressed) item vectors,
and the 10 best by original score are returned. No extra model is involved;
the original score is the same inner product used by Exact.

To guarantee enough items survive step 2, a method always asks the index for
(10 or `rerank`) + (number of items the user has seen) candidates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import faiss
import numpy as np

from .common import (ARTIFACTS, MAIN_PQ_BYTES, NPROBES, PQ_BYTES, RERANK_CANDIDATES,
                     TOP_K)


@dataclass(frozen=True)
class Method:
    name: str
    family: str                 # exact | ivf_flat | ivf_pq | ivf_pq_rerank
    index_name: str             # file stem under ARTIFACTS
    nprobe: int | None = None
    pq_bytes: int | None = None
    rerank: int | None = None

    def describe(self) -> dict:
        return asdict(self)


def experiment_grid() -> list[Method]:
    """Every configuration of the experiment, in a fixed order."""
    grid = [Method("exact", "exact", "flat")]
    grid += [Method(f"ivf_flat_np{p}", "ivf_flat", "ivf_flat", nprobe=p) for p in NPROBES]
    grid += [Method(f"ivf_pq{b}_np{p}", "ivf_pq", f"ivf_pq{b}", nprobe=p, pq_bytes=b)
             for b in PQ_BYTES for p in NPROBES]
    grid += [Method(f"ivf_pq{MAIN_PQ_BYTES}_np{p}_rr{r}", "ivf_pq_rerank",
                    f"ivf_pq{MAIN_PQ_BYTES}", nprobe=p, pq_bytes=MAIN_PQ_BYTES, rerank=r)
             for p in NPROBES for r in RERANK_CANDIDATES]
    return grid


class IndexCache:
    """Read each index file once and hand out the right nprobe setting."""

    def __init__(self) -> None:
        self._indexes: dict[str, object] = {}

    def get(self, method: Method):
        if method.index_name not in self._indexes:
            self._indexes[method.index_name] = faiss.read_index(
                str(ARTIFACTS / f"{method.index_name}.faiss"))
        index = self._indexes[method.index_name]
        if method.nprobe is not None:
            faiss.extract_index_ivf(index).nprobe = method.nprobe
        return index


def _first_valid(rows: np.ndarray, scores: np.ndarray, invalid: np.ndarray, count: int):
    """Per row, order candidates by (score desc, item ID asc) and keep `count`.

    Index rows follow increasing item ID, so the row number is the tie-breaker.
    Invalid candidates (padding or already seen) are pushed to the end and
    reported as -1.
    """
    batch, width = rows.shape
    scores = np.where(invalid, -np.inf, scores)
    owner = np.repeat(np.arange(batch), width)
    order = np.lexsort((rows.ravel(), -scores.ravel(), owner)).reshape(batch, width)
    order -= np.arange(batch)[:, None] * width
    rows = np.take_along_axis(rows, order, axis=1)[:, :count]
    scores = np.take_along_axis(scores, order, axis=1)[:, :count]
    invalid = ~np.isfinite(scores)
    rows = np.where(invalid, -1, rows)
    if rows.shape[1] < count:
        pad = count - rows.shape[1]
        rows = np.pad(rows, ((0, 0), (0, pad)), constant_values=-1)
        scores = np.pad(scores, ((0, 0), (0, pad)), constant_values=-np.inf)
    return rows, scores


def search_batch(method: Method, index, item_vectors: np.ndarray, queries: np.ndarray,
                 seen_rows: list[np.ndarray] | tuple) -> np.ndarray:
    """Top-10 index rows for a batch of users ([B, 10], -1 if fewer exist).

    `seen_rows` is (flat_rows, offsets) for these users, in batch order.
    """
    flat_seen, offsets = seen_rows
    num_seen = np.diff(offsets)
    keep = method.rerank or TOP_K
    k = int(min(keep + num_seen.max(initial=0), index.ntotal))
    scores, rows = index.search(queries, k)

    batch = len(queries)
    owner = np.repeat(np.arange(batch), num_seen)
    seen_keys = owner * index.ntotal + flat_seen
    result_keys = np.arange(batch)[:, None] * index.ntotal + rows
    invalid = (rows < 0) | np.isin(result_keys, seen_keys)
    rows, scores = _first_valid(rows, scores, invalid, keep)
    if not method.rerank:
        return rows

    # Rescore the shortlist with the original vectors (same inner product as Exact).
    valid = rows >= 0
    vectors = item_vectors[np.where(valid, rows, 0)]
    exact_scores = np.einsum("bkd,bd->bk", vectors, queries, optimize=True)
    rows, _ = _first_valid(rows, exact_scores, ~valid, TOP_K)
    return rows


def search_one(method: Method, index, item_vectors: np.ndarray, query: np.ndarray,
               seen: np.ndarray, timer=None) -> np.ndarray:
    """Top-10 index rows for one user, the way a serving system would run it.

    Used for latency measurement. `timer`, if given, receives the nanoseconds
    spent inside the FAISS search call alone.
    """
    keep = method.rerank or TOP_K
    k = min(keep + len(seen), index.ntotal)
    if timer is None:
        scores, rows = index.search(query, k)
    else:
        started = timer.clock()
        scores, rows = index.search(query, k)
        timer.search_ns += timer.clock() - started
    rows, scores = rows[0], scores[0]
    valid = rows >= 0
    if len(seen):
        valid &= ~np.isin(rows, seen)
    rows, scores = rows[valid], scores[valid]
    order = np.lexsort((rows, -scores))[:keep]
    rows = rows[order]
    if method.rerank:
        exact_scores = item_vectors[rows] @ query[0]
        rows = rows[np.lexsort((rows, -exact_scores))]
    top = rows[:TOP_K]
    if len(top) < TOP_K:
        top = np.pad(top, (0, TOP_K - len(top)), constant_values=-1)
    return top
