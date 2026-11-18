"""Shared paths, loading helpers and the experiment grid.

Everything that defines *what* is compared lives here, so every script and
every step uses the same settings.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from embedder.prepare_data import PROJECT_ROOT

PACKAGE = PROJECT_ROOT / "ann_search"
ARTIFACTS = PACKAGE / "artifacts"        # large intermediate files, not committed
RESULTS = PACKAGE / "results"            # what a person reads
FIGURES = RESULTS / "figures"

TOP_K = 10

# ----------------------------------------------------------------------------
# Experiment grid
# ----------------------------------------------------------------------------
NLIST = 4096                             # inside FAISS guidance 4*sqrt(N)..16*sqrt(N)
NPROBES = (4, 16, 64, 256)
PQ_BYTES = (16, 32, 64, 128, 256)        # bytes per item, 8 bits per sub-code
MAIN_PQ_BYTES = 64
RERANK_CANDIDATES = (20, 50, 100, 200, 500)
INDEX_SEED = 42                          # k-means seeds for IVF and PQ
TIMING_USERS = 10_000
TIMING_SEED = 0
TIMING_ROUNDS = 3

# Display bins for "number of distinct training reviewers of an item".
# They only group points for tables and plots; no analysis depends on a
# single split point.
REVIEW_BIN_EDGES = (1, 6, 11, 21, 51, 101, 201, 501)
REVIEW_BIN_LABELS = ("1-5", "6-10", "11-20", "21-50", "51-100", "101-200", "201-500", "501+")

LOGGER = logging.getLogger("ann_search")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )


def thread_budget() -> int:
    """Use the thread budget given by OMP_NUM_THREADS (1 if unset)."""
    budget = int(os.environ.get("OMP_NUM_THREADS", "1"))
    try:
        import torch

        torch.set_num_threads(budget)
    except ImportError:
        pass
    try:
        import faiss

        faiss.omp_set_num_threads(budget)
    except ImportError:
        pass
    return budget


def review_bin(counts: np.ndarray) -> np.ndarray:
    """Map reviewer counts to indices into REVIEW_BIN_LABELS."""
    return np.searchsorted(np.asarray(REVIEW_BIN_EDGES), counts, side="right") - 1


@dataclass
class SearchInputs:
    """Everything a search method needs, in test-loader order."""

    queries: np.ndarray            # [U, D] float32 SASRec user vectors
    item_vectors: np.ndarray       # [C, D] float32 catalog item vectors (index rows)
    catalog_ids: np.ndarray        # [C] model item ID of each index row (increasing)
    id_to_row: np.ndarray          # [num_items + 1] index row of a model item ID, -1 if absent
    targets: np.ndarray            # [U] model item ID of the held-out item
    target_rows: np.ndarray        # [U] index row of the held-out item
    seen_items: np.ndarray         # [S] concatenated pre-test histories (model item IDs)
    seen_offsets: np.ndarray       # [U + 1] CSR offsets into seen_items
    user_ids: np.ndarray           # [U] internal user indices
    item_train_reviewers: np.ndarray  # [num_items + 1] distinct training reviewers per item

    @property
    def num_users(self) -> int:
        return len(self.queries)

    def seen_rows_csr(self) -> tuple[np.ndarray, np.ndarray]:
        """Index rows to exclude per user, as CSR (rows, offsets).

        Mirrors evaluate.py: the whole pre-test history is excluded, except
        occurrences of the held-out target, and items outside the training
        catalog have no index row.
        """
        counts = np.diff(self.seen_offsets)
        owner = np.repeat(np.arange(self.num_users), counts)
        rows = self.id_to_row[self.seen_items]
        keep = (rows >= 0) & (self.seen_items != self.targets[owner])
        kept_counts = np.bincount(owner[keep], minlength=self.num_users)
        offsets = np.concatenate([[0], np.cumsum(kept_counts)]).astype(np.int64)
        return rows[keep].astype(np.int64), offsets


def load_inputs() -> SearchInputs:
    """Load the arrays written by export_vectors.py."""
    store = np.load(ARTIFACTS / "search_inputs.npz")
    return SearchInputs(**{key: store[key] for key in SearchInputs.__dataclass_fields__})


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run_environment() -> dict:
    """Hardware and software facts that the report must state."""
    info = {
        "python": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        info["cpu_model"] = next(
            (line.split(":", 1)[1].strip() for line in cpu.splitlines()
             if line.startswith("Model name")), None)
    except (OSError, subprocess.CalledProcessError):
        info["cpu_model"] = None
    try:
        info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    except AttributeError:
        pass
    for name in ("numpy", "faiss", "torch", "pandas", "matplotlib"):
        try:
            module = __import__(name)
            info[f"{name}_version"] = getattr(module, "__version__", None)
        except ImportError:
            info[f"{name}_version"] = None
    return info
