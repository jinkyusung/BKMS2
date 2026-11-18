"""Build the exact baseline and check it against the team's evaluate.py.

Exact search is the ground truth for every later comparison, so it is verified
twice: the target ranks must equal ``evaluate.py --ranks-output`` user by user,
and HR@10 must reproduce the committed ``test_metrics.json`` value.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from .common import ARTIFACTS, LOGGER, TOP_K, load_inputs, run_environment, setup_logging, thread_budget, write_json

# Guard against ties exactly at the top-k boundary; float32 scores make a tie
# this deep effectively impossible, and the assertion below would catch it.
TIE_MARGIN = 32


def seen_mask_entries(inputs, start: int, stop: int):
    """Return (row, column) pairs to exclude for users ``[start, stop)``.

    Vectorised over the batch, as in ``evaluate.py``: drop the whole pre-test
    history except occurrences of the target, and ignore items that are not in
    the training catalog because they have no index row.
    """
    offsets = inputs.seen_offsets
    flat = inputs.seen_items[offsets[start]:offsets[stop]]
    counts = np.diff(offsets[start:stop + 1])
    rows = np.repeat(np.arange(stop - start, dtype=np.int64), counts)
    columns = inputs.id_to_row[flat]
    keep = (columns >= 0) & (flat != inputs.targets[start:stop][rows])
    return rows[keep], columns[keep]


def exact_search(inputs, device: torch.device, *, chunk: int = 4096, batch: int = 2048):
    """Return top-10 index rows and the one-based rank of each held-out target.

    Scoring, filtering and tie-breaking follow ``evaluate.py``: raw inner
    products over the training catalog, the full pre-test history excluded
    except for the target itself, and equal scores resolved by smaller item ID.
    """
    items = torch.from_numpy(inputs.item_vectors).to(device)
    catalog_ids = torch.from_numpy(inputs.catalog_ids).to(device)
    num_users, num_items = inputs.num_users, len(catalog_ids)

    top_rows = np.empty((num_users, TOP_K), dtype=np.int64)
    ranks = np.empty(num_users, dtype=np.int64)

    for start in range(0, num_users, batch):
        stop = min(start + batch, num_users)
        queries = torch.from_numpy(inputs.queries[start:stop]).to(device)
        scores = torch.empty((stop - start, num_items), device=device)
        for item_start in range(0, num_items, chunk):
            item_stop = min(item_start + chunk, num_items)
            scores[:, item_start:item_stop] = queries @ items[item_start:item_stop].T
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Exact scoring produced non-finite values.")

        target_rows = torch.from_numpy(inputs.target_rows[start:stop]).to(device)
        rows = torch.arange(stop - start, device=device)
        target_scores = scores[rows, target_rows].clone()

        mask_rows, mask_cols = seen_mask_entries(inputs, start, stop)
        if len(mask_cols):
            scores[torch.from_numpy(mask_rows).to(device),
                   torch.from_numpy(mask_cols).to(device)] = -torch.inf

        ahead = scores.gt(target_scores[:, None]) | (
            scores.eq(target_scores[:, None])
            & catalog_ids[None, :].lt(catalog_ids[target_rows][:, None])
        )
        ranks[start:stop] = (1 + ahead.sum(dim=1)).cpu().numpy()

        # Order the shortlist by (score desc, item id asc), as evaluate.py ranks.
        values, candidates = torch.topk(scores, TOP_K + TIE_MARGIN, dim=1)
        boundary = values[:, TOP_K - 1]
        if bool((values[:, -1] == boundary).any()):
            raise ValueError("Too many tied scores at the top-k boundary.")
        order = np.lexsort((
            catalog_ids[candidates].cpu().numpy(), -values.cpu().numpy()
        ), axis=1)[:, :TOP_K]
        top_rows[start:stop] = np.take_along_axis(
            candidates.cpu().numpy(), order, axis=1
        )
        if start % (batch * 50) == 0:
            LOGGER.info("Exact users: %s/%s", start, num_users)
    return top_rows, ranks


def metrics_at_k(ranks: np.ndarray, k: int = TOP_K) -> dict[str, float]:
    hit = ranks <= k
    return {
        f"HR@{k}": float(hit.mean()),
        f"NDCG@{k}": float((hit / np.log2(ranks + 1)).mean()),
    }


def compare_with_evaluate(path: Path, inputs, ranks: np.ndarray) -> dict:
    """Compare per-user target ranks against evaluate.py's CSV, in test order."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    if header != ["user_id", "target_item", "rank"]:
        raise ValueError(f"Unexpected ranks CSV header: {header}")
    if len(body) != len(ranks):
        raise ValueError(f"evaluate.py has {len(body)} users, exact has {len(ranks)}.")
    reference = np.array([int(row[2]) for row in body], dtype=np.int64)
    mismatches = np.flatnonzero(reference != ranks)
    return {
        "reference_csv": str(path),
        "num_users": int(len(ranks)),
        "num_rank_mismatches": int(len(mismatches)),
        "first_mismatch_rows": mismatches[:10].tolist(),
        "reference_metrics": metrics_at_k(reference),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ranks-csv", type=Path,
                        default=ARTIFACTS / "evaluate_test_ranks.csv",
                        help="Output of evaluate.py --ranks-output, for verification.")
    parser.add_argument("--expected-hr10", type=float, default=0.030778163330295278,
                        help="HR@10 from the committed checkpoints/.../test_metrics.json.")
    args = parser.parse_args()
    setup_logging()
    thread_budget()

    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    inputs = load_inputs()
    started = time.monotonic()
    top_rows, ranks = exact_search(inputs, device)
    elapsed = time.monotonic() - started

    np.savez(ARTIFACTS / "exact_topk.npz", top_rows=top_rows, ranks=ranks)
    metrics = metrics_at_k(ranks)

    report = {
        "device": str(device),
        "elapsed_seconds": elapsed,
        "num_users": inputs.num_users,
        "num_catalog_items": int(len(inputs.catalog_ids)),
        "metrics": metrics,
        "environment": run_environment(),
        "expected_hr10": args.expected_hr10,
        "hr10_absolute_difference": abs(metrics["HR@10"] - args.expected_hr10),
        "target_in_top10_matches_rank": bool(
            ((top_rows == inputs.target_rows[:, None]).any(axis=1) == (ranks <= TOP_K)).all()
        ),
    }
    if args.ranks_csv.is_file():
        report["evaluate_py_comparison"] = compare_with_evaluate(args.ranks_csv, inputs, ranks)
    else:
        report["evaluate_py_comparison"] = f"skipped, {args.ranks_csv} not found"

    write_json(ARTIFACTS / "exact_baseline.json", report)
    LOGGER.info("Exact HR@10=%.6f (expected %.6f) in %.1fs",
                metrics["HR@10"], args.expected_hr10, elapsed)
    LOGGER.info("Top-10 membership agrees with ranks: %s",
                report["target_in_top10_matches_rank"])


if __name__ == "__main__":
    main()
