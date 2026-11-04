"""Evaluate a trained best.pt on the chronological test split by exact ranking."""

import argparse
import csv
import json
import logging
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from embedder.data_utils import create_dataloaders
from embedder.model import SASRec
from embedder.prepare_data import DEFAULT_CONFIG, PROJECT_ROOT, load_or_create_data
from embedder.trainer import metrics_from_ranks
from embedder.training_config import EVAL_KS, load_trainer_config

LOGGER = logging.getLogger("evaluate")


@torch.inference_mode()
def compute_test_ranks(
    model: SASRec,
    loader: DataLoader,
    device: torch.device,
    *,
    item_chunk_size: int = 4096,
) -> torch.Tensor:
    """Return every test target's full, one-based rank in loader order.

    Score the entire training catalog with raw inner products. Exclude padding,
    cold items, and the full pre-test history, retaining a repeated target.
    Equal scores favor smaller item IDs. Count all candidates ahead of the
    target, including ranks beyond the largest reported metric cutoff.

    Read target scores from the same chunked matrix products used for candidate
    scores. A separate scalar dot product can round differently and break ties.
    This requires a preliminary pass over chunks containing targets, followed
    by the full ranking pass; score memory stays O(batch_size * item_chunk_size).
    """
    if item_chunk_size < 1:
        raise ValueError("item_chunk_size must be positive.")
    if loader.dataset.split != "test":
        raise ValueError("Test evaluation requires a test loader.")
    if not len(loader.dataset):
        raise ValueError("No eligible test users remain after filtering cold targets.")
    catalog_mask = loader.dataset.catalog_mask.to(device)
    if catalog_mask.dtype != torch.bool or catalog_mask.shape != (model.num_items + 1,):
        raise ValueError("The test catalog must match the model's item count.")
    model.eval()
    all_ranks = []
    for step, batch in enumerate(loader, start=1):
        inputs = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        queries = model.encode(inputs, batch["padding_mask"].to(device))
        if not bool(catalog_mask[targets].all()):
            raise ValueError("Every test target must belong to the training catalog.")

        target_chunks = ((targets - 1) // item_chunk_size) * item_chunk_size + 1
        target_scores = queries.new_empty(len(targets))
        for start in target_chunks.unique(sorted=True).tolist():
            end = min(start + item_chunk_size, model.num_items + 1)
            scores = queries @ model.item_embedding.weight[start:end].T
            rows = target_chunks.eq(start).nonzero(as_tuple=False).flatten()
            target_scores[rows] = scores[rows, targets[rows] - start]
        if not bool(torch.isfinite(target_scores).all()):
            raise ValueError("Evaluation produced non-finite target scores.")

        seen_items = batch["seen_items"].to(device)
        offsets = batch["seen_offsets"].to(device)
        seen_rows = torch.repeat_interleave(
            torch.arange(len(targets), device=device), offsets[1:] - offsets[:-1],
            output_size=len(seen_items),
        )
        exclude_seen = seen_items.ne(targets[seen_rows])
        ranks = torch.ones(len(targets), dtype=torch.int64, device=device)
        for start in range(1, model.num_items + 1, item_chunk_size):
            end = min(start + item_chunk_size, model.num_items + 1)
            candidate_ids = torch.arange(start, end, device=device)
            scores = queries @ model.item_embedding.weight[start:end].T
            if not bool(torch.isfinite(scores[:, catalog_mask[start:end]]).all()):
                raise ValueError("Evaluation produced non-finite candidate scores.")
            scores.masked_fill_(~catalog_mask[start:end].unsqueeze(0), -torch.inf)
            in_chunk = exclude_seen & seen_items.ge(start) & seen_items.lt(end)
            scores[seen_rows[in_chunk], seen_items[in_chunk] - start] = -torch.inf
            ahead = scores.gt(target_scores[:, None]) | (
                scores.eq(target_scores[:, None]) & candidate_ids.lt(targets[:, None])
            )
            ranks += ahead.sum(dim=1)
        all_ranks.append(ranks.cpu())
        if step == 1 or step % 10 == 0 or step == len(loader):
            LOGGER.info("Test batches: %s/%s", step, len(loader))
    return torch.cat(all_ranks)


def _project_path(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _save_ranks(path: Path, loader: DataLoader, ranks: torch.Tensor) -> None:
    """Export original user/item IDs and full target ranks, in test order."""
    sequences = loader.dataset.sequences
    user_ids = loader.dataset.user_ids
    targets = sequences.items[sequences.offsets[user_ids + 1] - 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["user_id", "target_item", "rank"])
        writer.writerows(
            (sequences.user_mapping[user], sequences.item_mapping[target], rank)
            for user, target, rank in zip(user_ids.tolist(), targets.tolist(), ranks.tolist())
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Training YAML containing the original data paths.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Checkpoint path (default: config output_dir/best.pt).")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N (default: config).")
    parser.add_argument("--batch-size", type=int, help="Test batch size (default: config).")
    parser.add_argument("--item-chunk-size", type=int,
                        help="Items scored per chunk (default: config; no sampling).")
    parser.add_argument("--num-workers", type=int, help="DataLoader workers (default: config).")
    parser.add_argument("--output", type=Path,
                        help="Metrics JSON (default: checkpoint directory/test_metrics.json).")
    parser.add_argument("--ranks-output", type=Path,
                        help="Optionally save every test target's full rank as CSV.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        config = load_trainer_config(_project_path(args.config))
        checkpoint_path = (
            _project_path(args.checkpoint) if args.checkpoint else config.output_dir / "best.pt"
        )
        output = (
            _project_path(args.output) if args.output
            else checkpoint_path.parent / "test_metrics.json"
        )
        ranks_output = _project_path(args.ranks_output) if args.ranks_output else None
        input_paths = {
            checkpoint_path.resolve(), config.cache_path.resolve(), config.csv_path.resolve(),
            _project_path(args.config).resolve(),
        }
        if output.resolve() in input_paths:
            raise ValueError("Metrics output must not overwrite the checkpoint, input data, or config.")
        if ranks_output is not None and ranks_output.resolve() in input_paths | {output.resolve()}:
            raise ValueError("Ranks output must differ from metrics, checkpoint, data, and config paths.")
        batch_size = config.batch_size if args.batch_size is None else args.batch_size
        chunk_size = config.item_chunk_size if args.item_chunk_size is None else args.item_chunk_size
        workers = config.num_workers if args.num_workers is None else args.num_workers
        if batch_size < 1 or chunk_size < 1 or workers < 0:
            raise ValueError("batch-size/item-chunk-size must be positive; num-workers >= 0.")
        device_name = config.device if args.device is None else args.device
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if device_name == "auto" else torch.device(device_name)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required = {"model_config", "model_state_dict", "item_mapping", "catalog_mask"}
        if not isinstance(checkpoint, dict) or required - checkpoint.keys():
            raise ValueError("Checkpoint must contain model_config, model_state_dict, "
                             "item_mapping, and catalog_mask saved by embedder.trainer.")
        model = SASRec(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        data = load_or_create_data(config.csv_path, config.cache_path, logger=LOGGER)
        if checkpoint["item_mapping"] != data["item_mapping"]:
            raise ValueError("Data item mapping differs from the checkpoint. "
                             "Use the same data/configuration as training.")
        loader = create_dataloaders(
            data, batch_size=batch_size, max_len=model.max_len,
            num_workers=workers, seed=config.seed, splits=("test",),
        )["test"]
        catalog = checkpoint["catalog_mask"]
        if (
            not isinstance(catalog, torch.Tensor) or catalog.dtype != torch.bool
            or catalog.shape != (model.num_items + 1,)
            or not torch.equal(catalog, loader.dataset.catalog_mask)
        ):
            raise ValueError("Data training catalog differs from the checkpoint. "
                             "Use the same data/configuration as training.")

        # Use float32 without autocast or reduced-precision TF32 matrix products.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        model = model.to(device)
        LOGGER.info("Checkpoint: %s | epoch: %s | device: %s",
                    checkpoint_path, checkpoint.get("epoch"), device)
        LOGGER.info("Test users: %s | training catalog: %s | excluded short users: %s | "
                    "cold test targets: %s", len(loader.dataset), int(catalog.sum()),
                    loader.dataset.num_short_users, loader.dataset.num_cold_targets)
        LOGGER.info("Exact full-catalog ranking; full seen history excluded, target retained.")
        started = time.monotonic()
        ranks = compute_test_ranks(model, loader, device, item_chunk_size=chunk_size)
        metrics = metrics_from_ranks(ranks)
        elapsed = time.monotonic() - started
        if ranks_output is not None:
            _save_ranks(ranks_output, loader, ranks)
        report = {
            "split": "test",
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "model_config": checkpoint["model_config"],
            "cache_path": str(config.cache_path),
            "num_test_users": len(loader.dataset),
            "num_catalog_items": int(catalog.sum()),
            "num_short_users": loader.dataset.num_short_users,
            "num_cold_targets": loader.dataset.num_cold_targets,
            "batch_size": batch_size,
            "item_chunk_size": chunk_size,
            "device": str(device),
            "elapsed_seconds": elapsed,
            "metrics": metrics,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        print("    k     Recall@k      NDCG@k        HR@k")
        for k in EVAL_KS:
            print(f"  {k:3d}     {metrics[f'Recall@{k}']:.6f}     "
                  f"{metrics[f'NDCG@{k}']:.6f}     {metrics[f'HR@{k}']:.6f}")
        LOGGER.info("Test evaluation completed in %.1fs | metrics: %s", elapsed, output)
        if ranks_output is not None:
            LOGGER.info("Full test target ranks: %s", ranks_output)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
