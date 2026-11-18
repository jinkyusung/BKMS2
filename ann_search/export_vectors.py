"""Export the search inputs once, so every method shares identical data.

Writes ``artifacts/search_inputs.npz`` with the SASRec user vectors, the
catalog item vectors, the held-out targets, the seen-item filter and the
per-item training reviewer counts. The loader, the catalog and the seen
history come from ``embedder`` so they match ``evaluate.py`` exactly.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from embedder.data_utils import build_user_sequences, create_dataloaders
from embedder.model import SASRec
from embedder.prepare_data import DEFAULT_CONFIG, load_or_create_data
from embedder.training_config import load_trainer_config

from .common import ARTIFACTS, LOGGER, run_environment, setup_logging, thread_budget, write_json


def load_checkpoint_and_loader(config_path: Path, *, batch_size: int):
    """Load the trained model and the test loader exactly as evaluate.py does."""
    config = load_trainer_config(config_path)
    checkpoint = torch.load(config.output_dir / "best.pt", map_location="cpu", weights_only=True)
    model = SASRec(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data = load_or_create_data(config.csv_path, config.cache_path, logger=LOGGER)
    if checkpoint["item_mapping"] != data["item_mapping"]:
        raise ValueError("Data item mapping differs from the checkpoint.")
    loader = create_dataloaders(
        data, batch_size=batch_size, max_len=model.max_len,
        num_workers=0, seed=config.seed, splits=("test",),
    )["test"]
    if not torch.equal(checkpoint["catalog_mask"], loader.dataset.catalog_mask):
        raise ValueError("Data training catalog differs from the checkpoint.")
    return model, loader, checkpoint, config


def item_train_reviewers(config) -> np.ndarray:
    """Count distinct users whose *training* history contains each item.

    The training region is every eligible user's history minus the last two
    interactions, which is exactly the region ``create_dataloaders`` uses to
    build the training catalog.
    """
    data = load_or_create_data(config.csv_path, config.cache_path, logger=LOGGER)
    sequences = build_user_sequences(data)
    lengths = sequences.offsets[1:] - sequences.offsets[:-1]
    eligible = lengths.ge(4)
    user_ids = torch.nonzero(eligible, as_tuple=False).flatten()

    train_mask = torch.repeat_interleave(eligible, lengths)
    ends = sequences.offsets[user_ids + 1]
    train_mask[ends - 1] = False
    train_mask[ends - 2] = False

    owners = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int64), lengths
    )
    items = sequences.items[train_mask]
    users = owners[train_mask]
    # One reviewer counts once per item even if they reviewed it twice.
    pairs = torch.unique(torch.stack([users, items]), dim=1)
    counts = torch.bincount(pairs[1], minlength=sequences.num_items + 1)
    return counts.numpy()


@torch.inference_mode()
def export(args: argparse.Namespace) -> None:
    thread_budget()
    model, loader, checkpoint, config = load_checkpoint_and_loader(
        args.config, batch_size=args.batch_size
    )
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    # Match evaluate.py: full float32, no TF32 or autocast.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = model.to(device)

    catalog_mask = loader.dataset.catalog_mask
    catalog_ids = torch.nonzero(catalog_mask, as_tuple=False).flatten()
    id_to_row = torch.full((model.num_items + 1,), -1, dtype=torch.int64)
    id_to_row[catalog_ids] = torch.arange(len(catalog_ids), dtype=torch.int64)
    item_vectors = model.item_embedding.weight.detach().cpu()[catalog_ids]

    LOGGER.info("Catalog items: %s | dimension: %s | device: %s",
                len(catalog_ids), model.hidden_dim, device)

    queries, targets, seen_chunks, seen_lengths, users = [], [], [], [], []
    started = time.monotonic()
    for step, batch in enumerate(loader, start=1):
        encoded = model.encode(
            batch["input_ids"].to(device), batch["padding_mask"].to(device)
        )
        queries.append(encoded.float().cpu())
        targets.append(batch["targets"])
        users.append(batch["user_ids"])
        offsets = batch["seen_offsets"]
        seen_chunks.append(batch["seen_items"])
        seen_lengths.append(offsets[1:] - offsets[:-1])
        if step == 1 or step % 20 == 0 or step == len(loader):
            LOGGER.info("Encoded batches: %s/%s", step, len(loader))
    elapsed = time.monotonic() - started

    queries = torch.cat(queries)
    targets = torch.cat(targets)
    users = torch.cat(users)
    seen_items = torch.cat(seen_chunks)
    seen_offsets = torch.cat(
        [torch.zeros(1, dtype=torch.int64), torch.cat(seen_lengths).cumsum(0)]
    )
    if not bool(catalog_mask[targets].all()):
        raise ValueError("Every test target must belong to the training catalog.")
    if not bool(torch.isfinite(queries).all()):
        raise ValueError("Encoding produced non-finite user vectors.")

    reviewers = item_train_reviewers(config)
    if int((reviewers[catalog_ids.numpy()] == 0).sum()):
        raise ValueError("Every catalog item must have at least one training reviewer.")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez(
        ARTIFACTS / "search_inputs.npz",
        queries=queries.numpy().astype(np.float32),
        item_vectors=item_vectors.numpy().astype(np.float32),
        catalog_ids=catalog_ids.numpy(),
        id_to_row=id_to_row.numpy(),
        targets=targets.numpy(),
        target_rows=id_to_row[targets].numpy(),
        seen_items=seen_items.numpy(),
        seen_offsets=seen_offsets.numpy(),
        user_ids=users.numpy(),
        item_train_reviewers=reviewers,
    )

    # The seen filter decides how many candidates every method must retrieve.
    per_user_seen = np.diff(seen_offsets.numpy())
    write_json(ARTIFACTS / "export_vectors.json", {
        "checkpoint": str(config.output_dir / "best.pt"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "encode_seconds": elapsed,
        "num_test_users": int(len(queries)),
        "num_catalog_items": int(len(catalog_ids)),
        "num_model_items": int(model.num_items),
        "dimension": int(model.hidden_dim),
        "num_short_users": int(loader.dataset.num_short_users),
        "num_cold_targets": int(loader.dataset.num_cold_targets),
        "seen_per_user": {
            "min": int(per_user_seen.min()), "max": int(per_user_seen.max()),
            "mean": float(per_user_seen.mean()),
            "p50": int(np.percentile(per_user_seen, 50)),
            "p99": int(np.percentile(per_user_seen, 99)),
            "p999": int(np.percentile(per_user_seen, 99.9)),
        },
        "query_vector_mb": queries.numel() * 4 / 2**20,
        "item_vector_mb": item_vectors.numel() * 4 / 2**20,
        "environment": run_environment(),
    })
    LOGGER.info("Exported %s queries and %s item vectors in %.1fs",
                len(queries), len(catalog_ids), elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="auto")
    setup_logging()
    export(parser.parse_args())


if __name__ == "__main__":
    main()
