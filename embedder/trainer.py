"""Train SASRec embeddings and log full-catalog validation ranking metrics."""

import argparse
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from embedder.data_utils import create_dataloaders
from embedder.model import SASRec
from embedder.prepare_data import DEFAULT_CONFIG, load_or_create_data
from embedder.training_config import TrainerConfig, load_trainer_config

EVAL_KS = (10, 20, 50, 100)
LOGGER = logging.getLogger("embedder.trainer")


def metrics_from_ranks(
    ranks: torch.Tensor, ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, float]:
    """Macro-average metrics for one held-out item per user (one-based ranks)."""
    if ranks.ndim != 1 or not ranks.numel() or bool((ranks < 1).any()):
        raise ValueError("Metrics require a nonempty vector of positive ranks.")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("Metric cutoffs must be positive.")
    ranks = ranks.to(dtype=torch.float64)
    discounts = 1.0 / torch.log2(ranks + 1.0)
    metrics = {}
    for k in ks:
        hits = ranks.le(k)
        hit_rate = hits.double().mean().item()
        metrics[f"Recall@{k}"] = hit_rate
        metrics[f"NDCG@{k}"] = (discounts * hits).mean().item()
        metrics[f"HR@{k}"] = hit_rate
    return metrics


@torch.inference_mode()
def evaluate(
    model: SASRec,
    loader: DataLoader,
    device: torch.device,
    *,
    item_chunk_size: int = 4096,
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, float]:
    """Rank held-out items against the entire training catalog in chunks.

    Exclude padding, cold items, and each user's full seen history. A repeated
    held-out target stays eligible. Equal scores favor the smaller item ID.
    Chunking bounds score memory to [batch_size, item_chunk_size + max(ks)].
    Retaining the best max(ks) candidates gives exact metrics at every cutoff
    without sampling evaluation negatives.
    """
    if item_chunk_size < 1:
        raise ValueError("item_chunk_size must be positive.")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("Metric cutoffs must be positive.")
    if loader.dataset.split not in {"valid", "test"}:
        raise ValueError("Evaluation requires a validation or test loader.")
    if not len(loader.dataset):
        raise ValueError("No eligible evaluation users remain after filtering cold targets.")
    model.eval()
    catalog_mask = loader.dataset.catalog_mask.to(device)
    all_ranks = []
    for batch in loader:
        inputs = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        queries = model.encode(inputs, batch["padding_mask"].to(device))
        target_scores = (queries * model.get_item_embeddings(targets)).sum(dim=1)
        if not bool(torch.isfinite(target_scores).all()):
            raise ValueError("Evaluation produced non-finite target scores.")

        seen_items = batch["seen_items"].to(device)
        offsets = batch["seen_offsets"].to(device)
        seen_rows = torch.repeat_interleave(
            torch.arange(len(targets), device=device), offsets[1:] - offsets[:-1],
            output_size=len(seen_items),
        )
        exclude_seen = seen_items.ne(targets[seen_rows])
        top_scores = queries.new_empty((len(targets), 0))
        top_ids = torch.empty((len(targets), 0), dtype=torch.long, device=device)
        max_k = min(max(ks), model.num_items)
        for start in range(1, model.num_items + 1, item_chunk_size):
            end = min(start + item_chunk_size, model.num_items + 1)
            candidate_ids = torch.arange(start, end, device=device)
            scores = queries @ model.item_embedding.weight[start:end].T
            scores.masked_fill_(~catalog_mask[start:end].unsqueeze(0), -torch.inf)
            in_chunk = exclude_seen & seen_items.ge(start) & seen_items.lt(end)
            scores[seen_rows[in_chunk], seen_items[in_chunk] - start] = -torch.inf
            merged_scores = torch.cat([top_scores, scores], dim=1)
            merged_ids = torch.cat([top_ids, candidate_ids.expand(len(targets), -1)], dim=1)
            # Earlier chunks have smaller IDs. Stable sorting preserves their
            # precedence, and ID order within each score tie, across merges.
            order = torch.argsort(merged_scores, dim=1, descending=True, stable=True)[:, :max_k]
            top_scores = merged_scores.gather(1, order)
            top_ids = merged_ids.gather(1, order)
        matches = top_ids.eq(targets[:, None])
        ranks = torch.where(matches.any(1), matches.long().argmax(1) + 1, max(ks) + 1)
        all_ranks.append(ranks.cpu())
    return metrics_from_ranks(torch.cat(all_ranks), ks)


def train_one_epoch(
    model: SASRec,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    grad_clip: float = 1.0,
    log_every: int = 100,
    embedding_reg_weight: float = 1e-6,
    catalog_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Train with InfoNCE plus item L2; return losses averaged by position.

    ``embedding_reg_loss`` is the weighted regularization contribution to the
    total ``loss``. Passing zero skips regularization entirely.
    """
    if not math.isfinite(embedding_reg_weight) or embedding_reg_weight < 0:
        raise ValueError("embedding_reg_weight must be finite and nonnegative.")
    model.train()
    totals = {"loss": 0.0, "info_nce_loss": 0.0, "embedding_reg_loss": 0.0}
    total_positions = 0
    if catalog_mask is not None:
        catalog_mask = catalog_mask.to(device)
    for step, batch in enumerate(loader, start=1):
        arguments = {
            key: batch[key].to(device) for key in (
                "input_ids", "targets", "negative_ids", "loss_mask", "padding_mask"
            )
        }
        optimizer.zero_grad(set_to_none=True)
        info_nce_loss = model.compute_loss(**arguments)
        embedding_reg_loss = (
            embedding_reg_weight * model.embedding_regularization_loss(catalog_mask)
            if embedding_reg_weight > 0 else info_nce_loss.new_zeros(())
        )
        loss = info_nce_loss + embedding_reg_loss
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"Non-finite training loss at step {step}.")
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        positions = int((
            arguments["loss_mask"] & ~arguments["padding_mask"] & arguments["targets"].ne(0)
        ).sum())
        for name, component in (
            ("loss", loss), ("info_nce_loss", info_nce_loss),
            ("embedding_reg_loss", embedding_reg_loss),
        ):
            totals[name] += component.item() * positions
        total_positions += positions
        if log_every and (step % log_every == 0 or step == len(loader)):
            LOGGER.info(
                "  step %s/%s loss=%.6f info_nce_loss=%.6f embedding_reg_loss=%.6f",
                step, len(loader), totals["loss"] / total_positions,
                totals["info_nce_loss"] / total_positions,
                totals["embedding_reg_loss"] / total_positions,
            )
    if not total_positions:
        raise ValueError("The training loader contains no valid training positions.")
    return {name: value / total_positions for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        config = load_trainer_config(args.config)
    except ValueError as error:
        parser.error(str(error))
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    LOGGER.addHandler(handler)
    try:
        LOGGER.info("Configuration file: %s", args.config.expanduser().resolve())
        LOGGER.info("Training configuration: %s", asdict(config))
        _run_training(config)
    except Exception:
        LOGGER.exception("Training failed")
        raise
    finally:
        LOGGER.removeHandler(handler)
        handler.close()


def _run_training(config: TrainerConfig) -> None:
    output_dir = config.output_dir
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if config.device == "auto" else torch.device(config.device)
    data = load_or_create_data(config.csv_path, config.cache_path, logger=LOGGER)
    loaders = create_dataloaders(
        data, batch_size=config.batch_size, max_len=config.max_len,
        num_negatives=config.num_negatives, num_workers=config.num_workers, seed=config.seed,
    )
    train_dataset = loaders["train"].dataset
    valid_dataset = loaders["valid"].dataset
    if not len(valid_dataset):
        raise ValueError("No eligible validation users remain after filtering cold targets.")
    model_config = {
        "num_items": train_dataset.sequences.num_items,
        "max_len": config.max_len,
        "hidden_dim": config.hidden_dim,
        "num_blocks": config.num_blocks,
        "num_heads": config.num_heads,
        "dropout": config.dropout,
    }
    model = SASRec(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    LOGGER.info(
        f"Device: {device} | train users: {len(train_dataset):,} | "
        f"validation users: {len(valid_dataset):,} | "
        f"training catalog: {int(train_dataset.catalog_mask.sum()):,} items\n"
        f"Excluded short users: {train_dataset.num_short_users:,} | "
        f"cold validation targets: {valid_dataset.num_cold_targets:,}\n"
        "Validation: full training catalog, seen items excluded, target retained; "
        "one target per user (Recall@k = HR@k).",
    )
    best_score = -math.inf
    best_epoch = 0
    early_stop_score = -math.inf
    epochs_without_improvement = 0
    if config.patience:
        LOGGER.info(
            "Early stopping: monitor=NDCG@10, patience=%s, min_delta=%s",
            config.patience, config.min_delta,
        )
    else:
        LOGGER.info("Early stopping disabled (patience=0).")
    history = []
    for epoch in range(1, config.epochs + 1):
        started = time.monotonic()
        LOGGER.info("Epoch %s/%s", epoch, config.epochs)
        losses = train_one_epoch(
            model, loaders["train"], optimizer, device,
            grad_clip=config.grad_clip, log_every=config.log_every,
            embedding_reg_weight=config.embedding_reg_weight,
            catalog_mask=train_dataset.catalog_mask,
        )
        LOGGER.info("  Running full-catalog validation...")
        metrics = evaluate(
            model, loaders["valid"], device, item_chunk_size=config.item_chunk_size,
        )
        LOGGER.info(
            "  train_loss=%.6f info_nce_loss=%.6f embedding_reg_loss=%.6f | elapsed=%.1fs",
            losses["loss"], losses["info_nce_loss"], losses["embedding_reg_loss"],
            time.monotonic() - started,
        )
        LOGGER.info("    k     Recall@k      NDCG@k        HR@k")
        for k in EVAL_KS:
            LOGGER.info(
                "  %3d     %.6f     %.6f     %.6f",
                k, metrics[f"Recall@{k}"], metrics[f"NDCG@{k}"], metrics[f"HR@{k}"],
            )
        history.append({
            "epoch": epoch,
            "train_loss": losses["loss"],
            "train_info_nce_loss": losses["info_nce_loss"],
            "train_embedding_reg_loss": losses["embedding_reg_loss"],
            "validation": metrics,
        })
        if metrics["NDCG@10"] > best_score:
            best_score = metrics["NDCG@10"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_config": model_config,
                "model_state_dict": model.state_dict(),
                "embedding_reg_weight": config.embedding_reg_weight,
                "metrics": metrics,
                "catalog_mask": train_dataset.catalog_mask,
                "item_mapping": train_dataset.sequences.item_mapping,
            }, output_dir / "best.pt")
            torch.save({
                "item_ids": torch.arange(1, model.num_items + 1),
                "embeddings": model.get_item_embeddings().detach().cpu(),
                "item_mapping": train_dataset.sequences.item_mapping[1:],
                "catalog_mask": train_dataset.catalog_mask[1:],
            }, output_dir / "item_embeddings.pt")
            LOGGER.info("  Saved best model and item embeddings (NDCG@10=%.6f).", best_score)
        with (output_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2, allow_nan=False)
        if config.patience:
            score = metrics["NDCG@10"]
            if score > early_stop_score + config.min_delta:
                early_stop_score = score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                LOGGER.info(
                    "  No significant NDCG@10 improvement: %s/%s epochs "
                    "(current=%.6f, reference=%.6f, min_delta=%s).",
                    epochs_without_improvement, config.patience,
                    score, early_stop_score, config.min_delta,
                )
            if epochs_without_improvement >= config.patience:
                LOGGER.info(
                    "Early stopping at epoch %s after %s validation epochs without "
                    "significant NDCG@10 improvement. Best epoch: %s (NDCG@10=%.6f).",
                    epoch, epochs_without_improvement, best_epoch, best_score,
                )
                break
    LOGGER.info("Best epoch: %s | validation NDCG@10=%.6f", best_epoch, best_score)
    LOGGER.info("Artifacts: %s", output_dir)


if __name__ == "__main__":
    main()
