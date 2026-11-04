"""Prepare Amazon Reviews tensors and chronological SASRec DataLoaders."""

from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import SASRecDataset, UserSequences, collate_sasrec_batch


def csv_to_tensor(
    csv_path: str | Path,
    output_path: str | Path,
) -> dict[str, torch.Tensor | list[str | None]]:
    """Convert an interaction CSV, save it with torch.save, and return its data.

    Required columns: user_id, parent_asin, rating, timestamp.
    Row order is preserved; no filtering or train/test splitting is applied.

    The saved dictionary contains four one-dimensional tensors of equal length:
    user_indices and item_indices (int64), ratings (float32), and timestamps
    (int64, Unix milliseconds). IDs are indexed from one in first-seen order.
    Index zero is reserved for padding; both mappings contain None at index zero.
    user_mapping[index] and item_mapping[index] recover the original string IDs.
    Load the file using torch.load(output_path, weights_only=True).
    """
    frame = pd.read_csv(
        csv_path,
        usecols=["user_id", "parent_asin", "rating", "timestamp"],
        dtype={
            "user_id": str,
            "parent_asin": str,
            "rating": "float32",
            "timestamp": "int64",
        },
        keep_default_na=False,
    )
    if frame.empty:
        raise ValueError("The CSV must contain at least one interaction.")
    if frame[["user_id", "parent_asin"]].eq("").any().any():
        raise ValueError("User and item IDs must not be empty.")
    if not frame["rating"].between(1.0, 5.0).all():
        raise ValueError("Ratings must be finite values between 1.0 and 5.0.")

    user_indices, user_mapping = pd.factorize(frame["user_id"], sort=False)
    item_indices, item_mapping = pd.factorize(frame["parent_asin"], sort=False)

    data = {
        "user_indices": torch.as_tensor(user_indices + 1, dtype=torch.int64),
        "item_indices": torch.as_tensor(item_indices + 1, dtype=torch.int64),
        "ratings": torch.from_numpy(frame["rating"].to_numpy(copy=True)),
        "timestamps": torch.from_numpy(frame["timestamp"].to_numpy(copy=True)),
        "user_mapping": [None] + user_mapping.tolist(),
        "item_mapping": [None] + item_mapping.tolist(),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output_path)
    return data


def build_user_sequences(
    data: dict[str, torch.Tensor | list[str | None]],
) -> UserSequences:
    """Group all interactions by user and timestamp, preserving timestamp ties.

    Ratings are not used to filter or weight interactions. Index zero is reserved
    for padding. User u occupies items[offsets[u]:offsets[u + 1]], so offsets has
    num_users + 2 entries and offsets[0] == offsets[1] == 0.
    """
    users = data["user_indices"]
    items = data["item_indices"]
    timestamps = data["timestamps"]
    user_mapping = data["user_mapping"]
    item_mapping = data["item_mapping"]
    for name, values in (
        ("user_indices", users), ("item_indices", items), ("timestamps", timestamps)
    ):
        if not isinstance(values, torch.Tensor) or values.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional tensor.")
        if values.dtype != torch.int64 or values.device.type != "cpu":
            raise ValueError(f"{name} must be a CPU int64 tensor.")
    if not len(users) or not (len(users) == len(items) == len(timestamps)):
        raise ValueError("Interaction tensors must have the same nonzero length.")
    if not user_mapping or not item_mapping:
        raise ValueError("User and item mappings must include padding at zero.")
    if user_mapping[0] is not None or item_mapping[0] is not None:
        raise ValueError("Mapping index zero must be None (padding).")
    num_users = len(user_mapping) - 1
    if bool(((users < 1) | (users > num_users)).any()):
        raise ValueError("User indices must reference non-padding mapping entries.")
    if bool(((items < 1) | (items >= len(item_mapping))).any()):
        raise ValueError("Item indices must reference non-padding mapping entries.")

    # Stable sorting keeps original CSV row order when timestamps are equal.
    order = torch.argsort(timestamps, stable=True)
    order = order[torch.argsort(users[order], stable=True)]
    counts = torch.bincount(users, minlength=num_users + 1)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
    return UserSequences(
        items=items[order],
        timestamps=timestamps[order],
        offsets=offsets,
        user_mapping=user_mapping,
        item_mapping=item_mapping,
    )


def create_dataloaders(
    data: dict[str, torch.Tensor | list[str | None]] | str | Path,
    *,
    batch_size: int = 256,
    max_len: int = 50,
    num_negatives: int = 1,
    num_workers: int = 0,
    seed: int = 42,
    splits: tuple[Literal["train", "valid", "test"], ...] = ("train", "valid", "test"),
) -> dict[str, DataLoader]:
    """Create requested loaders from csv_to_tensor's result or .pt file.

    ``splits`` selects which datasets and loaders are constructed. Selecting
    only train/valid preserves the original chronological split boundaries and
    leaves the test interaction held out. Split seeds do not depend on which
    other splits are requested.

    For each chronological history h, train is h[:-2], validation targets h[-2],
    and test targets h[-1]. Validation inputs use train; test inputs also include
    the validation interaction. All inputs use left padding with item zero.
    Only train is shuffled, reproducibly using seed.

    Train batches contain user_ids [B], input_ids/targets/padding_mask/loss_mask
    [B, max_len], plus negative_ids [B, max_len, num_negatives]. Negatives are
    resampled on access from the training catalog, excluding each user's full
    training history. Sampling is reproducible for a fixed seed and worker count.
    A training history covering the entire catalog raises an error on access.
    Evaluation targets have shape [B]; seen_items and seen_offsets
    pack the full untruncated histories used to exclude previously seen items.
    The dataset's catalog_mask identifies training items (padding is False),
    and causal_mask [max_len, max_len] blocks attention to future positions.
    num_short_users and num_cold_targets report excluded queries on each dataset.
    """
    if batch_size < 1 or max_len < 1 or num_negatives < 1 or num_workers < 0:
        raise ValueError("batch_size/max_len/num_negatives must be positive; num_workers >= 0.")
    if (
        not splits or any(split not in {"train", "valid", "test"} for split in splits)
        or len(set(splits)) != len(splits)
    ):
        raise ValueError("splits must contain distinct entries from 'train', 'valid', and 'test'.")
    if isinstance(data, (str, Path)):
        data = torch.load(data, map_location="cpu", weights_only=True)
    sequences = build_user_sequences(data)
    lengths = sequences.offsets[1:] - sequences.offsets[:-1]
    eligible_users = lengths.ge(4)
    user_ids = torch.nonzero(eligible_users, as_tuple=False).flatten()
    if not len(user_ids):
        raise ValueError("At least one user needs four or more interactions.")

    # Build the catalog strictly from eligible users' training interactions.
    train_mask = torch.repeat_interleave(eligible_users, lengths)
    ends = sequences.offsets[user_ids + 1]
    train_mask[ends - 1] = False
    train_mask[ends - 2] = False
    catalog_mask = torch.zeros(sequences.num_items + 1, dtype=torch.bool)
    catalog_mask[sequences.items[train_mask]] = True

    loaders = {}
    for split in splits:
        index = ("train", "valid", "test").index(split)
        dataset = SASRecDataset(
            sequences, split, max_len, user_ids, catalog_mask,
            num_negatives=num_negatives, seed=seed + index,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            collate_fn=collate_sasrec_batch,
            generator=torch.Generator().manual_seed(seed + index),
        )
    return loaders
