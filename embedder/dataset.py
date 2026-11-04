"""SASRec datasets backed by compact, chronological user histories."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import Dataset, default_collate, get_worker_info


@dataclass
class UserSequences:
    items: torch.Tensor
    timestamps: torch.Tensor
    offsets: torch.Tensor
    user_mapping: list[str | None]
    item_mapping: list[str | None]

    @property
    def num_users(self) -> int:
        return len(self.user_mapping) - 1

    @property
    def num_items(self) -> int:
        return len(self.item_mapping) - 1


class SASRecDataset(Dataset):
    """Return left-padded inputs for chronological leave-one-out splits.

    Users need at least four interactions: two train interactions, one validation
    target, and one test target. Shorter histories remain in UserSequences but
    are excluded from all loaders. Evaluation targets outside the training
    catalog are excluded without changing the original split boundaries.

    ``padding_mask`` and ``causal_mask`` use True for blocked positions, as in
    PyTorch MultiheadAttention. Apply ``loss_mask`` to training losses. Targets
    are next-item indices, not ratings. Training samples include N negatives per
    valid position, drawn uniformly with replacement from the training catalog
    excluding the user's full training history.
    """

    def __init__(
        self,
        sequences: UserSequences,
        split: Literal["train", "valid", "test"],
        max_len: int,
        user_ids: torch.Tensor,
        catalog_mask: torch.Tensor,
        num_negatives: int = 1,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "valid", "test"}:
            raise ValueError("split must be 'train', 'valid', or 'test'.")
        if max_len < 1:
            raise ValueError("max_len must be positive.")
        if num_negatives < 1:
            raise ValueError("num_negatives must be positive.")
        self.sequences = sequences
        self.split = split
        self.max_len = max_len
        self.catalog_mask = catalog_mask
        self.catalog_ids = catalog_mask.nonzero(as_tuple=False).flatten()
        self.num_negatives = num_negatives
        self._negative_seed = seed
        self._negative_generator = torch.Generator().manual_seed(seed)
        self.num_short_users = int(
            ((sequences.offsets[2:] - sequences.offsets[1:-1]) < 4).sum()
        )
        self.num_cold_targets = 0
        if split != "train":
            ends = sequences.offsets[user_ids + 1]
            target_positions = ends - (2 if split == "valid" else 1)
            eligible = catalog_mask[sequences.items[target_positions]]
            self.num_cold_targets = int((~eligible).sum())
            user_ids = user_ids[eligible]
        self.user_ids = user_ids
        self.causal_mask = torch.triu(
            torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1
        )

    def __len__(self) -> int:
        return len(self.user_ids)

    def _left_pad(self, values: torch.Tensor) -> torch.Tensor:
        values = values[-self.max_len :]
        padded = torch.zeros(self.max_len, dtype=torch.int64)
        if values.numel():
            padded[-len(values) :] = values
        return padded

    def _sample_negatives(
        self, train_history: torch.Tensor, loss_mask: torch.Tensor
    ) -> torch.Tensor:
        worker = get_worker_info()
        if worker is not None and self._negative_seed != worker.seed:
            self._negative_seed = worker.seed
            self._negative_generator.manual_seed(worker.seed)

        seen = torch.unique(train_history[self.catalog_mask[train_history]])
        num_available = len(self.catalog_ids) - len(seen)
        if num_available < 1:
            raise ValueError("The user's training history leaves no eligible negative items.")

        negatives = torch.zeros(self.max_len, self.num_negatives, dtype=torch.int64)
        ranks = torch.randint(
            num_available, (int(loss_mask.sum()), self.num_negatives),
            generator=self._negative_generator,
        )
        # Map unseen-item ranks to catalog positions without constructing a
        # catalog-sized exclusion mask for every user or using rejection loops.
        excluded_positions = torch.searchsorted(self.catalog_ids, seen)
        gap_boundaries = excluded_positions - torch.arange(len(seen))
        positions = ranks + torch.searchsorted(gap_boundaries, ranks, right=True)
        negatives[loss_mask] = self.catalog_ids[positions]
        return negatives

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        user_id = self.user_ids[index]
        start = int(self.sequences.offsets[user_id])
        end = int(self.sequences.offsets[user_id + 1])
        history = self.sequences.items[start:end]

        if self.split == "train":
            train = history[:-2]
            input_ids = self._left_pad(train[:-1])
            targets = self._left_pad(train[1:])
            loss_mask = targets.ne(0)
            return {
                "user_ids": user_id,
                "input_ids": input_ids,
                "targets": targets,
                "padding_mask": input_ids.eq(0),
                "loss_mask": loss_mask,
                "negative_ids": self._sample_negatives(train, loss_mask),
            }

        target_position = -2 if self.split == "valid" else -1
        seen_items = history[:target_position]
        # Keep the full seen history for ranking filters, but do not feed
        # untrained item embeddings into the model's input sequence.
        known_history = seen_items[self.catalog_mask[seen_items]]
        input_ids = self._left_pad(known_history)
        return {
            "user_ids": user_id,
            "input_ids": input_ids,
            "targets": history[target_position],
            "padding_mask": input_ids.eq(0),
            "seen_items": seen_items,
        }


def collate_sasrec_batch(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Stack fixed-size tensors and pack full evaluation histories separately."""
    batch = default_collate(
        [{key: value for key, value in sample.items() if key != "seen_items"}
         for sample in samples]
    )
    if "seen_items" in samples[0]:
        histories = [sample["seen_items"] for sample in samples]
        lengths = torch.tensor([len(history) for history in histories])
        batch["seen_items"] = torch.cat(histories)
        batch["seen_offsets"] = torch.cat(
            [torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)]
        )
    return batch
