"""Causal SASRec encoder with sampled InfoNCE training at temperature one."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SASRecBlock(nn.Module):
    """Pre-normalized self-attention and a position-wise feed-forward network."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.attention_norm(hidden)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            attn_mask=attention_mask, need_weights=False,
        )
        hidden = hidden + self.attention_dropout(attended)
        hidden = hidden + self.feed_forward(self.feed_forward_norm(hidden))
        return hidden.masked_fill(padding_mask.unsqueeze(-1), 0)


class SASRec(nn.Module):
    """Encode item histories and score items using shared item embeddings.

    Item IDs are in [1, num_items]; zero is padding. ``forward`` returns
    [B, L, D] features, while ``encode`` returns the last valid feature [B, D].
    ``compute_loss`` consumes DataLoader negatives [B, L, N] and applies
    PyTorch cross-entropy to one positive and N negative inner-product logits.
    The temperature is fixed at one. Candidate filtering belongs to the caller.
    """

    def __init__(
        self,
        num_items: int,
        max_len: int = 50,
        hidden_dim: int = 64,
        num_blocks: int = 2,
        num_heads: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if min(num_items, max_len, hidden_dim, num_blocks, num_heads) < 1:
            raise ValueError("Item count, lengths, dimensions, blocks and heads must be positive.")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.num_items = num_items
        self.max_len = max_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [SASRecBlock(hidden_dim, num_heads, dropout) for _ in range(num_blocks)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def _resolve_padding_mask(
        self, input_ids: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[0] < 1:
            raise ValueError("input_ids must have shape [B, L] with B >= 1.")
        if not 1 <= input_ids.shape[1] <= self.max_len:
            raise ValueError("Sequence length must be between 1 and max_len.")
        if padding_mask is None:
            return input_ids.eq(0)
        if padding_mask.shape != input_ids.shape or padding_mask.dtype != torch.bool:
            raise ValueError("padding_mask must be boolean with shape [B, L].")
        return padding_mask | input_ids.eq(0)

    def forward(
        self, input_ids: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return causal features [B, L, D], with zero at padded positions."""
        padding_mask = self._resolve_padding_mask(input_ids, padding_mask)
        length = input_ids.shape[1]
        positions = torch.arange(length, device=input_ids.device)
        hidden = (
            self.item_embedding(input_ids) * math.sqrt(self.hidden_dim)
            + self.position_embedding(positions)
        )
        hidden = self.embedding_dropout(hidden)
        hidden = hidden.masked_fill(padding_mask.unsqueeze(-1), 0)

        attention_mask = self.causal_mask[:length, :length].unsqueeze(0)
        attention_mask = attention_mask | padding_mask.unsqueeze(1)
        # Padded queries may attend to themselves to avoid fully masked rows.
        # Their outputs are zeroed after every block and hidden from valid queries.
        attention_mask = attention_mask & ~torch.diag_embed(padding_mask)
        attention_mask = attention_mask.repeat_interleave(self.num_heads, dim=0)
        for block in self.blocks:
            hidden = block(hidden, attention_mask, padding_mask)
        return self.final_norm(hidden).masked_fill(padding_mask.unsqueeze(-1), 0)

    def encode(
        self, input_ids: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the last valid feature [B, D]; reject empty histories."""
        padding_mask = self._resolve_padding_mask(input_ids, padding_mask)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        last_positions = positions.expand_as(input_ids).masked_fill(padding_mask, -1).amax(1)
        if bool(last_positions.lt(0).any()):
            raise ValueError("encode requires at least one non-padding item per history.")
        hidden = self(input_ids, padding_mask)
        rows = torch.arange(input_ids.shape[0], device=input_ids.device)
        return hidden[rows, last_positions]

    def score_candidates(
        self,
        input_ids: torch.Tensor,
        candidate_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B, C] scores for shared [C] or per-history [B, C] candidates."""
        if candidate_ids.ndim not in (1, 2):
            raise ValueError("candidate_ids must have shape [C] or [B, C].")
        if candidate_ids.ndim == 2 and candidate_ids.shape[0] != input_ids.shape[0]:
            raise ValueError("Per-history candidates must have the same batch size as inputs.")
        queries = self.encode(input_ids, padding_mask)
        candidates = self.item_embedding(candidate_ids)
        if candidate_ids.ndim == 1:
            return queries @ candidates.T
        return torch.bmm(candidates, queries.unsqueeze(-1)).squeeze(-1)

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        negative_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return mean InfoNCE loss over valid positions, with temperature one."""
        padding_mask = self._resolve_padding_mask(input_ids, padding_mask)
        if targets.shape != input_ids.shape:
            raise ValueError("targets must have shape [B, L].")
        if loss_mask.shape != input_ids.shape or loss_mask.dtype != torch.bool:
            raise ValueError("loss_mask must be boolean with shape [B, L].")
        if (
            negative_ids.ndim != 3
            or negative_ids.shape[:2] != input_ids.shape
            or negative_ids.shape[2] < 1
        ):
            raise ValueError("negative_ids must have shape [B, L, N] with N >= 1.")
        valid = loss_mask & ~padding_mask & targets.ne(0)
        if not bool(valid.any()):
            raise ValueError("The loss requires at least one valid training position.")

        queries = self(input_ids, padding_mask)[valid]
        candidate_ids = torch.cat([targets[valid].unsqueeze(1), negative_ids[valid]], dim=1)
        if bool(candidate_ids.eq(0).any()):
            raise ValueError("Positive and negative candidates at valid positions cannot be padding.")
        candidates = self.item_embedding(candidate_ids)
        logits = torch.bmm(candidates, queries.unsqueeze(-1)).squeeze(-1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)

    def get_item_embeddings(self, item_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Return selected item vectors, or all item vectors excluding padding."""
        if item_ids is None:
            return self.item_embedding.weight[1:]
        return self.item_embedding(item_ids)

    def embedding_regularization_loss(
        self, catalog_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return half the sum of squared item weights, excluding padding.

        An optional boolean mask of shape [num_items + 1] selects the training
        catalog. Each selected item contributes once, independent of batch
        frequency. Position embeddings and encoder parameters are excluded.
        """
        embeddings = self.get_item_embeddings()
        if catalog_mask is not None:
            if catalog_mask.shape != (self.num_items + 1,) or catalog_mask.dtype != torch.bool:
                raise ValueError("catalog_mask must be boolean with shape [num_items + 1].")
            embeddings = embeddings[catalog_mask[1:].to(embeddings.device)]
        return 0.5 * embeddings.square().sum()
