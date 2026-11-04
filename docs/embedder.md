# Embedder

## Model

`embedder.model.SASRec` uses shared item embeddings, learned positional
embeddings, and causal self-attention blocks with residual connections,
LayerNorm, dropout, and a position-wise feed-forward network. Defaults are
`max_len=50`, `hidden_dim=64`, `num_blocks=2`, `num_heads=1`, and `dropout=0.2`.

| Method | Output |
| --- | --- |
| `forward(input_ids, padding_mask=None)` | Per-position features `[B, L, D]`; padded positions are zero. |
| `encode(input_ids, padding_mask=None)` | The last valid feature `[B, D]`; empty histories raise an error. |
| `score_candidates(input_ids, candidate_ids, padding_mask=None)` | Raw inner-product scores `[B, C]` for shared `[C]` or per-history `[B, C]` candidate IDs. |
| `get_item_embeddings(item_ids=None)` | Selected item embeddings, or all embeddings for IDs `1` through `num_items`. |
| `compute_loss(input_ids, targets, negative_ids, loss_mask, padding_mask=None)` | Mean InfoNCE loss over valid training positions. |

For example, one training step on CPU is:

```python
import torch

from embedder.data_utils import create_dataloaders
from embedder.model import SASRec

N = 64
loaders = create_dataloaders(data, max_len=50, num_negatives=N)
num_items = loaders["train"].dataset.sequences.num_items
model = SASRec(num_items=num_items, max_len=50)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

batch = next(iter(loaders["train"]))
model.train()
optimizer.zero_grad()
loss = model.compute_loss(
    input_ids=batch["input_ids"],
    targets=batch["targets"],
    negative_ids=batch["negative_ids"],
    loss_mask=batch["loss_mask"],
    padding_mask=batch["padding_mask"],
)
loss.backward()
optimizer.step()
```

Here, `data` is the interaction dictionary returned by `csv_to_tensor` or its
saved `.pt` path. `num_negatives` defaults to `1`; pass the desired $N$
explicitly. Move the model and batch tensors to the same device for GPU training.
Use `model.eval()` and `torch.no_grad()` for inference. Candidate selection and
filtering, including the training catalog and previously seen items, are handled
by the caller.

## Loss Function

The SASRec model is trained with InfoNCE loss at a fixed temperature of
$\tau = 1$. At each valid sequence position, the model compares one positive
item (the next observed item) against $N$ negative items supplied by the
DataLoader. Here, $N \geq 1$ denotes the number of negatives per position.

### Training Batch

Let $B$ be the batch size, $L$ the maximum sequence length, and $D$ the embedding
dimension.

| Field | Shape | Description |
| --- | --- | --- |
| `input_ids` | `[B, L]` | Chronological item sequences with left padding. |
| `targets` | `[B, L]` | Positive next-item IDs for each sequence position. |
| `negative_ids` | `[B, L, N]` | Negative item IDs sampled by the DataLoader. |
| `padding_mask` | `[B, L]` | `True` at padded input positions. |
| `loss_mask` | `[B, L]` | `True` at positions included in the loss. |

Item ID `0` is reserved for padding. Negative IDs at padded positions are also
set to `0`; these positions are excluded from the loss.

### Negative Sampling

The DataLoader accepts `num_negatives=N` and samples negatives uniformly with
replacement from the training item catalog. For each user, the candidate pool
excludes padding and every item in the user's full training history, including
items removed by sequence truncation and positive targets. Validation and test
interactions are not used to construct this exclusion set.

Negatives are resampled whenever a training sample is fetched, with randomness
controlled by the DataLoader seed. If a user has no eligible negative items,
sampling must raise a clear error.

### Objective

Let $h_{b,t} \in \mathbb{R}^{D}$ be the model output at batch row $b$ and sequence
position $t$, and let $e(i) \in \mathbb{R}^{D}$ be the shared item embedding for
item $i$. Denote the positive item by $y_{b,t}$ and the $j$-th negative item by
$n_{b,t,j}$, where $j \in \{1, \ldots, N\}$.

Scores are unnormalized inner products:

$$
s^{+}_{b,t} = h_{b,t}^{\top} e(y_{b,t}),
\qquad
s^{-}_{b,t,j} = h_{b,t}^{\top} e(n_{b,t,j}).
$$

Define the set of valid training positions as

$$
\mathcal{V}
= \{(b,t) \mid \texttt{loss\_mask}_{b,t} = \mathrm{True}\}.
$$

With temperature fixed at $1$, the batch loss is

$$
\mathcal{L}
= -\frac{1}{|\mathcal{V}|}
\sum_{(b,t) \in \mathcal{V}}
\log
\frac{\exp(s^{+}_{b,t})}
{\exp(s^{+}_{b,t}) + \sum_{j=1}^{N} \exp(s^{-}_{b,t,j})}.
$$

For numerical stability, compute this objective using cross-entropy on raw
logits. Gather the valid positions, concatenate the positive score as column
`0` followed by the $N$ negative scores, and obtain logits of shape
`[M, N + 1]`, where $M = |\mathcal{V}|$. Every class label is `0`, and the loss
is averaged over these $M$ positions. No explicit softmax or exponential is
needed before calling `torch.nn.functional.cross_entropy`. A batch without any
valid training positions raises an error.

This objective follows the
[InfoNCE formulation](https://arxiv.org/html/1807.03748v2#S2.SS3) with one positive
and $N$ negatives per prediction.
