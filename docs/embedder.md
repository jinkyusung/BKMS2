# Embedder

## Training and validation

Manage all data paths, model settings, training options, evaluation memory, and
logging in `embedder/config.yaml`. Train from the repository root:

```bash
conda run --no-capture-output -n BKMS2 python -m embedder.trainer
```

Direct execution with `python embedder/trainer.py` also works. The only trainer
CLI option is `--config path/to/config.yaml`, which selects a different complete
configuration. Every setting must be present in YAML; missing or unknown keys,
invalid types, and out-of-range values are rejected before training.

For example, edit these entries in the configuration file:

```yaml
epochs: 1000
batch_size: 4096
hidden_dim: 256
num_heads: 2
lr: 0.001
embedding_reg_weight: 1.0e-6
monitor_metric: Recall@50
patience: 10
min_delta: 0.0
device: auto
```

`device: auto` uses CUDA when available and otherwise CPU; select `cpu` or
`cuda:0` explicitly when needed. Model keys include `max_len`, `hidden_dim`,
`num_blocks`, `num_heads`, and `dropout`. Set `num_workers` for data loading,
`grad_clip` for gradient clipping (default `1.0`, `0` disables it), and
`log_every` for training step logs (default `100`, `0` disables them).
The CSV is converted only if the tensor cache is missing.

Model selection and early stopping monitor validation **Recall@50**
(`monitor_metric: Recall@50`). The monitor can be any reported Recall, NDCG,
or HR metric at k = 10, 20, 50, 100, and higher values are better.
By default, training stops after
**6 consecutive validation epochs without improvement** (`patience: 6`), up to
the maximum `epochs`. Set `patience: 0` to disable early stopping.
`min_delta` sets the minimum absolute increase required to reset patience
(default `0.0`); the score must exceed the last significant improvement by
strictly more than this amount. Smaller gains can accumulate toward that
threshold. The best model checkpoint still tracks the highest observed
monitored metric, including smaller gains. The stopping epoch and reason are logged, and
`history.json` includes every completed epoch, including the final one.

Every epoch writes training loss and validation **Recall@k, NDCG@k, HR@k** for
**k = 10, 20, 50, 100** to `train.log` in the output directory. Normal training
and data-loading messages go to this file instead of the console. Log entries
include timestamps and severity levels; runtime exceptions include tracebacks.
Follow progress with `tail -f checkpoints/sasrec_final/train.log`.
Validation holds out the penultimate interaction per
eligible user and ranks it against the entire training item catalog using raw
inner products. Padding, items absent from training, and all previously seen
items are excluded, including history truncated from the model input. A
held-out target that also appears in the history remains eligible. Ties favor
the smaller item ID. Cold validation targets and users with fewer than four
interactions are excluded and their counts are logged. The trainer constructs
only train and validation loaders, and its evaluation function accepts only a
validation loader. The final chronological interaction stays reserved for test;
the existing split boundaries remain `train = h[:-2]`, `valid = h[-2]`.
The shared data utility can construct a test loader separately when requested.

Each user has one validation target. For its one-based rank `r`, Recall@k and
HR@k are both `1` when `r <= k`, otherwise `0`; NDCG@k is `1 / log2(r + 1)`
when `r <= k`, otherwise `0`. Metrics average equally over eligible users.
Small catalogs use the same definitions even when `k` exceeds the catalog size.
Evaluation scores items in chunks (`item_chunk_size: 4096`) to bound memory;
it does not sample evaluation negatives.

Outputs go to `checkpoints/sasrec_final/` by default; override with
`output_dir` in YAML. Relative paths resolve from the repository root.
The directory contains:

- `train.log`: resolved configuration, data-loading messages, training progress,
  validation metrics, saved model details, and runtime errors.
- `best.pt`: model weights, model configuration, regularization coefficient, item mapping, catalog mask,
  epoch, validation metrics, and monitor name/score for the highest validation
  Recall@50 (or the metric chosen by `monitor_metric`).
- `history.json`: total training loss, InfoNCE loss, weighted embedding
  regularization loss, and all validation metrics for each epoch.

An existing output directory is reused and its artifacts, including `train.log`,
are overwritten on each run.
The trainer writes one model `.pt` file, `best.pt`. Its `model_state_dict`
contains all learned parameters, including item embeddings. Load the selected
model and obtain its embeddings with:

```python
import torch

from embedder.model import SASRec

checkpoint = torch.load("checkpoints/sasrec_final/best.pt", map_location="cpu", weights_only=True)
model = SASRec(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

trained_vectors = model.get_item_embeddings().detach()[checkpoint["catalog_mask"][1:]]
```

## Test evaluation

Run the standalone evaluator at the repository root after training:

```bash
conda run --no-capture-output -n BKMS2 python evaluate.py
```

`evaluate.py` loads `output_dir/best.pt` using the training YAML selected by
`--config` (default: `embedder/config.yaml`). It restores the architecture and
weights from the checkpoint, so later changes to model settings in YAML do not
change the evaluated model. It loads the original tensor cache, or recreates it
from the configured CSV, and requires its item mapping and reconstructed training
catalog to match the checkpoint. Use the original data: existing checkpoints do
not contain user histories or a dataset fingerprint, so these checks alone cannot
detect every possible change to interactions.

Only the test loader is constructed. For each chronological user history `h`,
the target is `h[-1]`, and the input uses `h[:-1]`, including the validation
interaction, filtered to trained items and truncated to the saved `max_len`.
The candidate catalog still comes strictly from `h[:-2]` across eligible users.
As in validation, users with fewer than four interactions and cold targets are
excluded and counted. The full pre-test history is excluded from candidates,
including truncated interactions; a repeated target remains eligible.

Every catalog candidate is scored by raw inner product, with ties favoring the
smaller internal item ID. The exact target rank is one plus the number of
eligible candidates ahead of it. Ranks are computed beyond 100 as well; no
negative sampling, approximate nearest-neighbor search, or rank cutoff is used.
Target scores are read from the same matrix products as candidate scores to
avoid inconsistent dot-product rounding. Scoring uses float32 without TF32 and
processes item chunks to bound memory, with a preliminary scoring pass over
chunks containing targets. Normal floating-point rounding still applies.

The script prints test Recall@k, NDCG@k, and HR@k for `k = 10, 20, 50, 100`,
using the same per-user definitions as validation. It saves metrics, checkpoint
epoch, eligible/excluded user counts, and evaluation settings to
`test_metrics.json` beside the checkpoint. Training artifacts are not changed.

```bash
conda run --no-capture-output -n BKMS2 python evaluate.py \
  --config embedder/config.yaml \
  --checkpoint checkpoints/sasrec_final/best.pt \
  --device cuda:0 --batch-size 256 --item-chunk-size 4096 \
  --output checkpoints/sasrec_final/test_metrics.json \
  --ranks-output checkpoints/sasrec_final/test_ranks.csv
```

`--ranks-output` optionally exports original `user_id`, original `target_item`,
and full one-based `rank` for every eligible test user as CSV. Resource overrides
`--device`, `--batch-size`, `--item-chunk-size`, and `--num-workers` default to
the training YAML. Relative paths resolve from the repository root, including
when the script is invoked from another directory.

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
| `embedding_regularization_loss(catalog_mask=None)` | Half the sum of squared item weights; padding is excluded and an optional training catalog mask selects eligible items. |

For example, one training step on CPU is:

```python
import torch

from embedder.data_utils import create_dataloaders
from embedder.model import SASRec

N = 64
loaders = create_dataloaders(data, max_len=50, num_negatives=N, splits=("train", "valid"))
num_items = loaders["train"].dataset.sequences.num_items
model = SASRec(num_items=num_items, max_len=50)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

batch = next(iter(loaders["train"]))
model.train()
optimizer.zero_grad()
info_nce_loss = model.compute_loss(
    input_ids=batch["input_ids"],
    targets=batch["targets"],
    negative_ids=batch["negative_ids"],
    loss_mask=batch["loss_mask"],
    padding_mask=batch["padding_mask"],
)
embedding_reg_loss = model.embedding_regularization_loss(loaders["train"].dataset.catalog_mask)
loss = info_nce_loss + 1e-6 * embedding_reg_loss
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

The trainer combines InfoNCE loss at a fixed temperature of $\tau = 1$ with
item embedding L2 regularization. At each valid sequence position, the model compares one positive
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

With temperature fixed at $1$, the InfoNCE loss is

$$
\mathcal{L}_{\mathrm{InfoNCE}}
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

### Embedding Regularization Loss

For the training item catalog $\mathcal{I}_{\mathrm{train}}$, the total objective is

$$
\mathcal{L}_{\mathrm{total}}
= \mathcal{L}_{\mathrm{InfoNCE}}
+ \lambda\,\mathcal{R}_{\mathrm{emb}},
\qquad
\mathcal{R}_{\mathrm{emb}}
= \frac{1}{2}\sum_{i \in \mathcal{I}_{\mathrm{train}}}\lVert e(i)\rVert_2^2.
$$

Set $\lambda$ using `embedding_reg_weight` in `config.yaml` (default `1.0e-6`);
set it to `0` to skip regularization. The sum includes each training catalog
item once per step, independent of its frequency in the batch. Padding, items
absent from training, positional embeddings, and encoder parameters do not
contribute to this penalty. `compute_loss` returns only InfoNCE; the trainer
adds the weighted result of `embedding_regularization_loss` before backpropagation.

Step and epoch logs report total `loss`, `info_nce_loss`, and `embedding_reg_loss`.
The latter is the weighted contribution $\lambda\mathcal{R}_{\mathrm{emb}}$.
Epoch averages are weighted by the number of valid sequence positions and are
also saved as `train_loss`, `train_info_nce_loss`, and `train_embedding_reg_loss`
in `history.json`. Validation metrics and early stopping use ranking scores.
