# BKMS2 Team 7

## Trained model and cached data

The selected checkpoint and processed tensor cache are stored with Git LFS.
Install Git LFS, then run from the repository root:

```bash
git lfs install
git lfs pull
```

The model is `checkpoints/sasrec_final/best.pt`; its matching data cache is
`data/cache/Beauty_and_Personal_Care.pt`. The selected configuration uses
`lr: 0.0003`, `dropout: 0.5`, and `seed: 42`. The best checkpoint is epoch 19,
with validation Recall@50 of 0.080555 and test Recall@50 of 0.070245.
Its configuration, training history, selection record, and test metrics are
stored beside the checkpoint. Raw data, package caches, and other experiments
remain ignored. The cached data is sufficient to run evaluation without the raw CSV.
Training again with the default configuration overwrites the saved model and training log;
use a separate configuration with a different `output_dir` to preserve them.

## Dataset download

Download the official **Amazon Reviews 2023 — Beauty_and_Personal_Care (5-core)** dataset.
Run from the repository root:

```bash
bash scripts/download_beauty.sh
```

The CSV is extracted into `./data/raw/`; the compressed archive is also kept.

```text
data/raw/
├── Beauty_and_Personal_Care.csv
└── Beauty_and_Personal_Care.csv.gz
```

CSV columns: `user_id` (user ID), `parent_asin` (item ID), `rating` (star rating), `timestamp` (Unix time in milliseconds).

[Official statistics](https://amazon-reviews-2023.github.io/data_processing/5core.html#before-data-splitting), before train/validation/test splitting:

| Users | Items | Interactions |
| ---: | ---: | ---: |
| ≈729.6K | ≈207.6K | ≈6.6M |

## Embedding training

```bash
conda run --no-capture-output -n BKMS2 python -m embedder.trainer
```

Each epoch logs validation Recall@k, NDCG@k, and HR@k for
`k = 10, 20, 50, 100` to `checkpoints/sasrec_final/train.log`.
The trainer creates train and validation loaders and saves the best model
checkpoint as `checkpoints/sasrec_final/best.pt`, selected by validation Recall@50.
Manage all training settings in `embedder/config.yaml`; the only trainer CLI
option is `--config` to select another complete YAML file. Early stopping uses
validation `monitor_metric: Recall@50` with `patience: 6` by default
(`patience: 0` disables it).
Item embedding L2 regularization uses `embedding_reg_weight: 1.0e-6`
(`0` disables it).
See [embedder documentation](docs/embedder.md) for
evaluation details and training options.

## Test evaluation

Load the trained `best.pt` and evaluate the reserved test split from the repository root:

```bash
conda run --no-capture-output -n BKMS2 python evaluate.py
```

The root-level `evaluate.py` computes exact target ranks over the entire training
item catalog, without negative sampling or approximate retrieval. It reports
test Recall/NDCG/HR at 10, 20, 50, and 100, and saves
`checkpoints/sasrec_final/test_metrics.json`. Use the same data and `--config` as training;
the model architecture is restored from the checkpoint. For another checkpoint
or to export each user's full target rank:

```bash
conda run --no-capture-output -n BKMS2 python evaluate.py \
  --checkpoint checkpoints/sasrec_final/best.pt \
  --ranks-output checkpoints/sasrec_final/test_ranks.csv
```

Use `--batch-size`, `--item-chunk-size`, `--num-workers`, or `--device` to adjust
evaluation resources. See [test evaluation details](docs/embedder.md#test-evaluation).
