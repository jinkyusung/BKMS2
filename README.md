# BKMS2 Team 7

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
`k = 10, 20, 50, 100` to `checkpoints/sasrec/train.log`.
The trainer creates train and validation loaders and saves the best model
checkpoint as `checkpoints/sasrec/best.pt`, selected by validation Recall@50.
Manage all training settings in `embedder/config.yaml`; the only trainer CLI
option is `--config` to select another complete YAML file. Early stopping uses
validation `monitor_metric: Recall@50` with `patience: 10` by default
(`patience: 0` disables it).
Item embedding L2 regularization uses `embedding_reg_weight: 1.0e-6`
(`0` disables it).
See [embedder documentation](docs/embedder.md) for
evaluation details and training options.
