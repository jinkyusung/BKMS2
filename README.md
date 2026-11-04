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
