# Vector search experiments (`ann_search/`)

Compares exact search with IVF-Flat, IVF-PQ and IVF-PQ + rerank on the
team's trained SASRec embeddings (Amazon Reviews 2023, Beauty_and_Personal_Care
5-core). It only reads the existing model and data; nothing outside this
folder is modified.

Results to read: `results/SUMMARY.md` (overview and figures),
`results/numbers.csv` (every number) and `results/why.csv` (follow-up analysis).

## Setup

1. Create the team environment and fetch the checkpoint (repository README):
   `git lfs pull` and `bash scripts/setup_bkms2.sh`.
2. Add the two extra packages:
   `conda run -n BKMS2 pip install -r ann_search/requirements.txt`

## Run

From the repository root, in this order:

    python -m ann_search.export_vectors                       # GPU recommended
    python evaluate.py --output ann_search/artifacts/evaluate_test_metrics.json \
                       --ranks-output ann_search/artifacts/evaluate_test_ranks.csv
    python -m ann_search.exact_baseline                       # GPU recommended
    OMP_NUM_THREADS=8 python -m ann_search.build_indexes
    OMP_NUM_THREADS=8 python -m ann_search.run_quality
    OMP_NUM_THREADS=1 taskset -c 0 python -m ann_search.run_timing
    OMP_NUM_THREADS=4 python -m ann_search.analyze
    OMP_NUM_THREADS=4 python -m ann_search.analyze_why

| step | script | resources | wall time (measured) |
|---|---|---|---|
| 1 | `export_vectors.py`, `evaluate.py`, `exact_baseline.py` | 1 GPU, 4 CPUs | ~3 min |
| 2 | `build_indexes.py` | 8 CPUs | ~6 min |
| 3 | `run_quality.py` | 8 CPUs | ~77 min |
| 4 | `run_timing.py` | 1 CPU core, pinned | ~16 min |
| 5 | `analyze.py` | 4 CPUs | ~6 min |
| 6 | `analyze_why.py` | 4 CPUs | ~2 min |

Always pass `--output` to `evaluate.py`; without it the committed
`checkpoints/sasrec_final/test_metrics.json` is overwritten. The
`--ranks-output` file is what `exact_baseline` compares against; if it is
missing, that check is skipped. Measure latency on an otherwise idle machine.

## What each file does

- `common.py`: paths, the experiment grid (nprobe, PQ sizes, rerank sizes),
  seeds, reviewer-count bins, input loading.
- `export_vectors.py`: encodes every test user with SASRec, takes the item
  vectors from the checkpoint, and stores targets, seen histories and per-item
  training reviewer counts. Uses the team's loader so data handling matches
  `evaluate.py`.
- `exact_baseline.py`: exact top-10 and target rank for every user; checks
  every rank against `evaluate.py --ranks-output`.
- `build_indexes.py`: Flat, IVF-Flat and IVF-PQ (16/32/64/128/256 bytes per
  item). All IVF indexes share one k-means coarse quantizer.
- `search_methods.py`: the methods and the retrieval rule they share.
- `run_quality.py`: every method on every test user; stores per-user outcomes.
- `run_timing.py`: per-query latency on a fixed sample of 10,000 users.
- `analyze.py`: `results/numbers.csv` and figures 1-7.
- `analyze_why.py`: follow-up analysis of why items with few reviewers are
  missed (cluster rank, cluster position for users, compression error, users
  gained by IVF-Flat); writes `results/why.csv` and figure 8. No new search.

## Design choices

- Score: inner product, as the model was trained and evaluated.
- Retrieval rule (all methods): remove items the user reviewed before the test
  item (the held-out target is kept, as in `evaluate.py`), return the 10 best,
  ties to the smaller item ID.
- Rerank: the best `r` remaining candidates by PQ score are rescored with the
  original vectors.
- ANN recall@10 is measured against the exact top-10 under the same vectors,
  scoring and filter.
- Quality uses all 728,536 test users. Latency uses 10,000 users (seed 0), one
  query at a time on one thread, three interleaved rounds, median reported.
- Seeds: index k-means 42, timing sample 0. Exact results reproduce
  `evaluate.py` user by user.
