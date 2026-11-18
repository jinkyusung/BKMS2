# Results summary

All 728,536 test users, 207,385 catalog items, 256-dimensional SASRec vectors,
FAISS 1.13.0 on CPU. Every number below is in `numbers.csv`; the table number
is given in brackets.

Terms
- ANN recall@10: share of Exact's top-10 items that the method also returns.
- HR@10: share of users whose held-out item is in the returned top-10.
- Reviewer count of an item: number of distinct users who reviewed it in the
  training part of the data.
- Main setting: IVF-PQ with 64-byte codes, 4,096 clusters.

## Main question: do items with fewer reviews lose more?

Yes, strongly. Most of this loss comes from the IVF step (the item's cluster
is not searched), not from PQ compression.

- IVF-PQ 64B, nprobe 64 returns 10% of Exact's top-10 items that have 1–5
  reviewers, against 59% of those with 501+ [2a, figure 4].
- Same pattern for held-out items. HR@10 relative to Exact on the same users
  (IVF-PQ 64B, nprobe 64): 0.15 when the held-out item has 1–5 reviewers,
  0.93–0.98 for 101–500. Without compression the loss remains: IVF-Flat gives
  0.25 (nprobe 64) and 0.63 (nprobe 256) for 1–5 [2f, figure 5]. The low bins
  are small (Exact hits 96 users in 1–5), so figure 5 shows 95% paired
  bootstrap intervals.
- The pattern holds within each Exact rank position [2e], so it is not because
  popular items sit higher in the lists.
- Cause [3b, figure 6]: at nprobe 64, 83% of Exact's 1–5-reviewer items lie in
  clusters that were not searched, against 3% for 501+. Among items in
  searched clusters, PQ loses a similar share in every bin (at nprobe 256:
  51% for 1–5, 40% for 501+).
- Consequence: rerank and larger PQ codes only recover the compression part,
  so they cannot beat IVF-Flat at the same nprobe. Even IVF-Flat at nprobe 256
  keeps only 37% of 1–5-reviewer items, against 99.8% for 501+ [2a].
- Item vector length hardly differs by reviewer count (median 0.54–0.58), and
  PQ error is not larger for rare items [4]. Why rare items end up in
  unsearched clusters: see the follow-up section below.
- PQ score error is largest for the most-reviewed items, so for 501+ IVF-PQ
  keeps 0.89 of Exact's HR@10 while IVF-Flat keeps 1.00 [2f, 4].

## Follow-up: why (results/why.csv, figure 8)

- Clusters of rare items point away from users. The mean user vector has
  cosine -0.53 with the centre of a 1-5-reviewer item's cluster and +0.58 for
  501+; for an average user that cluster ranks 3,348th of 4,096 (25th for
  501+). At nprobe 64 about 6 of 728,536 users search it [4, 3]. Rare items
  are not outliers inside their clusters (cosine to own centre 0.53-0.54 vs
  0.48-0.58) [2].
- Compression: popular items have no larger residuals or clusters, but their
  error relative to the residual is 29% higher (0.34 vs 0.27 at 64B) [5].
- Cells above 1.0: every user IVF-Flat gets right but Exact misses has an
  Exact top-10 item in an unsearched cluster, and the held-out item was ranked
  11-20 by Exact in all but one case [6].

## Sub question: which knob recovers quality most efficiently?

Latency is one query at a time on one CPU thread (10,000 users, median of
three rounds) [1, figure 2].

- Exact: 13.3 ms per query. Every IVF setting: 0.19–1.7 ms.
- nprobe (IVF-Flat): recall 0.52 / 0.80 / 0.95 / 0.99 at nprobe 4 / 16 / 64 /
  256, for 0.19 / 0.23 / 0.38 / 0.93 ms.
- IVF-PQ 64B alone stops at recall 0.57 whatever the nprobe; at nprobe 256,
  42% of Exact's items are lost to compression and 1% to unsearched
  clusters [3a].
- PQ code size at nprobe 64: 16 / 32 / 64 / 128 / 256 bytes give recall
  0.16 / 0.30 / 0.57 / 0.83 / 0.93.
- Rerank (64B, nprobe 64): 20 / 50 / 100 / 200 / 500 candidates give
  0.76 / 0.91 / 0.94 / 0.951 / 0.952. From 200 on it equals IVF-Flat at the
  same nprobe. It costs 0.02–0.26 ms extra.
- Speed: IVF-PQ is only clearly faster than IVF-Flat at large nprobe (nprobe
  256: 0.54 vs 0.93 ms); at nprobe 4–16 both take about 0.2 ms. With 256-byte
  codes IVF-PQ is slower than IVF-Flat (1.70 ms at nprobe 256).
- Memory [figure 3]: IVF-Flat 208 MB, IVF-PQ 64B 18.5 MB. Rerank needs the
  original vectors as well (221 MB), which removes PQ's memory advantage.
- Best recall per millisecond: IVF-Flat up to recall 0.95. Near 0.99,
  IVF-PQ 64B nprobe 256 + rerank 200 (0.989, 0.65 ms) is faster than IVF-Flat
  nprobe 256 (0.990, 0.93 ms).
- HR@10: Exact 0.0308, IVF-Flat nprobe 64 0.0296, IVF-PQ 64B nprobe 64 0.0271,
  the same + rerank 100 0.0296.

## Checks

- Exact reproduces the team's `evaluate.py` rank for every test user
  (0 differences) [0].
- The one-query timing path returns the same top-10 as the batched quality
  run for all 10,000 timing users in all 45 settings [1, last column].
- IVF-Flat misses are 100% "cluster not searched", as they must be [3a].

## Figures

1. `figures/1_review_counts.png`: items and test users per reviewer-count bin;
   Exact HR@10 per bin.
2. `figures/2_recall_vs_latency.png`
3. `figures/3_recall_vs_memory.png`
4. `figures/4_items_kept_by_reviews.png`: IVF-PQ 64B, items kept by reviewer count.
5. `figures/5_hr_by_reviews.png`: HR@10 relative to Exact by the held-out item's reviewer count.
6. `figures/6_miss_causes_by_reviews.png`: unsearched cluster vs compression.
7. `figures/7_item_vectors_by_reviews.png`: vector length and PQ error.
8. `figures/8_why_rare_items.png`: follow-up analysis (why.csv).

## Setup

Hardware: Intel Xeon Gold 5317 (3.0 GHz), NVIDIA RTX A5000 24 GB
(vector export only). Quality on 8 threads, latency on 1 pinned core. Index
k-means seed 42, timing sample seed 0. Run times: vector export and Exact
3 min, index build 6 min, quality 77 min, latency 16 min, analysis 6 min,
follow-up 2 min.
