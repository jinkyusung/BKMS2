"""Why are items with few reviewers missed by IVF? Three checks on saved results.

No new search: uses the exact top-10, the item vectors, the user vectors and
the IVF clusters already stored in artifacts/. The clusters are the same for
IVF-Flat and every IVF-PQ index.

1. Cluster rank: for each item in a user's exact top-10, how many clusters
   would have to be searched to reach the item's cluster (1 = the user's
   closest cluster). Shown per reviewer-count bin as the median rank and the
   share of items reached at nprobe 4 / 16 / 64 / 256 / 1024.
   Check: the share not reached at nprobe 64 must equal the "cluster not
   searched" share in numbers.csv table 3b.
2. Distance to the own cluster centre: cosine similarity and L2 distance
   between each catalog item and the centre of its cluster, per bin.
3. How often a cluster is searched: at nprobe 64, the share of test users who
   search each cluster; per bin, the median over catalog items of that share
   for the item's own cluster.

4. Where those clusters sit for users: an IVF index probes the clusters
   whose centre has the largest inner product with the user vector. Averaged
   over all test users this score is the centre's inner product with the
   mean user vector. Per bin (catalog items, own cluster): that average
   score, its rank among all 4,096 centres (1 = highest), the centre's length
   and its cosine with the mean user vector.
5. Compression error: IVF-PQ compresses the residual (item minus its centre).
   Per bin (catalog items, 64-byte codes): residual length, size of the own
   cluster, and compression error relative to the residual length.
6. Cells above 100% of Exact (IVF-Flat, nprobe 64): users IVF-Flat gets right
   but Exact misses ("gained") and the reverse ("lost"), per bin of the
   held-out item; the Exact rank of the held-out item for gained users; and
   the share of gained users for whom at least one Exact top-10 item is
   missing from the IVF-Flat list (must be 100%).

Writes results/why.csv and results/figures/8_why_rare_items.png.
"""

from __future__ import annotations

import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analyze import item_cluster, load_outcome
from .common import (ARTIFACTS, FIGURES, LOGGER, MAIN_PQ_BYTES, RESULTS, REVIEW_BIN_LABELS,
                     TOP_K, load_inputs, review_bin, setup_logging, thread_budget)

NUM_BINS = len(REVIEW_BIN_LABELS)
RANK_LEVELS = (4, 16, 64, 256, 1024)
MAIN_NPROBE = 64
CHUNK = 2048


def cluster_ranks(queries, centroids, clusters, chunk=CHUNK) -> np.ndarray:
    """[U, 10] rank of each exact top-10 item's cluster for that user.

    The IVF index probes the clusters with the largest inner product with the
    user vector, so rank = 1 + number of centres scoring strictly higher.
    """
    out = np.empty(clusters.shape, dtype=np.int32)
    for start in range(0, len(queries), chunk):
        scores = queries[start:start + chunk] @ centroids.T            # [c, nlist]
        own = np.take_along_axis(scores, clusters[start:start + chunk], axis=1)  # [c, 10]
        out[start:start + chunk] = 1 + (scores[:, None, :] > own[:, :, None]).sum(axis=2)
    return out


def probe_share(quantizer, queries, nlist, nprobe, chunk=65536) -> np.ndarray:
    """[nlist] share of users whose nprobe searched clusters include each cluster."""
    counts = np.zeros(nlist, dtype=np.int64)
    for start in range(0, len(queries), chunk):
        _, probed = quantizer.search(queries[start:start + chunk], nprobe)
        counts += np.bincount(probed.ravel(), minlength=nlist)
    return counts / len(queries)


def main() -> None:
    setup_logging()
    thread_budget()
    inputs = load_inputs()
    queries = np.ascontiguousarray(inputs.queries, dtype=np.float32)
    items = inputs.item_vectors
    exact = np.load(ARTIFACTS / "exact_topk.npz")
    exact_top, exact_ranks = exact["top_rows"], exact["ranks"]
    item_bin = review_bin(inputs.item_train_reviewers[inputs.catalog_ids])

    ivf = faiss.read_index(str(ARTIFACTS / "ivf_flat.faiss"))
    ivf_core = faiss.extract_index_ivf(ivf)
    quantizer = ivf_core.quantizer
    nlist = ivf_core.nlist
    centroids = quantizer.reconstruct_n(0, nlist)
    assign = item_cluster(ivf)
    if (assign < 0).any():
        raise RuntimeError("Some items have no cluster.")

    # 1. cluster rank of exact top-10 items
    LOGGER.info("Cluster ranks for %d users", len(queries))
    ranks = cluster_ranks(queries, centroids, assign[exact_top])
    top_bin = item_bin[exact_top]
    rank_rows = []
    for b, label in enumerate(REVIEW_BIN_LABELS):
        r = ranks[top_bin == b]
        row = {"reviewers": label, "exact top-10 items": r.size,
               "median cluster rank": float(np.median(r))}
        for level in RANK_LEVELS:
            row[f"reached at nprobe {level}"] = float((r <= level).mean())
        rank_rows.append(row)
    rank_df = pd.DataFrame(rank_rows)

    # 2. distance to own cluster centre (all catalog items)
    own_centre = centroids[assign]
    cosine = (items * own_centre).sum(1) / (
        np.linalg.norm(items, axis=1) * np.linalg.norm(own_centre, axis=1))
    l2 = np.linalg.norm(items - own_centre, axis=1)
    dist_rows = []
    for b, label in enumerate(REVIEW_BIN_LABELS):
        sel = item_bin == b
        dist_rows.append({"reviewers": label, "catalog items": int(sel.sum()),
                          "median cosine to own centre": float(np.median(cosine[sel])),
                          "median L2 distance to own centre": float(np.median(l2[sel]))})
    dist_df = pd.DataFrame(dist_rows)

    # 3. how often the item's cluster is searched (nprobe 64)
    LOGGER.info("Probe frequency at nprobe %d", MAIN_NPROBE)
    share = probe_share(quantizer, queries, nlist, MAIN_NPROBE)
    item_share = share[assign]
    freq_rows = []
    for b, label in enumerate(REVIEW_BIN_LABELS):
        sel = item_bin == b
        freq_rows.append({"reviewers": label, "catalog items": int(sel.sum()),
                          f"median share of users searching the item's cluster (nprobe {MAIN_NPROBE})":
                              float(np.median(item_share[sel]))})
    freq_df = pd.DataFrame(freq_rows)

    # 4. where the item's cluster sits for an average user
    mean_user = queries.mean(axis=0)
    centre_score = centroids @ mean_user                       # [nlist]
    centre_rank = np.empty(nlist, dtype=np.int64)
    centre_rank[np.argsort(-centre_score, kind="stable")] = np.arange(1, nlist + 1)
    centre_norm = np.linalg.norm(centroids, axis=1)
    centre_cos = centre_score / (centre_norm * np.linalg.norm(mean_user))
    pos_rows = []
    for b, label in enumerate(REVIEW_BIN_LABELS):
        c = assign[item_bin == b]
        pos_rows.append({"reviewers": label, "catalog items": int(c.size),
                         "median average score of own centre": float(np.median(centre_score[c])),
                         "median rank of own centre by average score": float(np.median(centre_rank[c])),
                         "median length of own centre": float(np.median(centre_norm[c])),
                         "median cosine of own centre with mean user vector": float(np.median(centre_cos[c]))})
    pos_df = pd.DataFrame(pos_rows)

    # 5. compression error relative to the residual
    LOGGER.info("Compression error, %dB codes", MAIN_PQ_BYTES)
    pq = faiss.read_index(str(ARTIFACTS / f"ivf_pq{MAIN_PQ_BYTES}.faiss"))
    pq.make_direct_map()
    approx = pq.reconstruct_n(0, pq.ntotal)
    del pq
    residual = np.linalg.norm(items - own_centre, axis=1)
    error = np.linalg.norm(items - approx, axis=1)
    del approx
    cluster_size = np.bincount(assign, minlength=nlist)[assign]
    pq_rows = []
    for b, label in enumerate(REVIEW_BIN_LABELS):
        sel = item_bin == b
        pq_rows.append({"reviewers": label, "catalog items": int(sel.sum()),
                        "median residual length": float(np.median(residual[sel])),
                        "median own cluster size (items)": float(np.median(cluster_size[sel])),
                        f"median compression error / residual length ({MAIN_PQ_BYTES}B)":
                            float(np.median(error[sel] / residual[sel]))})
    pq_df = pd.DataFrame(pq_rows)

    # 6. users IVF-Flat gets right but Exact misses
    kept, position = load_outcome("ivf_flat_np64")
    flat_hit = position > 0
    exact_hit = exact_ranks <= TOP_K
    target_bin = review_bin(inputs.item_train_reviewers[inputs.targets])
    gained = flat_hit & ~exact_hit
    lost = exact_hit & ~flat_hit
    gain_rows = []
    for b, label in enumerate(REVIEW_BIN_LABELS):
        sel = target_bin == b
        g = gained & sel
        gain_rows.append({"reviewers": label, "users Exact gets right": int((exact_hit & sel).sum()),
                          "lost by IVF-Flat": int((lost & sel).sum()),
                          "gained by IVF-Flat": int(g.sum()),
                          "gained: Exact rank 11-20": int((g & (exact_ranks <= 20)).sum()),
                          "gained: Exact rank 21-50": int((g & (exact_ranks > 20) & (exact_ranks <= 50)).sum()),
                          "gained: Exact rank 51+": int((g & (exact_ranks > 50)).sum())})
    gain_df = pd.DataFrame(gain_rows)
    gain_check = float((~kept[gained]).any(axis=1).mean()) if gained.any() else float("nan")
    LOGGER.info("Gained users with an Exact top-10 item missing: %.4f (must be 1)", gain_check)

    out = RESULTS / "why.csv"
    with out.open("w", encoding="utf-8") as handle:
        for title, frame in (("# 1. Cluster rank of Exact's top-10 items (1 = user's closest cluster)", rank_df),
                             ("# 2. Distance of each catalog item to its own cluster centre", dist_df),
                             (f"# 3. How often the item's cluster is searched (nprobe {MAIN_NPROBE})", freq_df),
                             ("# 4. Where the item's cluster sits for an average user (catalog items)", pos_df),
                             (f"# 5. Compression error relative to the residual ({MAIN_PQ_BYTES}B, catalog items)", pq_df),
                             ("# 6. IVF-Flat nprobe 64 vs Exact: users gained and lost, by the held-out item's reviewers", gain_df)):
            handle.write(title + "\n")
            frame.to_csv(handle, index=False)
            handle.write("\n")
        handle.write("# 6b. Check: gained users with at least one Exact top-10 item missing from IVF-Flat\n")
        handle.write(f"share,{gain_check}\n")
    LOGGER.info("Wrote %s", out)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    x = np.arange(NUM_BINS)
    for level in RANK_LEVELS:
        axes[0].plot(x, rank_df[f"reached at nprobe {level}"], "o-", label=f"nprobe {level}")
    axes[0].set(title="Exact top-10 items whose cluster is searched", ylabel="share", ylim=(0, 1.02))
    axes[0].legend(fontsize=8)
    axes[1].plot(x, freq_df.iloc[:, 2], "o-")
    axes[1].set(title=f"How often the item's cluster is searched (nprobe {MAIN_NPROBE})",
                ylabel="median share of users")
    axes[2].plot(x, pos_df["median rank of own centre by average score"], "o-")
    axes[2].set(title="Own cluster's rank for an average user", ylabel="median rank (1 = first searched)")
    axes[3].plot(x, dist_df["median cosine to own centre"], "o-")
    axes[3].set(title="Item vs. its own cluster centre", ylabel="median cosine similarity")
    axes[4].plot(x, pq_df["median residual length"], "o-", label="residual length")
    ax2 = axes[4].twinx()
    ax2.plot(x, pq_df[f"median compression error / residual length ({MAIN_PQ_BYTES}B)"], "s--",
             color="tab:red", label="error / residual")
    axes[4].set(title=f"Compression ({MAIN_PQ_BYTES}B): residual and relative error",
                ylabel="median residual length")
    ax2.set_ylabel("median error / residual", color="tab:red")
    axes[5].bar(x - 0.2, gain_df["lost by IVF-Flat"], 0.4, label="lost")
    axes[5].bar(x + 0.2, gain_df["gained by IVF-Flat"], 0.4, label="gained")
    axes[5].set(title="IVF-Flat nprobe 64 vs Exact: users", ylabel="users")
    axes[5].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x, REVIEW_BIN_LABELS, rotation=30)
        ax.set_xlabel("training reviewers of the item")
        ax.grid(alpha=0.3)
    axes[5].set_xlabel("training reviewers of the held-out item")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "8_why_rare_items.png", dpi=150)
    LOGGER.info("Wrote figure")


if __name__ == "__main__":
    main()
