"""Turn the stored per-user outcomes into the result tables and figures.

Writes, under results/:
- numbers.csv   every number, as several titled tables in one file
- figures/*.png the plots used in the summary

Analyses
1. Overall quality, latency and memory of every configuration.
2. Review count: does a method lose more for items with fewer training
   reviewers? Measured relative to Exact, at two levels:
   - items: of the items Exact puts in a user's top-10, the share the method
     also returns, by the item's reviewer count;
   - held-out targets: of the users Exact gets right, the share the method
     still gets right, by the target item's reviewer count;
   - HR@10 per target reviewer-count bin, as a ratio to Exact's HR@10 on the
     same users (paired bootstrap interval).
   Reviewer counts are shown in fixed bins (common.REVIEW_BIN_LABELS); no
   conclusion depends on one split point.
3. Why items are missed: an exact top-10 item missing from an IVF result was
   either in a cluster that was not searched (IVF), or in a searched cluster
   but pushed out by compressed scores (PQ).
4. Item vectors: vector length and PQ score error by reviewer count.
"""

from __future__ import annotations

import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (ARTIFACTS, FIGURES, LOGGER, MAIN_PQ_BYTES, NPROBES, PQ_BYTES, RESULTS,
                     REVIEW_BIN_LABELS, TOP_K, load_inputs, read_json, review_bin,
                     setup_logging, thread_budget)
from .run_quality import OUT as QUALITY_DIR
from .search_methods import experiment_grid

NUM_BINS = len(REVIEW_BIN_LABELS)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 0


def wilson(successes, trials, z: float = 1.96):
    """95% Wilson interval for a proportion (works for small counts)."""
    successes, trials = np.asarray(successes, float), np.asarray(trials, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = successes / trials
        centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
        half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials ** 2)) / (1 + z * z / trials)
    return p, centre - half, centre + half


def load_outcome(name: str):
    store = np.load(QUALITY_DIR / f"{name}.npz")
    kept = np.unpackbits(store["kept"], axis=1, count=TOP_K).astype(bool)
    return kept, store["target_position"].astype(np.int64)


def method_label(m) -> str:
    if m.family == "exact":
        return "Exact"
    if m.family == "ivf_flat":
        return f"IVF-Flat nprobe={m.nprobe}"
    if m.family == "ivf_pq":
        return f"IVF-PQ {m.pq_bytes}B nprobe={m.nprobe}"
    return f"IVF-PQ {m.pq_bytes}B nprobe={m.nprobe} +rerank {m.rerank}"


def item_cluster(ivf) -> np.ndarray:
    invlists = faiss.extract_index_ivf(ivf).invlists
    assignment = np.full(ivf.ntotal, -1, dtype=np.int64)
    for lst in range(invlists.nlist):
        size = invlists.list_size(lst)
        if size:
            ids = faiss.rev_swig_ptr(invlists.get_ids(lst), size).copy()
            assignment[ids] = lst
    return assignment


def searched_mask(quantizer, queries, exact_clusters, nprobe, chunk=65536) -> np.ndarray:
    """[U, 10] True where the exact top-10 item's cluster is among the probed ones."""
    out = np.empty(exact_clusters.shape, dtype=bool)
    for start in range(0, len(queries), chunk):
        _, probed = quantizer.search(queries[start:start + chunk], nprobe)
        out[start:start + chunk] = (
            exact_clusters[start:start + chunk, :, None] == probed[:, None, :]).any(axis=2)
    return out


def main() -> None:
    setup_logging()
    thread_budget()
    FIGURES.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    exact = np.load(ARTIFACTS / "exact_topk.npz")
    exact_top, exact_ranks = exact["top_rows"], exact["ranks"]
    exact_hit = exact_ranks <= TOP_K
    reviewers_row = inputs.item_train_reviewers[inputs.catalog_ids]
    item_bin = review_bin(reviewers_row)                  # per index row
    top_bin = item_bin[exact_top]                         # [U, 10]
    target_bin = review_bin(inputs.item_train_reviewers[inputs.targets])
    timing = read_json(ARTIFACTS / "run_timing.json")["methods"]
    build = read_json(ARTIFACTS / "build_indexes.json")
    item_vector_mb = inputs.item_vectors.nbytes / 2**20
    grid = experiment_grid()
    tables: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ 1. overall
    hr_exact = exact_hit.mean()
    rows, item_rows, target_rows, outcome_cache = [], [], [], {}
    for m in grid:
        kept, position = load_outcome(m.name)
        outcome_cache[m.name] = (kept, position)
        hit = position > 0
        index_info = build["indexes"][m.index_name]
        memory = index_info["file_mb"] + (item_vector_mb if m.rerank else 0.0)
        rows.append({
            "method": method_label(m), "family": m.family, "nprobe": m.nprobe,
            "pq_bytes": m.pq_bytes, "rerank": m.rerank,
            "ann_recall@10": kept.mean(), "HR@10": hit.mean(),
            "NDCG@10": np.where(hit, 1 / np.log2(np.maximum(position, 1) + 1), 0).mean(),
            "HR@10 / exact HR@10": hit.mean() / hr_exact,
            "exact hits kept": hit[exact_hit].mean(),
            "latency_ms": timing[m.name]["mean_ms"],
            "search_only_ms": timing[m.name]["search_only_mean_ms"],
            "p95_latency_ms": timing[m.name]["p95_ms"],
            "speedup_vs_exact": timing["exact"]["mean_ms"] / timing[m.name]["mean_ms"],
            "memory_mb": memory,
            "timing_users_differing_from_quality_run":
                timing[m.name]["users_differing_from_batched_quality"],
        })
        # review-count breakdowns
        item_kept = np.bincount(top_bin[kept], minlength=NUM_BINS)
        item_total = np.bincount(top_bin.ravel(), minlength=NUM_BINS)
        p, lo, hi = wilson(item_kept, item_total)
        hits_kept = np.bincount(target_bin[exact_hit & hit], minlength=NUM_BINS)
        hits_total = np.bincount(target_bin[exact_hit], minlength=NUM_BINS)
        q, qlo, qhi = wilson(hits_kept, hits_total)
        for b, label in enumerate(REVIEW_BIN_LABELS):
            item_rows.append({"method": method_label(m), "name": m.name, "reviewers": label,
                              "exact top-10 items": int(item_total[b]),
                              "share kept": p[b], "ci_low": lo[b], "ci_high": hi[b]})
            target_rows.append({"method": method_label(m), "name": m.name, "reviewers": label,
                                "users exact got right": int(hits_total[b]),
                                "share still right": q[b], "ci_low": qlo[b], "ci_high": qhi[b]})
    overall = pd.DataFrame(rows)
    tables["1. Overall: quality, latency, memory (all 728,536 test users; latency on 10,000)"] = overall

    item_df = pd.DataFrame(item_rows)
    target_df = pd.DataFrame(target_rows)
    tables["2a. Items: share of Exact's top-10 items also returned, by the item's reviewer count"] = \
        item_df.pivot(index="method", columns="reviewers", values="share kept")[list(REVIEW_BIN_LABELS)] \
        .reindex([method_label(m) for m in grid]).reset_index()
    tables["2b. Targets: share of users Exact got right that the method still gets right, by the target's reviewer count"] = \
        target_df.pivot(index="method", columns="reviewers", values="share still right")[list(REVIEW_BIN_LABELS)] \
        .reindex([method_label(m) for m in grid]).reset_index()
    users_per_bin = np.bincount(target_bin, minlength=NUM_BINS)
    items_per_bin = np.bincount(item_bin, minlength=NUM_BINS)
    tables["2c. Group sizes and Exact quality by reviewer count"] = pd.DataFrame({
        "reviewers": REVIEW_BIN_LABELS,
        "catalog items": items_per_bin,
        "share of items": items_per_bin / items_per_bin.sum(),
        "test users (by target)": users_per_bin,
        "share of users": users_per_bin / users_per_bin.sum(),
        "exact HR@10": np.bincount(target_bin[exact_hit], minlength=NUM_BINS) / users_per_bin,
        "users exact got right": np.bincount(target_bin[exact_hit], minlength=NUM_BINS),
        "times in Exact top-10 lists": np.bincount(top_bin.ravel(), minlength=NUM_BINS),
    })
    main_names = [f"ivf_pq{MAIN_PQ_BYTES}_np{p}" for p in NPROBES]
    tables["2d. Confidence intervals (95%, Wilson) for the main IVF-PQ settings"] = pd.concat([
        item_df[item_df["name"].isin(main_names)].assign(level="items").rename(
            columns={"exact top-10 items": "count", "share kept": "share"}),
        target_df[target_df["name"].isin(main_names)].assign(level="targets").rename(
            columns={"users exact got right": "count", "share still right": "share"}),
    ])[["level", "method", "reviewers", "count", "share", "ci_low", "ci_high"]]

    # Position check: popular items sit higher in Exact lists, and higher
    # positions are harder to lose. Compare bins within the same position.
    pos_rows = []
    for name in main_names:
        kept = outcome_cache[name][0]
        for position in range(TOP_K):
            k = np.bincount(top_bin[:, position][kept[:, position]], minlength=NUM_BINS)
            n = np.bincount(top_bin[:, position], minlength=NUM_BINS)
            pos_rows.append({"name": name, "exact position": position + 1,
                             **{label: (k[b] / n[b] if n[b] else np.nan)
                                for b, label in enumerate(REVIEW_BIN_LABELS)}})
    tables["2e. Items kept by reviewer count within the same Exact position (main IVF-PQ)"] = \
        pd.DataFrame(pos_rows)

    # HR@10 per target bin relative to Exact on the same users. Interval:
    # paired bootstrap over users; within a bin a user is one of four
    # (Exact hit, method hit) outcomes, so resampling users is a multinomial
    # draw over those four counts.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bin_masks = [target_bin == b for b in range(NUM_BINS)]
    hr_rows = []
    for m in grid:
        hit = outcome_cache[m.name][1] > 0
        for b, label in enumerate(REVIEW_BIN_LABELS):
            e, a = exact_hit[bin_masks[b]], hit[bin_masks[b]]
            counts = np.array([(e & a).sum(), (e & ~a).sum(), (~e & a).sum(), (~e & ~a).sum()])
            draws = rng.multinomial(counts.sum(), counts / counts.sum(), size=BOOTSTRAP_DRAWS)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = (draws[:, 0] + draws[:, 2]) / (draws[:, 0] + draws[:, 1])
            hr_rows.append({"method": method_label(m), "name": m.name, "reviewers": label,
                            "users": int(counts.sum()), "exact HR@10": e.mean(), "HR@10": a.mean(),
                            "HR@10 / exact HR@10": a.mean() / e.mean(),
                            "ci_low": np.nanpercentile(ratio, 2.5),
                            "ci_high": np.nanpercentile(ratio, 97.5)})
    tables["2f. HR@10 by the target's reviewer count, relative to Exact on the same users (95% paired bootstrap)"] = \
        pd.DataFrame(hr_rows)

    # ------------------------------------------------------------------ 3. causes
    ivf = faiss.read_index(str(ARTIFACTS / "ivf_flat.faiss"))
    quantizer = faiss.extract_index_ivf(ivf).quantizer
    exact_clusters = item_cluster(ivf)[exact_top]
    cause_rows, cause_bin_rows = [], []
    for nprobe in NPROBES:
        searched = searched_mask(quantizer, inputs.queries, exact_clusters, nprobe)
        for m in grid:
            if m.nprobe != nprobe:
                continue
            kept = outcome_cache[m.name][0]
            not_searched = ~kept & ~searched
            compression = ~kept & searched
            cause_rows.append({"method": method_label(m), "kept": kept.mean(),
                               "missed: cluster not searched": not_searched.mean(),
                               "missed: searched but lost to compressed scores": compression.mean()})
            if m.name in main_names or m.family == "ivf_flat":
                total = np.bincount(top_bin.ravel(), minlength=NUM_BINS)
                for b, label in enumerate(REVIEW_BIN_LABELS):
                    cause_bin_rows.append({
                        "method": method_label(m), "reviewers": label,
                        "kept": np.bincount(top_bin[kept], minlength=NUM_BINS)[b] / total[b],
                        "missed: cluster not searched":
                            np.bincount(top_bin[not_searched], minlength=NUM_BINS)[b] / total[b],
                        "missed: lost to compressed scores":
                            np.bincount(top_bin[compression], minlength=NUM_BINS)[b] / total[b]})
    tables["3a. Why Exact top-10 items are missed (share of all Exact top-10 items)"] = pd.DataFrame(cause_rows)
    tables["3b. Why items are missed, by reviewer count"] = pd.DataFrame(cause_bin_rows)

    # ------------------------------------------------------------------ 4. vectors
    norms = np.linalg.norm(inputs.item_vectors, axis=1)
    vec_rows = {"reviewers": REVIEW_BIN_LABELS,
                "median vector length": [np.median(norms[item_bin == b]) for b in range(NUM_BINS)],
                "q1 vector length": [np.percentile(norms[item_bin == b], 25) for b in range(NUM_BINS)],
                "q3 vector length": [np.percentile(norms[item_bin == b], 75) for b in range(NUM_BINS)]}
    for pq_bytes in PQ_BYTES:
        pq = faiss.read_index(str(ARTIFACTS / f"ivf_pq{pq_bytes}.faiss"))
        pq.make_direct_map()
        approx = pq.reconstruct_n(0, pq.ntotal)
        rel = np.linalg.norm(inputs.item_vectors - approx, axis=1) / norms
        vec_rows[f"median relative PQ error {pq_bytes}B"] = [np.median(rel[item_bin == b])
                                                           for b in range(NUM_BINS)]
        if pq_bytes == MAIN_PQ_BYTES:
            # Score error on the items that matter: each user's Exact top-10.
            err_sum = np.zeros(NUM_BINS)
            score_sum = np.zeros(NUM_BINS)
            for start in range(0, inputs.num_users, 65536):
                q = inputs.queries[start:start + 65536]
                rows_ = exact_top[start:start + 65536]
                true = np.einsum("bkd,bd->bk", inputs.item_vectors[rows_], q, optimize=True)
                est = np.einsum("bkd,bd->bk", approx[rows_], q, optimize=True)
                bins = top_bin[start:start + 65536].ravel()
                err_sum += np.bincount(bins, np.abs(true - est).ravel(), minlength=NUM_BINS)
                score_sum += np.bincount(bins, true.ravel(), minlength=NUM_BINS)
            count = np.bincount(top_bin.ravel(), minlength=NUM_BINS)
            vec_rows[f"mean |score error| {pq_bytes}B on Exact top-10 items"] = err_sum / count
            vec_rows["mean exact score of Exact top-10 items"] = score_sum / count
        del approx
    tables["4. Item vectors by reviewer count"] = pd.DataFrame(vec_rows)

    # ------------------------------------------------------------------ 0. setup
    export = read_json(ARTIFACTS / "export_vectors.json")
    exact_info = read_json(ARTIFACTS / "exact_baseline.json")
    quality_env = read_json(ARTIFACTS / "run_quality.json")["environment"]
    timing_env = read_json(ARTIFACTS / "run_timing.json")["environment"]
    setup = [
        ("test users (queries)", export["num_test_users"]),
        ("catalog items (index size)", export["num_catalog_items"]),
        ("vector dimension", export["dimension"]),
        ("exact HR@10 (this pipeline)", exact_info["metrics"]["HR@10"]),
        ("users whose rank differs from evaluate.py", exact_info["evaluate_py_comparison"]["num_rank_mismatches"]),
        ("IVF clusters (nlist)", build["nlist"]),
        ("IVF cluster size min / mean / max",
         f'{build["indexes"]["ivf_flat"]["list_size_min"]} / '
         f'{build["indexes"]["ivf_flat"]["list_size_mean"]:.1f} / {build["indexes"]["ivf_flat"]["list_size_max"]}'),
        ("IVF k-means train seconds", build["indexes"]["ivf_flat"]["train_seconds"]),
        *[(f"IVF-PQ {b}B train+add seconds",
           build["indexes"][f"ivf_pq{b}"]["train_seconds"] + build["indexes"][f"ivf_pq{b}"]["add_seconds"])
          for b in PQ_BYTES],
        ("quality run CPU / threads",
         f'{quality_env.get("cpu_model")} / {quality_env.get("omp_num_threads")}'),
        ("timing run CPU / threads / cores",
         f'{timing_env.get("cpu_model")} / {timing_env.get("omp_num_threads")} / {timing_env.get("cpu_affinity")}'),
        ("faiss / numpy / torch", f'{timing_env.get("faiss_version")} / {timing_env.get("numpy_version")} / {export["environment"].get("torch_version")}'),
    ]
    tables = {"0. Setup": pd.DataFrame(setup, columns=["item", "value"]), **tables}

    with (RESULTS / "numbers.csv").open("w", encoding="utf-8") as handle:
        for title, frame in tables.items():
            handle.write(f"# {title}\n")
            frame.to_csv(handle, index=False, float_format="%.6g")
            handle.write("\n")

    make_figures(overall, item_df, target_df, tables)
    LOGGER.info("Wrote %s and figures", RESULTS / "numbers.csv")


def make_figures(overall, item_df, target_df, tables) -> None:
    labels = list(REVIEW_BIN_LABELS)
    x = np.arange(len(labels))

    # Fig 1: how items and test users spread over reviewer counts
    sizes = tables["2c. Group sizes and Exact quality by reviewer count"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(x - 0.2, sizes["share of items"], 0.4, label="catalog items")
    ax[0].bar(x + 0.2, sizes["share of users"], 0.4, label="test users (by their target item)")
    ax[0].set_xticks(x, labels, rotation=30); ax[0].set_ylabel("share")
    ax[0].set_xlabel("training reviewers of the item"); ax[0].legend(); ax[0].set_title("Who is in each reviewer-count bin")
    ax[1].bar(x, sizes["exact HR@10"], color="gray")
    ax[1].set_xticks(x, labels, rotation=30); ax[1].set_ylabel("Exact HR@10")
    ax[1].set_xlabel("training reviewers of the target item"); ax[1].set_title("Exact search quality")
    fig.tight_layout(); fig.savefig(FIGURES / "1_review_counts.png", dpi=150); plt.close(fig)

    # Fig 2/3: recall versus latency and memory for the three knobs
    def series(frame, mask):
        return frame[mask]
    o = overall
    curves = [
        ("IVF-Flat (vary nprobe)", o.family.eq("ivf_flat"), "o-"),
        (f"IVF-PQ {MAIN_PQ_BYTES}B (vary nprobe)", o.family.eq("ivf_pq") & o.pq_bytes.eq(MAIN_PQ_BYTES), "s-"),
        ("IVF-PQ nprobe=64 (vary bytes)", o.family.eq("ivf_pq") & o.nprobe.eq(64), "^-"),
        (f"IVF-PQ {MAIN_PQ_BYTES}B nprobe=64 (vary rerank)", o.family.eq("ivf_pq_rerank") & o.nprobe.eq(64), "d-"),
    ]
    for column, xlabel, filename in (("latency_ms", "latency per query (ms, 1 thread, log scale)", "2_recall_vs_latency.png"),
                                     ("memory_mb", "index memory (MB, log scale)", "3_recall_vs_memory.png")):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for name, mask, style in curves:
            s = series(o, mask).sort_values(column)
            ax.plot(s[column], s["ann_recall@10"], style, label=name)
        ex = o[o.family.eq("exact")]
        ax.plot(ex[column], ex["ann_recall@10"], "k*", markersize=12, label="Exact")
        ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("ANN recall@10 (vs Exact top-10)")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=150); plt.close(fig)

    # Fig 4: ANN recall@10 of Exact's top-10 items by reviewer count, main IVF-PQ at each nprobe
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for nprobe in NPROBES:
        s = item_df[item_df["name"].eq(f"ivf_pq{MAIN_PQ_BYTES}_np{nprobe}")].set_index("reviewers").loc[labels]
        ax.errorbar(x, s["share kept"], yerr=[s["share kept"] - s.ci_low, s.ci_high - s["share kept"]],
                    marker="o", capsize=3, label=f"IVF-PQ {MAIN_PQ_BYTES}B nprobe={nprobe}")
    ax.set_xticks(x, labels, rotation=30); ax.set_xlabel("training reviewers of the item")
    ax.set_ylabel("ANN recall@10 on Exact top-10 items in the bin"); ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "4_items_kept_by_reviews.png", dpi=150); plt.close(fig)

    # Fig 5: HR@10 relative to Exact by the target's reviewer count, IVF-Flat vs IVF-PQ
    hr = tables["2f. HR@10 by the target's reviewer count, relative to Exact on the same users (95% paired bootstrap)"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for nprobe, color in ((64, "C0"), (256, "C3")):
        for name, label, style in ((f"ivf_flat_np{nprobe}", f"IVF-Flat nprobe={nprobe}", "--"),
                                   (f"ivf_pq{MAIN_PQ_BYTES}_np{nprobe}", f"IVF-PQ {MAIN_PQ_BYTES}B nprobe={nprobe}", "-")):
            s = hr[hr["name"].eq(name)].set_index("reviewers").loc[labels]
            value = s["HR@10 / exact HR@10"]
            ax.errorbar(x, value, yerr=[value - s.ci_low, s.ci_high - value], color=color,
                        linestyle=style, marker="o", capsize=3, label=label)
    ax.axhline(1.0, color="gray", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=30); ax.set_xlabel("training reviewers of the held-out item")
    ax.set_ylabel("HR@10 relative to Exact (same users)"); ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "5_hr_by_reviews.png", dpi=150); plt.close(fig)

    # Fig 6: why items are missed, by reviewer count
    causes = tables["3b. Why items are missed, by reviewer count"]
    fig, axes = plt.subplots(1, len(NPROBES), figsize=(14, 3.8), sharey=True)
    for ax, nprobe in zip(axes, NPROBES):
        s = causes[causes.method.eq(f"IVF-PQ {MAIN_PQ_BYTES}B nprobe={nprobe}")].set_index("reviewers").loc[labels]
        ax.bar(x, s["missed: cluster not searched"], label="cluster not searched (IVF)")
        ax.bar(x, s["missed: lost to compressed scores"], bottom=s["missed: cluster not searched"],
               label="lost to compressed scores (PQ)")
        ax.set_xticks(x, labels, rotation=45, fontsize=7); ax.set_title(f"nprobe={nprobe}")
    axes[0].set_ylabel("share of Exact top-10 items missed"); axes[0].legend(fontsize=7)
    fig.suptitle(f"IVF-PQ {MAIN_PQ_BYTES}B: why Exact top-10 items are missed")
    fig.tight_layout(); fig.savefig(FIGURES / "6_miss_causes_by_reviews.png", dpi=150); plt.close(fig)

    # Fig 7: item vectors
    vec = tables["4. Item vectors by reviewer count"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].errorbar(x, vec["median vector length"],
                   yerr=[vec["median vector length"] - vec["q1 vector length"],
                         vec["q3 vector length"] - vec["median vector length"]], marker="o", capsize=3)
    ax[0].set_xticks(x, labels, rotation=30); ax[0].set_ylabel("item vector length (median, IQR)")
    ax[0].set_xlabel("training reviewers of the item")
    for pq_bytes in PQ_BYTES:
        ax[1].plot(x, vec[f"median relative PQ error {pq_bytes}B"], marker="o", label=f"{pq_bytes}B")
    ax[1].set_xticks(x, labels, rotation=30); ax[1].set_ylabel("median relative PQ error")
    ax[1].set_xlabel("training reviewers of the item"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "7_item_vectors_by_reviews.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
