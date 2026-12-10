"""Reconstruct and visualize the saved numerical + behaviour selection."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/status_quota_comparison"
if not (RESULTS / "experiment.json").is_file():
    RESULTS = ROOT / "results"


def reconstruct(cache, seed, destination):
    import pandas as pd
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.model_selection import GroupShuffleSplit
    from threadpoolctl import threadpool_limits

    from trace_grouping import group_ids, representation
    from trace_sampling import select_sample

    traces = pd.read_pickle(cache)
    train_ids, held_ids = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=seed)
                               .split(traces, groups=traces.run_id))
    train, held = traces.iloc[train_ids], traces.iloc[held_ids]
    with threadpool_limits(limits=1):
        train_x, held_x = representation(train, held, use_context=False)
        model = MiniBatchKMeans(n_clusters=32, n_init=3, random_state=seed).fit(train_x)
        clusters = model.predict(held_x)
        projection = PCA(n_components=2).fit(train_x)
        points = projection.transform(held_x)
        centers = projection.transform(model.cluster_centers_)

    sizes = held.trace_bytes.to_numpy()
    benchmarks = held.benchmark.to_numpy(dtype=str)
    groups = group_ids(benchmarks, clusters)
    cap = int(sizes.sum()) // 10
    selection = select_sample(sizes, held.status.to_numpy(), groups, cap)
    rows = json.loads((RESULTS / "experiment.json").read_text(encoding="utf-8"))["results"]
    saved = next(r for r in rows if (r["scope"], r["budget"], r["seed"], r["method"])
                 == ("shared", 10, seed, "status_quota_numeric_behavior"))
    if (held.session_id.iloc[selection].tolist() != saved["retained_session_ids"]
            or int(sizes[selection].sum()) != saved["retained_bytes"] or cap != saved["budget_bytes"]):
        raise ValueError("Reconstructed selection differs from the saved evaluation")
    retained = np.zeros(len(held), dtype=bool)
    retained[selection] = True
    np.savez_compressed(destination, points=points, centers=centers, clusters=clusters,
                        benchmarks=benchmarks, retained=retained, seed=seed,
                        explained=projection.explained_variance_ratio_)
    print(f"Verified {retained.sum():,} retained sessions out of {len(held):,} held-out traces")


def draw(source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    with np.load(source) as data:
        points, centers, ids = data["points"], data["centers"], data["clusters"]
        kept, benches = data["retained"], data["benchmarks"]
        seed, explained = int(data["seed"]), data["explained"]

    ink = "#20283d"
    teal = "#007f75"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.2, 1])
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharex=left, sharey=left)
    heat = fig.add_subplot(grid[1, :])
    palette = ListedColormap([*plt.get_cmap("tab20").colors, *plt.get_cmap("tab20b").colors[:12]])

    left.scatter(*points.T, c=ids, cmap=palette, vmin=-.5, vmax=31.5, s=12,
                 alpha=.72, linewidths=0, rasterized=True)
    left.scatter(*centers.T, marker="X", c=ink, s=55, linewidths=.65,
                 edgecolors="white", label="Projected cluster center")
    left.legend(frameon=False, loc="upper right")
    left.set_title("A   Held-out traces by cluster", loc="left", weight="bold")

    right.scatter(*points[~kept].T, s=11, c="#c8d1db", alpha=.65, linewidths=0,
                  label="Omitted", rasterized=True)
    right.scatter(*points[kept].T, s=13, c=teal, alpha=.68, linewidths=0,
                  label="Retained", rasterized=True)
    right.legend(frameon=False, loc="upper right")
    right.set_title(f"B   10% shared byte cap  |  {kept.sum():,} of {len(kept):,} traces retained",
                    loc="left", weight="bold")
    for ax in (left, right):
        ax.set_xlabel(f"PC1 ({explained[0]:.1%} of historical feature variance)")
        ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
        ax.grid(alpha=.17, zorder=0)

    benchmark_names = np.unique(benches)
    available = np.zeros((len(benchmark_names), 32), dtype=int)
    retained = np.zeros_like(available)
    for row, name in enumerate(benchmark_names):
        mask = benches == name
        available[row] = np.bincount(ids[mask], minlength=32)
        retained[row] = np.bincount(ids[mask & kept], minlength=32)
    state = np.where(retained > 0, 2, np.where(available > 0, 1, 0))
    heat.imshow(state, cmap=ListedColormap(["#f4f5f7", "#edb878", teal]),
                aspect="auto", vmin=0, vmax=2)
    heat.set_xticks(range(32), [str(i + 1) for i in range(32)], fontsize=9)
    heat.set_yticks(range(len(benchmark_names)), benchmark_names)
    heat.set_xticks(np.arange(33) - .5, minor=True)
    heat.set_yticks(np.arange(len(benchmark_names) + 1) - .5, minor=True)
    heat.grid(which="minor", color="white", linewidth=1)
    heat.tick_params(which="minor", bottom=False, left=False)
    heat.set_xlabel("Cluster ID (displayed as 1–32)")
    heat.set_title("C   Selection coverage by benchmark and cluster", loc="left", weight="bold")
    heat.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(
        ["#f4f5f7", "#edb878", teal], ["Empty group", "Occupied, none retained", "At least one trace retained"]
    )], loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Trace clusters and sampler selections  |  Split seed {seed}",
                 x=.02, ha="left", fontweight="bold", fontsize=17)
    fig.supxlabel("Numerical + behaviour with status quota. PCA is a display projection of the original clustering space.",
                  fontsize=9)
    for extension in ("png", "svg"):
        fig.savefig(RESULTS / "figures" / f"05_trace_clusters.{extension}", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reconstruct", "draw"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".venv/followup_metadata.pkl")
    parser.add_argument("--projection", type=Path, default=ROOT / ".venv/cluster_projection.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "reconstruct":
        reconstruct(args.cache, args.seed, args.projection)
    else:
        draw(args.projection)
