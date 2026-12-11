"""Reconstruct and visualize the saved numerical + behaviour selection."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

# Support both module invocation and direct execution from the source tree.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import DEFAULT_SELECTION_CLUSTERS, RESULTS_DIR

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / RESULTS_DIR


def read_experiment(results_dir):
    payload = json.loads((results_dir / "experiment.json").read_text(encoding="utf-8"))
    # Archived experiment files predate the selection-cluster metadata.
    return payload.get("selection_clusters", DEFAULT_SELECTION_CLUSTERS), payload["results"]


def fitted_cluster_figure(projection, traces, seed, trials, budget=10):
    """Show the actual held-out cluster assignments and quota selections."""
    from src.evaluation import recover_samples

    trial = next(row for row in trials if row["scope"] == "shared"
                 and row["budget"] == budget and row["method"] == "status_quota")
    pool, samples = recover_samples(traces, seed, [trial])
    kept = pool.index.isin(samples["status_quota"].index)
    return cluster_selection_figure(
        projection, pool["benchmark"].to_numpy(dtype=str), kept, seed, budget,
        "All features + status quota",
    )


def reconstruct(cache, seed, destination, results_dir=RESULTS):
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from src.evaluation import split_traces
    from src.trace_grouping import fit_clusters, group_ids, project_clusters, representation
    from src.trace_sampling import select_sample

    count, rows = read_experiment(results_dir)
    traces = pd.read_pickle(cache)
    train, held = split_traces(traces, seed)
    with threadpool_limits(limits=1):
        train_x, held_x = representation(train, held, use_context=False)
        model, clusters = fit_clusters(train_x, held_x, count, seed)
        points, centers, clusters, explained = project_clusters(train_x, held_x, model, clusters)

    sizes = held.trace_bytes.to_numpy()
    benchmarks = held.benchmark.to_numpy(dtype=str)
    groups = group_ids(benchmarks, clusters)
    cap = int(sizes.sum()) // 10
    selection = select_sample(sizes, held.status.to_numpy(), groups, cap)
    saved = next(r for r in rows if (r["scope"], r["budget"], r["seed"], r["method"])
                 == ("shared", 10, seed, "status_quota_numeric_behavior"))
    # Verify the exact saved selection before exporting the projection.
    if (held.session_id.iloc[selection].tolist() != saved["retained_session_ids"]
            or int(sizes[selection].sum()) != saved["retained_bytes"] or cap != saved["budget_bytes"]):
        raise ValueError("Reconstructed selection differs from the saved evaluation")
    retained = np.zeros(len(held), dtype=bool)
    retained[selection] = True
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, points=points, centers=centers, clusters=clusters,
                        benchmarks=benchmarks, retained=retained, seed=seed,
                        explained=explained)
    print(f"Verified {retained.sum():,} retained sessions out of {len(held):,} held-out traces")


def _cluster_coverage(cluster_ids, benchmarks, retained_mask, cluster_count):
    """Classify each group as empty, omitted, or represented."""
    benchmark_names = np.unique(benchmarks)
    available = np.zeros((len(benchmark_names), cluster_count), dtype=int)
    retained = np.zeros_like(available)
    for row, benchmark in enumerate(benchmark_names):
        in_benchmark = benchmarks == benchmark
        available[row] = np.bincount(cluster_ids[in_benchmark], minlength=cluster_count)
        retained[row] = np.bincount(cluster_ids[in_benchmark & retained_mask], minlength=cluster_count)
    state = np.where(retained > 0, 2, np.where(available > 0, 1, 0))
    return benchmark_names, state


def _plot_assignments(ax, points, centers, cluster_ids, ink):
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    count = len(centers)
    palette = ListedColormap([*colormaps["tab20"].colors, *colormaps["tab20b"].colors][:count])

    ax.scatter(
        *points.T, c=cluster_ids, cmap=palette, vmin=-.5, vmax=count - .5, s=12,
        alpha=.72, linewidths=0, rasterized=True,
    )
    ax.scatter(
        *centers.T, marker="X", c=ink, s=55, linewidths=.65,
        edgecolors="white", label="Projected cluster center",
    )
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("A   Held-out traces by cluster", loc="left", weight="bold")


def _plot_retention(ax, points, kept, budget, teal):
    ax.scatter(
        *points[~kept].T, s=11, c="#c8d1db", alpha=.65, linewidths=0,
        label="Omitted", rasterized=True,
    )
    ax.scatter(
        *points[kept].T, s=13, c=teal, alpha=.68, linewidths=0,
        label="Retained", rasterized=True,
    )
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(
        f"B   {budget}% shared byte cap  |  {kept.sum():,} of {len(kept):,} traces retained",
        loc="left", weight="bold",
    )


def _plot_coverage(ax, cluster_ids, benches, kept, count, teal):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    benchmark_names, state = _cluster_coverage(cluster_ids, benches, kept, count)
    ax.imshow(state, cmap=ListedColormap(["#f4f5f7", "#edb878", teal]),
                aspect="auto", vmin=0, vmax=2)
    ax.set_xticks(range(count), [str(i + 1) for i in range(count)], fontsize=9)
    ax.set_yticks(range(len(benchmark_names)), benchmark_names)
    ax.set_xticks(np.arange(count + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(benchmark_names) + 1) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Cluster ID")
    ax.set_title("C   Selection coverage by benchmark and cluster", loc="left", weight="bold")
    coverage_legend = [
        Patch(facecolor="#f4f5f7", label="Empty group"),
        Patch(facecolor="#edb878", label="Occupied, none retained"),
        Patch(facecolor=teal, label="At least one trace retained"),
    ]
    ax.legend(handles=coverage_legend, loc="lower right", bbox_to_anchor=(1, 1.01),
                ncol=3, frameon=False, fontsize=9)


def cluster_selection_figure(projection, benches, kept, seed, budget, method):
    """Build the three-panel cluster view used by figure 05."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    points, centers, cluster_ids, explained = projection
    with rc_context({"font.size": 10, "text.color": "#20283d", "axes.labelcolor": "#20283d",
                     "axes.spines.top": False, "axes.spines.right": False}):
        ink = "#20283d"
        teal = "#007f75"
        fig = Figure(figsize=(13, 8), constrained_layout=True)
        FigureCanvasAgg(fig)
        count = len(centers)
        grid = fig.add_gridspec(2, 2, height_ratios=[2.2, 1])
        assignments = fig.add_subplot(grid[0, 0])
        selection = fig.add_subplot(grid[0, 1], sharex=assignments, sharey=assignments)
        heat = fig.add_subplot(grid[1, :])
        _plot_assignments(assignments, points, centers, cluster_ids, ink)
        _plot_retention(selection, points, kept, budget, teal)
        for ax in (assignments, selection):
            ax.set_xlabel(f"PC1 ({explained[0]:.1%} of historical feature variance)")
            ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
            ax.grid(alpha=.17, zorder=0)

        _plot_coverage(heat, cluster_ids, benches, kept, count, teal)
        fig.suptitle(f"Trace clusters and sampler selections  |  Split seed {seed}",
                     x=.02, ha="left", fontweight="bold", fontsize=17)
        fig.supxlabel(f"{method}. PCA is a display projection of the original clustering space.",
                      fontsize=9)
    return fig


def draw(source, results_dir=RESULTS):
    count, _ = read_experiment(results_dir)
    with np.load(source) as data:
        projection = tuple(data[key] for key in ("points", "centers", "clusters", "explained"))
        if len(data["centers"]) != count:
            raise ValueError(f"Projection cluster count does not match the {count}-cluster experiment")
        fig = cluster_selection_figure(
            projection, data["benchmarks"], data["retained"], int(data["seed"]), 10,
            f"Numerical + behaviour with status quota ({count} clusters)",
        )
    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(figures / f"05_trace_clusters.{extension}", dpi=210, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reconstruct", "draw"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".venv/followup_metadata.pkl")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--projection", type=Path,
                        help="Defaults to the matching projection cache")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    default_projection = (ROOT / ".venv/cluster_projection.npz" if args.results_dir == RESULTS
                          else args.results_dir / "cluster_projection.npz")
    projection = args.projection or default_projection
    if args.mode == "reconstruct":
        reconstruct(args.cache, args.seed, projection, args.results_dir)
    else:
        draw(projection, args.results_dir)


if __name__ == "__main__":
    main()
