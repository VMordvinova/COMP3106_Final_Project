"""Plot live and saved trace-sampling results."""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/status_quota_comparison"
if not (RESULTS / "experiment.json").is_file():
    RESULTS = ROOT / "results"
OUTPUT = RESULTS / "figures"
LEADING = "status_quota_numeric_behavior"
LABELS = {
    "random": "Random",
    LEADING: "Numerical + behaviour",
    "status_quota_numeric": "Numerical only",
    "status_quota_numeric_context": "Numerical + context",
    "status_quota": "All features",
    "cluster_representatives": "All features, no quota",
}
COLORS = {LEADING: "#007f75", "random": "#20283d", "status_quota": "#5272ba",
          "cluster_representatives": "#b0572d", "status_quota_numeric": "#778597",
          "status_quota_numeric_context": "#9364a3"}
COVERAGE = "failure_coverage_original_64"


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def percent_axis(ax):
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)


def sample_distributions(pool, samples, budget):
    """Compare status and step counts before and after sampling."""
    groups = {
        "Held-out pool": pool,
        "Random": samples["random"],
        "All features + quota": samples["status_quota"],
    }
    colors = ("#66758a", COLORS["random"], COLORS["status_quota"])
    statuses = sorted(pool["status"].fillna("Missing").unique())
    step_bins = [-np.inf, 5, 10, 20, 50, np.inf]
    step_labels = ["0–5", "6–10", "11–20", "21–50", "51+"]
    step_categories = [*step_labels, "Missing"] if pool["steps"].isna().any() else step_labels

    fig = Figure(figsize=(11, 4.6), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for index, ((name, traces), color) in enumerate(zip(groups.items(), colors)):
        status = traces["status"].fillna("Missing")
        steps = pd.cut(traces["steps"], bins=step_bins, labels=step_labels)
        steps = steps.astype("object").fillna("Missing")
        for ax, values, categories in (
            (axes[0], status, statuses),
            (axes[1], steps, step_categories),
        ):
            counts = values.value_counts().reindex(categories, fill_value=0)
            positions = np.arange(len(categories))
            bars = ax.barh(positions + (index - 1) * .25, counts, height=.23,
                           color=color, label=f"{name} ({len(traces)})")
            ax.bar_label(bars, labels=[str(count) if count else "" for count in counts],
                         padding=3, fontsize=8)
            ax.set_yticks(positions, categories)
    for ax, title in zip(axes, ("Recorded status", "Execution steps per trace")):
        ax.invert_yaxis()
        ax.margins(x=.15)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Traces")
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.10), ncol=3, frameon=False)
    fig.suptitle(f"Before and after sampling · {budget}% shared byte cap", fontweight="bold")
    return fig


def overview(data):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True, sharey=True)
    for row, scope in enumerate(("shared", "separate")):
        for col, (metric, title) in enumerate((
            ("failure_recall", "Failure recall"), (COVERAGE, "Failure-group coverage")
        )):
            ax = axes[row, col]
            for method in reversed(list(LABELS)):
                points = data[(data.scope == scope) & (data.method == method)]
                means = points.groupby("budget")[metric].mean() * 100
                color = COLORS[method]
                highlight = method in (LEADING, "random")
                ax.plot(means.index, means, "o-", color=color, label=LABELS[method],
                        lw=2.5 if highlight else 1.1, ms=4, zorder=4 if highlight else 2)
                ax.scatter(points.budget, points[metric] * 100, color=color, alpha=.24, s=13)
            percent_axis(ax)
            ax.set_title(f"{title} · {scope.capitalize()} cap", loc="left")
            ax.set_xticks([5, 10, 20, 30], ["5%", "10%", "20%", "30%"])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .012))
    fig.suptitle("Failure retention across storage budgets", x=.08, ha="left", fontweight="bold")
    fig.supxlabel("Byte cap (% of held-out bytes)", y=.105, fontsize=10)
    fig.tight_layout(rect=(0, .125, 1, .94))
    save(fig, "01_budget_performance")


def quota(data):
    table = data[(data.scope == "shared") & (data.budget == 10)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    order = ["cluster_representatives", "status_quota"]
    for ax, metric, title in zip(axes, ("status_coverage", "failure_recall"),
                                 ("Diagnostic status coverage", "Failure recall")):
        paired = table.pivot(index="seed", columns="method", values=metric)[order] * 100
        for values in paired.to_numpy():
            ax.plot([0, 1], values, "o-", color="#a8b3bd", alpha=.45, ms=4)
        means = paired.mean().to_numpy()
        ax.plot([0, 1], means, color="#007f75", lw=2.5)
        for index, value in enumerate(means):
            ax.scatter(index, value, color="#007f75", s=65, zorder=4)
            ax.annotate(f"{value:.1f}%", (index, value), xytext=(0, 9),
                        textcoords="offset points", ha="center", weight="bold")
        percent_axis(ax)
        ax.set_ylim(0, 115)
        ax.set_xlim(-.35, 1.35)
        ax.set_title(title, loc="left")
        ax.set_xticks([0, 1], ["Without quota", "With quota"])
    fig.suptitle("Status quota at the 10% shared byte cap", fontweight="bold")
    fig.text(.5, .02, "Gray lines pair identical splits. Teal markers show the five-split means.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .91))
    save(fig, "02_status_quota")


def ablation(data):
    methods = ["status_quota_numeric", "status_quota_numeric_context", LEADING, "status_quota"]
    pivot = data.pivot(index=["scope", "budget", "seed"], columns="method", values=COVERAGE)
    gains = pivot[methods].subtract(pivot["random"], axis=0).groupby(level=[0, 1]).mean() * 100
    limit = max(1, abs(gains.to_numpy()).max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.75), sharey=True, layout="constrained")
    for ax, scope in zip(axes, ("shared", "separate")):
        panel = gains.loc[scope].T
        image = ax.imshow(panel, cmap="BrBG", norm=norm, aspect="auto")
        for (row, col), value in np.ndenumerate(panel.to_numpy()):
            ax.text(col, row, f"{value:+.1f}", ha="center", va="center", weight="bold",
                    color="white" if abs(value) > limit * .66 else "#20283d")
        ax.set_title(f"{scope.capitalize()} cap")
        ax.set_xticks(range(len(panel.columns)), [f"{cap}%" for cap in panel.columns])
        ax.set_yticks(range(len(methods)), [LABELS[method] for method in methods])
        ax.set_xlabel("Byte cap")
    fig.colorbar(image, ax=axes, label="Percentage points", shrink=.83)
    fig.suptitle("Failure-group coverage gain over random sampling", fontweight="bold")
    save(fig, "03_feature_ablation")


def benchmark_chart(data):
    from sklearn.model_selection import GroupShuffleSplit
    from features import load_traces

    traces = load_traces(ROOT / "data")
    rows = []
    target = data[(data.budget == 10) & (data.method == LEADING)]
    for seed, evaluations in target.groupby("seed"):
        splitter = GroupShuffleSplit(n_splits=1, test_size=.30, random_state=int(seed))
        _, held_out = next(splitter.split(traces, groups=traces.run_id))
        test = traces.iloc[held_out].set_index("session_id")
        for row in evaluations.itertuples():
            selected = test.loc[row.retained_session_ids]
            if test.trace_bytes.sum() != row.bytes or selected.trace_bytes.sum() != row.retained_bytes:
                raise ValueError(f"Trace byte totals differ from saved result for seed {seed}")
            for benchmark, pool in test.groupby("benchmark"):
                retained = selected[selected.benchmark == benchmark]
                failures = (~pool.success.astype(bool)).sum()
                rows.append({
                    "benchmark": benchmark, "scope": row.scope,
                    "retained_bytes": 100 * retained.trace_bytes.sum() / pool.trace_bytes.sum(),
                    "failure_recall": 100 * (~retained.success.astype(bool)).sum() / failures
                    if failures else np.nan,
                })
    averages = pd.DataFrame(rows).groupby(["scope", "benchmark"]).mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, metric, title in zip(axes, ("retained_bytes", "failure_recall"),
                                ("Share of benchmark bytes retained", "Failure recall")):
        values = averages[metric].unstack("scope")
        positions = np.arange(len(values))
        for scope, offset, color in (("shared", -.18, "#007f75"), ("separate", .18, "#5272ba")):
            bars = ax.barh(positions + offset, values[scope], height=.33, color=color,
                           label=f"{scope.capitalize()} cap")
            ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
        ax.set_yticks(positions, values.index)
        ax.set_xlim(0, max(values.max().max() * 1.23, 12))
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
    axes[0].invert_yaxis()
    axes[0].axvline(10, color="#20283d", linestyle=":", linewidth=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Benchmark allocation at a 10% byte cap", fontweight="bold")
    fig.text(.5, .885, "Numerical + behaviour with status quota · Mean across five splits",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .86))
    save(fig, "04_benchmark_allocation")


if __name__ == "__main__":
    import argparse

    matplotlib.use("Agg")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-benchmarks", action="store_true", help="Use only the saved JSON")
    args = parser.parse_args()
    data = pd.DataFrame(json.loads((RESULTS / "experiment.json").read_text(encoding="utf-8"))["results"])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "text.color": "#20283d"})
    overview(data)
    quota(data)
    ablation(data)
    if not args.skip_benchmarks:
        benchmark_chart(data)
