"""Plot live and saved trace-sampling results."""
import json
from html import escape
from io import BytesIO
from pathlib import Path
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

# Support both module invocation and direct execution from the source tree.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import recover_samples, replay_demo, split_traces
from src.experiment import BUDGETS, RESULTS_DIR
from src.features import preview_trace
from src.trace_sampling import FAILURE_STATUSES

try:
    import ipywidgets as widgets
except ImportError:
    widgets = None


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / RESULTS_DIR / "figures"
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


# Notebook displays

DEMO_METHODS = {
    "random": "Random",
    "cluster_representatives": "All features, no quota",
    "status_quota": "All features + quota",
    "status_quota_numeric": "Numerical + quota",
    "status_quota_numeric_context": "Numerical + context + quota",
    "status_quota_numeric_behavior": "Numerical + behaviour + quota",
}

LIVE_COMPARISONS = {
    "Random vs. clustering + quota": ("random", "status_quota"),
    "Quota off vs. on": ("cluster_representatives", "status_quota"),
}
LIVE_COLUMNS = {
    "budget_bytes": "Byte cap",
    "retained_bytes": "Bytes retained",
    "retained_traces": "Traces retained",
    "failure_recall": "Failure recall",
    "status_coverage": "Tracked status coverage",
}
SAVED_METRICS = {
    "failure_recall": "Failure recall",
    "failure_precision": "Failure precision",
    "status_coverage": "Status coverage",
    "all_trace_coverage_original_64": "All-trace group coverage",
}


def _demo_controls(render, **controls):
    toolbar = widgets.Box(
        list(controls.values()),
        layout=widgets.Layout(
            display="flex", flex_flow="row wrap",
            padding="10px 12px", border="1px solid #91a5b5", width="100%",
        ),
    )
    output = widgets.Output(layout=widgets.Layout(width="100%"))

    # Replace the previous chart in the same output area after each interaction.
    def refresh(change=None):
        with output:
            output.clear_output(wait=True)
            render(**{name: control.value for name, control in controls.items()})

    for control in controls.values():
        control.observe(refresh, names="value")
    refresh()
    return widgets.VBox([toolbar, output], layout=widgets.Layout(max_width="900px", width="100%"))


def _demo_table(frame, caption):
    """Display a readable table with accessible labels and aligned values."""
    from IPython.display import HTML, display

    caption = escape(caption)
    table = frame.to_html(classes="trace-demo-table", border=0, na_rep="N/A")
    table = table.replace("<thead>", f"<caption>{caption}</caption><thead>", 1)
    display(HTML("""
    <style>
    table.trace-demo-table {width:100%; border-collapse:collapse; margin:14px 0 18px;
        color:#172c3f; background:#ffffff; font-variant-numeric:tabular-nums;}
    table.trace-demo-table caption {text-align:left; padding:9px 12px;
        background:#15263a; color:#ffffff; font-weight:650;}
    table.trace-demo-table thead th {background:#e5f2f0; color:#17413d;}
    table.trace-demo-table th, table.trace-demo-table td {padding:8px 12px;
        border-bottom:1px solid #dce7ea; text-align:right;}
    table.trace-demo-table tbody th {text-align:left;}
    table.trace-demo-table tbody tr:nth-child(even) {background:#f4f8fa;}
    </style>
    """ + table))


def _show_figure(figure):
    from IPython.display import Image, display

    with BytesIO() as image:
        figure.savefig(image, format="png", dpi=120, facecolor="white")
        display(Image(data=image.getvalue(), width=900))


def show_trace_preview(shard):
    print(json.dumps(preview_trace(shard), indent=2))


def show_demo_summary(demo):
    """Show a snapshot of the live run at the default demo cap."""
    from IPython.display import display

    trial = pd.DataFrame(row for row in demo.trials if row["scope"] == "shared" and row["budget"] == 10)
    trial["method"] = trial["method"].map(DEMO_METHODS)
    display(trial[["method", "budget_bytes", "retained_bytes", "retained_traces",
                   "failure_recall", "status_coverage"]])
    example = trial.loc[trial["method"] == DEMO_METHODS["status_quota"]].iloc[0]
    print("Example retained session IDs", example["retained_session_ids"][:3])


def _format_live_trials(trials):
    table = trials[list(LIVE_COLUMNS)].rename(index=DEMO_METHODS)
    for column in ("failure_recall", "status_coverage"):
        table[column] = table[column].map(lambda value: f"{value:.1%}" if pd.notna(value) else "N/A")
    for column in ("budget_bytes", "retained_bytes", "retained_traces"):
        table[column] = table[column].map(lambda value: f"{value:,}")
    return table.rename(columns=LIVE_COLUMNS)


def show_demo_comparison(demo):
    """Show the budget and sampler comparison controls."""
    from IPython.display import display

    live = pd.DataFrame(demo.trials)

    def show_live_comparison(budget=10, scenario="Random vs. clustering + quota"):
        at_cap = live[(live["scope"] == "shared") & (live["budget"] == budget)]
        methods = list(LIVE_COMPARISONS[scenario])
        trial_rows = at_cap.set_index("method").loc[methods]
        table = _format_live_trials(trial_rows)
        _demo_table(table, f"{budget}% shared byte cap | Demo shard")

        comparison_pool, samples = recover_samples(
            demo.traces, demo.seed, trial_rows.reset_index().to_dict("records")
        )
        if scenario == "Quota off vs. on":
            status_counts = pd.DataFrame({
                "Held-out pool": comparison_pool.status.value_counts(),
                **{DEMO_METHODS[method]: sample.status.value_counts() for method, sample in samples.items()},
            }).reindex(FAILURE_STATUSES).fillna(0).astype(int)
            _demo_table(status_counts, "Tracked diagnostic statuses")
        else:
            _show_figure(sample_distributions(comparison_pool, samples, budget))

    if widgets is None:
        show_live_comparison()
        show_live_comparison(scenario="Quota off vs. on")
    else:
        comparison_panel = _demo_controls(
            show_live_comparison,
            budget=widgets.Dropdown(options=BUDGETS, value=10, description="Cap (%)"),
            scenario=widgets.Dropdown(options=list(LIVE_COMPARISONS), description="Compare",
                                      layout=widgets.Layout(width="min(360px, 100%)")),
        )
        display(comparison_panel)


def show_demo_clusters(demo):
    from src.plot_clusters import fitted_cluster_figure

    _show_figure(fitted_cluster_figure(demo.projection, demo.traces, demo.seed, demo.trials))


def _replay_status_html(batch, batch_count, snapshot, replay_cap):
    start, stop, kept, used, added, dropped = snapshot
    usage = used / replay_cap if replay_cap else 0
    cards = (
        (f"{stop:,}", f"Traces received (+{stop - start})"),
        (f"{kept:,}", "Traces retained"),
        (f"+{len(added)}", "Entered sample"),
        (f"-{len(dropped)}", "Left sample"),
    )
    card_html = "".join(
        f'<div style="flex:1 0 130px;padding:11px 14px;background:#e5f2f0;border-radius:8px">'
        f'<strong style="display:block;font-size:1.4em">{value}</strong>{label}</div>'
        for value, label in cards
    )
    return f"""
        <div style="margin:14px 0;padding:16px;background:#f3f7fa;color:#172c3f;border-radius:10px">
          <p style="margin:0 0 10px"><strong>Batch {batch} of {batch_count}</strong></p>
          <div style="display:flex;flex-wrap:wrap;gap:8px">{card_html}</div>
          <p style="margin:14px 0 5px"><strong>{used:,} / {replay_cap:,} bytes</strong>
              &nbsp; {usage:.0%} of storage cap used</p>
          <div role="progressbar" aria-label="Storage cap used" aria-valuenow="{100 * usage:.0f}"
               aria-valuemin="0" aria-valuemax="100"
               style="height:10px;background:#d4e0e7;border-radius:8px;overflow:hidden">
            <div style="width:{usage:.2%};height:100%;background:#007f75"></div>
          </div>
        </div>
    """


def show_demo_replay(demo):
    """Show the batch controls and trace changes for the quota replay."""
    from IPython.display import HTML, display

    replay_cap, replay_sessions, replay_batches = replay_demo(demo)

    def show_replay(batch=1):
        snapshot = replay_batches[batch - 1]
        _, _, _, _, added, dropped = snapshot
        display(HTML(_replay_status_html(batch, len(replay_batches), snapshot, replay_cap)))
        changes = {**dict.fromkeys(sorted(added), "Entered"), **dict.fromkeys(sorted(dropped), "Left")}
        if changes:
            details = replay_sessions.loc[list(changes), ["status", "trace_bytes"]].copy()
            details.insert(0, "Change", list(changes.values()))
            details = details.rename(columns={"status": "Recorded status", "trace_bytes": "Bytes"})
            details["Bytes"] = details["Bytes"].map(lambda value: f"{value:,}")
            details.index.name = "Session"
            _demo_table(details, "Changes in this batch")
        else:
            display(HTML("<p>The retained sample stayed the same in this batch.</p>"))

    if widgets is None:
        show_replay(1)
        show_replay(len(replay_batches))
    else:
        replay_panel = _demo_controls(
            show_replay,
            batch=widgets.IntSlider(value=1, min=1, max=len(replay_batches),
                                    description="Batch", continuous_update=False),
        )
        display(replay_panel)


def read_saved_results(results_dir):
    path = results_dir / "experiment.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(payload["results"])


def show_saved_comparison(results_dir):
    """Compare the saved full-dataset averages by cap and allocation mode."""
    from IPython.display import display

    saved = read_saved_results(results_dir)

    def show_comparison(budget=10, scope="shared"):
        subset = saved[(saved["budget"] == budget) & (saved["scope"] == scope)]
        averages = subset.groupby("method")[list(SAVED_METRICS)].mean().reindex(DEMO_METHODS)
        averages = averages.rename(index=DEMO_METHODS, columns=SAVED_METRICS).rename_axis(None)
        formatted = averages.apply(lambda column: column.map(
            lambda value: f"{value:.1%}" if pd.notna(value) else "—"
        ))
        _demo_table(formatted, f"{budget}% {scope} byte cap | Full dataset, five-split means")

    if widgets is None:
        show_comparison(budget=10, scope="shared")
        show_comparison(budget=10, scope="separate")
    else:
        allocation_panel = _demo_controls(
            show_comparison,
            budget=widgets.Dropdown(options=BUDGETS, value=10, description="Cap (%)"),
            scope=widgets.Dropdown(options=["shared", "separate"], value="shared", description="Allocation"),
        )
        display(allocation_panel)


def show_saved_figures(results_dir):
    from IPython.display import Image, display

    figure_dir = results_dir / "figures"
    for filename in (
        "01_budget_performance.png",
        "02_status_quota.png",
        "03_feature_ablation.png",
        "04_benchmark_allocation.png",
        "05_trace_clusters.png",
    ):
        path = figure_dir / filename
        if path.is_file():
            display(Image(filename=str(path), width=900))
        else:
            print(f"Saved figure unavailable: {filename}")


# Report figures

def save(fig, name, output_dir=None):
    output_dir = OUTPUT if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output_dir / f"{name}.{extension}", dpi=220, facecolor="white")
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


def overview(data, *, output_dir=None):
    """Plot failure recall and group coverage across caps and allocations."""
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
    save(fig, "01_budget_performance", output_dir)


def quota(data, *, output_dir=None):
    """Compare quota-on and quota-off on each split at the 10% shared cap."""
    table = data[(data.scope == "shared") & (data.budget == 10)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    order = ["cluster_representatives", "status_quota"]
    for ax, metric, title in zip(axes, ("status_coverage", "failure_recall"),
                                 ("Diagnostic status coverage", "Failure recall")):
                # Pair quota-on and quota-off within each split before averaging.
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
    save(fig, "02_status_quota", output_dir)


def ablation(data, *, output_dir=None):
    """Show the failure-group coverage gain over matched random samples."""
    methods = ["status_quota_numeric", "status_quota_numeric_context", LEADING, "status_quota"]
    pivot = data.pivot(index=["scope", "budget", "seed"], columns="method", values=COVERAGE)
    # Compare methods with random at the same seed, cap, and allocation.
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
    save(fig, "03_feature_ablation", output_dir)


def _benchmark_averages(data):
    """Rebuild the held-out selections to measure retention by benchmark."""
    from src.features import load_traces

    traces = load_traces(ROOT / "data")
    rows = []
    target = data[(data.budget == 10) & (data.method == LEADING)]
    for seed, evaluations in target.groupby("seed"):
        _, held_out = split_traces(traces, int(seed))
        test = held_out.set_index("session_id")
        for row in evaluations.itertuples():
            selected = test.loc[row.retained_session_ids]
            if test.trace_bytes.sum() != row.bytes or selected.trace_bytes.sum() != row.retained_bytes:
                raise ValueError(f"Trace byte totals differ from saved result for seed {seed}")
            for benchmark, pool in test.groupby("benchmark"):
                retained = selected[selected.benchmark == benchmark]
                failures = (~pool.success.astype(bool)).sum()
                rows.append({
                    "benchmark": benchmark, "scope": row.scope,
                                        # The denominator is this benchmark's held-out bytes under either allocation.
                    "retained_bytes": 100 * retained.trace_bytes.sum() / pool.trace_bytes.sum(),
                    "failure_recall": 100 * (~retained.success.astype(bool)).sum() / failures
                    if failures else np.nan,
                })
    return pd.DataFrame(rows).groupby(["scope", "benchmark"]).mean()


def benchmark_chart(data, *, output_dir=None):
    """Compare benchmark byte retention and failure recall across allocations."""
    averages = _benchmark_averages(data)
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
    save(fig, "04_benchmark_allocation", output_dir)


def main():
    import argparse

    matplotlib.use("Agg")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-benchmarks", action="store_true", help="Use only the saved JSON")
    parser.add_argument("--results-dir", type=Path, default=ROOT / RESULTS_DIR,
                        help="Directory containing experiment.json and its figures")
    args = parser.parse_args()
    output_dir = args.results_dir / "figures"
    data = read_saved_results(args.results_dir)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "text.color": "#20283d"})
    for plot in (overview, quota, ablation):
        plot(data, output_dir=output_dir)
    if not args.skip_benchmarks:
        benchmark_chart(data, output_dir=output_dir)


if __name__ == "__main__":
    main()
