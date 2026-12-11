"""Compare cluster representatives with random sampling and matched ablations."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

from threadpoolctl import threadpool_limits

# Support both module invocation and direct execution from the source tree.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import SEEDS, evaluate, write_results
from src.experiment import RESULTS_DIR
from src.features import load_traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR,
                        help="Override the results directory (default: results)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--plot-clusters", action="store_true",
                        help="Save a PCA view of the fitted all-feature clusters for each seed")
    args = parser.parse_args()
    output_dir = args.output_dir
    start = perf_counter()
    traces = load_traces(args.data_dir, include_transitions=True)
    print(f"Loaded {len(traces):,} traces in {perf_counter() - start:.1f}s", flush=True)
    rows = []
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            projection = []
            trials = list(evaluate(traces, seed, on_cluster_fit=projection.append if args.plot_clusters else None))
            rows.extend(trials)
            if args.plot_clusters:
                from src.plot_clusters import fitted_cluster_figure

                figures = output_dir / "figures"
                figures.mkdir(parents=True, exist_ok=True)
                output = figures / f"fitted_clusters_seed_{seed}.png"
                figure = fitted_cluster_figure(projection[0], traces, seed, trials)
                figure.savefig(output, dpi=150, facecolor="white")
                print(f"Saved {output}", flush=True)
            print(f"Finished seed {seed}", flush=True)
    write_results(output_dir, args.seeds, rows)


if __name__ == "__main__":
    main()
