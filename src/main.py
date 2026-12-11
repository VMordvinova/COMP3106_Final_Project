"""Compare cluster representatives with random sampling and matched ablations."""

import argparse
import logging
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


logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR,
                        help="Override the results directory (default: results)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--plot-clusters", action="store_true",
                        help="Save a PCA view of the fitted all-feature clusters for each seed")
    parser.add_argument("--verbose", action="store_true",
                        help="Show the model-fitting and sampling stages within each split")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.verbose:
        logging.getLogger("src").setLevel(logging.DEBUG)

    output_dir = args.output_dir
    experiment_start = perf_counter()
    start = perf_counter()
    logger.info("Loading Parquet traces from %s", args.data_dir)
    traces = load_traces(args.data_dir, include_transitions=True)
    logger.info("Loaded %s traces in %.1fs", f"{len(traces):,}", perf_counter() - start)
    rows = []
    with threadpool_limits(limits=1):
        for split, seed in enumerate(args.seeds, start=1):
            split_start = perf_counter()
            logger.info("Evaluating split %d/%d (seed %d)", split, len(args.seeds), seed)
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
                logger.info("Saved cluster figure to %s", output)
            logger.info("Finished seed %d with %d evaluations in %.1fs",
                        seed, len(trials), perf_counter() - split_start)
    write_results(output_dir, args.seeds, rows)
    logger.info("Saved %d evaluations to %s in %.1fs total",
                len(rows), output_dir / "experiment.json", perf_counter() - experiment_start)


if __name__ == "__main__":
    main()
