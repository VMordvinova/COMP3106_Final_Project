"""Compare cluster representatives with random sampling and matched ablations."""

import argparse
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from evaluation import SEEDS, evaluate, write_results
from features import load_traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/status_quota_comparison"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    start = perf_counter()
    traces = load_traces(args.data_dir, include_transitions=True)
    print(f"Loaded {len(traces):,} traces in {perf_counter() - start:.1f}s", flush=True)
    rows = []
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            rows.extend(evaluate(traces, seed))
            print(f"Finished seed {seed}", flush=True)
    write_results(args.output_dir, args.seeds, rows)


if __name__ == "__main__":
    main()
