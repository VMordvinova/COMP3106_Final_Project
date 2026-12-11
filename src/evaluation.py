"""Prepare held-out trace data, score sampling trials, and write results."""

import json
import logging
from dataclasses import dataclass
from time import perf_counter

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from src.experiment import DEFAULT_SELECTION_CLUSTERS, run_sampling_experiment
from src.features import load_traces
from src.trace_grouping import (
    fit_clusters, fit_groups, group_ids, project_clusters, representation, transition_representation,
)
from src.trace_metrics import metrics
from src.trace_sampling import STATUS_RESERVE_PERCENT, select_sample


logger = logging.getLogger(__name__)
SEEDS = (17, 42, 101, 202, 3106)


def split_traces(traces, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    history, evaluation = next(splitter.split(traces, groups=traces.run_id))
    return traces.iloc[history], traces.iloc[evaluation]


def evaluate(traces, seed, on_cluster_fit=None):
    train, test = split_traces(traces, seed)
    logger.debug("Seed %d: %d historical traces, %d held-out traces", seed, len(train), len(test))
    benchmarks = test.benchmark.to_numpy()

    logger.debug("Seed %d: fitting preprocessing and the %d selection clusters", seed, DEFAULT_SELECTION_CLUSTERS)
    train_x, test_x = representation(train, test)
    train_edges, test_edges = transition_representation(train, test, train_x, test_x)

    model, clusters = fit_clusters(train_x, test_x, DEFAULT_SELECTION_CLUSTERS, seed)
    selection_groups = group_ids(benchmarks, clusters)

    if on_cluster_fit is not None:
        on_cluster_fit(project_clusters(train_x, test_x, model, clusters))

    logger.debug("Seed %d: fitting the 64-cluster scoring references", seed)
    groups = {
        "original_32": selection_groups,
        "original_64": fit_groups(train_x, test_x, benchmarks, 64, seed),
        "transitions_64": fit_groups(train_edges, test_edges, benchmarks, 64, seed),
    }

    logger.debug("Seed %d: evaluating sampling methods across byte caps and allocations", seed)
    for trial, indices in run_sampling_experiment(train, test, selection_groups, seed):
        yield {
            **trial,
            "retained_session_ids": test.session_id.iloc[indices].tolist(),
            **metrics(test, indices, groups),
        }


def recover_samples(traces, seed, trials):
    """Recover the held-out pool and selected rows from evaluation trials."""
    _, held_out = split_traces(traces, seed)
    pool = held_out.set_index("session_id", verify_integrity=True)

    samples = {}

    for trial in trials:
        method = trial["method"]
        sample = pool.loc[trial["retained_session_ids"]]

        if len(pool) != trial["traces"] or len(sample) != trial["retained_traces"]:
            raise ValueError(f"Trace counts do not match the evaluation trial for {method}")

        if method in samples:
            raise ValueError(f"Expected one evaluation trial per method, got multiple for {method}")

        samples[method] = sample

    return pool, samples


@dataclass
class DemoRun:
    traces: pd.DataFrame
    seed: int
    trials: list[dict]
    projection: tuple


def run_demo(shard, seed=42):
    """Run one demo split and capture the fitted-cluster projection."""
    if not shard.is_file():
        raise FileNotFoundError(f"Live demo requires {shard}")

    print(f"Loading {shard.name}...", flush=True)
    start = perf_counter()

    traces = load_traces(shard, include_transitions=True)

    print(f"Loaded {len(traces)} traces in {perf_counter() - start:.1f}s. Running seed {seed}...", flush=True)

    projections = []

    with threadpool_limits(limits=1):
        trials = list(evaluate(traces, seed, on_cluster_fit=projections.append))

    return DemoRun(traces, seed, trials, projections[0])


def replay_demo(demo, budget=10):
    """Replay the fitted quota sampler over four growing batches."""
    expected = next(row for row in demo.trials if row["scope"] == "shared"
                    and row["budget"] == budget and row["method"] == "status_quota")

    pool, _ = recover_samples(demo.traces, demo.seed, [expected])
    groups = group_ids(pool.benchmark.to_numpy(), demo.projection[2])

    cap = expected["budget_bytes"]
    batch_size = (len(pool) + 3) // 4
    batches = []
    previous = set()

    for start in range(0, len(pool), batch_size):
        stop = min(start + batch_size, len(pool))

        # Re-run selection as more traces become available.
        available = pool.iloc[:stop]
        indices = select_sample(
            available.trace_bytes.to_numpy(),
            available.status.to_numpy(),
            groups[:stop],
            cap
        )

        sample = available.iloc[indices]
        kept = set(sample.index)
        used = int(sample.trace_bytes.sum())

        if used > cap:
            raise RuntimeError("Replay exceeded the experiment's byte cap")

        batches.append((start, stop, len(kept), used, kept - previous, previous - kept))
        previous = kept

    if sample.index.tolist() != expected["retained_session_ids"]:
        raise RuntimeError("The final replay sample differs from the evaluated sample")

    return cap, pool, batches


def write_results(output_dir, seeds, rows):
    payload = {"seeds": seeds, "status_reserve_percent": STATUS_RESERVE_PERCENT, "results": rows}
    payload["selection_clusters"] = DEFAULT_SELECTION_CLUSTERS
    write_result_file(output_dir / "experiment.json", payload)


def write_result_file(destination, payload, indent=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(payload, allow_nan=False, indent=indent),
        encoding="utf-8"
    )

    # Replace the previous file only after the new one is written.
    temporary.replace(destination)
