"""Prepare held-out trace data, score sampling trials, and write results."""

import json

from sklearn.model_selection import GroupShuffleSplit

from experiment import run_sampling_experiment
from trace_grouping import (
    fit_clusters, fit_groups, group_ids, project_clusters, representation, transition_representation,
)
from trace_metrics import metrics
from trace_sampling import STATUS_RESERVE_PERCENT


SEEDS = (17, 42, 101, 202, 3106)


def split_traces(traces, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    history, evaluation = next(splitter.split(traces, groups=traces.run_id))
    return traces.iloc[history], traces.iloc[evaluation]


def evaluate(traces, seed, on_cluster_fit=None):
    train, test = split_traces(traces, seed)
    benchmarks = test.benchmark.to_numpy()
    train_x, test_x = representation(train, test)
    train_edges, test_edges = transition_representation(train, test, train_x, test_x)
    model, clusters = fit_clusters(train_x, test_x, 32, seed)
    selection_groups = group_ids(benchmarks, clusters)
    if on_cluster_fit is not None:
        on_cluster_fit(project_clusters(train_x, test_x, model, clusters))
    # The finer groupings are evaluation references only.
    groups = {
        "original_32": selection_groups,
        "original_64": fit_groups(train_x, test_x, benchmarks, 64, seed),
        "transitions_64": fit_groups(train_edges, test_edges, benchmarks, 64, seed),
    }

    for trial, indices in run_sampling_experiment(train, test, selection_groups, seed):
        yield {
            **trial,
            "retained_session_ids": test.session_id.iloc[indices].tolist(),
            **metrics(test, indices, groups),
        }


def recover_samples(traces, seed, trials):
    """Recover the held-out pool and selected rows from live evaluation trials."""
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


def write_results(output_dir, seeds, rows):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"seeds": seeds, "status_reserve_percent": STATUS_RESERVE_PERCENT, "results": rows}
    destination = output_dir / "experiment.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    temporary.replace(destination)
