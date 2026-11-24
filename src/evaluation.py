"""Prepare held-out trace data, score sampling trials, and write results."""

import json

from sklearn.model_selection import GroupShuffleSplit

from experiment import run_sampling_experiment
from trace_grouping import fit_groups, representation, transition_representation
from trace_metrics import metrics
from trace_sampling import STATUS_RESERVE_PERCENT


SEEDS = (17, 42, 101, 202, 3106)


def evaluate(traces, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    history, evaluation = next(splitter.split(traces, groups=traces.run_id))
    train, test = traces.iloc[history], traces.iloc[evaluation]
    benchmarks = test.benchmark.to_numpy()
    train_x, test_x = representation(train, test)
    train_edges, test_edges = transition_representation(train, test, train_x, test_x)
    selection_groups = fit_groups(train_x, test_x, benchmarks, 32, seed)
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


def write_results(output_dir, seeds, rows):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"seeds": seeds, "status_reserve_percent": STATUS_RESERVE_PERCENT, "results": rows}
    destination = output_dir / "experiment.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    temporary.replace(destination)
