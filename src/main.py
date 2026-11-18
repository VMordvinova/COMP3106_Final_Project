"""Compare cluster representatives with random sampling and matched ablations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, normalize
from threadpoolctl import threadpool_limits

from features import BEHAVIOR, CONTEXT, NUMERIC, load_traces


SEEDS = (17, 42, 101, 202, 3106)
BUDGETS = (5, 10, 20, 30)
FAILURE_STATUSES = ("error", "unfinished", "limit_reached")
STATUS_RESERVE_PERCENT = 10
METHOD = "status_quota"
FEATURE_ABLATIONS = (
    ("status_quota_numeric", False, False),
    ("status_quota_numeric_context", True, False),
    ("status_quota_numeric_behavior", False, True),
)


def representation(train, test, use_context=True, use_behavior=True):
    numerical = list(NUMERIC + (BEHAVIOR if use_behavior else ()))
    transform = ColumnTransformer([
        ("numerical", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            FunctionTransformer(np.log1p),
            RobustScaler(),
        ), numerical),
        ("context", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(CONTEXT) if use_context else []),
    ])
    return transform.fit_transform(train), transform.transform(test)


def select_traces(order, sizes, cap):
    selected = []
    remaining = cap
    for index in order:
        size = int(sizes[index])
        if size <= remaining:
            selected.append(index)
            remaining -= size
    return selected


def recall(retained, available):
    return retained / available if available else None


def diagnostic_metrics(pool, selected):
    failed = ~pool.success.astype(bool)
    retained_failed = ~selected.success.astype(bool)
    return {
        "traces": len(pool),
        "retained_traces": len(selected),
        "bytes": int(pool.trace_bytes.sum()),
        "retained_bytes": int(selected.trace_bytes.sum()),
        "failure_recall": recall(int(retained_failed.sum()), int(failed.sum())),
        "failure_precision": recall(int(retained_failed.sum()), len(selected)),
        "status_recall": {
            status: recall(
                int((selected.status == status).sum()), int((pool.status == status).sum())
            )
            for status in FAILURE_STATUSES
        },
    }


def status_first(sizes, statuses, cap):
    """Buy one example of each observed status that fits the reserve."""
    candidates = []
    for status in FAILURE_STATUSES:
        indices = np.flatnonzero(statuses == status)
        if len(indices):
            candidates.append(int(indices[sizes[indices].argmin()]))
    candidates.sort(key=lambda index: sizes[index])
    return select_traces(candidates, sizes, cap * STATUS_RESERVE_PERCENT // 100)


def transition_representation(train, test, train_x, test_x):
    vectorizer = DictVectorizer()
    train_edges = vectorizer.fit_transform(train.transition_features)
    if not train_edges.shape[1]:
        return normalize(train_x), normalize(test_x)
    train_edges = normalize(train_edges)
    test_edges = normalize(vectorizer.transform(test.transition_features))
    return (
        hstack([csr_matrix(normalize(train_x)), train_edges], format="csr"),
        hstack([csr_matrix(normalize(test_x)), test_edges], format="csr"),
    )


def group_ids(benchmarks, clusters):
    groups = list(zip(benchmarks, clusters))
    codes = {group: index for index, group in enumerate(sorted(set(groups)))}
    return np.array([codes[group] for group in groups])


def select_sample(sizes, statuses, groups, cap, use_status_quota=True):
    """Retain status examples first, then inexpensive traces from new groups."""
    selected = status_first(sizes, statuses, cap) if use_status_quota else []
    remaining = cap - int(sizes[selected].sum())
    covered = set(groups[selected])
    order = np.argsort(sizes, kind="stable")
    already_selected = set(selected)
    for index in order:
        size = int(sizes[index])
        if size > remaining:
            break
        group = groups[index]
        if group in covered:
            continue
        selected.append(int(index))
        already_selected.add(index)
        covered.add(group)
        remaining -= size
    return selected + select_traces(
        [index for index in order if index not in already_selected], sizes, remaining
    )


def fit_groups(train, test, benchmarks, count, seed):
    model = MiniBatchKMeans(n_clusters=min(count, train.shape[0]), n_init=3, random_state=seed)
    return group_ids(benchmarks, model.fit(train).predict(test))


def metrics(test, indices, groups):
    selected = test.iloc[indices]
    row = diagnostic_metrics(test, selected)
    failed = ~test.success.to_numpy(dtype=bool)
    kept_failures = indices[failed[indices]]
    for label, codes in groups.items():
        row[f"failure_coverage_{label}"] = recall(len(set(codes[kept_failures])), len(set(codes[failed])))
        row[f"all_trace_coverage_{label}"] = recall(len(set(codes[indices])), len(set(codes)))
    status_recalls = [value for value in row["status_recall"].values() if value is not None]
    row["benchmark_coverage"] = recall(
        selected.loc[~selected.success.astype(bool), "benchmark"].nunique(),
        test.loc[failed, "benchmark"].nunique(),
    )
    row["status_coverage"] = recall(sum(value > 0 for value in status_recalls), len(status_recalls))
    return row


def evaluate(traces, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    history, evaluation = next(splitter.split(traces, groups=traces.run_id))
    train, test = traces.iloc[history], traces.iloc[evaluation]
    sizes = test.trace_bytes.to_numpy()
    statuses = test.status.to_numpy()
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
    variants = {
        METHOD: (selection_groups, True),
        "cluster_representatives": (selection_groups, False),
    }
    for method, use_context, use_behavior in FEATURE_ABLATIONS:
        ablation_train, ablation_test = representation(train, test, use_context, use_behavior)
        variants[method] = (fit_groups(ablation_train, ablation_test, benchmarks, 32, seed), True)

    # Reproduce the seeded random order used in the historical comparisons.
    random_scores = np.random.default_rng(seed).random(len(test))
    tie_break = np.random.default_rng(seed).permutation(len(test))
    allocations = {
        "shared": [np.arange(len(test))],
        "separate": [np.flatnonzero(benchmarks == benchmark) for benchmark in np.unique(benchmarks)],
    }
    for scope, pools in allocations.items():
        pool_bytes = [int(sizes[pool].sum()) for pool in pools]
        random_orders = [np.lexsort((tie_break[pool], -random_scores[pool])) for pool in pools]
        for budget in BUDGETS:
            caps = [size * budget // 100 for size in pool_bytes]
            selections = {method: [] for method in ("random", *variants)}
            for pool, cap, random_order in zip(pools, caps, random_orders):
                local_sizes = sizes[pool]
                local_statuses = statuses[pool]
                samples = {"random": select_traces(random_order, local_sizes, cap)}
                for method, (codes, use_status_quota) in variants.items():
                    samples[method] = select_sample(
                        local_sizes, local_statuses, codes[pool], cap, use_status_quota
                    )
                for method, local in samples.items():
                    if len(local) != len(set(local)) or local_sizes[local].sum() > cap:
                        raise RuntimeError(f"Invalid sample or byte cap exceeded for {method}")
                    selections[method].extend(pool[local].tolist())
            for method, selected in selections.items():
                indices = np.asarray(selected, dtype=int)
                yield {
                    "scope": scope, "seed": seed, "budget": budget, "method": method,
                    "budget_bytes": sum(caps),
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
