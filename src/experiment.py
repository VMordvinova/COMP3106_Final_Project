"""Run sampling methods across byte budgets and allocation scopes."""

import numpy as np
from trace_grouping import fit_groups, representation
from trace_sampling import select_sample, select_traces


BUDGETS = (5, 10, 20, 30)
METHOD = "status_quota"
FEATURE_ABLATIONS = (
    ("status_quota_numeric", False, False),
    ("status_quota_numeric_context", True, False),
    ("status_quota_numeric_behavior", False, True),
)


def run_sampling_experiment(train, test, selection_groups, seed):
    """Yield each trial's settings and selected row indices in the test pool."""
    sizes = test.trace_bytes.to_numpy()
    statuses = test.status.to_numpy()
    benchmarks = test.benchmark.to_numpy()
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
                trial = {
                    "scope": scope, "seed": seed, "budget": budget, "method": method,
                    "budget_bytes": sum(caps),
                }
                yield trial, np.asarray(selected, dtype=int)
