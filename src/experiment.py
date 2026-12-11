"""Run sampling methods across byte budgets and allocation scopes."""

from pathlib import Path

import numpy as np
from src.trace_grouping import fit_groups, representation
from src.trace_sampling import select_sample, select_traces


BUDGETS = (5, 10, 20, 30)
DEFAULT_SELECTION_CLUSTERS = 32
RESULTS_DIR = Path("results")
METHOD = "status_quota"

FEATURE_ABLATIONS = (
    ("status_quota_numeric", False, False),
    ("status_quota_numeric_context", True, False),
    ("status_quota_numeric_behavior", False, True),
)


def random_priorities(size, seed):
    """Generate scores and tie-breaks for random sampling."""
    return np.random.default_rng(seed).random(size), np.random.default_rng(seed).permutation(size)


def run_sampling_experiment(train, test, selection_groups, seed):
    """Run sampling methods and return selected indices for each trial."""
    sizes = test.trace_bytes.to_numpy()
    statuses = test.status.to_numpy()
    benchmarks = test.benchmark.to_numpy()

    variants = {
        METHOD: (selection_groups, True),
        "cluster_representatives": (selection_groups, False),
    }

    for method, use_context, use_behavior in FEATURE_ABLATIONS:
        ablation_train, ablation_test = representation(train, test, use_context, use_behavior)
        groups = fit_groups(
            ablation_train, ablation_test, benchmarks,
            DEFAULT_SELECTION_CLUSTERS, seed
        )
        variants[method] = (groups, True)

    random_scores, tie_break = random_priorities(len(test), seed)

    allocations = {
        "shared": [np.arange(len(test))],
        "separate": [
            np.flatnonzero(benchmarks == benchmark)
            for benchmark in np.unique(benchmarks)
        ],
    }

    for scope, pools in allocations.items():
        pool_bytes = [int(sizes[pool].sum()) for pool in pools]
        random_orders = [
            np.lexsort((tie_break[pool], -random_scores[pool]))
            for pool in pools
        ]

        for budget in BUDGETS:
            caps = [size * budget // 100 for size in pool_bytes]
            selections = {method: [] for method in ("random", *variants)}

            for pool, cap, random_order in zip(pools, caps, random_orders):
                local_sizes = sizes[pool]
                local_statuses = statuses[pool]

                samples = {
                    "random": select_traces(random_order, local_sizes, cap)
                }

                for method, (codes, use_status_quota) in variants.items():
                    samples[method] = select_sample(
                        local_sizes, local_statuses, codes[pool],
                        cap, use_status_quota
                    )

                for method, local in samples.items():
                    if len(local) != len(set(local)) or local_sizes[local].sum() > cap:
                        raise RuntimeError(f"Invalid sample or byte cap exceeded for {method}")

                    selections[method].extend(pool[local].tolist())

            for method, selected in selections.items():
                trial = {
                    "scope": scope,
                    "seed": seed,
                    "budget": budget,
                    "method": method,
                    "budget_bytes": sum(caps),
                }

                yield trial, np.asarray(selected, dtype=int)