"""Measure failure retention and coverage in trace samples."""

from src.trace_sampling import FAILURE_STATUSES


def recall(retained, available):
        # A missing opportunity, such as a pool with no failures, has undefined recall.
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


def metrics(test, indices, groups):
    selected = test.iloc[indices]
    row = diagnostic_metrics(test, selected)
    failed = ~test.success.to_numpy(dtype=bool)
        # Group coverage for failures counts only groups with a retained failed trace.
    kept_failures = indices[failed[indices]]
    for label, codes in groups.items():
        row[f"failure_coverage_{label}"] = recall(len(set(codes[kept_failures])), len(set(codes[failed])))
        row[f"all_trace_coverage_{label}"] = recall(len(set(codes[indices])), len(set(codes)))
        # Exclude statuses absent from the held-out pool, then count each represented status once.
    status_recalls = [value for value in row["status_recall"].values() if value is not None]
    row["benchmark_coverage"] = recall(
        selected.loc[~selected.success.astype(bool), "benchmark"].nunique(),
        test.loc[failed, "benchmark"].nunique(),
    )
    row["status_coverage"] = recall(sum(value > 0 for value in status_recalls), len(status_recalls))
    return row
