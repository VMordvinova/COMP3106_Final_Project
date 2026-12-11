"""Select traces under fixed byte budgets."""

import numpy as np

# Faliure Status and percent for storage
FAILURE_STATUSES = ("error", "unfinished", "limit_reached")
STATUS_RESERVE_PERCENT = 10


# Cap is max storage
def select_traces(order, sizes, cap):
    selected = []
    remaining = cap

    for index in order:
        size = int(sizes[index])
        if size <= remaining:
            selected.append(index)
            remaining -= size

    return selected


def status_first(sizes, statuses, cap):
    """Select the cheapest available trace for each diagnostic status."""
    candidates = []

    for status in FAILURE_STATUSES:
        indices = np.flatnonzero(statuses == status)
        if len(indices):
            candidates.append(int(indices[sizes[indices].argmin()]))

    candidates.sort(key=lambda index: sizes[index])
    return select_traces(candidates, sizes, cap * STATUS_RESERVE_PERCENT // 100)


def select_sample(sizes, statuses, groups, cap, use_status_quota=True):
    """Prioritize status coverage, then group coverage."""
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