"""Select traces under byte budgets."""

import numpy as np


FAILURE_STATUSES = ("error", "unfinished", "limit_reached")
STATUS_RESERVE_PERCENT = 10


def select_traces(order, sizes, cap):
    selected = []
    remaining = cap
    for index in order:
        size = int(sizes[index])
                # A later trace may still fit even if this one is too large.
        if size <= remaining:
            selected.append(index)
            remaining -= size
    return selected


def status_first(sizes, statuses, cap):
    """Buy one example of each observed status that fits the reserve."""
    candidates = []
    for status in FAILURE_STATUSES:
        indices = np.flatnonzero(statuses == status)
        if len(indices):
            candidates.append(int(indices[sizes[indices].argmin()]))
        # Try the cheapest candidate for each tracked status first when the reserve is tight.
    candidates.sort(key=lambda index: sizes[index])
    return select_traces(candidates, sizes, cap * STATUS_RESERVE_PERCENT // 100)


def select_sample(sizes, statuses, groups, cap, use_status_quota=True):
    """Retain status examples first, then inexpensive traces from new groups."""
    selected = status_first(sizes, statuses, cap) if use_status_quota else []
        # Quota picks cover their groups, and unused reserve bytes return to the general budget.
    remaining = cap - int(sizes[selected].sum())
    covered = set(groups[selected])
        # Preserve held-out order when equally sized traces compete for the same space.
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
        # Once group coverage is handled, any unselected trace can use the remaining bytes.
    return selected + select_traces(
        [index for index in order if index not in already_selected], sizes, remaining
    )
