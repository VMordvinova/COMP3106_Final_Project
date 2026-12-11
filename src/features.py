"""Extract trace features and storage sizes from the local Parquet shards."""

from itertools import pairwise
import json
import logging
from time import perf_counter

import pandas as pd
import pyarrow.parquet as pq


logger = logging.getLogger(__name__)

NUMERIC = (
    "steps", "action_count", "execution_time", "total_tokens", "max_tokens",
    "llm_calls",
)
CONTEXT = ("benchmark", "benchmark_subset")
BEHAVIOR = (
    "tool_call_rate", "adjacent_tool_repeat_rate", "finish_change_rate",
    "error_span_rate", "distinct_tools",
)


def requested_tools(raw_output):
    if not raw_output:
        return []
    try:
        messages = json.loads(raw_output)
    except (TypeError, ValueError):
        return []
    if not isinstance(messages, list):
        return []
    names = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for part in message.get("parts") or []:
            if isinstance(part, dict) and part.get("type") in {"tool_call", "tool-call"}:
                names.append(part.get("name") or part.get("tool_name") or "<unknown>")
    return names


def behavior(spans, include_transitions=False):
    attributes = [
        span.get("attributes") or {}
        for span in sorted(filter(None, spans), key=lambda span: span.get("start_time") or "")
    ]
        # A span can request several tools, so span-level rates and tool-level rates use different denominators.
    tool_lists = [
        requested_tools(attrs.get("gen_ai.output.messages")) for attrs in attributes
    ]
    finishes = [
        tuple(attrs.get("gen_ai.response.finish_reasons") or []) for attrs in attributes
    ]
        # Flatten in span order to capture repetitions across span boundaries as well.
    tools = [tool for tool_list in tool_lists for tool in tool_list]
    features = {
        "llm_calls": len(attributes),
        "tool_call_rate": sum(map(bool, tool_lists)) / max(1, len(attributes)),
        "adjacent_tool_repeat_rate": sum(a == b for a, b in pairwise(tools))
        / max(1, len(tools) - 1),
        "finish_change_rate": sum(a != b for a, b in pairwise(finishes))
        / max(1, len(finishes) - 1),
        "error_span_rate": sum(bool(attrs.get("error.type")) for attrs in attributes)
        / max(1, len(attributes)),
        "distinct_tools": len(set(tools)),
    }
        # The transition and error counters feed the alternate scoring reference.
    if include_transitions:
        transitions = {}
        for first, second in pairwise(tools):
            key = f"transition:{first!r}->{second!r}"
            transitions[key] = transitions.get(key, 0) + 1
        for attrs in attributes:
            category = attrs.get("error.type")
            if category:
                key = f"error:{str(category).strip().casefold()}"
                transitions[key] = transitions.get(key, 0) + 1
        features["transition_features"] = transitions
    return features


def preview_trace(shard, span_limit=4):
    """Return a compact view of the first trace recorded in a Parquet shard."""
    columns = [
        "run_id", "session_id", "benchmark", "status", "success", "steps",
        "spans.list.element.span_id", "spans.list.element.parent_span_id",
        "spans.list.element.name", "spans.list.element.start_time",
        "spans.list.element.end_time", "spans.list.element.attributes.gen_ai.operation.name",
        "spans.list.element.attributes.gen_ai.response.finish_reasons",
    ]
    with pq.ParquetFile(shard) as parquet:
        batch = next(parquet.iter_batches(batch_size=1, columns=columns), None)
    if batch is None:
        raise ValueError(f"No traces found in {shard}")
    trace = batch.to_pylist()[0]
    spans = sorted(filter(None, trace.pop("spans") or []),
                   key=lambda span: span["start_time"] or "")
    return {**trace, "span_count": len(spans), "spans": spans[:span_limit]}


def load_traces(data_dir, include_transitions=False):
    """Load traces from a Parquet shard or a directory of shards."""
    paths = [data_dir] if data_dir.is_file() else sorted(data_dir.glob("*.parquet"))
    if not paths:
        raise ValueError(f"No Parquet shards found in {data_dir}")
    rows = []
    fields = (
        "run_id", "session_id", "success", "status", *CONTEXT, *NUMERIC[:-1],
    )
    for shard, path in enumerate(paths, start=1):
        shard_start = perf_counter()
        first_row = len(rows)
        next_update = shard_start + 30
        parquet = pq.ParquetFile(path)
        total = parquet.metadata.num_rows
        logger.info("Reading shard %d/%d: %s (%s traces)", shard, len(paths), path.name, f"{total:,}")
        for batch in parquet.iter_batches(batch_size=64):
            for trace in batch.to_pylist():
                row = {field: trace[field] for field in fields}
                row.update(behavior(trace["spans"] or [], include_transitions))
                serialized = json.dumps(
                    trace, ensure_ascii=False, separators=(",", ":")
                ) + "\n"
                row["trace_bytes"] = len(serialized.encode("utf-8"))
                rows.append(row)
            now = perf_counter()
            if now >= next_update and len(rows) - first_row < total:
                logger.info("Processed %s/%s traces from %s (%.0fs elapsed)",
                            f"{len(rows) - first_row:,}", f"{total:,}", path.name, now - shard_start)
                next_update = now + 30
        logger.info("Finished %s in %.1fs", path.name, perf_counter() - shard_start)
    traces = pd.DataFrame(rows)
    if traces.session_id.duplicated().any() or traces.run_id.isna().any():
        raise ValueError("Expected unique sessions and nonmissing run IDs")
    if traces.success.isna().any():
        raise ValueError("Expected a success outcome for every session")
    traces[list(CONTEXT)] = traces[list(CONTEXT)].fillna("<missing>")
    return traces
