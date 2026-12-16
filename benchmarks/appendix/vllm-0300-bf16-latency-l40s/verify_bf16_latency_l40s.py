"""Recompute the L40S latency record and its pre-registered interpretation.

Usage:

    python benchmarks/appendix/vllm-0300-bf16-latency-l40s/verify_bf16_latency_l40s.py

Checks the record's self-digest and campaign plan; that its nodes are the plan's
8, each with both passes in the plan's order passing every level's checks on an
L40S; that every cell (prompt length and concurrency level) holds 32 examples x 2
repeats of full prefill and the cache arm for each of its length's nodes and each
method; every percentile, decode rate, ratio, and node total; and each cell's
interpretation. The bootstrap intervals are checked unless --skip-bootstrap is
given. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORD = HERE / "bf16-latency-l40s.json"
PLAN = HERE / "campaign-plan.json"
RECORD_TYPE = "cachet.bf16_latency_l40s.v1"
METHODS = ("vanilla", "kv_packet")
PRIMARY_CELLS = ("16384-c4", "32768-c2")
EXAMPLES = 32
REPEATS = 2
ROUND = 6
THRESHOLD = 0.97
# A row is [example index, repeat, full prefill TTFT s, full prefill TTC s, cache
# TTFT s, cache TTC s]: one example and repeat in one pass, both arms.
INDEX, REPEAT, BASE_TTFT, BASE_TTC, CACHE_TTFT, CACHE_TTC = range(6)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, ROUND)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear interpolation between order statistics."""

    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _median(rows: Sequence[Sequence[float]], column: int) -> float:
    return percentile([float(row[column]) for row in rows], 0.5)


def _interval(values: list[float]) -> list[float]:
    return [_r(percentile(values, 0.025)), _r(percentile(values, 0.975))]


def cells(plan: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    """Each cell's id, prompt length, and concurrency level, shortest prompt first."""

    concurrency = plan["serving"]["concurrency"]
    return [
        (f"{context}-c{level}", int(context), level)
        for context in sorted(concurrency, key=int)
        for level in concurrency[context]
    ]


def arm_summary(rows: Sequence[Sequence[float]], ttft: int, ttc: int, output_tokens: int) -> dict[str, float]:
    first = [float(row[ttft]) for row in rows]
    complete = [float(row[ttc]) for row in rows]
    return {
        "p50_ttft_s": _r(percentile(first, 0.5)),
        "p95_ttft_s": _r(percentile(first, 0.95)),
        "p50_ttc_s": _r(percentile(complete, 0.5)),
        "p95_ttc_s": _r(percentile(complete, 0.95)),
        "p50_decode_tokens_per_s": _r(percentile([output_tokens / (float(row[ttc]) - float(row[ttft])) for row in rows], 0.5)),
    }


def _ratios(rows: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, dict[str, float]]:
    """Reference median / treatment median; ``rows`` holds each method's rows."""

    return {
        "kv_packet_vs_vanilla": {
            "ttft": _median(rows["vanilla"], CACHE_TTFT) / _median(rows["kv_packet"], CACHE_TTFT),
            "ttc": _median(rows["vanilla"], CACHE_TTC) / _median(rows["kv_packet"], CACHE_TTC),
        },
        "vanilla_vs_full_prefill": {
            "ttft": _median(rows["vanilla"], BASE_TTFT) / _median(rows["vanilla"], CACHE_TTFT),
            "ttc": _median(rows["vanilla"], BASE_TTC) / _median(rows["vanilla"], CACHE_TTC),
        },
        "kv_packet_vs_full_prefill": {
            "ttft": _median(rows["kv_packet"], BASE_TTFT) / _median(rows["kv_packet"], CACHE_TTFT),
            "ttc": _median(rows["kv_packet"], BASE_TTC) / _median(rows["kv_packet"], CACHE_TTC),
        },
    }


def interpretation(interval: Sequence[float]) -> str:
    if interval[0] >= THRESHOLD:
        return "no_cost_beyond_3_percent"
    if interval[1] < THRESHOLD:
        return "cost_above_3_percent"
    return "inconclusive"


def cell_statistics(cell: Mapping[str, Any], cell_id: str, nodes: Sequence[Mapping[str, Any]], output_tokens: int, *, resamples: int, seed: int) -> dict[str, Any]:
    requests = cell["requests"]
    node_ids = [node["node_id"] for node in nodes]
    pooled = {method: [row for node_id in node_ids for row in requests[node_id][method]] for method in METHODS}
    out: dict[str, Any] = {
        "arms": {
            method: {
                "full_prefill": arm_summary(pooled[method], BASE_TTFT, BASE_TTC, output_tokens),
                "cache": arm_summary(pooled[method], CACHE_TTFT, CACHE_TTC, output_tokens),
            }
            for method in METHODS
        },
        "ratios": {name: {metric: {"point": _r(value)} for metric, value in values.items()} for name, values in _ratios(pooled).items()},
        "per_node": {},
    }
    for node in nodes:
        rows = requests[node["node_id"]]
        first, second = node["passes"]
        out["per_node"][node["node_id"]] = {
            "kv_packet_vs_vanilla_ttft": _r(_median(rows["vanilla"], CACHE_TTFT) / _median(rows["kv_packet"], CACHE_TTFT)),
            "full_prefill_second_over_first_ttft": _r(_median(rows[second], BASE_TTFT) / _median(rows[first], BASE_TTFT)),
        }
    if resamples:
        by_example = {
            node_id: {method: {index: [row for row in requests[node_id][method] if row[INDEX] == index] for index in range(EXAMPLES)} for method in METHODS}
            for node_id in node_ids
        }
        rng = random.Random(f"{seed}:{cell_id}")
        draws: dict[tuple[str, str], list[float]] = {(name, metric): [] for name in out["ratios"] for metric in ("ttft", "ttc")}
        for _ in range(resamples):
            drawn = [rng.choice(node_ids) for _ in node_ids]
            picks = [[rng.randrange(EXAMPLES) for _ in range(EXAMPLES)] for _ in drawn]
            sample = {
                method: [row for node_id, indices in zip(drawn, picks, strict=True) for index in indices for row in by_example[node_id][method][index]]
                for method in METHODS
            }
            for name, values in _ratios(sample).items():
                for metric, value in values.items():
                    draws[(name, metric)].append(value)
        for (name, metric), values in draws.items():
            out["ratios"][name][metric]["ci95"] = _interval(values)
        out["interpretation"] = interpretation(out["ratios"]["kv_packet_vs_vanilla"]["ttft"]["ci95"])
    return out


def nodes_summary(nodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    attempts = [attempt for node in nodes for attempt in node["attempts"]]
    return {
        "nodes": len(nodes),
        "attempts": len(attempts),
        "capacity_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "capacity"),
        "failed_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "failed"),
        "cluster_hours": _r(sum(attempt["cluster_hours"] for attempt in attempts)),
    }


def derive(record: Mapping[str, Any], plan: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    output_tokens = plan["serving"]["forced_output_tokens"]
    return {
        "cells": {
            cell_id: cell_statistics(
                record["cells"][cell_id],
                cell_id,
                [node for node in record["nodes"] if node["context_tokens"] == context],
                output_tokens,
                resamples=resamples,
                seed=seed,
            )
            for cell_id, context, _ in cells(plan)
        },
        "nodes_summary": nodes_summary(record["nodes"]),
    }


def _strip_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip_intervals(item) for key, item in value.items() if key not in ("ci95", "interpretation")}
    return value


def _structure_issues(record: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    issues = []
    serving = plan["serving"]
    requests = EXAMPLES * serving["repeats"]
    planned = {node["node_id"]: node for node in plan["nodes"]}
    nodes = {node["node_id"]: node for node in record["nodes"]}
    if len(nodes) != len(record["nodes"]) or set(nodes) != set(planned):
        return ["nodes must be the campaign plan's"]
    for node_id, node in nodes.items():
        if any(node[key] != planned[node_id][key] for key in ("dataset", "context_tokens", "passes")):
            issues.append(f"{node_id} differs from its plan entry")
            continue
        levels = serving["concurrency"][str(node["context_tokens"])]
        if sorted(node["levels"], key=int) != [str(level) for level in levels]:
            issues.append(f"{node_id} must report each of its length's concurrency levels")
            continue
        for level, by_method in node["levels"].items():
            for method in METHODS:
                checks = by_method[method]
                loads = requests + serving["warmups_per_arm"]
                if not (
                    checks["gate_ok"] is True
                    and checks["interleaved"] is True
                    and checks["l40s"] is True
                    and checks["cold_attested_requests"] == requests
                    and checks["loads"] == checks["covered_loads"] == checks["cold_loads"] == loads
                    and checks["completion_tokens_ok"] is True
                    and checks["logical_prompt_tokens_ok"] is True
                ):
                    issues.append(f"{node_id} {method} c{level} did not pass its checks")
    planned_cells = cells(plan)
    if set(record["cells"]) != {cell_id for cell_id, _, _ in planned_cells}:
        issues.append("cells must be the campaign plan's")
        return issues
    for cell_id, context, _ in planned_cells:
        at_length = sorted(node_id for node_id, node in planned.items() if node["context_tokens"] == context)
        cell_requests = record["cells"][cell_id]["requests"]
        if sorted(cell_requests) != at_length:
            issues.append(f"{cell_id} must hold exactly its length's nodes")
            continue
        for node_id in at_length:
            for method in METHODS:
                rows = cell_requests[node_id][method]
                keys = sorted((row[INDEX], row[REPEAT]) for row in rows)
                if keys != [(index, repeat) for index in range(EXAMPLES) for repeat in range(1, REPEATS + 1)]:
                    issues.append(f"{cell_id} {node_id} {method} must hold every example and repeat once")
                elif any(len(row) != 6 or not row[BASE_TTFT] <= row[BASE_TTC] or not row[CACHE_TTFT] <= row[CACHE_TTC] for row in rows):
                    issues.append(f"{cell_id} {node_id} {method} has a malformed row")
    return issues


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    plan_bytes = PLAN.read_bytes()
    if record["plan_sha256"] != hashlib.sha256(plan_bytes).hexdigest():
        issues.append("plan_sha256 does not match campaign-plan.json")
    plan = json.loads(plan_bytes.decode("utf-8"))
    issues += _structure_issues(record, plan)
    if issues:
        return issues
    derived = derive(record, plan, resamples=record["bootstrap"]["resamples"] if bootstrap else 0)
    stored = {"cells": {cell_id: record["cells"][cell_id]["derived"] for cell_id in derived["cells"]}, "nodes_summary": record["nodes_summary"]}
    if not bootstrap:
        derived["cells"] = _strip_intervals(derived["cells"])
        stored["cells"] = _strip_intervals(stored["cells"])
    for key in derived:
        if canonical(stored[key]) != canonical(derived[key]):
            issues.append(f"{key} differs from the values derived from the record")
    return issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=RECORD)
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args(argv)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    issues = verify(record, bootstrap=not args.skip_bootstrap)
    for issue in issues:
        print(f"FAIL: {issue}")
    if not issues:
        print(f"OK: {record['closed_record_sha256']}")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
