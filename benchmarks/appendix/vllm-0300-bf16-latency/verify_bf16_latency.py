"""Recompute the BF16 latency record.

Usage:

    python benchmarks/appendix/vllm-0300-bf16-latency/verify_bf16_latency.py

Checks the record's self-digest and campaign plan; that its jobs are the plan's
24, each passing every concurrency level's checks; that every cell holds 32
examples x 2 repeats of full prefill and the cache arm for each method and
dataset; and every percentile, decode rate, speedup, and job total. The
bootstrap intervals (about a minute) are checked unless --skip-bootstrap is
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
RECORD = HERE / "bf16-latency.json"
PLAN = HERE / "campaign-plan.json"
RECORD_TYPE = "cachet.bf16_latency.v1"
METHODS = ("kv_packet", "vanilla")
DATASETS = ("hotpotqa", "musique", "niah", "biography")
EXAMPLES = 32
REPEATS = 2
ROUND = 6
# A row is [example index, repeat, full prefill TTFT s, full prefill TTC s, cache
# TTFT s, cache TTC s]: one example and repeat in one job, both arms.
INDEX, REPEAT, BASE_TTFT, BASE_TTC, CACHE_TTFT, CACHE_TTC = range(6)
SPEEDUPS = ("vanilla_vs_full_prefill", "kv_packet_vs_full_prefill", "kv_packet_vs_vanilla")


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


def _interval(values: list[float]) -> list[float]:
    return [_r(percentile(values, 0.025)), _r(percentile(values, 0.975))]


def cell_ids(plan: Mapping[str, Any]) -> list[str]:
    return [f"{target}-c{level}" for target, levels in plan["serving"]["concurrency"].items() for level in levels]


def arm_summary(rows: Sequence[Sequence[float]], ttft: int, ttc: int, output_tokens: int) -> dict[str, float]:
    first = [float(row[ttft]) for row in rows]
    complete = [float(row[ttc]) for row in rows]
    decode = [output_tokens / (float(row[ttc]) - float(row[ttft])) for row in rows]
    return {
        "p50_ttft_s": _r(percentile(first, 0.5)),
        "p95_ttft_s": _r(percentile(first, 0.95)),
        "p50_ttc_s": _r(percentile(complete, 0.5)),
        "p95_ttc_s": _r(percentile(complete, 0.95)),
        "p50_decode_tokens_per_s": _r(percentile(decode, 0.5)),
    }


def _speedups(rows: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, dict[str, float]]:
    """Reference median / treatment median for TTFT and TTC; ``rows`` holds each method's rows."""

    def median(method: str, column: int) -> float:
        return percentile([float(row[column]) for row in rows[method]], 0.5)

    return {
        "vanilla_vs_full_prefill": {
            "ttft": median("vanilla", BASE_TTFT) / median("vanilla", CACHE_TTFT),
            "ttc": median("vanilla", BASE_TTC) / median("vanilla", CACHE_TTC),
        },
        "kv_packet_vs_full_prefill": {
            "ttft": median("kv_packet", BASE_TTFT) / median("kv_packet", CACHE_TTFT),
            "ttc": median("kv_packet", BASE_TTC) / median("kv_packet", CACHE_TTC),
        },
        "kv_packet_vs_vanilla": {
            "ttft": median("vanilla", CACHE_TTFT) / median("kv_packet", CACHE_TTFT),
            "ttc": median("vanilla", CACHE_TTC) / median("kv_packet", CACHE_TTC),
        },
    }


def cell_statistics(cell: Mapping[str, Any], cell_id: str, output_tokens: int, *, resamples: int, seed: int) -> dict[str, Any]:
    """Percentiles per method and arm, and speedups with crossed bootstrap intervals."""

    requests = cell["requests"]
    pooled = {method: [row for dataset in DATASETS for row in requests[method][dataset]] for method in METHODS}
    out: dict[str, Any] = {
        "arms": {
            method: {
                "full_prefill": arm_summary(pooled[method], BASE_TTFT, BASE_TTC, output_tokens),
                "cache": arm_summary(pooled[method], CACHE_TTFT, CACHE_TTC, output_tokens),
            }
            for method in METHODS
        },
        "speedups": {
            name: {metric: {"point": _r(value)} for metric, value in values.items()}
            for name, values in _speedups(pooled).items()
        },
    }
    if resamples:
        by_example = {
            method: {
                dataset: {index: [row for row in requests[method][dataset] if row[INDEX] == index] for index in range(EXAMPLES)}
                for dataset in DATASETS
            }
            for method in METHODS
        }
        rng = random.Random(f"{seed}:{cell_id}")
        draws: dict[tuple[str, str], list[float]] = {(name, metric): [] for name in SPEEDUPS for metric in ("ttft", "ttc")}
        for _ in range(resamples):
            datasets = [rng.choice(DATASETS) for _ in DATASETS]
            picks = [[rng.randrange(EXAMPLES) for _ in range(EXAMPLES)] for _ in datasets]
            sample = {
                method: [
                    row
                    for dataset, indices in zip(datasets, picks, strict=True)
                    for index in indices
                    for row in by_example[method][dataset][index]
                ]
                for method in METHODS
            }
            for name, values in _speedups(sample).items():
                for metric, value in values.items():
                    draws[(name, metric)].append(value)
        for (name, metric), values in draws.items():
            out["speedups"][name][metric]["ci95"] = _interval(values)
    return out


def jobs_summary(jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in METHODS:
        attempts = [attempt for job in jobs if job["method"] == method for attempt in job["attempts"]]
        out[method] = {
            "jobs": sum(1 for job in jobs if job["method"] == method),
            "attempts": len(attempts),
            "capacity_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "capacity"),
            "failed_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "failed"),
            "cluster_hours": _r(sum(attempt["cluster_hours"] for attempt in attempts)),
        }
    out["cluster_hours"] = _r(sum(out[method]["cluster_hours"] for method in METHODS))
    return out


def derive(record: Mapping[str, Any], plan: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    output_tokens = plan["serving"]["forced_output_tokens"]
    return {
        "cells": {
            cell_id: cell_statistics(record["cells"][cell_id], cell_id, output_tokens, resamples=resamples, seed=seed)
            for cell_id in cell_ids(plan)
        },
        "jobs_summary": jobs_summary(record["jobs"]),
    }


def _strip_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip_intervals(item) for key, item in value.items() if key != "ci95"}
    return value


def _structure_issues(record: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    issues = []
    serving = plan["serving"]
    requests = EXAMPLES * serving["repeats"]
    expected = {job["job_id"]: job for job in plan["jobs"]}
    jobs = {job["job_id"]: job for job in record["jobs"]}
    if len(jobs) != len(record["jobs"]) or set(jobs) != set(expected):
        return ["jobs must be the campaign plan's"]
    for job_id, job in jobs.items():
        planned = expected[job_id]
        if any(job[key] != planned[key] for key in ("method", "dataset", "context_tokens", "concurrency")):
            issues.append(f"{job_id} differs from its plan entry")
        if job["wheel_commit"] not in record["wheels"]:
            issues.append(f"{job_id} names a wheel the record does not list")
        if len(planned["concurrency"]) > 1 and job["interleaved"] is not True:
            issues.append(f"{job_id} runs several levels without interleaving")
        if sorted(job["levels"], key=int) != [str(level) for level in planned["concurrency"]]:
            issues.append(f"{job_id} must report each of its concurrency levels")
            continue
        for level, checks in job["levels"].items():
            loads = requests + serving["warmups_per_arm"]
            if not (
                checks["gate_ok"] is True
                and checks["cold_attested_requests"] == requests
                and checks["loads"] == checks["covered_loads"] == checks["cold_loads"] == loads
                and checks["completion_tokens_ok"] is True
                and checks["logical_prompt_tokens_ok"] is True
            ):
                issues.append(f"{job_id} c{level} did not pass its checks")
    if set(record["cells"]) != set(cell_ids(plan)):
        issues.append("cells must be the campaign plan's")
        return issues
    for cell_id, cell in record["cells"].items():
        for method in METHODS:
            for dataset in DATASETS:
                rows = cell["requests"][method][dataset]
                keys = sorted((row[INDEX], row[REPEAT]) for row in rows)
                if keys != [(index, repeat) for index in range(EXAMPLES) for repeat in range(1, REPEATS + 1)]:
                    issues.append(f"{cell_id} {method} {dataset} must hold every example and repeat once")
                elif any(len(row) != 6 or not row[BASE_TTFT] <= row[BASE_TTC] or not row[CACHE_TTFT] <= row[CACHE_TTC] for row in rows):
                    issues.append(f"{cell_id} {method} {dataset} has a malformed row")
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
    stored = {
        "cells": {cell_id: record["cells"][cell_id]["derived"] for cell_id in cell_ids(plan)},
        "jobs_summary": record["jobs_summary"],
    }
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
