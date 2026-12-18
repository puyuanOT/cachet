"""Recompute the resident-payload record and its pre-registered interpretation.

Usage:

    python benchmarks/appendix/vllm-0300-l40s-resident-payloads/verify_resident_payloads.py

Checks the record's self-digest and campaign plan; that its jobs are the plan's
4, each with both passes in the plan's order passing every level's checks on an
L40S, every load of a cold pass cold and every load of a resident pass finding
all of its file's pages resident; that every concurrency level holds 32 examples
x 2 repeats of full prefill and the cache arm for each job and pass; every
percentile, decode rate, ratio, per-job value, and run-hour total; and each
level's interpretation. The bootstrap intervals are checked unless
--skip-bootstrap is given. Exits non-zero on any mismatch.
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
RECORD = HERE / "resident-payloads.json"
PLAN = HERE / "campaign-plan.json"
RECORD_TYPE = "cachet.l40s_resident_payloads.v1"
PASSES = ("cold", "resident")
PRIMARY_LEVEL = "c4"
EXAMPLES = 32
REPEATS = 2
ROUND = 6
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


def levels(plan: Mapping[str, Any]) -> list[str]:
    return [f"c{level}" for level in plan["serving"]["concurrency"]]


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
    """Reference median / treatment median, so values above 1 favor the treatment; ``rows`` holds each pass's rows."""

    return {
        "resident_vs_full_prefill": {
            "ttft": _median(rows["resident"], BASE_TTFT) / _median(rows["resident"], CACHE_TTFT),
            "ttc": _median(rows["resident"], BASE_TTC) / _median(rows["resident"], CACHE_TTC),
        },
        "cold_vs_full_prefill": {
            "ttft": _median(rows["cold"], BASE_TTFT) / _median(rows["cold"], CACHE_TTFT),
            "ttc": _median(rows["cold"], BASE_TTC) / _median(rows["cold"], CACHE_TTC),
        },
        "resident_vs_cold": {
            "ttft": _median(rows["cold"], CACHE_TTFT) / _median(rows["resident"], CACHE_TTFT),
            "ttc": _median(rows["cold"], CACHE_TTC) / _median(rows["resident"], CACHE_TTC),
        },
    }


def interpretation(interval: Sequence[float]) -> str:
    if interval[0] > 1:
        return "resident_cache_faster_than_full_prefill"
    if interval[1] < 1:
        return "resident_cache_slower_than_full_prefill"
    return "inconclusive"


def level_statistics(level: Mapping[str, Any], level_id: str, jobs: Sequence[Mapping[str, Any]], output_tokens: int, *, resamples: int, seed: int) -> dict[str, Any]:
    requests = level["requests"]
    job_ids = [job["job_id"] for job in jobs]
    pooled = {name: [row for job_id in job_ids for row in requests[job_id][name]] for name in PASSES}
    out: dict[str, Any] = {
        "arms": {
            name: {
                "full_prefill": arm_summary(pooled[name], BASE_TTFT, BASE_TTC, output_tokens),
                "cache": arm_summary(pooled[name], CACHE_TTFT, CACHE_TTC, output_tokens),
            }
            for name in PASSES
        },
        "ratios": {ratio: {metric: {"point": _r(value)} for metric, value in values.items()} for ratio, values in _ratios(pooled).items()},
        "per_job": {},
    }
    for job in jobs:
        rows = requests[job["job_id"]]
        first, second = job["passes"]
        own = _ratios(rows)
        out["per_job"][job["job_id"]] = {
            **{f"{ratio}_ttft": _r(own[ratio]["ttft"]) for ratio in own},
            "full_prefill_second_over_first_ttft": _r(_median(rows[second], BASE_TTFT) / _median(rows[first], BASE_TTFT)),
        }
    if resamples:
        by_example = {
            job_id: {name: {index: [row for row in requests[job_id][name] if row[INDEX] == index] for index in range(EXAMPLES)} for name in PASSES}
            for job_id in job_ids
        }
        rng = random.Random(f"{seed}:{level_id}")
        draws: dict[tuple[str, str], list[float]] = {(ratio, metric): [] for ratio in out["ratios"] for metric in ("ttft", "ttc")}
        for _ in range(resamples):
            drawn = [rng.choice(job_ids) for _ in job_ids]
            picks = [[rng.randrange(EXAMPLES) for _ in range(EXAMPLES)] for _ in drawn]
            sample = {
                name: [row for job_id, indices in zip(drawn, picks, strict=True) for index in indices for row in by_example[job_id][name][index]]
                for name in PASSES
            }
            for ratio, values in _ratios(sample).items():
                for metric, value in values.items():
                    draws[(ratio, metric)].append(value)
        for (ratio, metric), values in draws.items():
            out["ratios"][ratio][metric]["ci95"] = _interval(values)
        out["interpretation"] = interpretation(out["ratios"]["resident_vs_full_prefill"]["ttft"]["ci95"])
    return out


def run_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    attempts = [attempt for job in record["jobs"] for attempt in job["attempts"]]
    support = record["support_runs"]
    return {
        "jobs": len(record["jobs"]),
        "attempts": len(attempts),
        "spot_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "spot"),
        "failed_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "failed"),
        "job_run_hours": _r(sum(attempt["run_hours"] for attempt in attempts)),
        "support_run_hours": _r(sum(run["run_hours"] for run in support)),
        "run_hours": _r(sum(attempt["run_hours"] for attempt in attempts) + sum(run["run_hours"] for run in support)),
    }


def derive(record: Mapping[str, Any], plan: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    output_tokens = plan["serving"]["forced_output_tokens"]
    return {
        "levels": {
            level_id: level_statistics(record["levels"][level_id], level_id, record["jobs"], output_tokens, resamples=resamples, seed=seed)
            for level_id in levels(plan)
        },
        "run_summary": run_summary(record),
    }


def _strip_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip_intervals(item) for key, item in value.items() if key not in ("ci95", "interpretation")}
    return value


def _pass_issues(job_id: str, name: str, checks_by_level: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    serving = plan["serving"]
    requests = EXAMPLES * serving["repeats"]
    loads = requests + serving["warmups_per_arm"]
    if sorted(checks_by_level) != sorted(levels(plan)):
        return [f"{job_id} {name} must report each concurrency level"]
    issues = []
    for level_id, checks in checks_by_level.items():
        if not (
            checks["gate_ok"] is True
            and checks["interleaved"] is True
            and checks["l40s"] is True
            and checks["page_cache_flags_ok"] is True
            and checks["attested_requests"] == requests
            and checks["loads"] == checks["covered_loads"] == checks["loads_in_state"] == loads
            and checks["completion_tokens_ok"] is True
            and checks["logical_prompt_tokens_ok"] is True
            and checks["resident_fraction"] == ([0.0, 0.0] if name == "cold" else [1.0, 1.0])
        ):
            issues.append(f"{job_id} {name} {level_id} did not pass its checks")
    return issues


def _structure_issues(record: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    issues = []
    planned = [{key: job[key] for key in ("job_id", "dataset", "passes")} for job in plan["jobs"]]
    if [{key: job[key] for key in ("job_id", "dataset", "passes")} for job in record["jobs"]] != planned:
        return ["jobs must be the campaign plan's, in its order"]
    for job in record["jobs"]:
        if sorted(job["pass_checks"]) != sorted(PASSES):
            issues.append(f"{job['job_id']} must report both passes")
            continue
        for name in PASSES:
            issues += _pass_issues(job["job_id"], name, job["pass_checks"][name], plan)
    if sorted(record["levels"]) != sorted(levels(plan)):
        issues.append("levels must be the campaign plan's")
        return issues
    job_ids = sorted(job["job_id"] for job in record["jobs"])
    for level_id in levels(plan):
        level_requests = record["levels"][level_id]["requests"]
        if sorted(level_requests) != job_ids:
            issues.append(f"{level_id} must hold exactly the plan's jobs")
            continue
        for job_id in job_ids:
            if sorted(level_requests[job_id]) != sorted(PASSES):
                issues.append(f"{level_id} {job_id} must hold both passes")
                continue
            for name in PASSES:
                rows = level_requests[job_id][name]
                keys = sorted((row[INDEX], row[REPEAT]) for row in rows)
                if keys != [(index, repeat) for index in range(EXAMPLES) for repeat in range(1, REPEATS + 1)]:
                    issues.append(f"{level_id} {job_id} {name} must hold every example and repeat once")
                elif any(len(row) != 6 or not row[BASE_TTFT] <= row[BASE_TTC] or not row[CACHE_TTFT] <= row[CACHE_TTC] for row in rows):
                    issues.append(f"{level_id} {job_id} {name} has a malformed row")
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
    stored = {"levels": {level_id: record["levels"][level_id]["derived"] for level_id in derived["levels"]}, "run_summary": record["run_summary"]}
    if not bootstrap:
        derived["levels"] = _strip_intervals(derived["levels"])
        stored["levels"] = _strip_intervals(stored["levels"])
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
