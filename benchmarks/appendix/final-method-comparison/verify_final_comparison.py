"""Recompute the final method comparison from its two evidence records.

Usage:

    python benchmarks/appendix/final-method-comparison/verify_final_comparison.py

Checks both records' self-digests and that they hold every job, example, and request
``campaign-plan.json`` registers; then every mean, difference, interval, test, ratio, and
verdict in the README's rules, the comparison with the sealed BF16 run, InfoFlow KV's
sealed Quality v2 report, and both ``publication_evidence`` decisions. The bootstraps (a
few minutes) run unless --skip-bootstrap is given. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
PLAN_PATH = HERE / "campaign-plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
QUALITY_RECORD = HERE / "quality.json"
LATENCY_RECORD = HERE / "latency.json"
INFOFLOW_REPORT = HERE / "quality-v2-report-infoflow-kv.json"
SEALED_BF16 = BENCHMARKS / "appendix" / "vllm-0300-bf16-quality-v2" / "kv-packet-vanilla-paired.json"
QUALITY_TYPE = "cachet.final_method_comparison.quality.v1"
LATENCY_TYPE = "cachet.final_method_comparison.latency.v1"

FULL = "full_prefill"
VANILLA = "vanilla_prefill"
METHODS = (VANILLA, "kv_packet", "attuner", "infoflow_kv", "cacheblend")
ARMS = (FULL, *METHODS)
PRIMARY = {"hotpotqa": "exact_match", "musique": "answer_em", "niah": "accuracy", "biography": "exact_match"}
SECONDARY = {"hotpotqa": "f1", "musique": "answer_f1"}
DECISION_DATASETS = ("hotpotqa", "musique", "niah")
NON_INFERIORITY_MARGIN = -0.02
ALPHA = 0.05
TTFT_COST_LIMIT = 0.97
RESAMPLES, SEED = PLAN["bootstrap"]["resamples"], PLAN["bootstrap"]["seed"]
EXAMPLES_PER_JOB, REPEATS = PLAN["latency"]["examples"], PLAN["latency"]["repeats"]

# A quality row is [example id, documents, one entry per arm in ARMS order]. An entry is
# [primary score, TTFT s, time to completion s], then the secondary score where there is
# one, or null for an arm the dataset does not run.
SCORE, TTFT, TTC, SECOND = range(4)
# A latency row is [example index, repeat, then each arm's TTFT s and time to completion s in ARMS order].


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical({**record, "closed_record_sha256": ""}).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, 6)


def _interval(values: list[float]) -> list[float]:
    values.sort()

    def percentile(fraction: float) -> float:
        position = fraction * (len(values) - 1)
        lower = int(position)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)

    return [_r(percentile(0.025)), _r(percentile(0.975))]


def sign_test(wins: int, losses: int) -> float:
    """The exact two-sided p-value that wins and losses are equally likely."""

    total = wins + losses
    tail = sum(math.comb(total, count) for count in range(min(wins, losses) + 1))
    return min(1.0, float(2 * tail / 2**total))


def holm(p_values: Mapping[Any, float]) -> dict[Any, float]:
    """Holm's step-down adjusted p-values."""

    adjusted, running = {}, 0.0
    for rank, (key, value) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(p_values) - rank) * value))
        adjusted[key] = running
    return adjusted


def methods_of(dataset: str) -> tuple[str, ...]:
    planned = next(chunk["cache_methods"] for chunk in PLAN["quality"]["chunks"] if chunk["dataset"] == dataset)
    return tuple(method for method in METHODS if method in planned)


# --- Quality -------------------------------------------------------------------------


def quality_statistics(rows: Sequence[Sequence[Any]], dataset: str, *, resamples: int) -> dict[str, Any]:
    """Each arm's mean, and every paired difference. Primary scores are 0 or 1, so an example is its pattern of scores."""

    size, methods = len(rows), methods_of(dataset)
    arms = (FULL, *methods)
    column = {arm: [row[2][ARMS.index(arm)] for row in rows] for arm in arms}
    scores = {arm: [entry[SCORE] for entry in entries] for arm, entries in column.items()}
    pairs = [(method, FULL) for method in methods] + list(combinations(methods, 2))
    out: dict[str, Any] = {
        "metric": PRIMARY[dataset],
        "examples": size,
        "means": {arm: {"point": _r(sum(values) / size)} for arm, values in scores.items()},
        "minus_full_prefill": {method: {"point": _r((sum(scores[method]) - sum(scores[FULL])) / size)} for method in methods},
        "pairs": {},
        "median_ttft_s": {arm: _r(statistics.median(entry[TTFT] for entry in entries)) for arm, entries in column.items()},
        "median_time_to_completion_s": {arm: _r(statistics.median(entry[TTC] for entry in entries)) for arm, entries in column.items()},
    }
    if dataset in SECONDARY:
        out["secondary_means"] = {arm: _r(sum(entry[SECOND] for entry in entries) / size) for arm, entries in column.items()}
    for left, right in combinations(methods, 2):
        wins = sum(1 for a, b in zip(scores[left], scores[right], strict=True) if a > b)
        losses = sum(1 for a, b in zip(scores[left], scores[right], strict=True) if a < b)
        out["pairs"][f"{left}_minus_{right}"] = {
            "point": _r((wins - losses) / size), "wins": wins, "losses": losses, "p": float(f"{sign_test(wins, losses):.6g}"),
        }
    if not resamples:
        return out
    rng = random.Random(f"{SEED}:{dataset}")
    patterns = list(zip(*(scores[arm] for arm in arms), strict=True))
    draws: dict[Any, list[float]] = {key: [] for key in (*arms, *pairs)}
    for _ in range(resamples):
        counts = Counter(rng.choices(patterns, k=size))
        sums = {arm: sum(count for pattern, count in counts.items() if pattern[position]) for position, arm in enumerate(arms)}
        for arm in arms:
            draws[arm].append(sums[arm] / size)
        for left, right in pairs:
            draws[left, right].append((sums[left] - sums[right]) / size)
    for arm in arms:
        out["means"][arm]["ci95"] = _interval(draws[arm])
    for left, right in pairs:
        target = out["minus_full_prefill"][left] if right == FULL else out["pairs"][f"{left}_minus_{right}"]
        target["ci95"] = _interval(draws[left, right])
        if right == FULL and dataset in DECISION_DATASETS:
            target["non_inferior"] = target["ci95"][0] >= NON_INFERIORITY_MARGIN
    return out


def add_pairwise_verdicts(datasets: Mapping[str, dict[str, Any]]) -> None:
    """Holm-adjust the sign tests over every pair and dataset, and name the better method."""

    adjusted = holm({(dataset, name): pair["p"] for dataset, values in datasets.items() for name, pair in values["pairs"].items()})
    for (dataset, name), value in adjusted.items():
        pair = datasets[dataset]["pairs"][name]
        left, right = name.split("_minus_")
        pair["holm_p"] = float(f"{value:.6g}")
        pair["better"] = None if value >= ALPHA else left if pair["wins"] > pair["losses"] else right


def niah_by_length(rows: Sequence[Sequence[Any]], cells: Sequence[str]) -> dict[str, Any]:
    grouped: dict[str, list[Sequence[Any]]] = {}
    for row, cell in zip(rows, cells, strict=True):
        grouped.setdefault(cell.split("-depth-")[0], []).append(row)
    arms = (FULL, *methods_of("niah"))
    return {
        length: {
            "examples": len(group),
            "accuracy": {arm: _r(sum(row[2][ARMS.index(arm)][SCORE] for row in group) / len(group)) for arm in arms},
            "median_ttft_s": {arm: _r(statistics.median(row[2][ARMS.index(arm)][TTFT] for row in group)) for arm in arms},
        }
        for length, group in sorted(grouped.items(), key=lambda item: int(item[0].split("-")[1].rstrip("k")))
    }


def against_sealed_bf16(record: Mapping[str, Any], sealed: Mapping[str, Any]) -> dict[str, Any]:
    """This run's mean minus the sealed BF16 run's on the same examples, for the arms both ran."""

    arms = {FULL: 0, VANILLA: 1, "kv_packet": 3}
    out: dict[str, Any] = {}
    for dataset in PRIMARY:
        earlier = {row[0]: row[2] for row in sealed["datasets"][dataset]["rows"]}
        rows = record["datasets"][dataset]["rows"]
        out[dataset] = {}
        for arm, position in arms.items():
            changes = [row[2][ARMS.index(arm)][SCORE] - earlier[row[0]][position][SCORE] for row in rows]
            out[dataset][arm] = {"difference": _r(sum(changes) / len(rows)), "changed_examples": sum(1 for change in changes if change)}
    return out


def infoflow_report_sealed() -> bool:
    """Whether InfoFlow KV's Quality v2 report exists and ``verify_sealed_records.py`` pins it and passes."""

    if not INFOFLOW_REPORT.exists():
        return False
    spec = importlib.util.spec_from_file_location("verify_sealed_records", BENCHMARKS / "verify_sealed_records.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load verify_sealed_records.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pinned = module.SEALED_RECORDS.get(f"appendix/{HERE.name}/{INFOFLOW_REPORT.name}")
    return pinned is not None and pinned[1] == hashlib.sha256(INFOFLOW_REPORT.read_bytes()).hexdigest() and module.verify() == []


def publication_evidence(record: Mapping[str, Any], method: str, *, report_sealed: bool) -> dict[str, Any]:
    """The README's criteria for one method. A request may load once per attempt; each job has one warmup request."""

    planned = [chunk for chunk in PLAN["quality"]["chunks"] if method in chunk["cache_methods"]]
    jobs = {job["chunk_id"]: job for job in record["jobs"]}
    passes = {chunk["chunk_id"]: jobs[chunk["chunk_id"]]["methods"][method] for chunk in planned}
    datasets = sorted({chunk["dataset"] for chunk in planned})
    criteria = {
        "every_job_passed_its_gate_with_one_cold_load_per_request": all(
            passes[chunk["chunk_id"]]["gate_ok"] is True and passes[chunk["chunk_id"]]["cold_attested_requests"] == chunk["examples"] for chunk in planned
        ),
        "every_protocol_example_scored_without_errors": all(
            jobs[chunk["chunk_id"]]["request_errors"] == passes[chunk["chunk_id"]]["request_errors"] == 0 for chunk in planned
        )
        and all(
            len(record["datasets"][dataset]["rows"]) == sum(chunk["examples"] for chunk in planned if chunk["dataset"] == dataset)
            and all(row[2][ARMS.index(arm)] is not None for row in record["datasets"][dataset]["rows"] for arm in (FULL, method))
            for dataset in datasets
        ),
    }
    if method == "attuner":
        criteria["every_load_covered_the_whole_prefix"] = all(entry["loads"] == entry["loads_covering_whole_prefix"] > 0 for entry in passes.values())
    else:
        criteria["every_load_covered_every_whole_block"] = all(entry["loads"] == entry["loads_covering_whole_blocks"] > 0 for entry in passes.values())
        criteria["every_load_recomputed_its_tokens_once"] = all(entry["loads"] == entry["recomputations"] for entry in passes.values())
        criteria["quality_v2_report_sealed"] = report_sealed
    return {"datasets": datasets, "criteria": criteria, "publication_evidence": "passed" if all(criteria.values()) else "failed"}


def derive_quality(record: Mapping[str, Any], sealed_bf16: Mapping[str, Any], *, resamples: int, report_sealed: bool) -> dict[str, Any]:
    datasets = {dataset: quality_statistics(record["datasets"][dataset]["rows"], dataset, resamples=resamples) for dataset in PRIMARY}
    add_pairwise_verdicts(datasets)
    datasets["niah"]["by_length"] = niah_by_length(record["datasets"]["niah"]["rows"], record["datasets"]["niah"]["niah_cells"])
    return {
        "datasets": datasets,
        "minus_sealed_bf16": against_sealed_bf16(record, sealed_bf16),
        "publication_evidence": {method: publication_evidence(record, method, report_sealed=report_sealed) for method in ("attuner", "infoflow_kv")},
        "gpu_hours": _r(sum(attempt["gpu_hours"] for job in record["jobs"] for attempt in job["attempts"])),
    }


def quality_issues(record: Mapping[str, Any]) -> list[str]:
    issues = []
    chunks = PLAN["quality"]["chunks"]
    if [job["chunk_id"] for job in record["jobs"]] != [chunk["chunk_id"] for chunk in chunks]:
        return ["quality jobs must be the plan's 46 chunks in order"]
    for chunk, job in zip(chunks, record["jobs"], strict=True):
        if job["input_sha256"] != chunk["input_sha256"] or job["examples"] != chunk["examples"] or list(job["methods"]) != chunk["cache_methods"]:
            issues.append(f"{chunk['chunk_id']}: input, example count, or method order differs from the plan")
    for dataset in PRIMARY:
        cell = record["datasets"][dataset]
        rows, runs = cell["rows"], (FULL, *methods_of(dataset))
        width = 4 if dataset in SECONDARY else 3
        if len(rows) != sum(chunk["examples"] for chunk in chunks if chunk["dataset"] == dataset) or len({row[0] for row in rows}) != len(rows):
            issues.append(f"{dataset}: rows must hold every protocol example once")
        for row in rows:
            entries = dict(zip(ARMS, row[2], strict=True))
            if any((entries[arm] is not None) != (arm in runs) for arm in ARMS) or any(
                len(entries[arm]) != width or entries[arm][SCORE] not in (0, 1) for arm in runs
            ):
                issues.append(f"{dataset}: {row[0]} has the wrong shape")
                break
        if dataset == "niah":
            owners = [chunk["chunk_id"] for chunk in chunks if chunk["dataset"] == dataset for _ in range(chunk["examples"])]
            if len(cell["niah_cells"]) != len(rows) or any(not owner.startswith(name) for owner, name in zip(owners, cell["niah_cells"], strict=False)):
                issues.append("niah: each row's grid cell must be its plan chunk's")
    return issues


# --- Latency -------------------------------------------------------------------------


def _median(rows: Sequence[Sequence[Any]], column: int) -> float:
    return float(statistics.median([row[column] for row in rows]))


def _ttft(arm: str) -> int:
    return 2 + 2 * ARMS.index(arm)


def cell_statistics(jobs: Mapping[str, Sequence[Sequence[Any]]], cell: str, *, resamples: int) -> dict[str, Any]:
    """One prompt length and concurrency level over its four jobs' requests."""

    rows = [row for job in jobs.values() for row in job]
    columns = {"ttft": {arm: _ttft(arm) for arm in ARMS}, "time_to_completion": {arm: _ttft(arm) + 1 for arm in ARMS}}

    def ratios(sample: Sequence[Sequence[Any]]) -> dict[tuple[str, str], float]:
        medians = {name: {arm: _median(sample, column) for arm, column in by_arm.items()} for name, by_arm in columns.items()}
        out = {(f"{name}_speedup_over_full_prefill", method): values[FULL] / values[method] for name, values in medians.items() for method in METHODS}
        out.update({("vanilla_kv_ttft_over", method): medians["ttft"][VANILLA] / medians["ttft"][method] for method in METHODS[1:]})
        return out

    points = ratios(rows)
    out: dict[str, Any] = {
        "requests_per_arm": len(rows),
        **{f"median_{name}_s": {arm: _r(_median(rows, column)) for arm, column in by_arm.items()} for name, by_arm in columns.items()},
    }
    for (group, method), value in points.items():
        out.setdefault(group, {})[method] = {"point": _r(value)}
    out["ttft_over_vanilla_kv_by_job"] = {
        job_id: {method: _r(_median(job, _ttft(method)) / _median(job, _ttft(VANILLA))) for method in METHODS[1:]} for job_id, job in jobs.items()
    }
    if not resamples:
        return out
    rng = random.Random(f"{SEED}:{cell}")
    by_example = [[job[index * REPEATS : (index + 1) * REPEATS] for index in range(EXAMPLES_PER_JOB)] for job in jobs.values()]
    draws: dict[tuple[str, str], list[float]] = {key: [] for key in points}
    for _ in range(resamples):
        sample = [row for job in rng.choices(by_example, k=len(by_example)) for example in rng.choices(job, k=EXAMPLES_PER_JOB) for row in example]
        for key, value in ratios(sample).items():
            draws[key].append(value)
    for (group, method), values in draws.items():
        low, high = _interval(values)
        target = out[group][method]
        target["ci95"] = [low, high]
        if group == "vanilla_kv_ttft_over":
            target["verdict"] = "no_cost_beyond_3_percent" if low >= TTFT_COST_LIMIT else "cost_above_3_percent" if high < TTFT_COST_LIMIT else "inconclusive"
        else:
            target["verdict"] = "faster" if low > 1 else "slower" if high < 1 else "inconclusive"
    return out


def latency_cells() -> dict[str, tuple[int, int]]:
    return {
        f"{context}-c{level}": (context, level)
        for context in sorted({job["context_tokens"] for job in PLAN["latency"]["jobs"]})
        for level in next(job["request_parallelism"] for job in PLAN["latency"]["jobs"] if job["context_tokens"] == context)
    }


def derive_latency(record: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    cells = {
        cell: cell_statistics(
            {job["job_id"]: job["levels"][str(level)]["rows"] for job in record["jobs"] if job["context_tokens"] == context}, cell, resamples=resamples
        )
        for cell, (context, level) in latency_cells().items()
    }
    # A ratio's position is the method's place in its job, counted from 1 after full prefill.
    by_position: dict[str, dict[str, list[float]]] = {method: {} for method in METHODS[1:]}
    orders = {job["job_id"]: job["cache_methods"] for job in record["jobs"]}
    for values in cells.values():
        for job_id, by_method in values["ttft_over_vanilla_kv_by_job"].items():
            for method, ratio in by_method.items():
                by_position[method].setdefault(str(orders[job_id].index(method) + 1), []).append(ratio)
    return {
        "cells": cells,
        "median_ttft_over_vanilla_kv_by_position": {
            method: {position: {"cells": len(values), "median": _r(statistics.median(values))} for position, values in sorted(positions.items())}
            for method, positions in by_position.items()
        },
        "gpu_hours": _r(sum(attempt["gpu_hours"] for job in record["jobs"] for attempt in job["attempts"])),
    }


def latency_issues(record: Mapping[str, Any]) -> list[str]:
    issues = []
    if [job["job_id"] for job in record["jobs"]] != [job["job_id"] for job in PLAN["latency"]["jobs"]]:
        return ["latency jobs must be the plan's 12 in order"]
    requests = EXAMPLES_PER_JOB * REPEATS
    order = [[index, repeat] for index in range(EXAMPLES_PER_JOB) for repeat in range(1, REPEATS + 1)]
    for planned, job in zip(PLAN["latency"]["jobs"], record["jobs"], strict=True):
        name = planned["job_id"]
        if any(job[key] != planned[key] for key in ("dataset", "context_tokens", "input_sha256", "cache_methods")):
            issues.append(f"{name}: dataset, length, input, or method order differs from the plan")
        if list(job["levels"]) != [str(level) for level in planned["request_parallelism"]]:
            issues.append(f"{name}: concurrency levels differ from the plan")
            continue
        for level, cell in job["levels"].items():
            if [row[:2] for row in cell["rows"]] != order or any(len(row) != 2 + 2 * len(ARMS) or min(row[2:]) <= 0 for row in cell["rows"]):
                issues.append(f"{name} at concurrency {level}: rows must time every arm on every example and repeat")
            for method in METHODS:
                entry = cell["methods"][method]
                if (
                    entry["gate_ok"] is not True
                    or entry["cold_attested_requests"] != requests
                    or entry["forced_output_tokens_ok"] is not True
                    or entry["loads"] < requests
                    or entry["loads_covering_whole_blocks"] != entry["loads"]
                    or (method in ("infoflow_kv", "cacheblend") and entry["recomputations"] != entry["loads"])
                ):
                    issues.append(f"{name} at concurrency {level}: {method}'s gate, loads, or recomputations are incomplete")
    return issues


# --- Verification --------------------------------------------------------------------


def without_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: without_intervals(item) for key, item in value.items() if key not in ("ci95", "non_inferior", "verdict")}
    return value


def _envelope_issues(record: Mapping[str, Any], record_type: str) -> list[str]:
    issues = []
    if record.get("record_type") != record_type:
        issues.append(f"record_type must be {record_type}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if record.get("campaign_plan_sha256") != hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest():
        issues.append("campaign_plan_sha256 does not match campaign-plan.json")
    return issues


def _derived_issues(record: Mapping[str, Any], derived: Mapping[str, Any], *, bootstrap: bool) -> list[str]:
    stored = record["derived"]
    if not bootstrap:
        derived, stored = without_intervals(derived), without_intervals(stored)
    return [f"{key} differs from the values derived from the rows" for key in sorted(stored.keys() | derived.keys()) if canonical(stored.get(key)) != canonical(derived.get(key))]


def verify_quality(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues = _envelope_issues(record, QUALITY_TYPE) or quality_issues(record)
    if issues:
        return issues
    sealed = json.loads(SEALED_BF16.read_text(encoding="utf-8"))
    derived = derive_quality(record, sealed, resamples=RESAMPLES if bootstrap else 0, report_sealed=infoflow_report_sealed())
    issues = _derived_issues(record, derived, bootstrap=bootstrap)
    if INFOFLOW_REPORT.exists():
        summaries = json.loads(INFOFLOW_REPORT.read_text(encoding="utf-8"))["summaries"]
        for dataset, metric in PRIMARY.items():
            for arm, side in ((FULL, "baseline"), ("infoflow_kv", "cached")):
                mean = sum(row[2][ARMS.index(arm)][SCORE] for row in record["datasets"][dataset]["rows"]) / len(record["datasets"][dataset]["rows"])
                if abs(mean - summaries[dataset]["metrics"][metric][side]) > 1e-9:
                    issues.append(f"{dataset}: {arm}'s scores differ from InfoFlow KV's Quality v2 report")
    return issues


def verify_latency(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues = _envelope_issues(record, LATENCY_TYPE) or latency_issues(record)
    return issues or _derived_issues(record, derive_latency(record, resamples=RESAMPLES if bootstrap else 0), bootstrap=bootstrap)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args(argv)
    failed = False
    for path, check in ((QUALITY_RECORD, verify_quality), (LATENCY_RECORD, verify_latency)):
        record = json.loads(path.read_text(encoding="utf-8"))
        issues = check(record, bootstrap=not args.skip_bootstrap)
        for issue in issues:
            print(f"FAIL: {path.name}: {issue}")
        if not issues:
            print(f"OK: {path.name} {record['closed_record_sha256']}")
        failed = failed or bool(issues)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
