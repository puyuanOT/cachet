"""Recompute the KV Packet upstream reproduction decision from its evidence record.

Usage:

    python benchmarks/appendix/kv-packet-upstream-reproduction/verify_reproduction.py

Checks the record's self-digest, recomputes every pooled F1 from the per-example
counts, recomputes the paired bootstrap intervals with the recorded seed, and
re-evaluates the pre-registered criteria in README.md. Exits non-zero on any
mismatch. ``--skip-bootstrap`` skips the interval recomputation, which takes a
few minutes.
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

RECORD = Path(__file__).resolve().parent / "kv-packet-upstream-reproduction.json"
RECORD_TYPE = "cachet.upstream_reproduction.kv_packet.v1"
METHODS = ("full_recompute", "kv_packet", "no_recompute")
DATASETS = ("hotpot_qa", "musique", "biography", "niah")
DIFFERENCES = {
    "kv_packet_minus_no_recompute": ("kv_packet", "no_recompute"),
    "kv_packet_minus_full_recompute": ("kv_packet", "full_recompute"),
}
AGREEMENT_TOLERANCE = 0.10


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def pooled_f1(tp: int, fp: int, fn: int) -> float:
    """Upstream's calculate_metrics: F1 of pooled precision and recall."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def method_totals(examples: Sequence[Mapping[str, Any]], method: str, indices: Sequence[int] | None = None) -> tuple[int, int, int]:
    rows = examples if indices is None else [examples[index] for index in indices]
    return (
        sum(row[method][0] for row in rows),
        sum(row[method][1] for row in rows),
        sum(row[method][2] for row in rows),
    )


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def bootstrap_intervals(examples: Sequence[Mapping[str, Any]], *, resamples: int, seed: int) -> dict[str, list[float]]:
    """Example-level paired percentile bootstrap of pooled F1 and its differences."""
    rng = random.Random(seed)
    size = len(examples)
    counts = {method: [tuple(row[method]) for row in examples] for method in METHODS}
    draws: dict[str, list[float]] = {name: [] for name in (*METHODS, *DIFFERENCES)}
    for _ in range(resamples):
        indices = [rng.randrange(size) for _ in range(size)]
        f1 = {}
        for method in METHODS:
            rows = counts[method]
            tp = fp = fn = 0
            for index in indices:
                row = rows[index]
                tp += row[0]
                fp += row[1]
                fn += row[2]
            f1[method] = pooled_f1(tp, fp, fn)
            draws[method].append(f1[method])
        for name, (left, right) in DIFFERENCES.items():
            draws[name].append(f1[left] - f1[right])
    intervals = {}
    for name, values in draws.items():
        values.sort()
        intervals[name] = [round(_percentile(values, 0.025), 6), round(_percentile(values, 0.975), 6)]
    return intervals


def evaluate_criteria(record: Mapping[str, Any]) -> dict[str, bool]:
    runs = {run["label"]: run for run in record["runs"]}
    upstream = record["upstream"]["reported_f1"]
    r100, r500 = runs["r100"], runs["r500"]
    execution = all(
        run["num_samples"] == len(run["datasets"][dataset]["examples"])
        and run["datasets"][dataset]["all_examples_scored"]
        for run in (r100, r500)
        for dataset in DATASETS
    )
    agreement = all(
        abs(r100["datasets"][dataset]["methods"][method]["f1"] - upstream[dataset][method]) <= AGREEMENT_TOLERANCE
        for dataset in DATASETS
        for method in METHODS
    )
    beats = all(
        r100["datasets"][dataset]["differences"]["kv_packet_minus_no_recompute"]["point"] > 0
        and r500["datasets"][dataset]["differences"]["kv_packet_minus_no_recompute"]["ci95"][0] > 0
        for dataset in DATASETS
    )
    return {"execution": execution, "agreement_with_upstream": agreement, "kv_packet_beats_no_recompute": beats}


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    settings = record["bootstrap"]
    for run in record["runs"]:
        for dataset in DATASETS:
            cell = run["datasets"][dataset]
            examples = cell["examples"]
            for method in METHODS:
                tp, fp, fn = method_totals(examples, method)
                stored = cell["methods"][method]
                if (stored["tp"], stored["fp"], stored["fn"]) != (tp, fp, fn):
                    issues.append(f"{run['label']}/{dataset}/{method}: totals differ from the examples")
                if round(pooled_f1(tp, fp, fn), 6) != stored["f1"]:
                    issues.append(f"{run['label']}/{dataset}/{method}: f1 differs from the examples")
            for name, (left, right) in DIFFERENCES.items():
                point = round(cell["methods"][left]["f1"] - cell["methods"][right]["f1"], 6)
                if point != cell["differences"][name]["point"]:
                    issues.append(f"{run['label']}/{dataset}/{name}: point difference is wrong")
            if bootstrap:
                intervals = bootstrap_intervals(examples, resamples=settings["resamples"], seed=settings["seed"])
                for method in METHODS:
                    if intervals[method] != cell["methods"][method]["f1_ci95"]:
                        issues.append(f"{run['label']}/{dataset}/{method}: f1 interval differs")
                for name in DIFFERENCES:
                    if intervals[name] != cell["differences"][name]["ci95"]:
                        issues.append(f"{run['label']}/{dataset}/{name}: interval differs")
    criteria = evaluate_criteria(record)
    for name, passed in criteria.items():
        if record["criteria"][name]["passed"] is not passed:
            issues.append(f"criterion {name} is recorded as {record['criteria'][name]['passed']}, recomputed {passed}")
    expected = "reproduced" if all(criteria.values()) else "not_reproduced"
    if record["decision"]["upstream_reproduction"] != expected:
        issues.append(f"decision must be {expected}")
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
        print(f"OK: {record['decision']['upstream_reproduction']} ({record['closed_record_sha256']})")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
