"""Recompute the KV Packet upstream reproduction decision from its evidence record.

Usage:

    python benchmarks/appendix/kv-packet-upstream-reproduction/verify_reproduction.py

Checks the record's self-digest and the SHA-256 of the committed harness files,
recomputes every pooled F1 from the per-example counts, recomputes the paired
bootstrap intervals with the recorded seed (about ten seconds), and re-derives
the criteria, the reported checks, and the decision in README.md. Exits
non-zero on any mismatch.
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
RECORD = HERE / "kv-packet-upstream-reproduction.json"
RECORD_TYPE = "cachet.upstream_reproduction.kv_packet.v1"
METHODS = ("full_recompute", "kv_packet", "no_recompute")
DATASETS = ("hotpot_qa", "musique", "biography", "niah")
SAMPLE_SIZES = {"r100": 100, "r500": 500}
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


def method_totals(examples: Sequence[Mapping[str, Any]], method: str) -> tuple[int, int, int]:
    return (
        sum(row[method][0] for row in examples),
        sum(row[method][1] for row in examples),
        sum(row[method][2] for row in examples),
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


def _runs(record: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {run["label"]: run for run in record["runs"]}


def derive_criteria(record: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The three pre-registered criteria in README.md, with the values they rest on."""
    runs = _runs(record)
    upstream = record["upstream"]["reported_f1"]
    r100, r500 = runs["r100"], runs["r500"]
    execution = all(
        run["num_samples"] == SAMPLE_SIZES[label]
        and len(run["datasets"][dataset]["examples"]) == SAMPLE_SIZES[label]
        and run["datasets"][dataset]["all_examples_scored"] is True
        for label, run in (("r100", r100), ("r500", r500))
        for dataset in DATASETS
    )
    deviations = {
        dataset: {
            method: round(r100["datasets"][dataset]["methods"][method]["f1"] - upstream[dataset][method], 6)
            for method in METHODS
        }
        for dataset in DATASETS
    }
    r100_points = {
        dataset: r100["datasets"][dataset]["differences"]["kv_packet_minus_no_recompute"]["point"] for dataset in DATASETS
    }
    r500_intervals = {
        dataset: r500["datasets"][dataset]["differences"]["kv_packet_minus_no_recompute"]["ci95"] for dataset in DATASETS
    }
    return {
        "execution": {"passed": execution},
        "agreement_with_upstream": {
            "passed": all(abs(value) <= AGREEMENT_TOLERANCE for row in deviations.values() for value in row.values()),
            "tolerance": AGREEMENT_TOLERANCE,
            "r100_minus_upstream": deviations,
        },
        "kv_packet_beats_no_recompute": {
            "passed": all(r100_points[dataset] > 0 and r500_intervals[dataset][0] > 0 for dataset in DATASETS),
            "r100_point": r100_points,
            "r500_ci95": r500_intervals,
        },
    }


def identical_prefix(reference: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, dict[str, dict[str, int]]]:
    """How many of reference's examples score identically at the same position in other."""
    out = {}
    for dataset in DATASETS:
        ref = reference["datasets"][dataset]["examples"]
        oth = other["datasets"][dataset]["examples"]
        out[dataset] = {
            method: {
                "identical": sum(
                    1
                    for index, row in enumerate(ref)
                    if index < len(oth)
                    and oth[index]["example_sha256"] == row["example_sha256"]
                    and oth[index][method] == row[method]
                ),
                "of": len(ref),
            }
            for method in METHODS
        }
    return out


def derive_reported(record: Mapping[str, Any]) -> dict[str, Any]:
    """Checks reported beside the criteria; they do not enter the decision."""
    runs = _runs(record)
    upstream = record["upstream"]["reported_f1"]
    return {
        "r500_minus_upstream": {
            dataset: {
                method: round(runs["r500"]["datasets"][dataset]["methods"][method]["f1"] - upstream[dataset][method], 6)
                for method in METHODS
            }
            for dataset in DATASETS
        },
        "r100_examples_identical_in_r500": identical_prefix(runs["r100"], runs["r500"]),
        "r100_examples_identical_in_reruns": {
            rerun["label"]: identical_prefix(runs["r100"], rerun) for rerun in record["reruns"]
        },
    }


def decision(criteria: Mapping[str, Mapping[str, Any]]) -> str:
    return "reproduced" if all(item["passed"] for item in criteria.values()) else "not_reproduced"


def verify(record: Mapping[str, Any], *, bootstrap: bool = True, harness_dir: Path | None = HERE) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if harness_dir is not None:
        harness = record["harness"]
        recorder = hashlib.sha256((harness_dir / "kvp_recorder.py").read_bytes()).hexdigest()
        if recorder != harness["recorder_sha256"]:
            issues.append("kvp_recorder.py does not match the recorded SHA-256")
        job_script = hashlib.sha256((harness_dir / "kvp_repro_job.py").read_bytes()).hexdigest()
        if job_script not in harness["job_script_sha256_by_job"].values():
            issues.append("kvp_repro_job.py matches no job's recorded SHA-256")
    settings = record["bootstrap"]
    for run in (*record["runs"], *record["reruns"]):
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
    criteria = derive_criteria(record)
    if record["criteria"] != criteria:
        issues.append("criteria differ from the values derived from the runs")
    if record["reported"] != derive_reported(record):
        issues.append("reported checks differ from the values derived from the runs")
    expected = decision(criteria)
    if record["decision"]["upstream_reproduction"] != expected:
        issues.append(f"decision must be {expected}")
    return issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=RECORD)
    args = parser.parse_args(argv)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    issues = verify(record)
    for issue in issues:
        print(f"FAIL: {issue}")
    if not issues:
        print(f"OK: {record['decision']['upstream_reproduction']} ({record['closed_record_sha256']})")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
