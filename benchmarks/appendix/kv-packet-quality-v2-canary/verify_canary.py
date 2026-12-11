"""Recompute the KV Packet Quality v2 canary's statistics and decision from its record.

Usage:

    python benchmarks/appendix/kv-packet-quality-v2-canary/verify_canary.py

Checks the record's self-digest and the SHA-256 of the committed harness,
recomputes every arm's mean primary metric and every paired bootstrap interval
from the per-example scores (about ten seconds), and re-derives the criteria and
the decision in README.md. Exits non-zero on any mismatch.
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
RECORD = HERE / "kv-packet-quality-v2-canary.json"
RECORD_TYPE = "cachet.kv_packet_quality_v2_canary.v1"
ARMS = ("baseline_prefill", "vanilla_prefill", "kv_packet", "kv_packet_without_adapters")
DATASETS = ("hotpotqa", "musique", "biography", "niah")
MULTI_DOCUMENT_DATASETS = ("hotpotqa", "musique")
EXAMPLES_PER_DATASET = 200
KEY_TOLERANCE = 0.02
DIFFERENCES = {
    "kv_packet_minus_vanilla": ("kv_packet", "vanilla_prefill"),
    "kv_packet_minus_baseline": ("kv_packet", "baseline_prefill"),
    "vanilla_minus_baseline": ("vanilla_prefill", "baseline_prefill"),
    "kv_packet_minus_without_adapters": ("kv_packet", "kv_packet_without_adapters"),
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def scored_examples(cell: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [example for example in cell["examples"] if example["aligned"]]


def arm_means(examples: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return {arm: round(sum(e["scores"][arm] for e in examples) / len(examples), 6) for arm in ARMS}


def bootstrap_intervals(examples: Sequence[Mapping[str, Any]], *, resamples: int, seed: int) -> dict[str, list[float]]:
    """Example-level paired percentile bootstrap of arm means and their differences."""
    rng = random.Random(seed)
    size = len(examples)
    scores = {arm: [e["scores"][arm] for e in examples] for arm in ARMS}
    draws: dict[str, list[float]] = {name: [] for name in (*ARMS, *DIFFERENCES)}
    for _ in range(resamples):
        indices = [rng.randrange(size) for _ in range(size)]
        means = {arm: sum(scores[arm][i] for i in indices) / size for arm in ARMS}
        for arm in ARMS:
            draws[arm].append(means[arm])
        for name, (left, right) in DIFFERENCES.items():
            draws[name].append(means[left] - means[right])
    intervals = {}
    for name, values in draws.items():
        values.sort()
        intervals[name] = [round(_percentile(values, 0.025), 6), round(_percentile(values, 0.975), 6)]
    return intervals


def derive_criteria(record: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    fidelity = record["fidelity"]
    fidelity_passed = all(
        fidelity[dataset]["documents"] > 0
        and fidelity[dataset]["adapter_matches_upstream"] is True
        and fidelity[dataset]["max_value_error"] <= fidelity[dataset]["upstream_rerun_max_value_error"]
        and fidelity[dataset]["max_key_error_over_scale"] <= KEY_TOLERANCE
        for dataset in DATASETS
    )
    intervals = {
        dataset: record["datasets"][dataset]["differences"]["kv_packet_minus_vanilla"]["ci95"]
        for dataset in MULTI_DOCUMENT_DATASETS
    }
    return {
        "fidelity": {"passed": fidelity_passed, "key_tolerance": KEY_TOLERANCE},
        "kv_packet_beats_vanilla": {
            "passed": all(interval[0] > 0 for interval in intervals.values()),
            "ci95": intervals,
        },
    }


def decision(criteria: Mapping[str, Mapping[str, Any]]) -> str:
    if not criteria["fidelity"]["passed"]:
        return "no_conclusion"
    return "kv_packet_beats_vanilla" if criteria["kv_packet_beats_vanilla"]["passed"] else "kv_packet_does_not_beat_vanilla"


def verify(record: Mapping[str, Any], *, bootstrap: bool = True, harness_dir: Path | None = HERE) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if harness_dir is not None:
        for name, field in (("kvp_canary.py", "harness_sha256"), ("kvp_canary_job.py", "job_script_sha256")):
            actual = hashlib.sha256((harness_dir / name).read_bytes()).hexdigest()
            if actual != record["harness"][field]:
                issues.append(f"{name} does not match the recorded SHA-256")
    settings = record["bootstrap"]
    for dataset in DATASETS:
        cell = record["datasets"][dataset]
        if len(cell["examples"]) != EXAMPLES_PER_DATASET:
            issues.append(f"{dataset}: record must hold {EXAMPLES_PER_DATASET} examples")
        examples = scored_examples(cell)
        if cell["aligned"] != len(examples):
            issues.append(f"{dataset}: aligned count differs from the examples")
        means = arm_means(examples)
        for arm in ARMS:
            if cell["arms"][arm]["mean"] != means[arm]:
                issues.append(f"{dataset}/{arm}: mean differs from the examples")
        for name, (left, right) in DIFFERENCES.items():
            if cell["differences"][name]["point"] != round(means[left] - means[right], 6):
                issues.append(f"{dataset}/{name}: point difference is wrong")
        if bootstrap:
            intervals = bootstrap_intervals(examples, resamples=settings["resamples"], seed=settings["seed"])
            for arm in ARMS:
                if cell["arms"][arm]["ci95"] != intervals[arm]:
                    issues.append(f"{dataset}/{arm}: interval differs")
            for name in DIFFERENCES:
                if cell["differences"][name]["ci95"] != intervals[name]:
                    issues.append(f"{dataset}/{name}: interval differs")
    criteria = derive_criteria(record)
    if record["criteria"] != criteria:
        issues.append("criteria differ from the values derived from the record")
    if record["decision"] != decision(criteria):
        issues.append(f"decision must be {decision(criteria)}")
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
        print(f"OK: {record['decision']} ({record['closed_record_sha256']})")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
