"""Recompute the Attuner Transformers canary's statistics and decision from its record.

Usage:

    python benchmarks/appendix/attuner-quality-v2-canary/verify_attuner_canary.py

Checks the record's self-digest and the SHA-256 of the committed harness, job
driver, and data builder, recomputes every arm's mean primary metric, every
paired bootstrap interval, and the exploratory F1 statistics from the
per-example scores, and re-derives the G1 criterion and the decision in
README.md. Exits non-zero on any mismatch.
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
RECORD = HERE / "attuner-quality-v2-canary.json"
RECORD_TYPE = "cachet.attuner_quality_v2_canary.v1"
MULTI_DOCUMENT_DATASETS = ("hotpotqa", "musique")
SINGLE_DOCUMENT_DATASETS = ("biography", "niah")
DATASETS = (*MULTI_DOCUMENT_DATASETS, *SINGLE_DOCUMENT_DATASETS)
EXAMPLES = {"hotpotqa": 200, "musique": 200, "biography": 200, "niah": 54}
EXPLORATORY_METRICS = {"hotpotqa": "f1", "musique": "answer_f1"}
MULTI_DOCUMENT_ARMS = ("baseline_prefill", "vanilla_prefill", "attuner", "attuner_mixed")
SINGLE_DOCUMENT_ARMS = ("baseline_prefill", "vanilla_prefill")
MULTI_DOCUMENT_DIFFERENCES = {
    "attuner_minus_vanilla": ("attuner", "vanilla_prefill"),
    "attuner_minus_baseline": ("attuner", "baseline_prefill"),
    "vanilla_minus_baseline": ("vanilla_prefill", "baseline_prefill"),
    "attuner_mixed_minus_vanilla": ("attuner_mixed", "vanilla_prefill"),
    "attuner_mixed_minus_attuner": ("attuner_mixed", "attuner"),
}
SINGLE_DOCUMENT_DIFFERENCES = {"vanilla_minus_baseline": ("vanilla_prefill", "baseline_prefill")}
HARNESS_FILES = {
    "attuner_cachet.py": "harness_sha256",
    "canary_job.py": "job_script_sha256",
    "build_training_data.py": "builder_sha256",
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def arms_for(dataset: str) -> tuple[str, ...]:
    return MULTI_DOCUMENT_ARMS if dataset in MULTI_DOCUMENT_DATASETS else SINGLE_DOCUMENT_ARMS


def differences_for(dataset: str) -> Mapping[str, tuple[str, str]]:
    return MULTI_DOCUMENT_DIFFERENCES if dataset in MULTI_DOCUMENT_DATASETS else SINGLE_DOCUMENT_DIFFERENCES


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def means(scores: Mapping[str, Sequence[float]]) -> dict[str, float]:
    return {arm: round(sum(values) / len(values), 6) for arm, values in scores.items()}


def bootstrap(
    scores: Mapping[str, Sequence[float]],
    differences: Mapping[str, tuple[str, str]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, list[float]]:
    """Example-level paired percentile bootstrap of arm means and their differences."""

    rng = random.Random(seed)
    arms = list(scores)
    size = len(scores[arms[0]])
    draws: dict[str, list[float]] = {name: [] for name in (*arms, *differences)}
    for _ in range(resamples):
        indices = [rng.randrange(size) for _ in range(size)]
        sample = {arm: sum(scores[arm][i] for i in indices) / size for arm in arms}
        for arm in arms:
            draws[arm].append(sample[arm])
        for name, (left, right) in differences.items():
            draws[name].append(sample[left] - sample[right])
    intervals = {}
    for name, values in draws.items():
        values.sort()
        intervals[name] = [round(_percentile(values, 0.025), 6), round(_percentile(values, 0.975), 6)]
    return intervals


def dataset_statistics(dataset: str, examples: Sequence[Mapping[str, Any]], *, resamples: int, seed: int) -> dict[str, Any]:
    """Arm means and paired differences of the primary metric and, for QA datasets, of F1."""

    arms, differences = arms_for(dataset), differences_for(dataset)
    result: dict[str, Any] = {}
    columns = {"primary": "scores"}
    if dataset in EXPLORATORY_METRICS:
        columns["exploratory"] = "exploratory_scores"
    for name, field in columns.items():
        scores = {arm: [example[field][arm] for example in examples] for arm in arms}
        point = means(scores)
        intervals = bootstrap(scores, differences, resamples=resamples, seed=seed)
        result[name] = {
            "arms": {arm: {"mean": point[arm], "ci95": intervals[arm]} for arm in arms},
            "differences": {
                difference: {"point": round(point[left] - point[right], 6), "ci95": intervals[difference]}
                for difference, (left, right) in differences.items()
            },
        }
    return result


def derive_criteria(record: Mapping[str, Any]) -> dict[str, Any]:
    intervals = {
        dataset: record["datasets"][dataset]["primary"]["differences"]["attuner_minus_vanilla"]["ci95"]
        for dataset in MULTI_DOCUMENT_DATASETS
    }
    return {"attuner_beats_vanilla": {"passed": all(low > 0 for low, _ in intervals.values()), "ci95": intervals}}


def decision(criteria: Mapping[str, Any]) -> str:
    return "attuner_beats_vanilla" if criteria["attuner_beats_vanilla"]["passed"] else "attuner_does_not_beat_vanilla"


def verify(record: Mapping[str, Any], *, bootstrap_intervals: bool = True, harness_dir: Path | None = HERE) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if harness_dir is not None:
        for name, field in HARNESS_FILES.items():
            if hashlib.sha256((harness_dir / name).read_bytes()).hexdigest() != record["harness"][field]:
                issues.append(f"{name} does not match the recorded SHA-256")
    settings = record["bootstrap"]
    for dataset in DATASETS:
        cell = record["datasets"][dataset]
        examples = cell["examples"]
        if len(examples) != EXAMPLES[dataset] or len({e["example_id"] for e in examples}) != len(examples):
            issues.append(f"{dataset}: record must hold {EXAMPLES[dataset]} distinct examples")
            continue
        if any(set(e["scores"]) != set(arms_for(dataset)) for e in examples):
            issues.append(f"{dataset}: every example must score exactly {arms_for(dataset)}")
            continue
        expected = dataset_statistics(dataset, examples, resamples=settings["resamples"], seed=settings["seed"])
        for name, statistics in expected.items():
            for arm, values in statistics["arms"].items():
                recorded = cell[name]["arms"][arm]
                if recorded["mean"] != values["mean"] or (bootstrap_intervals and recorded["ci95"] != values["ci95"]):
                    issues.append(f"{dataset}/{name}/{arm}: mean or interval differs from the examples")
            for difference, values in statistics["differences"].items():
                recorded = cell[name]["differences"][difference]
                if recorded["point"] != values["point"] or (bootstrap_intervals and recorded["ci95"] != values["ci95"]):
                    issues.append(f"{dataset}/{name}/{difference}: point or interval differs from the examples")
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
