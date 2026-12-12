"""Recompute the complete-dataset KV Packet reproduction from its evidence record.

Usage:

    python benchmarks/appendix/kv-packet-upstream-complete/verify_complete.py

Checks the record's self-digest, the SHA-256 of the committed harness, that the
shards cover every example of each dataset exactly once and every example is
either scored or listed as skipped, that each shard's examples give the F1 in
the result file upstream's run_eval.py wrote for that shard, every pooled and
macro F1, and the reported comparisons with the reproduction's R500 run and
upstream's result files. The full paired bootstrap (about 80 seconds) runs
unless --skip-bootstrap is given. Exits non-zero on any mismatch.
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
RECORD = HERE / "kv-packet-upstream-complete.json"
REPRODUCTION = HERE.parent / "kv-packet-upstream-reproduction" / "kv-packet-upstream-reproduction.json"
RECORD_TYPE = "cachet.upstream_reproduction.kv_packet.complete.v1"
METHODS = ("full_recompute", "kv_packet", "no_recompute")
DATASETS = ("hotpot_qa", "musique", "biography", "niah")
COMPLETE_SIZES = {"hotpot_qa": 7405, "musique": 2417, "biography": 4952, "niah": 3250}
DIFFERENCES = {
    "kv_packet_minus_no_recompute": ("kv_packet", "no_recompute"),
    "kv_packet_minus_full_recompute": ("kv_packet", "full_recompute"),
    "full_recompute_minus_no_recompute": ("full_recompute", "no_recompute"),
}
HASH_PREFIX = 16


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


def example_f1(counts: Sequence[int]) -> float:
    tp, fp, fn = counts
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def method_columns(rows: Sequence[Sequence[Any]]) -> dict[str, dict[str, list]]:
    """Per method: tp, fp, fn, and per-example F1 columns in example order.

    A row is ``[index, input hash prefix, *counts per method]``.
    """
    columns = {}
    for offset, method in enumerate(METHODS, start=2):
        counts = [row[offset] for row in rows]
        columns[method] = {
            "tp": [c[0] for c in counts],
            "fp": [c[1] for c in counts],
            "fn": [c[2] for c in counts],
            "f1": [example_f1(c) for c in counts],
        }
    return columns


def point_estimates(rows: Sequence[Sequence[Any]]) -> dict[str, dict[str, Any]]:
    columns = method_columns(rows)
    out = {}
    for method in METHODS:
        column = columns[method]
        tp, fp, fn = sum(column["tp"]), sum(column["fp"]), sum(column["fn"])
        out[method] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": round(pooled_f1(tp, fp, fn), 6),
            "macro_f1": round(sum(column["f1"]) / len(rows), 6),
        }
    return out


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def bootstrap_intervals(rows: Sequence[Sequence[Any]], *, resamples: int, seed: int) -> dict[str, dict[str, list[float]]]:
    """Example-level paired percentile bootstrap of pooled and macro F1 and their differences."""
    rng = random.Random(seed)
    size = len(rows)
    columns = method_columns(rows)
    names = (*METHODS, *DIFFERENCES)
    draws: dict[str, dict[str, list[float]]] = {"f1": {name: [] for name in names}, "macro_f1": {name: [] for name in names}}
    for _ in range(resamples):
        indices = [rng.randrange(size) for _ in range(size)]
        pooled, macro = {}, {}
        for method in METHODS:
            column = columns[method]
            tp = sum(map(column["tp"].__getitem__, indices))
            fp = sum(map(column["fp"].__getitem__, indices))
            fn = sum(map(column["fn"].__getitem__, indices))
            pooled[method] = pooled_f1(tp, fp, fn)
            macro[method] = sum(map(column["f1"].__getitem__, indices)) / size
        for metric, values in (("f1", pooled), ("macro_f1", macro)):
            for method in METHODS:
                draws[metric][method].append(values[method])
            for name, (left, right) in DIFFERENCES.items():
                draws[metric][name].append(values[left] - values[right])
    intervals: dict[str, dict[str, list[float]]] = {"f1": {}, "macro_f1": {}}
    for metric, by_name in draws.items():
        for name, values in by_name.items():
            values.sort()
            intervals[metric][name] = [round(_percentile(values, 0.025), 6), round(_percentile(values, 0.975), 6)]
    return intervals


def shards_tile(shards: Sequence[Mapping[str, Any]], dataset: str) -> bool:
    ranges = sorted((shard["start"], shard["end"]) for shard in shards if shard["dataset"] == dataset)
    cursor = 0
    for start, end in ranges:
        if start != cursor or end <= start:
            return False
        cursor = end
    return cursor == COMPLETE_SIZES[dataset]


def _r500(reproduction: Mapping[str, Any]) -> Mapping[str, Any]:
    return next(run for run in reproduction["runs"] if run["label"] == "r500")


def derive_reported(record: Mapping[str, Any], reproduction: Mapping[str, Any]) -> dict[str, Any]:
    """The comparisons README.md reports; none of them is a decision."""
    datasets = record["datasets"]
    r500 = _r500(reproduction)
    upstream = reproduction["upstream"]["reported_f1"]
    first_500 = {}
    for dataset in DATASETS:
        sources = {shard["source"] for shard in record["shards"] if shard["dataset"] == dataset and shard["start"] == 0}
        reference = r500["datasets"][dataset]["examples"]
        by_index = {row[0]: row for row in datasets[dataset]["rows"] if row[0] < len(reference)}
        first_500[dataset] = {
            "source": sources.pop() if len(sources) == 1 else "mixed",
            **{
                method: sum(
                    1
                    for index, ref in enumerate(reference)
                    if index in by_index
                    and by_index[index][1] == ref["example_sha256"][:HASH_PREFIX]
                    and list(by_index[index][offset]) == list(ref[method])
                )
                for offset, method in enumerate(METHODS, start=2)
            },
            "of": len(reference),
        }
    niah_by_task: dict[str, dict[str, Any]] = {}
    niah = datasets["niah"]
    if "tasks" in niah:
        grouped: dict[str, list[Sequence[Any]]] = {}
        for task, row in zip(niah["tasks"], niah["rows"], strict=True):
            grouped.setdefault(task, []).append(row)
        for task in sorted(grouped):
            estimates = point_estimates(grouped[task])
            niah_by_task[task] = {"examples": len(grouped[task]), **{method: estimates[method]["f1"] for method in METHODS}}
    return {
        "kv_packet_beats_no_recompute": {
            dataset: datasets[dataset]["differences"]["kv_packet_minus_no_recompute"]["ci95"][0] > 0 for dataset in DATASETS
        },
        "complete_minus_r500": {
            dataset: {
                method: round(datasets[dataset]["methods"][method]["f1"] - r500["datasets"][dataset]["methods"][method]["f1"], 6)
                for method in METHODS
            }
            for dataset in DATASETS
        },
        "complete_minus_upstream_100": {
            dataset: {method: round(datasets[dataset]["methods"][method]["f1"] - upstream[dataset][method], 6) for method in METHODS}
            for dataset in DATASETS
        },
        "first_500_against_r500": first_500,
        "niah_by_task": niah_by_task,
    }


def verify(
    record: Mapping[str, Any],
    *,
    bootstrap: bool = True,
    harness_dir: Path | None = HERE,
    reproduction_path: Path = REPRODUCTION,
) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    reproduction = json.loads(reproduction_path.read_text(encoding="utf-8"))
    if record["reproduction_record_sha256"] != reproduction["closed_record_sha256"]:
        issues.append("reproduction_record_sha256 does not match the reproduction record")
    harness = record["harness"]
    if harness_dir is not None:
        for name, field in (("kvp_recorder.py", "recorder_sha256"), ("kvp_repro_job.py", "job_script_sha256")):
            if hashlib.sha256((harness_dir / name).read_bytes()).hexdigest() != harness[field]:
                issues.append(f"{name} does not match the recorded SHA-256")
    recorders = {harness["recorder_sha256"], harness["first_recorder_sha256"]}
    for shard in record["shards"]:
        if shard["source"] != "complete":
            continue
        label = f"{shard['dataset']} {shard['start']}-{shard['end']}"
        if shard["recorder_sha256"] not in recorders:
            issues.append(f"{label}: unknown recorder")
        rows = [row for row in record["datasets"][shard["dataset"]]["rows"] if shard["start"] <= row[0] < shard["end"]]
        columns = method_columns(rows)
        for method in METHODS:
            recomputed = pooled_f1(*(sum(columns[method][key]) for key in ("tp", "fp", "fn")))
            if abs(recomputed - shard["upstream_result_f1"][method]) > 1e-12:
                issues.append(f"{label}/{method}: upstream's result file F1 differs from the examples")
    settings = record["bootstrap"]
    for dataset in DATASETS:
        cell = record["datasets"][dataset]
        rows = cell["rows"]
        indices = [row[0] for row in rows]
        skipped = [item["index"] for item in cell["skipped"]]
        if indices != sorted(indices) or sorted(indices + skipped) != list(range(COMPLETE_SIZES[dataset])):
            issues.append(f"{dataset}: every example must be scored or skipped exactly once")
        if cell["examples"] != len(rows) or cell["complete_examples"] != COMPLETE_SIZES[dataset]:
            issues.append(f"{dataset}: example counts are wrong")
        if not shards_tile(record["shards"], dataset):
            issues.append(f"{dataset}: shards do not cover every example exactly once")
        if len({row[1] for row in rows}) != len(rows):
            issues.append(f"{dataset}: example hashes repeat")
        estimates = point_estimates(rows)
        for method in METHODS:
            stored = cell["methods"][method]
            for key in ("tp", "fp", "fn", "f1", "macro_f1"):
                if stored[key] != estimates[method][key]:
                    issues.append(f"{dataset}/{method}: {key} differs from the examples")
        for name, (left, right) in DIFFERENCES.items():
            difference = cell["differences"][name]
            if difference["point"] != round(estimates[left]["f1"] - estimates[right]["f1"], 6):
                issues.append(f"{dataset}/{name}: point difference is wrong")
            if difference["macro_point"] != round(estimates[left]["macro_f1"] - estimates[right]["macro_f1"], 6):
                issues.append(f"{dataset}/{name}: macro point difference is wrong")
        if bootstrap:
            intervals = bootstrap_intervals(rows, resamples=settings["resamples"], seed=settings["seed"])
            for method in METHODS:
                if cell["methods"][method]["f1_ci95"] != intervals["f1"][method]:
                    issues.append(f"{dataset}/{method}: f1 interval differs")
                if cell["methods"][method]["macro_f1_ci95"] != intervals["macro_f1"][method]:
                    issues.append(f"{dataset}/{method}: macro f1 interval differs")
            for name in DIFFERENCES:
                if cell["differences"][name]["ci95"] != intervals["f1"][name]:
                    issues.append(f"{dataset}/{name}: interval differs")
                if cell["differences"][name]["macro_ci95"] != intervals["macro_f1"][name]:
                    issues.append(f"{dataset}/{name}: macro interval differs")
    if record["reported"] != derive_reported(record, reproduction):
        issues.append("reported comparisons differ from the values derived from the record")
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
