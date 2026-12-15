"""Recompute the KV Packet vLLM canary from its evidence record.

Usage:

    python benchmarks/appendix/kv-packet-vllm-canary/verify_vllm_canary.py

Checks the record's self-digest and the Transformers canary record it pairs
with, that every dataset holds its pre-registered examples in every arm, the
three engine-validation conditions, every mean, difference, and interval, the
live-canary conditions, both decisions, and the reported format, latency, and
load statistics. The paired bootstrap (about two minutes) runs unless
--skip-bootstrap is given. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORD = HERE / "kv-packet-vllm-canary.json"
CANARY = HERE.parent / "kv-packet-quality-v2-canary" / "kv-packet-quality-v2-canary.json"
RECORD_TYPE = "cachet.kv_packet.vllm_canary.v1"
DATASETS = ("hotpotqa", "musique", "biography", "niah")
EXAMPLES = {"hotpotqa": 200, "musique": 200, "biography": 200, "niah": 54}
DECISION_DATASETS = ("hotpotqa", "musique")
SMOKE_EXAMPLES = 20
# Each paired dataset has two jobs, each serving baseline prefill and one cache arm.
ARMS = ("baseline_vanilla_job", "vanilla", "baseline_kv_packet_job", "kv_packet")
CANARY_ARMS = {"baseline_vanilla_job": "baseline_prefill", "vanilla": "vanilla_prefill", "kv_packet": "kv_packet"}
CACHE_ARMS = {"vanilla": "baseline_vanilla_job", "kv_packet": "baseline_kv_packet_job"}
KV_PACKET_JOBS = ("smoke-layerwise", "smoke-serial", *(f"kv-packet-{dataset}" for dataset in DATASETS))
MAX_TOKENS = 256
WARMUPS = 1
FIDELITY_MARGIN = 0.05
NON_INFERIORITY = -0.02
ROUND = 6
# An arm entry is [score, parser status, completion tokens, TTFT s, time to completion s, output SHA-256 prefix].
SCORE, PARSER, COMPLETION, TTFT, TTC, OUTPUT = range(6)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, ROUND)


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def _interval(values: list[float]) -> list[float]:
    values.sort()
    return [_r(_percentile(values, 0.025)), _r(_percentile(values, 0.975))]


def _column(rows: Sequence[Sequence[Any]], arm: str, field: int) -> list[Any]:
    offset = 3 + ARMS.index(arm)
    return [row[offset][field] for row in rows]


def canary_scores(canary: Mapping[str, Any], dataset: str, example_ids: Sequence[str]) -> dict[str, list[float]]:
    """The Transformers canary's per-example scores for the record's examples, in order."""

    by_id = {example["example_id"]: example for example in canary["datasets"][dataset]["examples"]}
    return {arm: [float(by_id[example_id]["scores"][canary_arm]) for example_id in example_ids] for arm, canary_arm in CANARY_ARMS.items()}


def score_statistics(rows: Sequence[Sequence[Any]], canary: Mapping[str, Any], dataset: str, *, resamples: int, seed: int) -> dict[str, Any]:
    """Arm means and paired differences with percentile bootstrap intervals."""

    scores = {arm: [float(value) for value in _column(rows, arm, SCORE)] for arm in ARMS}
    reference = canary_scores(canary, dataset, [row[0] for row in rows])
    differences: dict[str, tuple[list[float], list[float]]] = {
        "kv_packet_minus_vanilla": (scores["kv_packet"], scores["vanilla"]),
        "kv_packet_minus_baseline": (scores["kv_packet"], scores["baseline_kv_packet_job"]),
        "vanilla_minus_baseline": (scores["vanilla"], scores["baseline_vanilla_job"]),
        "kv_packet_minus_transformers_kv_packet": (scores["kv_packet"], reference["kv_packet"]),
        "vanilla_minus_transformers_vanilla": (scores["vanilla"], reference["vanilla"]),
        "baseline_minus_transformers_baseline": (scores["baseline_vanilla_job"], reference["baseline_vanilla_job"]),
    }
    size = len(rows)
    point_means = {arm: _r(sum(values) / size) for arm, values in scores.items()}
    point_differences = {name: _r((sum(left) - sum(right)) / size) for name, (left, right) in differences.items()}
    out: dict[str, Any] = {
        "means": {arm: {"point": point_means[arm]} for arm in ARMS},
        "differences": {name: {"point": point_differences[name]} for name in differences},
    }
    if resamples:
        rng = random.Random(seed)
        draws: dict[str, list[float]] = {key: [] for key in (*ARMS, *differences)}
        for _ in range(resamples):
            indices = [rng.randrange(size) for _ in range(size)]
            for arm, values in scores.items():
                draws[arm].append(sum(map(values.__getitem__, indices)) / size)
            for name, (left, right) in differences.items():
                draws[name].append((sum(map(left.__getitem__, indices)) - sum(map(right.__getitem__, indices))) / size)
        for arm in ARMS:
            out["means"][arm]["ci95"] = _interval(draws[arm])
        for name in differences:
            out["differences"][name]["ci95"] = _interval(draws[name])
    return out


def latency_statistics(rows: Sequence[Sequence[Any]], *, resamples: int, seed: int) -> dict[str, Any]:
    """Median TTFT and time to completion per arm, and each cache arm's median TTFT speedup."""

    ttft = {arm: [float(value) for value in _column(rows, arm, TTFT)] for arm in ARMS}
    ttc = {arm: [float(value) for value in _column(rows, arm, TTC)] for arm in ARMS}
    out: dict[str, Any] = {
        "median_ttft_s": {arm: _r(statistics.median(values)) for arm, values in ttft.items()},
        "median_time_to_completion_s": {arm: _r(statistics.median(values)) for arm, values in ttc.items()},
        "ttft_speedup": {
            arm: {"point": _r(statistics.median(ttft[baseline]) / statistics.median(ttft[arm]))}
            for arm, baseline in CACHE_ARMS.items()
        },
    }
    if resamples:
        rng = random.Random(seed)
        size = len(rows)
        draws: dict[str, list[float]] = {arm: [] for arm in CACHE_ARMS}
        for _ in range(resamples):
            indices = [rng.randrange(size) for _ in range(size)]
            for arm, baseline in CACHE_ARMS.items():
                draws[arm].append(
                    statistics.median(map(ttft[baseline].__getitem__, indices))
                    / statistics.median(map(ttft[arm].__getitem__, indices))
                )
        for arm in CACHE_ARMS:
            out["ttft_speedup"][arm]["ci95"] = _interval(draws[arm])
    return out


def format_statistics(rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ARMS:
        statuses: dict[str, int] = {}
        for status in _column(rows, arm, PARSER):
            statuses[status] = statuses.get(status, 0) + 1
        completions = [int(value) for value in _column(rows, arm, COMPLETION)]
        out[arm] = {
            "parser_statuses": dict(sorted(statuses.items())),
            "hit_cap": sum(1 for value in completions if value >= MAX_TOKENS),
            "mean_completion_tokens": _r(sum(completions) / len(completions)),
        }
    return out


def load_statistics(rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Mean cached slots per handoff and per load for each cache arm; a load is [end, handoff total]."""

    out: dict[str, Any] = {}
    for position, arm in enumerate(CACHE_ARMS):
        loads = [row[3 + len(ARMS)][position] for row in rows]
        out[arm] = {
            "mean_handoff_tokens": _r(sum(total for _, total in loads) / len(loads)),
            "mean_loaded_tokens": _r(sum(end for end, _ in loads) / len(loads)),
            "loads_covering_whole_prefix": sum(1 for end, total in loads if end == total),
        }
    return out


def niah_cells(rows: Sequence[Sequence[Any]], cells: Sequence[str]) -> dict[str, Any]:
    """Median TTFT per arm in each NIAH context length."""

    grouped: dict[str, list[Sequence[Any]]] = {}
    for row, cell in zip(rows, cells, strict=True):
        grouped.setdefault(cell.split("-depth-")[0], []).append(row)
    return {
        length: {
            "examples": len(group),
            "median_ttft_s": {arm: _r(statistics.median(float(value) for value in _column(group, arm, TTFT))) for arm in ARMS},
        }
        for length, group in sorted(grouped.items(), key=lambda item: int(item[0].split("-")[1].rstrip("k")))
    }


def baseline_agreement(rows: Sequence[Sequence[Any]]) -> dict[str, int]:
    same = sum(
        1
        for left, right in zip(_column(rows, "baseline_vanilla_job", OUTPUT), _column(rows, "baseline_kv_packet_job", OUTPUT), strict=True)
        if left == right
    )
    return {"identical_outputs": same, "of": len(rows)}


def engine_validation(record: Mapping[str, Any]) -> dict[str, Any]:
    jobs = {job["name"]: job for job in record["jobs"]}
    gate = all(
        name in jobs and jobs[name]["gate_ok"] is True and jobs[name]["cold_attested_requests"] == jobs[name]["examples"]
        for name in KV_PACKET_JOBS
    )
    whole_prefix = all(
        name in jobs
        and jobs[name]["loads"] == jobs[name]["examples"] + WARMUPS
        and jobs[name]["loads_covering_whole_prefix"] == jobs[name]["loads"]
        for name in KV_PACKET_JOBS
    )
    smoke = record["smoke"]["rows"]
    identical = len(smoke) == SMOKE_EXAMPLES and all(row[1] == row[2] for row in smoke)
    return {
        "gate_passed_by_every_kv_packet_job": gate,
        "every_kv_packet_load_covers_its_prefix": whole_prefix,
        "smoke_outputs_identical_across_load_strategies": identical,
        "passed": gate and whole_prefix and identical,
    }


def live_canary(datasets: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dataset in DECISION_DATASETS:
        differences = datasets[dataset]["scores"]["differences"]
        beats = differences["kv_packet_minus_vanilla"]["ci95"][0] > 0
        fidelity = differences["kv_packet_minus_transformers_kv_packet"]
        comparable = fidelity["ci95"][0] <= 0 <= fidelity["ci95"][1] and abs(fidelity["point"]) <= FIDELITY_MARGIN
        out[dataset] = {"kv_packet_beats_vanilla": beats, "comparable_with_transformers": comparable}
    out["passed"] = all(out[dataset]["kv_packet_beats_vanilla"] and out[dataset]["comparable_with_transformers"] for dataset in DECISION_DATASETS)
    return out


def decisions(engine: Mapping[str, Any], live: Mapping[str, Any]) -> dict[str, str]:
    if not engine["passed"]:
        return {"engine_validation": "failed", "live_canary": "not_evaluated"}
    return {"engine_validation": "passed", "live_canary": "passed" if live["passed"] else "failed"}


def derive(record: Mapping[str, Any], canary: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    datasets: dict[str, Any] = {}
    for dataset in DATASETS:
        cell = record["datasets"][dataset]
        rows = cell["rows"]
        derived: dict[str, Any] = {
            "scores": score_statistics(rows, canary, dataset, resamples=resamples, seed=seed),
            "latency": latency_statistics(rows, resamples=resamples, seed=seed),
            "format": format_statistics(rows),
            "loads": load_statistics(rows),
            "baseline_agreement": baseline_agreement(rows),
        }
        if dataset == "niah":
            derived["niah_by_length"] = niah_cells(rows, cell["niah_cells"])
        datasets[dataset] = derived
    engine = engine_validation(record)
    out: dict[str, Any] = {"datasets": datasets, "engine_validation": engine}
    if resamples:
        live = live_canary(datasets)
        out["live_canary"] = live
        out["decisions"] = decisions(engine, live)
    return out


def _strip_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip_intervals(item) for key, item in value.items() if key != "ci95"}
    return value


def verify(record: Mapping[str, Any], *, bootstrap: bool = True, canary_path: Path = CANARY) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    canary = json.loads(canary_path.read_text(encoding="utf-8"))
    if record["transformers_canary_record_sha256"] != canary["closed_record_sha256"]:
        issues.append("transformers_canary_record_sha256 does not match the Transformers canary record")
    for dataset in DATASETS:
        rows = record["datasets"][dataset]["rows"]
        ids = [row[0] for row in rows]
        expected = [example["example_id"] for example in canary["datasets"][dataset]["examples"]][: EXAMPLES[dataset]]
        if ids != expected:
            issues.append(f"{dataset}: rows must be the Transformers canary's first {EXAMPLES[dataset]} examples in order")
    smoke_ids = [row[0] for row in record["smoke"]["rows"]]
    if smoke_ids != [row[0] for row in record["datasets"]["hotpotqa"]["rows"][:SMOKE_EXAMPLES]]:
        issues.append("smoke rows must be the first 20 HotpotQA examples")
    resamples = record["bootstrap"]["resamples"] if bootstrap else 0
    derived = derive(record, canary, resamples=resamples)
    stored: dict[str, Any] = {key: record[key] for key in ("engine_validation", "live_canary", "decisions")}
    stored["datasets"] = {dataset: record["datasets"][dataset]["derived"] for dataset in DATASETS}
    if not bootstrap:
        # The live canary needs the intervals, so only the point values are checked.
        derived["datasets"] = _strip_intervals(derived["datasets"])
        stored["datasets"] = _strip_intervals(stored["datasets"])
    for key in derived:
        if canonical(stored[key]) != canonical(derived[key]):
            issues.append(f"{key} differs from the values derived from the rows")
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
