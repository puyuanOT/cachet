"""Recompute the Attuner vLLM canary from its evidence record.

Usage:

    python benchmarks/appendix/attuner-vllm-canary/verify_attuner_vllm_canary.py

Checks the record's self-digest and the Transformers canary record it pairs
with, that every dataset holds its pre-registered examples in every arm, the
four engine-validation conditions (including that each Attuner job's declared
checkpoint and method configuration are the ones its adapter record yields),
every mean, difference, and interval, the live-canary conditions, both
decisions, and the reported format, latency, and load statistics. The paired
bootstrap runs unless --skip-bootstrap is given. Exits non-zero on any mismatch.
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
RECORD = HERE / "attuner-vllm-canary.json"
CANARY = HERE.parent / "attuner-quality-v2-canary" / "attuner-quality-v2-canary.json"
RECORD_TYPE = "cachet.attuner.vllm_canary.v1"
DATASETS = ("hotpotqa", "musique")
EXAMPLES = {"hotpotqa": 200, "musique": 200}
SMOKE_EXAMPLES = 20
# Each dataset has two jobs, each serving baseline prefill and one cache arm.
ARMS = ("baseline_vanilla_job", "vanilla", "baseline_attuner_job", "attuner")
CANARY_ARMS = {"baseline_vanilla_job": "baseline_prefill", "vanilla": "vanilla_prefill", "attuner": "attuner"}
CACHE_ARMS = {"vanilla": "baseline_vanilla_job", "attuner": "baseline_attuner_job"}
ATTUNER_JOBS = ("smoke-layerwise", "smoke-serial", "attuner-hotpotqa", "attuner-musique")
MAX_TOKENS = 256
WARMUPS = 1
FIDELITY_MARGIN = 0.05
ROUND = 6
# An arm entry is [score, parser status, completion tokens, TTFT s, time to completion s, output SHA-256 prefix].
SCORE, PARSER, COMPLETION, TTFT, TTC, OUTPUT = range(6)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def attuner_method_config_digest(adapter: Mapping[str, Any]) -> str:
    """The method config digest Attuner artifacts built with this adapter record carry."""

    return hashlib.sha256(canonical({"method": "attuner", "adapter": dict(adapter)}).encode("utf-8")).hexdigest()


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
        "attuner_minus_vanilla": (scores["attuner"], scores["vanilla"]),
        "attuner_minus_baseline": (scores["attuner"], scores["baseline_attuner_job"]),
        "vanilla_minus_baseline": (scores["vanilla"], scores["baseline_vanilla_job"]),
        "attuner_minus_transformers_attuner": (scores["attuner"], reference["attuner"]),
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


def baseline_agreement(rows: Sequence[Sequence[Any]]) -> dict[str, int]:
    same = sum(
        1
        for left, right in zip(_column(rows, "baseline_vanilla_job", OUTPUT), _column(rows, "baseline_attuner_job", OUTPUT), strict=True)
        if left == right
    )
    return {"identical_outputs": same, "of": len(rows)}


def engine_validation(record: Mapping[str, Any]) -> dict[str, Any]:
    jobs = {job["name"]: job for job in record["jobs"]}
    gate = all(
        name in jobs and jobs[name]["gate_ok"] is True and jobs[name]["cold_attested_requests"] == jobs[name]["examples"]
        for name in ATTUNER_JOBS
    )
    whole_prefix = all(
        name in jobs
        and jobs[name]["loads"] == jobs[name]["examples"] + WARMUPS
        and jobs[name]["loads_covering_whole_prefix"] == jobs[name]["loads"]
        for name in ATTUNER_JOBS
    )
    smoke = record["smoke"]["rows"]
    identical = len(smoke) == SMOKE_EXAMPLES and all(row[1] == row[2] for row in smoke)
    checkpoints = record["setting"]["checkpoints"]
    bound = all(
        name in jobs
        and jobs[name]["served_checkpoint_sha256"] == checkpoints[jobs[name]["dataset"]]["merged_checkpoint_sha256"]
        == checkpoints[jobs[name]["dataset"]]["adapter"]["merged_checkpoint_sha256"]
        and jobs[name]["method_config_digest"] == checkpoints[jobs[name]["dataset"]]["method_config_digest"]
        == attuner_method_config_digest(checkpoints[jobs[name]["dataset"]]["adapter"])
        for name in ATTUNER_JOBS
    )
    return {
        "gate_passed_by_every_attuner_job": gate,
        "every_attuner_load_covers_its_prefix": whole_prefix,
        "smoke_outputs_identical_across_load_strategies": identical,
        "every_attuner_artifact_names_its_served_checkpoint": bound,
        "passed": gate and whole_prefix and identical and bound,
    }


def live_canary(datasets: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dataset in DATASETS:
        differences = datasets[dataset]["scores"]["differences"]
        beats = differences["attuner_minus_vanilla"]["ci95"][0] > 0
        fidelity = differences["attuner_minus_transformers_attuner"]
        comparable = fidelity["ci95"][0] <= 0 <= fidelity["ci95"][1] and abs(fidelity["point"]) <= FIDELITY_MARGIN
        out[dataset] = {"attuner_beats_vanilla": beats, "comparable_with_transformers": comparable}
    out["passed"] = all(out[dataset]["attuner_beats_vanilla"] and out[dataset]["comparable_with_transformers"] for dataset in DATASETS)
    return out


def decisions(engine: Mapping[str, Any], live: Mapping[str, Any]) -> dict[str, str]:
    if not engine["passed"]:
        return {"engine_validation": "failed", "live_canary": "not_evaluated"}
    return {"engine_validation": "passed", "live_canary": "passed" if live["passed"] else "failed"}


def derive(record: Mapping[str, Any], canary: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    datasets: dict[str, Any] = {}
    for dataset in DATASETS:
        rows = record["datasets"][dataset]["rows"]
        datasets[dataset] = {
            "scores": score_statistics(rows, canary, dataset, resamples=resamples, seed=seed),
            "latency": latency_statistics(rows, resamples=resamples, seed=seed),
            "format": format_statistics(rows),
            "loads": load_statistics(rows),
            "baseline_agreement": baseline_agreement(rows),
        }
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
        ids = [row[0] for row in record["datasets"][dataset]["rows"]]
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
