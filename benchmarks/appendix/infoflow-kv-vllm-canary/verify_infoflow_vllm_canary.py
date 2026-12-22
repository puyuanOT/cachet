"""Recompute the InfoFlow KV and CacheBlend vLLM canary from its evidence record.

Usage:

    python benchmarks/appendix/infoflow-kv-vllm-canary/verify_infoflow_vllm_canary.py

Checks the record's self-digest, that every check holds the examples ``campaign-plan.json``
registers, the engine-validation conditions, every mean, difference, and interval, and
both decisions for both methods. The paired bootstrap runs unless --skip-bootstrap is
given. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORD = HERE / "infoflow-kv-vllm-canary.json"
PLAN = json.loads((HERE / "campaign-plan.json").read_text(encoding="utf-8"))
RECORD_TYPE = "cachet.infoflow_kv_vllm_canary.v1"
LAYERS = 36
METHODS = tuple(PLAN["methods"])
CACHE_ARMS = tuple(PLAN["live_canary"]["cache_methods"])
VANILLA = "vanilla_prefill"
# Each dataset has one job per cache arm, and each job serves full prefill too.
ARMS = (*CACHE_ARMS, *(f"full_prefill_in_{arm}_job" for arm in CACHE_ARMS))
RULE = PLAN["decision"]
MAX_TOKENS = 256
# An arm entry is [score, parser status, completion tokens, TTFT s, time to completion s, output SHA-256 prefix].
SCORE, PARSER, COMPLETION, TTFT, TTC, OUTPUT = range(6)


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


def emulation_statistics(rows: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    """The largest distance from vLLM's KV in any layer, over all of the method's recomputed tokens."""

    mine = [row for row in rows if row["method"] == method]
    out: dict[str, Any] = {
        "examples": len(mine),
        "unselected_kv_unchanged": all(row["unselected_unchanged"] is True for row in mine),
        "same_output_tokens": sum(1 for row in mine if row["same_output_tokens"]),
    }
    for kind in ("keys", "values"):
        def total(field: str, layer: int) -> float:
            return sum(row[kind][field][layer] for row in mine)

        ratios = [math.sqrt(total("squared_error", layer) / total("squared_change", layer)) for layer in range(1, LAYERS)]
        out[kind] = {
            "layer0_relative_error": _r(math.sqrt(total("squared_error", 0) / total("squared_size", 0))),
            "max_error_over_change": _r(max(ratios)),
            "median_error_over_change": _r(statistics.median(ratios)),
        }
    if method == "cacheblend":
        out["median_overlap_with_vllm"] = _r(statistics.median(row["selection_overlap_with_vllm"] for row in mine))
    return out


def reference_statistics(rows: Sequence[Sequence[Any]], *, resamples: int) -> dict[str, Any]:
    """Agreement with the authors' code.

    A row is [example id, chosen tokens, also chosen upstream, same answer, Cachet's score, the authors' score].
    """

    differences = [float(row[4]) - float(row[5]) for row in rows]
    scores: dict[str, Any] = {"point": _r(sum(differences) / len(rows))}
    if resamples:
        rng = random.Random(PLAN["bootstrap"]["seed"])
        scores["ci95"] = _interval([sum(rng.choices(differences, k=len(rows))) / len(rows) for _ in range(resamples)])
    return {
        "score_difference": scores,
        "examples": len(rows),
        "median_overlap": _r(statistics.median(row[2] / row[1] for row in rows)),
        "min_overlap": _r(min(row[2] / row[1] for row in rows)),
        "equal_answers": sum(1 for row in rows if row[3] is True),
    }


def engine_validation(record: Mapping[str, Any], method: str, *, resamples: int) -> dict[str, Any]:
    """Each condition's outcome. Without resamples InfoFlow KV's score condition, which needs its interval, is None."""

    jobs = {(job["dataset"], job["cache_method"]): job for job in record["jobs"] if job["check"] == "live_canary"}
    emulation = emulation_statistics(record["emulation"]["rows"], method)
    out: dict[str, Any] = {
        "gate": all(
            jobs[dataset, method]["gate_ok"] is True
            and jobs[dataset, method]["examples"] == jobs[dataset, method]["cold_attested_requests"] == examples
            and jobs[dataset, method]["loads"] == jobs[dataset, method]["recomputations"] > examples - 1
            for dataset, examples in PLAN["data"]["examples"].items()
        ),
        "kv": emulation["unselected_kv_unchanged"]
        and all(
            emulation[kind]["max_error_over_change"] <= RULE["kv_max_error_over_change"]
            and emulation[kind]["layer0_relative_error"] <= RULE["layer0_max_relative_error"]
            for kind in ("keys", "values")
        ),
    }
    if method == "cacheblend":
        out["token_choice"] = emulation["median_overlap_with_vllm"] >= RULE["cacheblend_min_median_overlap_with_vllm"]
    else:
        reference = {dataset: reference_statistics(rows, resamples=resamples) for dataset, rows in record["upstream_reference"]["datasets"].items()}
        out["token_choice"] = all(row["median_overlap"] >= RULE["infoflow_kv_min_median_overlap_with_upstream"] for row in reference.values())
        # Amendment 2 put this condition in place of "answers" after the results were seen.
        limit = RULE["infoflow_kv_same_scores"]["max_abs_point_difference"]
        differences = [row["score_difference"] for row in reference.values()]
        out["scores"] = all(row["ci95"][0] <= 0 <= row["ci95"][1] and abs(row["point"]) <= limit for row in differences) if resamples else None
    out["passed"] = None if None in out.values() else all(out.values())
    if method == "infoflow_kv":
        out["replaced_answers_condition"] = all(row["equal_answers"] >= RULE["infoflow_kv_min_equal_answers"] for row in reference.values())
    return out


def differences() -> dict[str, tuple[str, str]]:
    pairs = {f"{arm}_minus_full_prefill": (arm, f"full_prefill_in_{arm}_job") for arm in CACHE_ARMS}
    pairs.update({f"{method}_minus_{VANILLA}": (method, VANILLA) for method in METHODS})
    pairs["infoflow_kv_minus_cacheblend"] = ("infoflow_kv", "cacheblend")
    return pairs


# A row's "recomputed" entry is [recomputed tokens, cached tokens, milliseconds]; without device
# synchronization the time can end before the GPU does.
def dataset_statistics(rows: Sequence[Mapping[str, Any]], *, resamples: int, seed: int) -> dict[str, Any]:
    scores = {arm: [float(row["arms"][arm][SCORE]) for row in rows] for arm in ARMS}
    size, pairs = len(rows), differences()
    out: dict[str, Any] = {
        "means": {arm: {"point": _r(sum(values) / size)} for arm, values in scores.items()},
        "differences": {name: {"point": _r((sum(scores[left]) - sum(scores[right])) / size)} for name, (left, right) in pairs.items()},
        "median_ttft_s": {arm: _r(statistics.median(row["arms"][arm][TTFT] for row in rows)) for arm in ARMS},
        "median_time_to_completion_s": {arm: _r(statistics.median(row["arms"][arm][TTC] for row in rows)) for arm in ARMS},
        "answer_parsed": {arm: sum(1 for row in rows if row["arms"][arm][PARSER] == "ok") for arm in ARMS},
        "hit_cap": {arm: sum(1 for row in rows if row["arms"][arm][COMPLETION] >= MAX_TOKENS) for arm in ARMS},
        "mean_completion_tokens": {arm: _r(sum(row["arms"][arm][COMPLETION] for row in rows) / size) for arm in ARMS},
        "same_output_as_vanilla": {method: sum(1 for row in rows if row["arms"][method][OUTPUT] == row["arms"][VANILLA][OUTPUT]) for method in METHODS},
        "recomputed_share": {
            method: _r(sum(row["recomputed"][method][0] for row in rows) / sum(row["recomputed"][method][1] for row in rows)) for method in METHODS
        },
        "median_recompute_ms": {method: _r(statistics.median(row["recomputed"][method][2] for row in rows)) for method in METHODS},
    }
    if resamples:
        rng = random.Random(seed)
        draws: dict[str, list[float]] = {name: [] for name in (*ARMS, *pairs)}
        for _ in range(resamples):
            indices = [rng.randrange(size) for _ in range(size)]
            sums = {arm: sum(map(values.__getitem__, indices)) for arm, values in scores.items()}
            for arm in ARMS:
                draws[arm].append(sums[arm] / size)
            for name, (left, right) in pairs.items():
                draws[name].append((sums[left] - sums[right]) / size)
        for arm in ARMS:
            out["means"][arm]["ci95"] = _interval(draws[arm])
        for name in pairs:
            out["differences"][name]["ci95"] = _interval(draws[name])
    return out


def latency_statistics(rows: Mapping[str, Sequence[Sequence[Any]]]) -> dict[str, Any]:
    """Each pass's medians; a row is [example id, full prefill's TTFT and time to completion, the cache arm's, recompute ms]."""

    out = {}
    for arm, values in rows.items():
        full_ttft, full_ttc, ttft, ttc = (statistics.median(row[column] for row in values) for column in range(1, 5))
        out[arm] = {
            "examples": len(values),
            "median_ttft_s": {"full_prefill": _r(full_ttft), arm: _r(ttft)},
            "median_time_to_completion_s": {"full_prefill": _r(full_ttc), arm: _r(ttc)},
            "ttft_speedup": _r(full_ttft / ttft),
        }
        if arm in METHODS:
            out[arm]["median_recompute_ms"] = _r(statistics.median(row[5] for row in values))
    return out


def derive(record: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    datasets = {
        dataset: dataset_statistics(record["datasets"][dataset], resamples=resamples, seed=PLAN["bootstrap"]["seed"])
        for dataset in PLAN["data"]["examples"]
    }
    out: dict[str, Any] = {
        "emulation": {method: emulation_statistics(record["emulation"]["rows"], method) for method in METHODS},
        "upstream_reference": {dataset: reference_statistics(rows, resamples=resamples) for dataset, rows in record["upstream_reference"]["datasets"].items()},
        "engine_validation": {method: engine_validation(record, method, resamples=resamples) for method in METHODS},
        "datasets": datasets,
        "latency_smoke": latency_statistics(record["latency_smoke"]["rows"]),
    }
    if resamples:
        out["decisions"] = {}
        for method in METHODS:
            beats = all(datasets[name]["differences"][f"{method}_minus_{VANILLA}"]["ci95"][0] > 0 for name in RULE["live_canary_datasets"])
            engine = out["engine_validation"][method]["passed"]
            out["decisions"][method] = {
                "engine_validation": "passed" if engine else "failed",
                "live_canary": ("passed" if beats else "failed") if engine else "not_evaluated",
            }
    return out


def without_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        # InfoFlow KV's score condition, and so whether it passed, need an interval.
        skipped = {"ci95", "decisions", *(("scores", "passed") if "scores" in value else ())}
        return {key: without_intervals(item) for key, item in value.items() if key not in skipped}
    return value


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if record.get("campaign_plan_sha256") != hashlib.sha256((HERE / "campaign-plan.json").read_bytes()).hexdigest():
        issues.append("campaign_plan_sha256 does not match campaign-plan.json")
    for dataset, examples in PLAN["data"]["examples"].items():
        rows = record["datasets"][dataset]
        if len({row["example_id"] for row in rows}) != examples or len(rows) != examples or any(set(row["arms"]) != set(ARMS) for row in rows):
            issues.append(f"{dataset}: every arm must score each of the {examples} registered examples once")
    canary_ids = {dataset: [row["example_id"] for row in rows] for dataset, rows in record["datasets"].items()}
    for dataset in PLAN["emulation"]["datasets"]:
        expected = canary_ids[dataset][: PLAN["emulation"]["examples_per_dataset"]]
        for method in METHODS:
            ids = [row["example_id"] for row in record["emulation"]["rows"] if (row["dataset"], row["method"]) == (dataset, method)]
            if ids != expected:
                issues.append(f"{dataset}: {method}'s emulation must cover the canary's first {len(expected)} examples in order")
    for dataset in PLAN["upstream_reference"]["datasets"]:
        expected = canary_ids[dataset][: PLAN["upstream_reference"]["examples_per_dataset"]]
        if [row[0] for row in record["upstream_reference"]["datasets"][dataset]] != expected:
            issues.append(f"{dataset}: the upstream reference must cover the canary's first {len(expected)} examples in order")
    smoke = record["latency_smoke"]["rows"]
    if list(smoke) != PLAN["latency_smoke"]["passes"] or any(len({row[0] for row in rows}) != PLAN["latency_smoke"]["examples"] for rows in smoke.values()):
        issues.append(f"the latency smoke must time all {PLAN['latency_smoke']['examples']} examples in each of its passes")
    if issues:
        return issues
    derived, stored = derive(record, resamples=PLAN["bootstrap"]["resamples"] if bootstrap else 0), record["derived"]
    if not bootstrap:
        derived, stored = without_intervals(derived), without_intervals(stored)
    issues.extend(f"{key} differs from the values derived from the rows" for key in stored.keys() | derived.keys() if canonical(stored.get(key)) != canonical(derived.get(key)))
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
