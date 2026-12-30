"""Recompute the loader study's statistics and decisions from its evidence record.

    python benchmarks/appendix/faster-loading/verify_faster_loading.py [--skip-bootstrap]

The record holds every request's timings in the loader comparison and the host-memory runs, and
every development example's score from bf16 and from int8 payloads. This checks the record's
self-digest and that it holds what ``campaign-plan.json`` registers, and recomputes every ratio,
interval, and decision. Parts that have not run are absent. Exits non-zero on any mismatch.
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
RECORD = HERE / "faster-loading.json"
PLAN_PATH = HERE / "campaign-plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
RECORD_TYPE = "cachet.faster_loading.v1"
RESAMPLES, SEED = PLAN["bootstrap"]["resamples"], PLAN["bootstrap"]["seed"]
FULL, VANILLA = "full_prefill", "vanilla_prefill"
RULE, QUALITY = PLAN["adoption_rule"], PLAN["int8_quality_rule"]
RESIDENCIES = tuple(PLAN["amended_before_serving_runs"]["residency"])
LEVELS = tuple(str(level) for level in RULE["cells_concurrency"])
# Each change with the loader variant that adds it, in the plan's order.
CHANGES = (("blake3_chunk_digests", "blake3"), ("int8_payloads", "blake3_int8"), ("cold_read_check", "blake3_int8_fast_check"))
# The sets the int8 rule names: the 2,000 development examples together, and the NIAH prompts.
QUALITY_SETS = {"development": tuple(QUALITY["development_examples"]), "niah": ("niah",)}
EXAMPLES, REPEATS = PLAN["latency"]["examples"], PLAN["latency"]["repeats"]

# A timing cell is {example id: [[TTFT, time to completion], ...one pair per repeat]}.
Timings = Mapping[str, Sequence[Sequence[float]]]


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical({**record, "closed_record_sha256": ""}).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, 6)


def interval(values: list[float]) -> list[float]:
    values.sort()

    def percentile(fraction: float) -> float:
        position = fraction * (len(values) - 1)
        lower = int(position)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)

    return [_r(percentile(0.025)), _r(percentile(0.975))]


def median_ttft(jobs: Mapping[str, Timings]) -> float:
    return statistics.median(repeat[0] for cell in jobs.values() for repeats in cell.values() for repeat in repeats)


def ttft_ratio(old: Mapping[str, Timings], new: Mapping[str, Timings], label: str, *, resamples: int) -> dict[str, Any]:
    """Old median TTFT over new, above 1 where the new is faster; jobs are resampled, then examples within each."""

    out: dict[str, Any] = {"ratio": _r(median_ttft(old) / median_ttft(new))}
    if resamples:
        rng, names, draws = random.Random(f"{SEED}:{label}"), sorted(old), []
        for _ in range(resamples):
            before: list[float] = []
            after: list[float] = []
            for name in rng.choices(names, k=len(names)):
                for example in rng.choices(sorted(old[name]), k=len(old[name])):
                    before += [repeat[0] for repeat in old[name][example]]
                    after += [repeat[0] for repeat in new[name][example]]
            draws.append(statistics.median(before) / statistics.median(after))
        out["ci95"] = interval(draws)
    return out


def faster_enough(cells: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> bool | None:
    """The latency half of the adoption rule. None without intervals, unless a cell already fails it."""

    ratios = [cell["ratio"] for levels in cells.values() for cell in levels.values()]
    if any(ratio < 1 / (1 + RULE["max_slowdown"]) for ratio in ratios):
        return False
    candidates = [cells[residency][str(level)] for residency in cells for level in RULE["at_concurrency_any_of"]]
    large = [cell for cell in candidates if cell["ratio"] >= RULE["min_ttft_ratio"]]
    if not large:
        return False
    return None if "ci95" not in large[0] else any(cell["ci95"][0] > RULE["interval_above"] for cell in large)


def loader_statistics(loaders: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """Each change against the variant before it, and against today's loader."""

    def cells(variant: str, residency: str, level: str, arm: str = "cache") -> dict[str, Timings]:
        return {job: variants[variant][residency][level][arm] for job, variants in loaders.items()}

    def compare(old: str, new: str) -> dict[str, Any]:
        return {
            residency: {level: ttft_ratio(cells(old, residency, level), cells(new, residency, level), f"{old}:{new}:{residency}:{level}", resamples=resamples) for level in LEVELS}
            for residency in RESIDENCIES
        }

    order = ("today", *(variant for _, variant in CHANGES))
    out: dict[str, Any] = {"median_ttft_s": {
        residency: {level: {
            **{variant: _r(median_ttft(cells(variant, residency, level))) for variant in order},
            FULL: _r(statistics.median(median_ttft(cells(variant, residency, level, FULL)) for variant in order)),
        } for level in LEVELS} for residency in RESIDENCIES
    }}
    out["changes"] = {}
    for (change, variant), before in zip(CHANGES, order, strict=False):
        steps = compare(before, variant)
        out["changes"][change] = {"against": before, "ttft_ratio": steps, "faster_enough": faster_enough(steps)}
    out["against_today"] = {variant: compare("today", variant) for variant in order[2:]}
    return out


def host_memory_statistics(host: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """Every method from host memory against full prefill, and Vanilla KV against each other method."""

    methods = PLAN["latency"]["methods"]
    out: dict[str, Any] = {"median_ttft_s": {}, "full_prefill_over_method": {}, "vanilla_over_method": {}}
    for level in LEVELS:
        cells = {arm: {job: levels[level][arm] for job, levels in host.items()} for arm in (FULL, *methods)}
        out["median_ttft_s"][level] = {arm: _r(median_ttft(cell)) for arm, cell in cells.items()}
        out["full_prefill_over_method"][level] = {method: ttft_ratio(cells[FULL], cells[method], f"host:{FULL}:{method}:{level}", resamples=resamples) for method in methods}
        out["vanilla_over_method"][level] = {method: ttft_ratio(cells[VANILLA], cells[method], f"host:{VANILLA}:{method}:{level}", resamples=resamples) for method in methods if method != VANILLA}
    return out


def quality_statistics(quality: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """int8 minus bf16, paired by example, per dataset and over each set the rule names."""

    out: dict[str, Any] = {"methods": {}}
    for method, datasets in quality.items():
        entry: dict[str, Any] = {"datasets": {}, "sets": {}}
        differences = {name: [new - old for old, new in zip(cell["bfloat16"], cell["int8_scaled"], strict=True)] for name, cell in datasets.items()}
        for name, cell in datasets.items():
            entry["datasets"][name] = {"bfloat16": _r(statistics.fmean(cell["bfloat16"])), "int8_scaled": _r(statistics.fmean(cell["int8_scaled"])), "same_answers": cell["same_answers"]}
        for label, names in QUALITY_SETS.items():
            groups = {name: differences[name] for name in names if name in differences}
            if groups:
                entry["sets"][label] = mean_difference(groups, f"int8:{method}:{label}", resamples=resamples)
        out["methods"][method] = entry
    drops = [cell for entry in out["methods"].values() for cell in entry["sets"].values()]
    out["keeps_quality"] = None if any("ci95" not in cell for cell in drops) else all(cell["ci95"][0] >= -QUALITY["max_drop"] for cell in drops)
    return out


def mean_difference(groups: Mapping[str, Sequence[float]], label: str, *, resamples: int) -> dict[str, Any]:
    """The mean over every example, resampled within each dataset."""

    size = sum(map(len, groups.values()))
    out: dict[str, Any] = {"examples": size, "difference": _r(sum(map(sum, groups.values())) / size)}
    if resamples:
        rng = random.Random(f"{SEED}:{label}")
        out["ci95"] = interval([sum(sum(rng.choices(values, k=len(values))) for values in groups.values()) / size for _ in range(resamples)])
    return out


def decisions(derived: Mapping[str, Any]) -> dict[str, bool | None]:
    """Whether each change is adopted. int8 also needs its quality; None where a part is missing or undecided."""

    changes = derived["loaders"]["changes"]
    out: dict[str, bool | None] = {change: cell["faster_enough"] for change, cell in changes.items()}
    if out["int8_payloads"]:
        out["int8_payloads"] = derived["int8_quality"]["keeps_quality"] if "int8_quality" in derived else None
    return out


def derive(record: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part, function in (("loaders", loader_statistics), ("host_memory", host_memory_statistics), ("int8_quality", quality_statistics)):
        if part in record:
            out[part] = function(record[part], resamples=resamples)
    if "loaders" in out:
        out["adopted"] = decisions(out)
    return out


def structure_issues(record: Mapping[str, Any]) -> list[str]:
    issues = []

    def timed(cell: Any) -> bool:
        return len(cell) == EXAMPLES and all(len(repeats) == REPEATS and all(0 < ttft <= done for ttft, done in repeats) for repeats in cell.values())

    if "loaders" in record:
        jobs = record["loaders"]
        if sorted(f"{job}-16384.jsonl" for job in jobs) != sorted(PLAN["latency"]["change_jobs_inputs"]):
            issues.append("loaders: jobs differ from the plan")
        for job, variants in jobs.items():
            examples = {tuple(sorted(cell)) for by_residency in variants.values() for levels in by_residency.values() for arms in levels.values() for cell in arms.values()}
            if set(variants) != {"today", *(variant for _, variant in CHANGES)} or len(examples) != 1 or not all(
                set(by_residency) == set(RESIDENCIES) and all(set(levels) == set(LEVELS) and all(set(arms) == {FULL, "cache"} and all(map(timed, arms.values())) for arms in levels.values()) for levels in by_residency.values())
                for by_residency in variants.values()
            ):
                issues.append(f"loaders: {job} must time every variant, residency, and level on the same examples")
    if "host_memory" in record:
        jobs = record["host_memory"]
        if sorted(f"{job}-16384.jsonl" for job in jobs) != sorted(PLAN["latency"]["inputs_sha256"]):
            issues.append("host_memory: jobs differ from the plan")
        if not all(set(levels) == set(LEVELS) and all(set(arms) == {FULL, *PLAN["latency"]["methods"]} and all(map(timed, arms.values())) for arms in levels.values()) for levels in jobs.values()):
            issues.append("host_memory: every job must time every method and level")
    if "int8_quality" in record:
        quality, sizes = record["int8_quality"], {**QUALITY["development_examples"], "niah": QUALITY["new_niah_prompts"]}
        niah = set(PLAN["amended_before_serving_runs"]["niah_quality_methods"])
        for method in QUALITY["methods"]:
            wanted = {*QUALITY["development_examples"], *(("niah",) if method in niah else ())}
            if set(quality.get(method, {})) != wanted:
                issues.append(f"int8_quality: {method} must cover {', '.join(sorted(wanted))}")
        for method, datasets in quality.items():
            for name, cell in datasets.items():
                if not len(cell["bfloat16"]) == len(cell["int8_scaled"]) == len(set(cell["ids"])) == len(cell["ids"]) == sizes[name]:
                    issues.append(f"int8_quality: {method} must score every {name} example in both dtypes once")
    return issues


def without_bootstrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: without_bootstrap(item) for key, item in value.items() if key not in ("ci95", "faster_enough", "keeps_quality", "adopted")}
    return value


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if record.get("campaign_plan_sha256") != hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest():
        issues.append("campaign_plan_sha256 does not match campaign-plan.json")
    issues += structure_issues(record)
    if issues:
        return issues
    derived, stored = derive(record, resamples=RESAMPLES if bootstrap else 0), record["derived"]
    if not bootstrap:
        derived, stored = without_bootstrap(derived), without_bootstrap(stored)
    return [f"{key} differs from the values derived from the rows" for key in sorted(stored.keys() | derived.keys()) if canonical(stored.get(key)) != canonical(derived.get(key))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-bootstrap", action="store_true", help="check everything but the intervals and the decisions that need them")
    args = parser.parse_args(argv)
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    issues = verify(record, bootstrap=not args.skip_bootstrap)
    for issue in issues:
        print(f"FAIL: {issue}", file=sys.stderr)
    if not issues:
        print(f"OK: {record['closed_record_sha256']}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
