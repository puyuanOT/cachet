"""Recompute the InfoFlow KV reproduction record's statistics and its pre-registered decision.

Usage:

    python benchmarks/appendix/infoflow-kv-upstream-reproduction/verify_infoflow_reproduction.py

Checks the record's self-digest and campaign plan; that every dataset holds one
F1 score per scored example for each arm, on the same examples in LongBench's
order; every mean and paired difference; the two criteria and the
``upstream_reproduction`` decision (with NarrativeQA excluded from the first
criterion when it ran truncated); the harness's median timings; and the
secondary runs' means and paired differences, including no sink token − sink
token. Bootstrap intervals are checked unless --skip-bootstrap is given. Exits
non-zero on any mismatch.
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
RECORD = HERE / "infoflow-kv-upstream-reproduction.json"
PLAN = HERE / "campaign-plan.json"
RECORD_TYPE = "cachet.infoflow_kv_upstream_reproduction.v1"
ARMS = ("baseline", "no_recompute", "guided_recompute_norm", "cacheblend")
DATASETS = ("2wikimqa", "hotpotqa", "musique", "narrativeqa")
NARRATIVEQA_MODES = ("untruncated", "truncated")
SECONDARY_VARIANTS = ("sink", "nosink")
# The timings the harness reports for each arm.
TIMING_FIELDS = {
    "baseline": ("ttft_ms",),
    "no_recompute": ("ttft_ms", "extraction_ms"),
    "guided_recompute_norm": ("ttft_ms", "extraction_ms", "scoring_ms", "recompute_ms", "recompute_positions"),
    "cacheblend": ("ttft_ms",),
}
ROUND = 4
# Each comparison is (treatment, reference): treatment − reference, paired by example.
COMPARISONS = (
    ("guided_recompute_norm", "no_recompute"),
    ("cacheblend", "no_recompute"),
    ("guided_recompute_norm", "cacheblend"),
    ("guided_recompute_norm", "baseline"),
)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, ROUND)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear interpolation between order statistics."""

    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def paired(treatment: Sequence[float], reference: Sequence[float], label: str, *, resamples: int, seed: int) -> dict[str, Any]:
    """Mean paired difference with a percentile bootstrap interval, seeded by the comparison's label."""

    differences = [a - b for a, b in zip(treatment, reference, strict=True)]
    out: dict[str, Any] = {"mean_difference": _r(sum(differences) / len(differences))}
    if resamples:
        rng = random.Random(f"{seed}:{label}")
        size = len(differences)
        draws = [sum(rng.choices(differences, k=size)) / size for _ in range(resamples)]
        out["ci95"] = [_r(percentile(draws, 0.025)), _r(percentile(draws, 0.975))]
    return out


def comparison(cell: Mapping[str, Any], dataset: str, treatment: str, reference: str, *, resamples: int, seed: int) -> dict[str, Any]:
    return paired(cell[treatment], cell[reference], f"{dataset}:{treatment}:{reference}", resamples=resamples, seed=seed)


def secondary_comparisons(secondary: Mapping[str, Any], *, resamples: int, seed: int) -> dict[str, Any]:
    """The primary comparisons within each variant, and each arm without the sink token against with it."""

    out = {
        f"{variant}:{dataset}:{treatment}-{reference}": paired(
            secondary[variant][dataset][treatment], secondary[variant][dataset][reference],
            f"{variant}:{dataset}:{treatment}:{reference}", resamples=resamples, seed=seed)
        for variant in SECONDARY_VARIANTS
        for dataset in DATASETS
        for treatment, reference in COMPARISONS
    }
    for dataset in DATASETS:
        for arm in ARMS:
            out[f"nosink-sink:{dataset}:{arm}"] = paired(
                secondary["nosink"][dataset][arm], secondary["sink"][dataset][arm], f"nosink-sink:{dataset}:{arm}", resamples=resamples, seed=seed)
    return out


def derive(record: Mapping[str, Any], plan: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    scores = record["scores"]
    means = {dataset: {arm: _r(sum(scores[dataset][arm]) / len(scores[dataset][arm])) for arm in ARMS} for dataset in DATASETS}
    comparisons = {
        f"{dataset}:{treatment}-{reference}": comparison(scores[dataset], dataset, treatment, reference, resamples=resamples, seed=seed)
        for dataset in DATASETS
        for treatment, reference in COMPARISONS
    }
    paper = plan["paper_table3_passage_split"]
    decision = plan["decision"]
    counted = [d for d in DATASETS if not (d == "narrativeqa" and record["narrativeqa_mode"] == "truncated")]
    within = {
        dataset: abs(means[dataset]["guided_recompute_norm"] - paper["guided_recompute_norm"][dataset]) <= decision["tolerance_f1"]
        for dataset in DATASETS
    }
    required = decision["min_datasets_within_tolerance"] if len(counted) == len(DATASETS) else len(counted)
    criteria: dict[str, Any] = {
        "within_tolerance": within,
        "counted_datasets": counted,
        "required_within_tolerance": required,
        "infoflow_matches_the_paper": sum(within[dataset] for dataset in counted) >= required,
        "infoflow_beats_no_recompute": None,
    }
    out: dict[str, Any] = {
        "means": means,
        "differences_from_paper": {
            dataset: {arm: _r(means[dataset][arm] - paper[arm][dataset]) for arm in ARMS} for dataset in DATASETS
        },
        "comparisons": comparisons,
        "secondary_means": {
            variant: {dataset: {arm: _r(sum(cell[arm]) / len(cell[arm])) for arm in ARMS} for dataset, cell in runs.items()}
            for variant, runs in record["secondary"].items()
        },
        "secondary_comparisons": secondary_comparisons(record["secondary"], resamples=resamples, seed=seed),
        "median_timings": {
            dataset: {arm: {field: _r(statistics.median(values)) for field, values in arms[arm].items()} for arm in ARMS}
            for dataset, arms in record["timings"].items()
        },
        "run_hours": _r(sum(run["hours"] for run in record["runs"]) + record["diagnostic_hours"]),
    }
    if resamples:
        criteria["infoflow_beats_no_recompute"] = all(
            comparisons[f"{dataset}:guided_recompute_norm-no_recompute"]["ci95"][0] > 0
            for dataset in decision["beats_no_recompute_datasets"]
        )
        out["upstream_reproduction"] = (
            "reproduced" if criteria["infoflow_matches_the_paper"] and criteria["infoflow_beats_no_recompute"] else "not_reproduced"
        )
    out["criteria"] = criteria
    return out


def _strip_bootstrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: (None if key == "infoflow_beats_no_recompute" else _strip_bootstrap(item))
            for key, item in value.items()
            if key not in ("ci95", "upstream_reproduction")
        }
    return value


def _structure_issues(record: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    issues = []
    if record.get("narrativeqa_mode") not in NARRATIVEQA_MODES:
        issues.append(f"narrativeqa_mode must be one of {NARRATIVEQA_MODES}")
    if set(record["secondary"]) != set(SECONDARY_VARIANTS):
        return [*issues, f"secondary must hold exactly {SECONDARY_VARIANTS}"]
    expected = plan["data"]["scored_examples"]
    for group, runs in (("scores", {"primary": record["scores"]}), *(("secondary", {k: v}) for k, v in record["secondary"].items())):
        for name, cells in runs.items():
            if set(cells) != set(DATASETS):
                issues.append(f"{group}/{name} must cover exactly {DATASETS}")
                continue
            for dataset, cell in cells.items():
                ids = cell["ids"]
                if len(ids) != expected or len(set(ids)) != expected:
                    issues.append(f"{group}/{name}/{dataset} must hold {expected} distinct examples")
                if any(len(cell[arm]) != len(ids) for arm in ARMS):
                    issues.append(f"{group}/{name}/{dataset} must score every example in every arm")
    if set(record["timings"]) != set(DATASETS):
        return [*issues, f"timings must cover exactly {DATASETS}"]
    for dataset, arms in record["timings"].items():
        if any(set(arms[arm]) != set(TIMING_FIELDS[arm]) or any(len(v) != expected for v in arms[arm].values()) for arm in ARMS):
            issues.append(f"{dataset}: timings must hold each arm's fields for every example")
    if issues:
        return issues
    for dataset in DATASETS:
        if any(record["secondary"][variant][dataset]["ids"] != record["scores"][dataset]["ids"] for variant in record["secondary"]):
            issues.append(f"{dataset}: secondary runs must score the primary run's examples in the same order")
    return issues


def verify(record: Mapping[str, Any], *, bootstrap: bool = True, plan_path: Path = PLAN) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if record.get("campaign_plan_sha256") != hashlib.sha256(plan_path.read_bytes()).hexdigest():
        issues.append("campaign_plan_sha256 does not match campaign-plan.json")
    structure = _structure_issues(record, plan)
    if structure:
        return issues + structure
    resamples = record["bootstrap"]["resamples"] if bootstrap else 0
    derived = derive(record, plan, resamples=resamples)
    stored = record["derived"]
    if not bootstrap:
        derived, stored = _strip_bootstrap(derived), _strip_bootstrap(stored)
    for key in derived:
        if canonical(stored.get(key)) != canonical(derived[key]):
            issues.append(f"derived.{key} differs from the values recomputed from the scores")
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
        print(f"OK: {record['derived']['upstream_reproduction']} ({record['closed_record_sha256']})")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
