"""Recompute the Attuner reproduction record's statistics and its pre-registered decisions.

Usage:

    python benchmarks/appendix/attuner-upstream-reproduction/verify_attuner_reproduction.py

Checks the record's self-digest and campaign plan; that every evaluated dataset
holds one score per example for each method the plan evaluates, on the same
examples (PersonaMem-v2: the plan's fixed random subset); every mean, paired
difference, and run-hour total; the ``upstream_reproduction`` decision; and the
geometry rule for the next phase. Bootstrap intervals are checked unless
--skip-bootstrap is given. Exits non-zero on any mismatch.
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
RECORD = HERE / "attuner-upstream-reproduction.json"
PLAN = HERE / "campaign-plan.json"
RECORD_TYPE = "cachet.attuner_upstream_reproduction.v1"
ROUND = 4
# Each comparison is (dataset, treatment, reference): treatment − reference, paired by example.
COMPARISONS = (
    ("musique", "pic_attuner", "pic"),
    ("musique", "pic_attuner", "full"),
    ("musique", "position_oracle", "pic"),
    ("musique", "pic_pos_attuner", "pic_attuner"),
    ("personamem_v2", "pic_attuner", "pic"),
    ("personamem_v2", "pic_attuner", "full"),
    ("theoremqa", "pic_attuner", "pic"),
    ("theoremqa", "pic_attuner", "full"),
    ("champ", "pic_attuner", "pic"),
    ("champ", "pic_attuner", "full"),
    ("champ", "pic_pos_attuner", "pic_attuner"),
)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, ROUND)


def mean_percent(values: Sequence[float]) -> float:
    return 100.0 * sum(values) / len(values)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear interpolation between order statistics."""

    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def expected_methods(plan: Mapping[str, Any], dataset: str) -> list[str]:
    methods = list(plan["evaluation"]["methods"])
    if dataset in plan["evaluation"]["position_oracle_datasets"]:
        methods.append("position_oracle")
    if dataset in plan["geometry_rule"]["ablation_datasets"]:
        methods.append("pic_pos_attuner")
    return methods


def comparison(scores: Mapping[str, Any], dataset: str, treatment: str, reference: str, *, resamples: int, seed: int) -> dict[str, Any]:
    differences = [100.0 * (a - b) for a, b in zip(scores[dataset][treatment], scores[dataset][reference], strict=True)]
    out: dict[str, Any] = {"mean_difference": _r(sum(differences) / len(differences))}
    if resamples:
        rng = random.Random(f"{seed}:{dataset}:{treatment}:{reference}")
        size = len(differences)
        draws = [sum(rng.choices(differences, k=size)) / size for _ in range(resamples)]
        out["ci95"] = [_r(percentile(draws, 0.025)), _r(percentile(draws, 0.975))]
    return out


def derive(record: Mapping[str, Any], plan: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    scores = record["scores"]
    means = {
        dataset: {method: _r(mean_percent(scores[dataset][method])) for method in expected_methods(plan, dataset)}
        for dataset in plan["evaluation"]["datasets"]
    }
    comparisons = {
        f"{dataset}:{treatment}-{reference}": comparison(scores, dataset, treatment, reference, resamples=resamples, seed=seed)
        for dataset, treatment, reference in COMPARISONS
    }
    out: dict[str, Any] = {
        "means": means,
        "comparisons": comparisons,
        "run_hours": _r(sum(run["hours"] for run in record["runs"]) + record["diagnostic_hours"]),
    }
    targets = plan["paper_targets"]["values"]
    decision = plan["decision"]
    rule = plan["geometry_rule"]["pic_pos_adapter_musique_f1_at_least_pic_adapter_minus"]
    attuner = means["musique"]["pic_attuner"]
    criteria = {
        "musique_attuner_minus_pic_above_zero": None,
        "attuner_musique_within_tolerance": abs(attuner - targets["attuner"]["musique"]) <= decision["attuner_musique_f1_max_distance_from_paper"],
        "full_prefill_within_tolerance": all(
            abs(means[dataset]["full"] - targets["full"][dataset]) <= tolerance
            for dataset, tolerance in decision["full_prefill_max_distance_from_paper"].items()
        ),
    }
    if resamples:
        low = comparisons["musique:pic_attuner-pic"]["ci95"][0]
        criteria["musique_attuner_minus_pic_above_zero"] = low > decision["musique_attuner_minus_pic_interval_low_above"]
        out["upstream_reproduction"] = "reproduced" if all(criteria.values()) else "not_reproduced"
    out["criteria"] = criteria
    out["geometry"] = "true_positions" if means["musique"]["pic_pos_attuner"] >= attuner - rule else "local_positions"
    return out


def _strip_bootstrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: (None if key == "musique_attuner_minus_pic_above_zero" else _strip_bootstrap(item))
            for key, item in value.items()
            if key not in ("ci95", "upstream_reproduction")
        }
    return value


def _structure_issues(record: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    issues = []
    scores = record["scores"]
    if set(scores) != set(plan["evaluation"]["datasets"]):
        return ["scores must cover exactly the plan's datasets"]
    for dataset, count in plan["evaluation"]["datasets"].items():
        entry = scores[dataset]
        if len(entry["ids"]) != count or len(set(entry["ids"])) != count:
            issues.append(f"{dataset} must hold {count} distinct examples")
        methods = expected_methods(plan, dataset)
        if sorted(key for key in entry if key not in ("ids", "metric")) != sorted(methods):
            issues.append(f"{dataset} must hold exactly {methods}")
            continue
        for method in methods:
            values = entry[method]
            if len(values) != len(entry["ids"]) or any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in values):
                issues.append(f"{dataset} {method} must hold one score in [0, 1] per example")
    subset = record["data"]["personamem_subset"]
    ids = sorted(scores["personamem_v2"]["ids"])
    if hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest() != subset["ids_sha256"]:
        issues.append("PersonaMem-v2 examples differ from the recorded subset")
    return issues


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues: list[str] = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    plan_bytes = PLAN.read_bytes()
    if record["plan_sha256"] != hashlib.sha256(plan_bytes).hexdigest():
        issues.append("plan_sha256 does not match campaign-plan.json")
    plan = json.loads(plan_bytes.decode("utf-8"))
    issues += _structure_issues(record, plan)
    if issues:
        return issues
    derived = derive(record, plan, resamples=record["bootstrap"]["resamples"] if bootstrap else 0)
    stored = record["derived"]
    if not bootstrap:
        stored = _strip_bootstrap(stored)
        derived = _strip_bootstrap(derived)
    for key in derived:
        if canonical(stored.get(key)) != canonical(derived[key]):
            issues.append(f"derived {key} differs from the values recomputed from the record")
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
