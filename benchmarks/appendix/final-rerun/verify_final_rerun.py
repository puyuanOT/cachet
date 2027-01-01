"""Recompute the final rerun's results from its two evidence records, by the previous comparison's own rules.

    python benchmarks/appendix/final-rerun/verify_final_rerun.py [--skip-bootstrap]

Statistics, tests, and verdicts are ``final-method-comparison/verify_final_comparison.py``'s functions,
given this run's plan, arms, and seed. What is new here: each latency job has a pass from local disk and
one from host memory, and every arm is set beside its predecessor in the previous comparison, paired by
example. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "campaign-plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
PREVIOUS = HERE.parent / PLAN["previous"]["folder"]
QUALITY_RECORD, LATENCY_RECORD = HERE / "quality.json", HERE / "latency.json"
QUALITY_TYPE, LATENCY_TYPE = "cachet.final_rerun.quality.v1", "cachet.final_rerun.latency.v1"
METHODS = ("vanilla_prefill", "kv_packet", "attuner", "infoflow_kv", "infoflow_kv_25")
RECOMPUTING = ("infoflow_kv", "infoflow_kv_25")
RESIDENCIES = ("cold", "resident")


def previous_rules() -> ModuleType:
    """A private copy of the previous verifier that reads this run's plan and arms."""

    spec = importlib.util.spec_from_file_location("final_rerun_rules", PREVIOUS / PLAN["previous"]["verifier"])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PLAN, module.PLAN_PATH, module.METHODS, module.ARMS = PLAN, PLAN_PATH, METHODS, (module.FULL, *METHODS)  # type: ignore[attr-defined]
    module.RESAMPLES, module.SEED = PLAN["bootstrap"]["resamples"], PLAN["bootstrap"]["seed"]  # type: ignore[attr-defined]
    module.EXAMPLES_PER_JOB, module.REPEATS = PLAN["latency"]["examples"], PLAN["latency"]["repeats"]  # type: ignore[attr-defined]
    return module


RULES = previous_rules()
OLD_ARMS = ("full_prefill", "vanilla_prefill", "kv_packet", "attuner", "infoflow_kv", "cacheblend")


def previous_record(name: str) -> dict[str, Any]:
    data = (PREVIOUS / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PLAN["previous"]["records_sha256"][name]:
        raise SystemExit(f"{PREVIOUS.name}/{name} is not the record this run is registered against")
    return json.loads(data)


def against_previous(record: Mapping[str, Any], before: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """Each arm's primary score minus its predecessor's on the same examples."""

    out: dict[str, Any] = {}
    for dataset, cell in record["datasets"].items():
        old = {row[0]: row[2] for row in before["datasets"][dataset]["rows"]}
        arms = [arm for arm in RULES.ARMS if arm == RULES.FULL or arm in RULES.methods_of(dataset)]
        columns = [(RULES.ARMS.index(arm), OLD_ARMS.index(PLAN["previous"]["arm_before"][arm])) for arm in arms]
        changes = [tuple(row[2][new][RULES.SCORE] - old[row[0]][was][RULES.SCORE] for new, was in columns) for row in cell["rows"]]
        size = len(changes)
        entry = {
            arm: {"against": PLAN["previous"]["arm_before"][arm], "difference": RULES._r(sum(change[i] for change in changes) / size), "changed_examples": sum(1 for change in changes if change[i])}
            for i, arm in enumerate(arms)
        }
        if resamples:
            rng = random.Random(f"{RULES.SEED}:previous:{dataset}")
            draws: list[list[float]] = [[] for _ in arms]
            for _ in range(resamples):
                counts = Counter(rng.choices(changes, k=size)).items()
                for i, values in enumerate(draws):
                    values.append(sum(change[i] * count for change, count in counts) / size)
            for arm, values in zip(arms, draws, strict=True):
                entry[arm]["ci95"] = RULES._interval(values)
        out[dataset] = entry
    return out


def derive_quality(record: Mapping[str, Any], before: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    datasets = {dataset: RULES.quality_statistics(record["datasets"][dataset]["rows"], dataset, resamples=resamples) for dataset in RULES.PRIMARY}
    RULES.add_pairwise_verdicts(datasets)
    datasets["niah"]["by_length"] = RULES.niah_by_length(record["datasets"]["niah"]["rows"], record["datasets"]["niah"]["niah_cells"])
    return {
        "datasets": datasets, "minus_previous": against_previous(record, before, resamples=resamples),
        "gpu_hours": RULES._r(sum(attempt["gpu_hours"] for job in record["jobs"] for attempt in job["attempts"])),
    }


def quality_issues(record: Mapping[str, Any]) -> list[str]:
    issues = RULES.quality_issues(record)
    for chunk, job in zip(PLAN["quality"]["chunks"], record["jobs"], strict=False):
        if job["request_errors"]:
            issues.append(f"{chunk['chunk_id']}: full prefill had request errors")
        for method, entry in job["methods"].items():
            loads = entry["loads"]
            whole = entry["loads_covering_whole_blocks"] if method in RECOMPUTING else entry["loads_covering_whole_prefix"] if method in ("attuner", "kv_packet") else entry["loads_covering_whole_blocks"]
            if (
                entry["gate_ok"] is not True or entry["request_errors"] or entry["cold_attested_requests"] != chunk["examples"] or not loads == whole >= chunk["examples"]
                or entry["recomputations"] != (loads if method in RECOMPUTING else 0)
            ):
                issues.append(f"{chunk['chunk_id']}: {method}'s gate, loads, or recomputations are incomplete")
    return issues


def one_residency(record: Mapping[str, Any], residency: str) -> dict[str, Any]:
    """One residency's twelve passes in the previous record's shape, whose load check reads ``cold_attested_requests``."""

    attested = f"{residency}_attested_requests"
    return {"jobs": [
        {
            **{key: job[key] for key in ("job_id", "dataset", "context_tokens", "input_sha256", "cache_methods")}, "attempts": job["attempts"] if residency == "cold" else [],
            "levels": {
                level: {"rows": cell["rows"], "methods": {method: {**entry, "cold_attested_requests": entry[attested]} for method, entry in cell["methods"].items()}}
                for level, cell in job["passes"][residency].items()
            },
        }
        for job in record["jobs"]
    ]}


def latency_issues(record: Mapping[str, Any]) -> list[str]:
    issues = []
    for residency in RESIDENCIES:
        if any(residency not in job["passes"] for job in record["jobs"]):
            issues.append(f"every latency job needs its {residency} pass")
            continue
        view = one_residency(record, residency)
        issues += [f"{residency}: {issue}" for issue in RULES.latency_issues(view)]
        issues += [
            f"{residency}: {job['job_id']} at concurrency {level}: infoflow_kv_25 did not recompute once per load"
            for job in view["jobs"] for level, cell in job["levels"].items()
            if cell["methods"]["infoflow_kv_25"]["recomputations"] != cell["methods"]["infoflow_kv_25"]["loads"]
        ]
    return issues


def derive_latency(record: Mapping[str, Any], before: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    out: dict[str, Any] = {residency: RULES.derive_latency(one_residency(record, residency), resamples=resamples) for residency in RESIDENCIES}
    out["gpu_hours"] = out["cold"].pop("gpu_hours")
    del out["resident"]["gpu_hours"]
    # Medians from other nodes and another day, so this is side by side without an interval.
    out["median_ttft_s_before_and_now"] = {
        cell: {arm: [before["derived"]["cells"][cell]["median_ttft_s"][PLAN["previous"]["arm_before"][arm]], values["median_ttft_s"][arm]] for arm in RULES.ARMS}
        for cell, values in out["cold"]["cells"].items()
    }
    return out


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    kind = record.get("record_type")
    if kind not in (QUALITY_TYPE, LATENCY_TYPE):
        return ["unknown record_type"]
    quality = kind == QUALITY_TYPE
    issues = RULES._envelope_issues(record, kind) or (quality_issues if quality else latency_issues)(record)
    if issues:
        return issues
    derive, before = (derive_quality, previous_record("quality.json")) if quality else (derive_latency, previous_record("latency.json"))
    return RULES._derived_issues(record, derive(record, before, resamples=RULES.RESAMPLES if bootstrap else 0), bootstrap=bootstrap)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-bootstrap", action="store_true", help="check everything but the intervals and the verdicts that need them")
    args = parser.parse_args(argv)
    failed = False
    for path in (QUALITY_RECORD, LATENCY_RECORD):
        record = json.loads(path.read_text(encoding="utf-8"))
        issues = verify(record, bootstrap=not args.skip_bootstrap)
        for issue in issues:
            print(f"FAIL: {path.name}: {issue}", file=sys.stderr)
        if not issues:
            print(f"OK: {path.name} {record['closed_record_sha256']}")
        failed = failed or bool(issues)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
