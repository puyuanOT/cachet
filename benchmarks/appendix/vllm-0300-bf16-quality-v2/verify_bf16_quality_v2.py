"""Recompute the BF16 Quality v2 paired record and KV Packet's publication decision.

Usage:

    python benchmarks/appendix/vllm-0300-bf16-quality-v2/verify_bf16_quality_v2.py

Checks the record's self-digest and campaign plan; that it cites both sealed
Quality v2 reports by file and closed-record digest; that its jobs are the
plan's 92 and its rows hold every protocol example once, in plan order; that
each arm's mean scores in the rows equal its sealed report's; every paired
difference, latency, load, NIAH, and job statistic; the comparison with the
sealed 4-bit report; and the four pre-registered publication criteria. The
paired bootstrap (a few minutes) runs unless --skip-bootstrap is given. Exits
non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
RECORD = HERE / "kv-packet-vanilla-paired.json"
PLAN = HERE / "campaign-plan.json"
SEALED_4BIT = BENCHMARKS / "appendix" / "vllm-0300-quality-v2" / "quality-v2-report.json"
RECORD_TYPE = "cachet.kv_packet.bf16_quality_v2_paired.v1"
REPORTS = {"kv_packet": "quality-v2-report-kv-packet.json", "vanilla": "quality-v2-report-vanilla.json"}
REPORT_REGIONS = {
    "kv_packet": "cachet:vllm-0300-bf16-quality-v2:kv-packet",
    "vanilla": "cachet:vllm-0300-bf16-quality-v2:vanilla",
}
DATASETS = ("hotpotqa", "musique", "niah", "biography")
EXAMPLES = {"hotpotqa": 7405, "musique": 2417, "niah": 1000, "biography": 2000}
PRIMARY = {"hotpotqa": "exact_match", "musique": "answer_em", "niah": "accuracy", "biography": "exact_match"}
SECONDARY = {"hotpotqa": "f1", "musique": "answer_f1"}
METHODS = ("kv_packet", "vanilla")
# Each chunk has two jobs, each serving baseline prefill and one cache arm.
ARMS = ("baseline_vanilla_job", "vanilla", "baseline_kv_packet_job", "kv_packet")
CACHE_ARMS = {"vanilla": "baseline_vanilla_job", "kv_packet": "baseline_kv_packet_job"}
REPORT_ARMS = {
    "baseline_vanilla_job": ("vanilla", "baseline"),
    "vanilla": ("vanilla", "cached"),
    "baseline_kv_packet_job": ("kv_packet", "baseline"),
    "kv_packet": ("kv_packet", "cached"),
}
WARMUPS = 1
BLOCK_TOKENS = 16
KV_PACKET_SLOTS_PER_DOCUMENT = 16
ROUND = 6
# A row is [example_id, documents, arm entries in ARMS order, baseline outputs
# identical (1 or 0), [[loaded end, handoff tokens] of the Vanilla load, the same
# of the KV Packet load]]. An arm entry is [primary score, TTFT s, time to
# completion s], then the secondary score on HotpotQA and MuSiQue.
SCORE, TTFT, TTC, SECOND = range(4)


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


def _column(rows: Sequence[Sequence[Any]], arm: str, field: int) -> list[float]:
    position = ARMS.index(arm)
    return [float(row[2][position][field]) for row in rows]


def _length(cell: str) -> str:
    return cell.split("-depth-")[0]


def dataset_statistics(rows: Sequence[Sequence[Any]], dataset: str, *, resamples: int, seed: int) -> dict[str, Any]:
    """Arm means, cross-run paired differences, and latency, with percentile bootstrap intervals."""

    size = len(rows)
    scores = {arm: _column(rows, arm, SCORE) for arm in ARMS}
    ttft = {arm: _column(rows, arm, TTFT) for arm in ARMS}
    ttc = {arm: _column(rows, arm, TTC) for arm in ARMS}
    differences: dict[str, tuple[list[float], list[float]]] = {
        "kv_packet_minus_vanilla": (scores["kv_packet"], scores["vanilla"]),
        "baseline_kv_packet_job_minus_baseline_vanilla_job": (scores["baseline_kv_packet_job"], scores["baseline_vanilla_job"]),
    }
    out: dict[str, Any] = {"means": {arm: _r(sum(values) / size) for arm, values in scores.items()}}
    if dataset in SECONDARY:
        second = {arm: _column(rows, arm, SECOND) for arm in ARMS}
        out["secondary_means"] = {arm: _r(sum(values) / size) for arm, values in second.items()}
        differences["kv_packet_minus_vanilla_secondary"] = (second["kv_packet"], second["vanilla"])
    out["differences"] = {name: {"point": _r((sum(left) - sum(right)) / size)} for name, (left, right) in differences.items()}
    out["latency"] = {
        "median_ttft_s": {arm: _r(statistics.median(values)) for arm, values in ttft.items()},
        "median_time_to_completion_s": {arm: _r(statistics.median(values)) for arm, values in ttc.items()},
        "ttft_speedup": {
            arm: {"point": _r(statistics.median(ttft[baseline]) / statistics.median(ttft[arm]))}
            for arm, baseline in CACHE_ARMS.items()
        },
    }
    if resamples:
        rng = random.Random(f"{seed}:{dataset}")
        population = range(size)
        draws: dict[str, list[float]] = {key: [] for key in (*differences, *CACHE_ARMS)}
        for _ in range(resamples):
            indices = rng.choices(population, k=size)
            for name, (left, right) in differences.items():
                draws[name].append((sum(map(left.__getitem__, indices)) - sum(map(right.__getitem__, indices))) / size)
            for arm, baseline in CACHE_ARMS.items():
                draws[arm].append(
                    statistics.median(map(ttft[baseline].__getitem__, indices))
                    / statistics.median(map(ttft[arm].__getitem__, indices))
                )
        for name in differences:
            out["differences"][name]["ci95"] = _interval(draws[name])
        for arm in CACHE_ARMS:
            out["latency"]["ttft_speedup"][arm]["ci95"] = _interval(draws[arm])
    return out


def load_statistics(rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Cached tokens per load for each cache arm, and KV Packet's slots per example."""

    out: dict[str, Any] = {}
    for position, arm in enumerate(("vanilla", "kv_packet")):
        loads = [row[4][position] for row in rows]
        out[arm] = {
            "mean_handoff_tokens": _r(sum(total for _, total in loads) / len(loads)),
            "mean_loaded_tokens": _r(sum(end for end, _ in loads) / len(loads)),
            "loads_covering_whole_prefix": sum(1 for end, total in loads if end == total),
            "loads_covering_every_full_block": sum(1 for end, total in loads if end == total // BLOCK_TOKENS * BLOCK_TOKENS),
        }
    out["kv_packet"]["mean_slots"] = _r(KV_PACKET_SLOTS_PER_DOCUMENT * sum(row[1] for row in rows) / len(rows))
    out["kv_packet"]["handoffs_exceeding_vanilla_by_their_slots"] = sum(
        1 for row in rows if row[4][1][1] - row[4][0][1] == KV_PACKET_SLOTS_PER_DOCUMENT * row[1]
    )
    return out


def niah_by_length(rows: Sequence[Sequence[Any]], cells: Sequence[str]) -> dict[str, Any]:
    """Accuracy, median TTFT, and TTFT speedup per arm in each NIAH context length."""

    grouped: dict[str, list[Sequence[Any]]] = {}
    for row, cell in zip(rows, cells, strict=True):
        grouped.setdefault(_length(cell), []).append(row)
    out = {}
    for length, group in sorted(grouped.items(), key=lambda item: int(item[0].split("-")[1].rstrip("k"))):
        ttft = {arm: statistics.median(_column(group, arm, TTFT)) for arm in ARMS}
        out[length] = {
            "examples": len(group),
            "accuracy": {arm: _r(sum(_column(group, arm, SCORE)) / len(group)) for arm in ARMS},
            "median_ttft_s": {arm: _r(value) for arm, value in ttft.items()},
            "ttft_speedup": {arm: _r(ttft[baseline] / ttft[arm]) for arm, baseline in CACHE_ARMS.items()},
        }
    return out


def jobs_summary(jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in METHODS:
        mine = [job for job in jobs if job["method"] == method]
        attempts = [attempt for job in mine for attempt in job["attempts"]]
        out[method] = {
            "jobs": len(mine),
            "attempts": len(attempts),
            "capacity_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "capacity"),
            "failed_attempts": sum(1 for attempt in attempts if attempt["outcome"] == "failed"),
            "cluster_hours": _r(sum(attempt["cluster_hours"] for attempt in attempts)),
        }
    out["cluster_hours"] = _r(sum(out[method]["cluster_hours"] for method in METHODS))
    return out


def sealed_4bit_comparison(reports: Mapping[str, Mapping[str, Any]], sealed: Mapping[str, Any]) -> dict[str, Any]:
    """Each dataset's primary metric in both BF16 reports and the sealed 4-bit, fp8_e5m2 report."""

    out = {}
    for dataset in DATASETS:
        metric = PRIMARY[dataset]
        value = {method: reports[method]["summaries"][dataset]["metrics"][metric] for method in METHODS}
        old = sealed["summaries"][dataset]["metrics"][metric]
        out[dataset] = {
            "metric": metric,
            "bf16_baseline_vanilla_job": _r(value["vanilla"]["baseline"]),
            "bf16_vanilla": _r(value["vanilla"]["cached"]),
            "bf16_baseline_kv_packet_job": _r(value["kv_packet"]["baseline"]),
            "bf16_kv_packet": _r(value["kv_packet"]["cached"]),
            "q4_fp8_baseline": _r(old["baseline"]),
            "q4_fp8_vanilla": _r(old["cached"]),
        }
    return out


def _sealed_records_module() -> Any:
    spec = importlib.util.spec_from_file_location("verify_sealed_records", BENCHMARKS / "verify_sealed_records.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load verify_sealed_records.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kv_packet_report_sealed(report_bytes: bytes) -> bool:
    """Whether verify_sealed_records.py pins the KV Packet report and its README region, and passes."""

    sealed = _sealed_records_module()
    path = f"appendix/{HERE.name}/{REPORTS['kv_packet']}"
    pinned = sealed.SEALED_RECORDS.get(path)
    return (
        pinned is not None
        and pinned[1] == hashlib.sha256(report_bytes).hexdigest()
        and REPORT_REGIONS["kv_packet"] in sealed.GOVERNED_REGIONS
        and sealed.verify() == []
    )


def decision(record: Mapping[str, Any], reports: Mapping[str, Mapping[str, Any]], *, sealed: bool) -> dict[str, Any]:
    """The pre-registered criteria for KV Packet's publication_evidence."""

    plan_chunks = len(json.loads(PLAN.read_text(encoding="utf-8"))["chunks"])
    jobs = [job for job in record["jobs"] if job["method"] == "kv_packet"]
    gate = len(jobs) == plan_chunks and all(
        job["plan_ok"] is True and job["gate_ok"] is True and job["cold_attested_requests"] == job["examples"] for job in jobs
    )
    summaries = reports["kv_packet"]["summaries"]
    complete = all(
        summaries[dataset]["pairs"] == EXAMPLES[dataset] and summaries[dataset]["errors"] == {"baseline": 0, "cached": 0}
        for dataset in DATASETS
    ) and all(len(record["datasets"][dataset]["rows"]) == EXAMPLES[dataset] for dataset in DATASETS)
    whole_prefix = len(jobs) == plan_chunks and all(
        job["loads"] == job["examples"] + WARMUPS and job["loads_covering_whole_prefix"] == job["loads"] for job in jobs
    )
    criteria = {
        "every_kv_packet_job_passed_the_gate": gate,
        "both_kv_packet_run_arms_scored_every_example": complete,
        "every_kv_packet_load_covered_its_prefix": whole_prefix,
        "kv_packet_report_sealed": sealed,
    }
    return {"criteria": criteria, "publication_evidence": "passed" if all(criteria.values()) else "failed"}


def derive(
    record: Mapping[str, Any],
    reports: Mapping[str, Mapping[str, Any]],
    sealed_4bit: Mapping[str, Any],
    *,
    resamples: int,
    sealed: bool,
) -> dict[str, Any]:
    seed = record["bootstrap"]["seed"]
    datasets: dict[str, Any] = {}
    for dataset in DATASETS:
        cell = record["datasets"][dataset]
        rows = cell["rows"]
        derived = {
            **dataset_statistics(rows, dataset, resamples=resamples, seed=seed),
            "loads": load_statistics(rows),
            "baseline_agreement": {"identical_outputs": sum(row[3] for row in rows), "of": len(rows)},
        }
        if dataset == "niah":
            derived["niah_by_length"] = niah_by_length(rows, cell["niah_cells"])
        datasets[dataset] = derived
    return {
        "datasets": datasets,
        "jobs_summary": jobs_summary(record["jobs"]),
        "sealed_4bit_comparison": sealed_4bit_comparison(reports, sealed_4bit),
        "decision": decision(record, reports, sealed=sealed),
    }


def _strip_intervals(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip_intervals(item) for key, item in value.items() if key != "ci95"}
    return value


def _structure_issues(record: Mapping[str, Any], plan: Mapping[str, Any]) -> list[str]:
    issues = []
    expected_jobs = {(method, chunk["chunk_id"]): chunk for chunk in plan["chunks"] for method in METHODS}
    jobs = {(job["method"], job["chunk_id"]): job for job in record["jobs"]}
    if len(jobs) != len(record["jobs"]) or set(jobs) != set(expected_jobs):
        issues.append("jobs must be one per cache method and plan chunk")
    elif any(job["dataset"] != expected_jobs[key]["dataset"] or job["examples"] != expected_jobs[key]["examples"] for key, job in jobs.items()):
        issues.append("a job's dataset or example count differs from its plan chunk")
    for dataset in DATASETS:
        cell = record["datasets"][dataset]
        rows = cell["rows"]
        chunks = [chunk for chunk in plan["chunks"] if chunk["dataset"] == dataset]
        if len(rows) != EXAMPLES[dataset] or sum(chunk["examples"] for chunk in chunks) != len(rows):
            issues.append(f"{dataset}: rows must hold the {EXAMPLES[dataset]} protocol examples")
        if len({row[0] for row in rows}) != len(rows):
            issues.append(f"{dataset}: an example appears more than once")
        width = 4 if dataset in SECONDARY else 3
        if any(len(row) != 5 or len(row[2]) != len(ARMS) or any(len(entry) != width for entry in row[2]) for row in rows):
            issues.append(f"{dataset}: rows have the wrong shape")
        if dataset == "niah":
            cells = cell["niah_cells"]
            owners = [chunk["chunk_id"] for chunk in chunks for _ in range(chunk["examples"])]
            if len(cells) != len(rows) or any(not owner.startswith(cell_id) for owner, cell_id in zip(owners, cells, strict=False)):
                issues.append("niah: each row's grid cell must be its plan chunk's")
    return issues


def _report_issues(record: Mapping[str, Any], reports: Mapping[str, Mapping[str, Any]], raw: Mapping[str, bytes]) -> list[str]:
    issues = []
    for method in METHODS:
        cited = record["reports"][method]
        report = reports[method]
        if cited["file"] != REPORTS[method] or cited["file_sha256"] != hashlib.sha256(raw[method]).hexdigest():
            issues.append(f"{method} report file differs from the one the record cites")
        if cited["closed_record_sha256"] != report["closed_record_sha256"] or closed_sha256(report) != report["closed_record_sha256"]:
            issues.append(f"{method} report closed_record_sha256 differs or does not recompute")
        if report["execution"].get("cached_arm_id") != f"document_kv_cache:{'vanilla_prefill' if method == 'vanilla' else method}":
            issues.append(f"{method} report names another cached arm")
        if report["execution"]["plan_sha256"] != record["plan_sha256"]:
            issues.append(f"{method} report cites another campaign plan")
    for dataset in DATASETS:
        rows = record["datasets"][dataset]["rows"]
        for arm, (method, side) in REPORT_ARMS.items():
            metrics = reports[method]["summaries"][dataset]["metrics"]
            if abs(sum(_column(rows, arm, SCORE)) / len(rows) - metrics[PRIMARY[dataset]][side]) > 1e-9:
                issues.append(f"{dataset}: {arm} primary scores differ from the {method} report")
            if dataset in SECONDARY and abs(sum(_column(rows, arm, SECOND)) / len(rows) - metrics[SECONDARY[dataset]][side]) > 1e-4:
                issues.append(f"{dataset}: {arm} secondary scores differ from the {method} report")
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
    raw = {method: (HERE / REPORTS[method]).read_bytes() for method in METHODS}
    reports = {method: json.loads(raw[method].decode("utf-8")) for method in METHODS}
    issues += _structure_issues(record, json.loads(plan_bytes.decode("utf-8")))
    issues += _report_issues(record, reports, raw)
    if issues:
        return issues
    sealed_4bit = json.loads(SEALED_4BIT.read_text(encoding="utf-8"))
    resamples = record["bootstrap"]["resamples"] if bootstrap else 0
    derived = derive(record, reports, sealed_4bit, resamples=resamples, sealed=kv_packet_report_sealed(raw["kv_packet"]))
    stored: dict[str, Any] = {key: record[key] for key in ("jobs_summary", "sealed_4bit_comparison", "decision")}
    stored["datasets"] = {dataset: record["datasets"][dataset]["derived"] for dataset in DATASETS}
    if not bootstrap:
        derived["datasets"] = _strip_intervals(derived["datasets"])
        stored["datasets"] = _strip_intervals(stored["datasets"])
    for key in derived:
        if canonical(stored[key]) != canonical(derived[key]):
            issues.append(f"{key} differs from the values derived from the record")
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
