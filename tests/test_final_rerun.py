"""Tests of the final rerun's plan and verifier, on the final comparison's own rows reshaped to this run's plan."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from document_kv_cache.artifact_identity import method_config_digest
from document_kv_cache.selective_recompute import INFOFLOW_KV_RATIOS, selective_recompute_method_config

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "final-rerun"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))
BEFORE = json.loads((APPENDIX / "final-method-comparison" / "campaign-plan.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def verifier():
    spec = importlib.util.spec_from_file_location("verify_final_rerun", EVIDENCE_DIR / "verify_final_rerun.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def previous(verifier):
    return {name: verifier.previous_record(f"{name}.json") for name in ("quality", "latency")}


def test_the_plan_reruns_the_final_comparisons_jobs_with_the_versions_that_were_picked():
    def key(items, *names):
        return [{name: item[name] for name in names} for item in items]

    assert key(PLAN["quality"]["chunks"], "chunk_id", "examples", "input_sha256", "source_sha256") == key(BEFORE["quality"]["chunks"], "chunk_id", "examples", "input_sha256", "source_sha256")
    assert key(PLAN["latency"]["jobs"], "job_id", "input_sha256", "request_parallelism", "attuner_checkpoint") == key(BEFORE["latency"]["jobs"], "job_id", "input_sha256", "request_parallelism", "attuner_checkpoint")
    methods = {"vanilla_prefill", "kv_packet", "attuner", "infoflow_kv", "infoflow_kv_25"}
    for chunk in PLAN["quality"]["chunks"]:
        assert set(chunk["cache_methods"]) == (methods if chunk["dataset"] in ("hotpotqa", "musique") else {"vanilla_prefill", "kv_packet"})
    assert all(set(job["cache_methods"]) == methods for job in PLAN["latency"]["jobs"])
    assert sorted(job["passes"][0] for job in PLAN["latency"]["jobs"]) == ["cold"] * 6 + ["resident"] * 6
    assert {name: PLAN["methods"][name]["recompute_ratio"] for name in ("infoflow_kv", "infoflow_kv_25")} == {method.value: ratio for method, ratio in INFOFLOW_KV_RATIOS.items() if ratio <= 0.25}

    better = json.loads((APPENDIX / "better-quality" / "better-quality.json").read_text(encoding="utf-8"))
    picked = better["derived"]["carried_forward"]
    assert picked == {"infoflow_ratios": ["infoflow_kv", "infoflow_kv_25"], "attuner_positions": "true", "attuner_examples_per_dataset": 16000, "kv_packet_adapters": "retrained"}
    for dataset in ("hotpotqa", "musique"):
        assert PLAN["methods"]["attuner"]["checkpoints"][dataset]["adapter_sha256"] == better["adapter_sha256"]["attuner_true_16k"][dataset]
        assert PLAN["methods"]["kv_packet"]["adapters"][dataset]["adapter_sha256"] == better["adapter_sha256"]["kv_packet_retrained"][dataset]
    for dataset in ("niah", "biography"):
        assert PLAN["methods"]["kv_packet"]["adapters"][dataset] == BEFORE["methods"]["kv_packet"]["adapters"][dataset]
    loading = json.loads((APPENDIX / "faster-loading" / "campaign-plan.json").read_text(encoding="utf-8"))
    assert PLAN["engine"]["scale_table_sha256"] == loading["int8_quality_rule"]["scale_table_sha256"]
    assert len(method_config_digest(selective_recompute_method_config("infoflow_kv_25"))) == 64


def test_the_readme_states_the_plans_rules(verifier):
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    budget = PLAN["budget"]["final-rerun"]
    pairs = sum(len(verifier.RULES.methods_of(dataset)) * (len(verifier.RULES.methods_of(dataset)) - 1) // 2 for dataset in verifier.RULES.PRIMARY)
    for phrase in (
        "No version here has been scored on them before", "a lower end at or above −0.02", f"{pairs} in all, Holm-adjusted", "at least 0.97", f"seed {PLAN['bootstrap']['seed']}",
        *(f"`{name}`" for name in (*PLAN["quality"]["pilots"], PLAN["latency"]["pilot"])), f"{budget['cap_gpu_hours']} GPU-hours at most", f"about {budget['expected_gpu_hours']} expected", f"At {budget['projection_stop_gpu_hours']} the rest is projected",
    ):
        assert phrase in readme, phrase


def _entry(loads: int, method: str, residency: str = "cold", **changes) -> dict:
    return {
        "gate_ok": True, "cold_attested_requests": loads if residency == "cold" else 0, "resident_attested_requests": loads if residency == "resident" else 0, "request_errors": 0, "loads": loads + 1,
        "loads_covering_whole_prefix": loads + 1, "loads_covering_whole_blocks": loads + 1, "recomputations": loads + 1 if method.startswith("infoflow") else 0, "forced_output_tokens_ok": True, **changes,
    }


def _close(verifier, record: dict, kind: str) -> dict:
    record |= {"record_type": kind, "campaign_plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest()}
    return record | {"closed_record_sha256": verifier.RULES.closed_sha256(record)}


@pytest.fixture(scope="module")
def quality_record(verifier, previous):
    """The final comparison's rows with CacheBlend's column serving as InfoFlow KV at 25%."""

    old = previous["quality"]
    datasets = copy.deepcopy(old["datasets"])
    for dataset, cell in datasets.items():
        for row in cell["rows"]:
            row[2] = [entry if arm == "full_prefill" or arm in verifier.RULES.methods_of(dataset) else None for arm, entry in zip(verifier.RULES.ARMS, row[2], strict=True)]
    jobs = [
        {**{key: chunk[key] for key in ("chunk_id", "dataset", "examples", "input_sha256")}, "request_errors": 0, "attempts": [{"gpu_hours": 1.0}], "methods": {method: _entry(chunk["examples"], method) for method in chunk["cache_methods"]}}
        for chunk in PLAN["quality"]["chunks"]
    ]
    record = {"jobs": jobs, "datasets": datasets}
    record["derived"] = verifier.derive_quality(record, old, resamples=20)
    return _close(verifier, record, verifier.QUALITY_TYPE)


def test_the_same_rows_give_the_final_comparisons_numbers_and_no_change(verifier, previous, quality_record):
    assert verifier.verify(quality_record, bootstrap=False) == []
    derived, old = quality_record["derived"], previous["quality"]["derived"]
    assert derived["gpu_hours"] == 46
    for dataset, values in derived["datasets"].items():
        for arm, mean in values["means"].items():
            was = "cacheblend" if arm == "infoflow_kv_25" else arm
            assert mean["point"] == old["datasets"][dataset]["means"][was]["point"]
        for arm, change in derived["minus_previous"][dataset].items():
            assert arm == "infoflow_kv_25" or (change["difference"], change["changed_examples"]) == (0, 0)
    # InfoFlow KV at 25% is set against InfoFlow KV at 15%.
    scores = old["datasets"]["hotpotqa"]["means"]
    assert derived["minus_previous"]["hotpotqa"]["infoflow_kv_25"]["difference"] == pytest.approx(scores["cacheblend"]["point"] - scores["infoflow_kv"]["point"], abs=2e-6)
    assert sum(len(values["pairs"]) for values in derived["datasets"].values()) == 22


def test_the_verifier_rejects_incomplete_quality_jobs_and_other_rows(verifier, quality_record):
    for change in ({"recomputations": 0}, {"gate_ok": False}, {"cold_attested_requests": 5}, {"loads_covering_whole_blocks": 5}, {"request_errors": 1}):
        record = copy.deepcopy(quality_record)
        record["jobs"][0]["methods"]["infoflow_kv_25"] |= change
        assert any("hotpotqa-00: infoflow_kv_25" in issue for issue in verifier.quality_issues(record)), change
    record = copy.deepcopy(quality_record)
    row = record["datasets"]["musique"]["rows"][0][2]
    row[1][0] = 1 - row[1][0]
    record["closed_record_sha256"] = verifier.RULES.closed_sha256(record)
    assert "datasets differs from the values derived from the rows" in verifier.verify(record, bootstrap=False)


def test_latency_needs_both_passes_and_is_set_beside_the_final_comparison(verifier, previous):
    jobs = []
    for planned, old in zip(PLAN["latency"]["jobs"], previous["latency"]["jobs"], strict=True):
        passes = {
            residency: {level: {"rows": cell["rows"], "methods": {method: _entry(64, method, residency) for method in planned["cache_methods"]}} for level, cell in old["levels"].items()}
            for residency in verifier.RESIDENCIES
        }
        jobs.append({**{key: planned[key] for key in ("job_id", "dataset", "context_tokens", "input_sha256", "cache_methods")}, "attempts": [{"gpu_hours": 2.0}], "passes": passes})
    record = {"jobs": jobs}
    record["derived"] = verifier.derive_latency(record, previous["latency"], resamples=5)
    record = _close(verifier, record, verifier.LATENCY_TYPE)

    assert verifier.verify(record, bootstrap=False) == [] and record["derived"]["gpu_hours"] == 24
    old = previous["latency"]["derived"]["cells"]
    for cell, arms in record["derived"]["median_ttft_s_before_and_now"].items():
        assert arms["attuner"] == [old[cell]["median_ttft_s"]["attuner"]] * 2
        assert arms["infoflow_kv_25"] == [old[cell]["median_ttft_s"]["infoflow_kv"], old[cell]["median_ttft_s"]["cacheblend"]]
    for residency, key in (("resident", "resident_attested_requests"), ("cold", "recomputations")):
        broken = copy.deepcopy(record)
        broken["jobs"][3]["passes"][residency]["2"]["methods"]["infoflow_kv_25"][key] = 0
        assert any(issue.startswith(f"{residency}: latency-biography-8k at concurrency 2") for issue in verifier.latency_issues(broken))
    del record["jobs"][0]["passes"]["resident"]
    assert verifier.latency_issues(record) == ["every latency job needs its resident pass"]
