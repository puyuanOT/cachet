"""Tests of the final method comparison's plan and job wrapper."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from document_kv_cache.methods import method_spec
from document_kv_cache.quality_v2 import render_quality_v2_readme_region
from document_kv_cache.vllm_smoke import RELEASE_GENERATOR_FACTORIES, VLLMReleaseBenchmarkConfig, validate_further_releases

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "final-method-comparison"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))
METHODS = ("vanilla_prefill", "attuner", "infoflow_kv", "cacheblend", "kv_packet")


def _arm(method: str, dataset: str) -> dict[str, str]:
    if method == "attuner":
        checkpoint = PLAN["methods"]["attuner"]["checkpoints"][dataset]
        return {
            "cache_method": method, "attuner_checkpoint": "/Volumes/merged", "attuner_checkpoint_sha256": checkpoint["merged_checkpoint_sha256"],
            "method_config_digest": checkpoint["method_config_digest"],
        }
    if method == "kv_packet":
        adapter = PLAN["methods"]["kv_packet"]["adapters"][dataset]
        return {
            "cache_method": method, "kv_packet_adapter_path": "/Volumes/8_8.pt", "kv_packet_adapter_sha256": adapter["adapter_sha256"],
            "kv_packet_adapter_source": adapter["source"], "method_config_digest": adapter["method_config_digest"],
        }
    return {"cache_method": method}


def _jobs():
    for chunk in PLAN["quality"]["chunks"]:
        yield chunk["dataset"], chunk["dataset"], chunk["cache_methods"]
    for job in PLAN["latency"]["jobs"]:
        yield job["dataset"], job["attuner_checkpoint"], job["cache_methods"]


def test_every_planned_job_is_one_the_release_benchmark_accepts():
    for dataset, checkpoint, methods in _jobs():
        base = VLLMReleaseBenchmarkConfig(raw_dataset_specs=(f"{dataset}=/Volumes/input.jsonl",))
        arms = [_arm(method, checkpoint if method == "attuner" else dataset) for method in methods]
        first, *further = (VLLMReleaseBenchmarkConfig.further_arm(base, arm) for arm in arms)
        assert first.generator_factory == RELEASE_GENERATOR_FACTORIES[methods[0]]
        validate_further_releases(first, tuple(further))


def test_quality_covers_the_whole_protocol_in_the_earlier_runs_chunks():
    earlier = json.loads((APPENDIX / "vllm-0300-bf16-quality-v2" / "campaign-plan.json").read_text(encoding="utf-8"))["chunks"]
    chunks = PLAN["quality"]["chunks"]
    assert [{key: value for key, value in chunk.items() if key != "cache_methods"} for chunk in chunks] == earlier
    totals = Counter()
    for chunk in chunks:
        totals[chunk["dataset"]] += chunk["examples"]
        assert set(chunk["cache_methods"]) == set(METHODS) - (set() if chunk["dataset"] in ("hotpotqa", "musique") else {"attuner"})
    assert totals == {"hotpotqa": 7405, "musique": 2417, "niah": 1000, "biography": 2000}
    by_dataset = {chunk["dataset"]: chunk["cache_methods"] for chunk in chunks}
    assert sum(len(list(combinations(methods, 2))) for methods in by_dataset.values()) == 32


def test_latency_runs_every_method_on_each_node_and_balances_kv_packets_position():
    jobs = PLAN["latency"]["jobs"]
    assert len({job["job_id"] for job in jobs}) == 12
    assert all(sorted(job["cache_methods"]) == sorted(METHODS) for job in jobs)
    for length in (8192, 16384, 32768):
        cell = [job for job in jobs if job["context_tokens"] == length]
        assert {job["dataset"] for job in cell} == {"hotpotqa", "musique", "niah", "biography"}
        assert Counter(job["cache_methods"].index("kv_packet") for job in cell) == {0: 2, 4: 2}
        assert all(job["request_parallelism"] == ([1, 2] if length == 32768 else [1, 2, 4]) for job in cell)
    assert PLAN["quality"]["pilot"] in {chunk["chunk_id"] for chunk in PLAN["quality"]["chunks"]}
    assert PLAN["latency"]["pilot"] in {job["job_id"] for job in jobs}


def test_the_readme_states_the_plans_rules():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    assert PLAN["budget"]["final-quality"] == {"cap_gpu_hours": 180, "projection_stop_gpu_hours": 160}
    assert PLAN["budget"]["final-latency"] == {"cap_gpu_hours": 80, "projection_stop_gpu_hours": 70}
    for phrase in (
        "lower end at or above −0.02", "32 tests in all", "Holm-adjusted over the 32, is below 0.05", "interval's lower end is at least 0.97",
        "10,000 bootstrap draws with seed 20261222", "Quality is capped at 180 GPU-hours", "latency at 80", "passes 160 or 70",
        "At most six on-demand nodes at once", "CacheBlend's cannot pass, because its live canary failed",
        "`upstream_reproduction` is `not_reproduced`",
    ):
        assert phrase in readme
    assert PLAN["bootstrap"]["seed"] == 20261222 and PLAN["execution"]["max_on_demand_nodes"] == 6


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("comparison_runner", EVIDENCE_DIR / "comparison_runner.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_failed_job_stops_the_ones_after_it(runner, tmp_path, monkeypatch):
    script, stop, ran = tmp_path / "runner.py", tmp_path / "campaign" / "STOP", tmp_path / "ran"
    script.write_text(
        "import os, pathlib, sys\n"
        "assert 'OPENSSL_FORCE_FIPS_MODE' not in os.environ\n"
        f"open({str(ran)!r}, 'a').write(sys.argv[2] + '\\n')\n"
        "raise SystemExit(3 if sys.argv[2] == 'bad' else 0)\n"
    )
    monkeypatch.setenv("OPENSSL_FORCE_FIPS_MODE", "0")

    def run(name: str) -> int:
        local = tmp_path / f"cachet-vllm-smoke-{name}"
        local.mkdir()
        argv = ["--benchmark-id", name, "--local-root", str(tmp_path)]
        return runner.main(["--runner", str(script), "--stop-file", str(stop), "--pass-json", json.dumps(argv)])

    assert run("good") == 0 and not stop.exists()
    with pytest.raises(SystemExit, match="bad failed with 3"):
        run("bad")
    assert stop.read_text().startswith("bad failed with 3 at ")
    with pytest.raises(SystemExit, match="late not started: the campaign stopped: bad failed with 3"):
        run("late")
    assert ran.read_text().split() == ["good", "bad"]
    # Jobs that ran cleaned up after themselves; the one that never started had nothing to clean.
    assert [path.name for path in tmp_path.glob("cachet-vllm-smoke-*")] == ["cachet-vllm-smoke-late"]


def test_the_wrapper_rejects_a_job_id_that_names_another_directory(runner):
    with pytest.raises(ValueError, match="plain --benchmark-id"):
        runner.job_identity(["--benchmark-id", "../other"])


@pytest.fixture(scope="module")
def verifier():
    spec = importlib.util.spec_from_file_location("verify_final_comparison", EVIDENCE_DIR / "verify_final_comparison.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# How often each arm answers correctly in the synthetic record.
RATES = {"full_prefill": 0.6, "vanilla_prefill": 0.3, "kv_packet": 0.6, "attuner": 0.5, "infoflow_kv": 0.45, "cacheblend": 0.3}


def _sealed(verifier, record):
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    return record


@pytest.fixture(scope="module")
def quality_record(verifier):
    rng = random.Random(7)
    datasets = {name: {"rows": []} for name in verifier.PRIMARY}
    datasets["niah"]["niah_cells"] = []
    jobs = []
    for chunk in PLAN["quality"]["chunks"]:
        dataset = chunk["dataset"]
        runs = (verifier.FULL, *chunk["cache_methods"])
        for index in range(chunk["examples"]):
            entries = [
                [int(rng.random() < RATES[arm]), 0.4, 0.8, *([0.5] if dataset in verifier.SECONDARY else [])] if arm in runs else None for arm in verifier.ARMS
            ]
            datasets[dataset]["rows"].append([f"{chunk['chunk_id']}-{index}", 1, entries])
            if dataset == "niah":
                datasets[dataset]["niah_cells"].append(chunk["chunk_id"])
        loads = chunk["examples"] + 1
        jobs.append({
            **{key: chunk[key] for key in ("chunk_id", "input_sha256", "examples")}, "request_errors": 0, "attempts": [{"outcome": "success", "gpu_hours": 1.5}],
            "methods": {
                method: {
                    "gate_ok": True, "cold_attested_requests": chunk["examples"], "request_errors": 0, "loads": loads,
                    "loads_covering_whole_prefix": loads, "loads_covering_whole_blocks": loads, "recomputations": loads,
                }
                for method in chunk["cache_methods"]
            },
        })
    return {
        "record_type": verifier.QUALITY_TYPE, "jobs": jobs, "datasets": datasets,
        "campaign_plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest(),
    }


@pytest.fixture(scope="module")
def latency_record(verifier):
    rng = random.Random(8)
    ttft = {"full_prefill": 2.0, "vanilla_prefill": 1.0, "kv_packet": 1.0, "attuner": 1.0, "infoflow_kv": 1.9, "cacheblend": 2.2}
    jobs = []
    for planned in PLAN["latency"]["jobs"]:
        levels = {}
        for level in planned["request_parallelism"]:
            rows = [
                [index, repeat, *(value for arm in verifier.ARMS for value in (ttft[arm] * rng.uniform(0.99, 1.01), ttft[arm] + 3))]
                for index in range(32) for repeat in (1, 2)
            ]
            entry = {"gate_ok": True, "cold_attested_requests": 64, "forced_output_tokens_ok": True, "loads": 65, "loads_covering_whole_blocks": 65, "recomputations": 65}
            levels[str(level)] = {"rows": rows, "methods": {method: dict(entry) for method in verifier.METHODS}}
        jobs.append({**planned, "levels": levels, "attempts": [{"outcome": "success", "gpu_hours": 2.0}]})
    return {
        "record_type": verifier.LATENCY_TYPE, "jobs": jobs,
        "campaign_plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest(),
    }


def test_the_exact_sign_test_and_holms_adjustment(verifier):
    assert verifier.sign_test(0, 0) == 1.0 and verifier.sign_test(5, 5) == 1.0
    assert verifier.sign_test(9, 1) == pytest.approx(22 / 1024) == verifier.sign_test(1, 9)
    assert verifier.sign_test(3000, 1000) < 1e-200
    assert verifier.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_quality_verdicts_follow_the_pre_registered_rules(verifier, quality_record, monkeypatch):
    monkeypatch.setattr(verifier, "RESAMPLES", 50)
    monkeypatch.setattr(verifier, "infoflow_report_sealed", lambda: True)
    monkeypatch.setattr(verifier, "INFOFLOW_REPORT", EVIDENCE_DIR / "no-such-report.json")
    sealed = json.loads(verifier.SEALED_BF16.read_text(encoding="utf-8"))
    ids = {name: [row[0] for row in cell["rows"]] for name, cell in sealed["datasets"].items()}
    record = json.loads(json.dumps(quality_record))
    for dataset, names in ids.items():
        for row, name in zip(record["datasets"][dataset]["rows"], names, strict=True):
            row[0] = name
    record["derived"] = derived = verifier.derive_quality(record, sealed, resamples=50, report_sealed=True)
    assert verifier.verify_quality(_sealed(verifier, record)) == []
    assert verifier.verify_quality(record, bootstrap=False) == []

    pairs = {(dataset, name): pair for dataset, values in derived["datasets"].items() for name, pair in values["pairs"].items()}
    assert len(pairs) == 32
    assert pairs["hotpotqa", "vanilla_prefill_minus_kv_packet"]["better"] == "kv_packet"
    assert pairs["hotpotqa", "attuner_minus_infoflow_kv"]["better"] == "attuner"
    assert pairs["hotpotqa", "vanilla_prefill_minus_cacheblend"]["better"] is None
    hotpotqa = derived["datasets"]["hotpotqa"]["minus_full_prefill"]
    assert hotpotqa["vanilla_prefill"]["non_inferior"] is False and hotpotqa["vanilla_prefill"]["ci95"][1] < -0.25
    assert "non_inferior" not in derived["datasets"]["biography"]["minus_full_prefill"]["kv_packet"]
    assert "attuner" not in derived["datasets"]["niah"]["means"]
    evidence = derived["publication_evidence"]
    assert [evidence[method]["publication_evidence"] for method in ("attuner", "infoflow_kv")] == ["passed", "passed"]
    assert evidence["attuner"]["datasets"] == ["hotpotqa", "musique"]

    record["jobs"][0]["methods"]["attuner"]["loads_covering_whole_prefix"] -= 1
    record["jobs"][0]["methods"]["infoflow_kv"]["recomputations"] -= 1
    assert verifier.verify_quality(_sealed(verifier, record), bootstrap=False) == ["publication_evidence differs from the values derived from the rows"]
    for method in ("attuner", "infoflow_kv"):
        assert verifier.publication_evidence(record, method, report_sealed=True)["publication_evidence"] == "failed"
    record["datasets"]["niah"]["rows"].pop()
    assert "niah: rows must hold every protocol example once" in verifier.verify_quality(_sealed(verifier, record), bootstrap=False)


def test_latency_verdicts_follow_the_pre_registered_rules(verifier, latency_record, monkeypatch):
    monkeypatch.setattr(verifier, "RESAMPLES", 50)
    record = json.loads(json.dumps(latency_record))
    record["derived"] = derived = verifier.derive_latency(record, resamples=50)
    assert verifier.verify_latency(_sealed(verifier, record)) == []
    assert list(derived["cells"]) == ["8192-c1", "8192-c2", "8192-c4", "16384-c1", "16384-c2", "16384-c4", "32768-c1", "32768-c2"]
    cell = derived["cells"]["16384-c1"]
    assert cell["requests_per_arm"] == 256
    verdicts = {method: value["verdict"] for method, value in cell["ttft_speedup_over_full_prefill"].items()}
    assert verdicts == {"vanilla_prefill": "faster", "kv_packet": "faster", "attuner": "faster", "infoflow_kv": "faster", "cacheblend": "slower"}
    costs = {method: value["verdict"] for method, value in cell["vanilla_kv_ttft_over"].items()}
    assert costs == {"kv_packet": "no_cost_beyond_3_percent", "attuner": "no_cost_beyond_3_percent", "infoflow_kv": "cost_above_3_percent", "cacheblend": "cost_above_3_percent"}
    assert set(derived["median_ttft_over_vanilla_kv_by_position"]["kv_packet"]) == {"1", "5"}

    record["jobs"][0]["levels"]["1"]["rows"][3][2] *= 9
    record["jobs"][0]["levels"]["1"]["methods"]["infoflow_kv"]["recomputations"] = 64
    assert "latency-hotpotqa-8k at concurrency 1: infoflow_kv's gate, loads, or recomputations are incomplete" in verifier.verify_latency(_sealed(verifier, record))


@pytest.mark.parametrize("part", ("quality", "latency"))
def test_the_published_records_verify_and_the_readme_cites_them(verifier, part):
    record = json.loads((EVIDENCE_DIR / f"{part}.json").read_text(encoding="utf-8"))
    assert getattr(verifier, f"verify_{part}")(record, bootstrap=False) == []
    assert record["closed_record_sha256"] in (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")


def test_the_benchmark_root_shows_infoflow_kvs_sealed_report_as_rendered(verifier):
    assert verifier.infoflow_report_sealed()
    region = render_quality_v2_readme_region(json.loads(verifier.INFOFLOW_REPORT.read_text(encoding="utf-8")))
    marker = "<!-- cachet:final-method-comparison:infoflow-kv:{} -->"
    assert f"{marker.format('begin')}{region}{marker.format('end')}" in (APPENDIX.parent / "README.md").read_text(encoding="utf-8")


def test_lifecycle_fields_follow_the_published_decisions(verifier):
    decisions = json.loads(verifier.QUALITY_RECORD.read_text(encoding="utf-8"))["derived"]["publication_evidence"]
    for method in ("attuner", "infoflow_kv"):
        assert method_spec(method).lifecycle.publication_evidence.value == decisions[method]["publication_evidence"] == "passed"
    assert method_spec("cacheblend").lifecycle.publication_evidence.value == "not_run"
