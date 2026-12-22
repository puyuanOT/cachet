"""Tests of the final method comparison's plan and job wrapper."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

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
