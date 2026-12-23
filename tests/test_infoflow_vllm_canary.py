"""Tests of the InfoFlow KV and CacheBlend vLLM canary's verifier and input preparation."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import benchmark_cache_prefix_segments, build_prefill_prompt
from document_kv_cache.methods import MethodValidationStatus, UpstreamReproductionStatus, method_spec
from document_kv_cache.quality_v2 import quality_v2_scorer_registry

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "infoflow-kv-vllm-canary"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, EVIDENCE_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verifier():
    return _load("verify_infoflow_vllm_canary")


@pytest.fixture(scope="module")
def synthetic(verifier) -> dict:
    """A record in which both methods pass every condition, with plain numbers."""

    plan = verifier.PLAN
    datasets = {}
    for dataset, count in plan["data"]["examples"].items():
        datasets[dataset] = [
            {
                "example_id": f"{dataset}-{index}",
                "arms": {
                    arm: [float(index % 4 != 0 if arm.startswith("full") else index % 2 == 0 if arm in verifier.METHODS else index % 8 == 0),
                          "ok", 12, 0.2, 0.3, f"{index:016x}"]
                    for arm in verifier.ARMS
                },
                "recomputed": {method: [15, 100, 40.0] for method in verifier.METHODS},
            }
            for index in range(count)
        ]
    kv = {"squared_error": [0.0001] * verifier.LAYERS, "squared_change": [0.01] * verifier.LAYERS, "squared_size": [1.0] * verifier.LAYERS}
    emulation = [
        {
            "dataset": dataset, "method": method, "example_id": f"{dataset}-{index}", "context_tokens": 100, "recomputed_tokens": 15,
            "unselected_unchanged": True, "same_output_tokens": True, "keys": kv, "values": kv,
            **({"selection_overlap_with_vllm": 0.99} if method == "cacheblend" else {}),
        }
        for method in verifier.METHODS
        for dataset in plan["emulation"]["datasets"]
        for index in range(plan["emulation"]["examples_per_dataset"])
    ]
    record = {
        "record_type": verifier.RECORD_TYPE,
        "campaign_plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest(),
        "datasets": datasets,
        "emulation": {"rows": emulation},
        "upstream_reference": {
            "datasets": {dataset: [[f"{dataset}-{index}", 100, 95, index >= 10, float(index % 2), float(index % 2)] for index in range(100)] for dataset in plan["upstream_reference"]["datasets"]}
        },
        "latency_smoke": {
            "rows": {arm: [[f"smoke-{index}", 2.0, 5.0, 1.0, 4.0, None if arm == "vanilla_prefill" else 50.0] for index in range(32)]
                     for arm in plan["latency_smoke"]["passes"]}
        },
        "jobs": [
            {"check": "live_canary", "dataset": dataset, "cache_method": arm, "examples": count, "gate_ok": True,
             "cold_attested_requests": count, "loads": count + 1, "recomputations": count + 1}
            for dataset, count in plan["data"]["examples"].items()
            for arm in verifier.CACHE_ARMS
        ],
    }
    return record


def _closed(verifier, record: dict) -> dict:
    record["derived"] = verifier.derive(record, resamples=verifier.PLAN["bootstrap"]["resamples"])
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    return record


def test_a_record_that_meets_every_condition_passes_both_decisions(verifier, synthetic, monkeypatch):
    monkeypatch.setitem(verifier.PLAN["bootstrap"], "resamples", 200)
    record = _closed(verifier, copy.deepcopy(synthetic))

    assert verifier.verify(record) == []
    assert record["derived"]["latency_smoke"]["cacheblend"]["ttft_speedup"] == 2.0
    assert "median_recompute_ms" not in record["derived"]["latency_smoke"]["vanilla_prefill"]
    assert record["derived"]["decisions"] == {method: {"engine_validation": "passed", "live_canary": "passed"} for method in verifier.METHODS}
    record["datasets"]["hotpotqa"][0]["arms"]["infoflow_kv"][0] = 0.0
    assert "closed_record_sha256 does not match the record" in verifier.verify(record, bootstrap=False)
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    assert verifier.verify(record, bootstrap=False) == ["datasets differs from the values derived from the rows"]


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "infoflow-kv-vllm-canary.json").read_text(encoding="utf-8"))


def test_the_evidence_record_recomputes_its_point_values(verifier):
    assert verifier.verify(_record(), bootstrap=False) == []


def test_lifecycles_follow_the_canary_decisions(verifier):
    decisions = _record()["derived"]["decisions"]
    assert decisions == {
        "infoflow_kv": {"engine_validation": "passed", "live_canary": "passed"},
        "cacheblend": {"engine_validation": "passed", "live_canary": "failed"},
    }
    for method, decision in decisions.items():
        lifecycle = method_spec(method).lifecycle
        assert lifecycle.engine_validation is MethodValidationStatus(decision["engine_validation"])
        assert lifecycle.live_canary is MethodValidationStatus(decision["live_canary"])
        assert lifecycle.upstream_reproduction is UpstreamReproductionStatus.NOT_REPRODUCED
    assert _record()["derived"]["engine_validation"]["infoflow_kv"]["replaced_answers_condition"] is False
    for path in ("docs/infoflow-kv.md", "CHANGELOG.md"):
        assert "changed after its results were seen" in " ".join((EVIDENCE_DIR.parents[2] / path).read_text(encoding="utf-8").split())


@pytest.mark.parametrize(
    ("edit", "method", "condition"),
    (
        (lambda r: r["jobs"][1].update(recomputations=200), "infoflow_kv", "gate"),
        (lambda r: r["jobs"][2].update(gate_ok=False), "cacheblend", "gate"),
        (lambda r: r["emulation"]["rows"][0].update(unselected_unchanged=False), "infoflow_kv", "kv"),
        (lambda r: [row["keys"]["squared_error"].__setitem__(7, 0.0007) for row in r["emulation"]["rows"]], "cacheblend", "kv"),
        (lambda r: [row["values"]["squared_error"].__setitem__(0, 0.0005) for row in r["emulation"]["rows"]], "infoflow_kv", "kv"),
        (lambda r: [row.update(selection_overlap_with_vllm=0.94) for row in r["emulation"]["rows"]], "cacheblend", "token_choice"),
        (lambda r: [row.__setitem__(2, 89) for row in r["upstream_reference"]["datasets"]["musique"]], "infoflow_kv", "token_choice"),
        (lambda r: [row.__setitem__(5, 0.0) for row in r["upstream_reference"]["datasets"]["hotpotqa"][:14]], "infoflow_kv", "scores"),
    ),
)
def test_each_engine_condition_fails_on_its_own(verifier, synthetic, edit, method, condition):
    record = json.loads(json.dumps(synthetic))
    edit(record)

    result = verifier.engine_validation(record, method, resamples=200)

    assert result["passed"] is False
    assert [name for name, passed in result.items() if not passed] == [condition, "passed"]


def test_the_replaced_answers_condition_is_reported_but_does_not_decide(verifier, synthetic):
    record = json.loads(json.dumps(synthetic))
    record["upstream_reference"]["datasets"]["hotpotqa"][50][3] = False

    result = verifier.engine_validation(record, "infoflow_kv", resamples=200)

    assert result["replaced_answers_condition"] is False
    assert result["scores"] is True and result["passed"] is True
    assert verifier.engine_validation(record, "infoflow_kv", resamples=0)["passed"] is None
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    assert "it was chosen knowing it would pass" in readme


def test_the_plan_pins_every_input_and_the_registered_rules(verifier):
    plan, readme = verifier.PLAN, " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    assert plan["methods"] == ["infoflow_kv", "cacheblend"]
    digests = [*plan["data"]["inputs_sha256"].values(), *plan["upstream_reference"]["token_inputs_sha256"].values(), plan["latency_smoke"]["input_sha256"]]
    assert all(len(digest) == len(hashlib.sha256().hexdigest()) for digest in digests)
    assert plan["budget"] == {"workload": "selective-recompute", "phase_gpu_hours_cap": 50, "projection_stop_gpu_hours": 40}
    for phrase in (
        "at most 0.25 of the distance between Vanilla's KV and vLLM's",
        "at most 0.02 of the size of vLLM's KV",
        "median share of Cachet's chosen tokens that the authors' code also chose is at least 0.9",
        "vLLM's own layer-1 keys also choose is at least 0.95",
        "at least 90 of the 100 reference examples have the same answer",
        "seed 260305353",
    ):
        assert phrase in readme


def test_validation_job_checks_inputs_and_keeps_the_logs_of_a_failed_check(tmp_path, monkeypatch):
    job = _load("validation_job")
    source = tmp_path / "script.py"
    source.write_text("print('ran')\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    def check(args, local, out):
        assert job.verified(args.script, local).read_text() == source.read_text()
        job.run([sys.executable, str(source)], env={}, log=out / "check.log")
        job.run([sys.executable, "-c", "raise SystemExit(3)"], env={}, log=out / "check.log")

    monkeypatch.setitem(job.CHECKS, "emulation", check)
    arguments = ["validation_job.py", "--check", "emulation", "--run-label", "r", "--output-dir", str(tmp_path / "volume"), "--dataset", "hotpotqa:x=y",
                 "--local-root", str(tmp_path / "local")]
    monkeypatch.setattr(sys, "argv", [*arguments, "--script", f"{source}={digest}"])
    with pytest.raises(SystemExit, match="command failed with 3; see check.log"):
        job.main()
    assert "ran" in (tmp_path / "volume" / "check.log").read_text()
    assert not (tmp_path / "volume" / "complete.json").exists()

    monkeypatch.setattr(sys, "argv", [*arguments, "--script", f"{source}={'0' * 64}"])
    with pytest.raises(SystemExit, match="differs from its pinned SHA-256"):
        job.main()


def test_upstream_inputs_cut_the_prompt_where_cachets_connector_does(tmp_path):
    prepare, scorer = _load("prepare_upstream_inputs"), quality_v2_scorer_registry().get("hotpotqa")
    documents = [{"document_id": f"d{index}", "title": f"T{index}", "text": f"Text of document {index}. " * 3} for index in range(3)]
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps({"dataset": "hotpotqa", "example_id": "e", "query": "Which one?", "expected_answer": "a", "documents": documents}) + "\n")
    (example,) = load_benchmark_jsonl(path)

    row = prepare.token_row(example, scorer, lambda text: [ord(character) for character in text])

    cached = [token for segment in row["segments"] for token in segment]
    assert len(cached) % prepare.BLOCK_SIZE == 0
    assert "".join(map(chr, cached + row["rest"])) == build_prefill_prompt(example, scorer=scorer)
    texts = [text for _, text in benchmark_cache_prefix_segments(example, scorer=scorer)]
    assert ["".join(map(chr, segment)) for segment in row["segments"][:-1]] == texts[:-1]
    assert texts[-1].startswith("".join(map(chr, row["segments"][-1])))
    assert sum(map(len, texts)) - len(cached) < prepare.BLOCK_SIZE
    assert "".join(map(chr, row["question"])) == example.query
