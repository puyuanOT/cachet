from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from document_kv_cache.methods import UpstreamReproductionStatus, method_spec

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "infoflow-kv-upstream-reproduction"


def _job():
    spec = importlib.util.spec_from_file_location("infoflow_job", EVIDENCE_DIR / "infoflow_job.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def test_infoflow_plan_matches_the_readme_driver_and_patch():
    plan, job = _plan(), _job()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert "Status: **complete; not reproduced under the decision rule.**" in readme
    assert plan["upstream"]["commit"] == job.UPSTREAM_COMMIT
    assert plan["upstream"]["archive_sha256"] in readme
    assert plan["patch"]["sha256"] == hashlib.sha256((EVIDENCE_DIR / plan["patch"]["file"]).read_bytes()).hexdigest()
    assert (plan["models"]["primary"]["id"], plan["models"]["primary"]["revision"]) == job.MODELS["qwen3-14b"]
    assert (plan["models"]["secondary"]["id"], plan["models"]["secondary"]["revision"]) == job.MODELS["qwen3-4b-instruct-2507"]
    assert plan["data"]["sha256"] == job.LONGBENCH_SHA256
    assert plan["data"]["longbench"]["data_zip_sha256"] in readme
    assert set(plan["arms"]) == set(job.ARM_KEYS) == set(plan["paper_table3_passage_split"])
    assert plan["memory_probe"] == {"stories": job.PROBE_STORIES, "truncated_context_tokens": job.TRUNCATED_CONTEXT_TOKENS}
    assert plan["pilot_examples"] == job.PILOT_EXAMPLES
    for arm, values in plan["paper_table3_passage_split"].items():
        for value in values.values():
            assert f"{value:.4f}" in readme, (arm, value)
    assert "InfoFlow KV's mean F1 is within ±0.03 of the paper's on at least three of the four datasets" in readme
    assert "This phase is capped at 40 GPU-hours" in readme
    assert "## Amendment 1: NarrativeQA Runs Truncated (Before The Full Runs)" in readme
    assert f"`max_context_tokens` set to {job.TRUNCATED_CONTEXT_TOKENS:,}" in readme
    assert "## Amendment 3: The Qwen3-4B Patch Was Incomplete (Before Any Qwen3-4B Run)" in readme
    assert "## Amendment 2: More Nodes, Same GPU (Before Any NarrativeQA Or Qwen3-4B Run)" in readme


def test_infoflow_runs_use_the_authors_setting_for_each_step():
    job, plan = _job(), _plan()
    config = job.run_config("hotpotqa", "/models/qwen3-14b", "results/x", num_samples=None)

    assert (config["top_p"], config["default_split"], config["batch_size"], config["max_new_tokens"]) == (
        plan["config"]["top_p"], plan["config"]["default_split"], plan["config"]["batch_size"], plan["config"]["max_new_tokens"])
    assert config["layer_indices"] is None and config["warmup_samples"] == plan["config"]["warmup_samples"]
    assert [s.get("method") and f"{s['name']}_{s['method']}" or s["name"] for s in config["strategies"]] == list(job.ARM_KEYS)
    assert "max_context_tokens" not in config
    assert job.run_config("narrativeqa", "m", "o", num_samples=None, max_context_tokens=32768)["max_context_tokens"] == 32768
    assert [run["num_samples"] for run in job.step_runs("pilot")] == [20] * 4
    assert {run["model"] for run in job.step_runs("eval")} == {"qwen3-14b"}
    assert all(run["copy"] == "upstream" and run["env"] == {} for step in ("pilot", "probe", "eval") for run in job.step_runs(step))
    assert job.step_runs("eval_narrativeqa_truncated")[0]["max_context_tokens"] == plan["memory_probe"]["truncated_context_tokens"]
    sink, nosink = job.step_runs("eval4b"), job.step_runs("eval4b_nosink")
    assert all(run["copy"] == "upstream-4b" and run["model"] == "qwen3-4b-instruct-2507" for run in sink + nosink)
    assert all(run["env"] == {"INFOFLOW_NO_THINK": "1"} for run in sink)
    assert all(run["env"] == {"INFOFLOW_NO_THINK": "1", "INFOFLOW_NO_SINK": "1"} for run in nosink)
    with pytest.raises(ValueError):
        job.step_runs("setup")
    assert {run["dataset"] for run in job.step_runs("eval")} == set(job.DATASETS)


def test_infoflow_probe_takes_the_longest_stories_and_scores_drop_all_text():
    job = _job()
    lines = [json.dumps({"_id": f"s{i}", "input": f"q{i}", "length": length}) for i, length in enumerate((5, 9, 9, 1, 7))]

    assert [json.loads(line)["_id"] for line in job.probe_rows(lines)] == ["s1", "s2", "s4"]
    results = [{"input": "q1", "prediction": "secret", "context": "ctx", "answer": "a", "f1_score": 0.5, "ttft_ms": 12.0,
                "recompute_positions": 30, "strategy": "standard_norm", "tokens_generated": 4}]
    rows = job.sanitized_scores(results, lines, warmup=1)
    assert rows == [{"_id": "s1", "f1": 0.5, "ttft_ms": 12.0, "recompute_positions": 30, "tokens_generated": 4}]
    with pytest.raises(ValueError, match="order"):
        job.sanitized_scores([{**results[0], "input": "other"}], lines, warmup=1)
    env = job.child_env({"OPENSSL_FORCE_FIPS_MODE": "0", "INFOFLOW_NO_SINK": "1", "PYTHONPATH": "x"}, Path("/tmp"), {})
    assert "OPENSSL_FORCE_FIPS_MODE" not in env and "INFOFLOW_NO_SINK" not in env and "PYTHONPATH" not in env


def test_infoflow_patch_changes_only_the_qwen_head_dim_think_block_and_sink_token():
    patch = (EVIDENCE_DIR / "qwen3_4b_instruct.patch").read_text(encoding="utf-8")
    files = [line.split(" b/")[-1] for line in patch.splitlines() if line.startswith("diff --git")]

    assert files == [
        "llm/models/qwen/kv_cache/extractor.py",
        "llm/models/qwen/kv_cache/recomputer.py",
        "llm/scripts/inference_with_recompute_kv.py",
    ]
    added = [line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert sum('getattr(config, "head_dim", None)' in line for line in added) == 3
    assert sum("self.hidden_size = self.num_heads * self.head_dim" in line for line in added) == 1
    assert any('os.environ.get("INFOFLOW_NO_SINK") == "1"' in line for line in added)
    assert any('os.environ.get("INFOFLOW_NO_THINK") == "1"' in line for line in added)


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_infoflow_reproduction", EVIDENCE_DIR / "verify_infoflow_reproduction.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_record(verifier, *, infoflow_offset: float = 0.0, no_recompute: float = 0.05, narrativeqa_mode: str = "truncated") -> dict:
    """A record whose InfoFlow KV scores sit at the paper's means plus an offset."""

    plan = _plan()
    size = plan["data"]["scored_examples"]
    paper = plan["paper_table3_passage_split"]
    ids = [f"example-{index}" for index in range(size)]

    def cell(dataset: str) -> dict:
        return {"ids": ids, "baseline": [0.5] * size, "cacheblend": [0.3] * size, "no_recompute": [no_recompute] * size,
                "guided_recompute_norm": [paper["guided_recompute_norm"][dataset] + infoflow_offset] * size}

    record = {
        "record_type": verifier.RECORD_TYPE,
        "campaign_plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest(),
        "narrativeqa_mode": narrativeqa_mode,
        "bootstrap": {"resamples": 50, "seed": plan["bootstrap"]["seed"]},
        "runs": [{"label": "r1", "hours": 1.0}],
        "diagnostic_hours": 0.5,
        "scores": {dataset: cell(dataset) for dataset in verifier.DATASETS},
        "timings": {dataset: {arm: {field: [1.0] * size for field in fields} for arm, fields in verifier.TIMING_FIELDS.items()}
                    for dataset in verifier.DATASETS},
        "secondary": {variant: {dataset: cell(dataset) for dataset in verifier.DATASETS} for variant in verifier.SECONDARY_VARIANTS},
    }
    return _sealed(verifier, record)


def _sealed(verifier, record: dict) -> dict:
    record["derived"] = verifier.derive(record, _plan(), resamples=record["bootstrap"]["resamples"])
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    return record


def test_infoflow_record_recomputes_its_point_values_and_sets_the_lifecycle():
    record = json.loads((EVIDENCE_DIR / "infoflow-kv-upstream-reproduction.json").read_text(encoding="utf-8"))

    assert _verifier().verify(record, bootstrap=False) == []
    assert record["derived"]["upstream_reproduction"] == "not_reproduced"
    assert record["derived"]["criteria"]["within_tolerance"] == {"2wikimqa": True, "hotpotqa": True, "musique": False, "narrativeqa": False}
    lifecycle = method_spec("infoflow_kv").lifecycle
    assert lifecycle is not None and lifecycle.upstream_reproduction is UpstreamReproductionStatus.NOT_REPRODUCED


def test_infoflow_verifier_applies_the_decision_rule_and_the_truncation_amendment():
    verifier = _verifier()

    reproduced = _synthetic_record(verifier)
    assert verifier.verify(reproduced) == []
    assert reproduced["derived"]["upstream_reproduction"] == "reproduced"
    assert reproduced["derived"]["run_hours"] == 1.5
    assert reproduced["derived"]["criteria"]["counted_datasets"] == ["2wikimqa", "hotpotqa", "musique"]
    assert reproduced["derived"]["criteria"]["required_within_tolerance"] == 3
    assert _synthetic_record(verifier, infoflow_offset=-0.04)["derived"]["upstream_reproduction"] == "not_reproduced"
    assert _synthetic_record(verifier, no_recompute=0.9)["derived"]["upstream_reproduction"] == "not_reproduced"

    size = _plan()["data"]["scored_examples"]
    for mode, decision in (("untruncated", "reproduced"), ("truncated", "not_reproduced")):
        one_off = _synthetic_record(verifier, narrativeqa_mode=mode)
        one_off["scores"]["musique"]["guided_recompute_norm"] = [0.45] * size
        assert _sealed(verifier, one_off)["derived"]["upstream_reproduction"] == decision, mode


def test_infoflow_verifier_rejects_altered_scores_missing_examples_and_unsealed_records():
    verifier = _verifier()

    altered = _synthetic_record(verifier)
    altered["scores"]["hotpotqa"]["guided_recompute_norm"][0] = 0.0
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "derived.means differs from the values recomputed from the scores" in verifier.verify(altered)
    unsealed = _synthetic_record(verifier)
    unsealed["diagnostic_hours"] = 0.25
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed)
    short = json.loads(json.dumps(_synthetic_record(verifier)))
    for values in short["scores"]["musique"].values():
        values.pop()
    assert any(issue.startswith("scores/primary/musique must hold 199") for issue in verifier.verify(short))
    reordered = json.loads(json.dumps(_synthetic_record(verifier)))
    reordered["secondary"]["nosink"]["2wikimqa"]["ids"].reverse()
    assert "2wikimqa: secondary runs must score the primary run's examples in the same order" in verifier.verify(reordered)
