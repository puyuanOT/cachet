from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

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

    assert "Status: **pre-registered; runs pending.**" in readme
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
    assert any('os.environ.get("INFOFLOW_NO_SINK") == "1"' in line for line in added)
    assert any('os.environ.get("INFOFLOW_NO_THINK") == "1"' in line for line in added)
