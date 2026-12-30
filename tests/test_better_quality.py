"""Tests of the better-quality phase's plan, evaluation harness, trainer wrapper, and job."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_kv_cache.selective_recompute import INFOFLOW_KV_RATIOS

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "better-quality"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))
HARNESS = APPENDIX / PLAN["attuner"]["harness"]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, EVIDENCE_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_plan_matches_the_code_and_the_records_it_builds_on():
    job, canary = _module("development_job"), json.loads((APPENDIX / PLAN["attuner"]["recipe"]).read_text(encoding="utf-8"))
    final = json.loads((APPENDIX / "final-method-comparison" / "campaign-plan.json").read_text(encoding="utf-8"))

    assert PLAN["infoflow_ratios"]["methods"] == {method.value: ratio for method, ratio in INFOFLOW_KV_RATIOS.items()}
    assert hashlib.sha256(HARNESS.read_bytes()).hexdigest() == PLAN["attuner"]["harness_sha256"]
    assert (job.MODEL, job.REVISION) == (PLAN["model"]["id"], PLAN["model"]["revision"])
    assert {f"{name}=={version}" for name, version in PLAN["attuner"]["trainer_environment"].items()} <= set(job.TRAINER_REQUIREMENTS)
    assert PLAN["attuner"]["data"]["max_capped_fraction"] == canary["teacher_pilot"]["max_capped_fraction"]
    assert PLAN["attuner"]["current"]["adapter_sha256"] == {name: final["methods"]["attuner"]["checkpoints"][name]["adapter_sha256"] for name in ("hotpotqa", "musique")}
    latency = {f"{item['dataset']}-{item['context_tokens']}.jsonl": item["input_sha256"] for item in final["latency"]["jobs"]}
    assert PLAN["infoflow_ratios"]["latency_inputs_sha256"].items() <= latency.items()
    ours, authors = PLAN["kv_packet_retrained"], PLAN["kv_packet_retrained"]["authors"]
    assert ours["updates"] * ours["batch_size"] == ours["example_passes"] == authors["example_passes"] == authors["epochs"] * authors["examples_per_dataset"]


def test_the_readme_states_the_plans_rules():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    budget = PLAN["budget"]
    for phrase in (
        "Status: **pre-registered; no GPU job has run.**",
        "**No version tuned here is scored on the test sets in this phase.**",
        "if the 95% interval of the mean paired F1 difference lies above 0",
        "the 95% interval of full prefill's median time to first token over the method's must lie above 1",
        "at most 25% of the new answers hit the 256-token limit",
        f"{budget['cap_gpu_hours']} GPU-hours at most, {budget['expected_gpu_hours']} expected",
        f"At {budget['projection_stop_gpu_hours']} the rest is projected",
    ):
        assert phrase in readme, phrase


def test_added_training_examples_leave_out_trained_and_held_out_questions():
    inputs = _module("training_inputs")
    rows = [{"example_id": f"q{index}", "query": f"Question {index}?"} for index in range(40)]
    rows += [{"example_id": "again", "query": "question 3"}, {"example_id": "q3-id", "query": "another"}]
    held_out = [{"example_id": "dev", "query": "Question 3?"}, {"example_id": "q3-id", "query": "the same id"}]

    chosen = inputs.choose(rows, {"q0", "q1"}, held_out, count=37)

    assert chosen == {f"q{index}" for index in range(40)} - {"q0", "q1", "q3"}
    assert inputs.choose(rows, {"q0", "q1"}, held_out, count=5) == inputs.choose(rows[::-1], {"q0", "q1"}, held_out, count=5)
    assert (inputs.SEED, inputs.ADDED) == (PLAN["attuner"]["data"]["sample_seed"], PLAN["attuner"]["data"]["added_per_dataset"])


def test_arms_that_need_another_model_or_payload_run_alone():
    quality = _module("development_quality")
    quality.check_arms(["full_prefill", "vanilla_prefill", *INFOFLOW_KV_RATIOS])
    quality.check_arms(["attuner"])
    quality.check_arms(["full_prefill", "kv_packet"])
    for arms in (["full_prefill"], ["attuner", "vanilla_prefill"], ["kv_packet", "vanilla_prefill"], ["full_prefill", "attuner"], ["infoflow_kv", "infoflow_kv"]):
        with pytest.raises(ValueError):
            quality.check_arms(arms)


def test_every_arm_is_served_for_every_example_and_payloads_are_deleted(tmp_path):
    quality, asked = _module("development_quality"), []

    class LLM:
        def generate(self, requests, transfer, use_tqdm):
            asked.append((requests[0]["cache_salt"], transfer))
            text = "<final_answer>Ada</final_answer>" if transfer != "vanilla_prefill" else "<final_answer>Ada Smith</final_answer>"
            return [SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1, 2])])]

    def batches():
        for number in range(2):
            directory = tmp_path / f"batch-{number}"
            directory.mkdir()
            example = SimpleNamespace(example_id=f"e{number}", dataset="hotpotqa", references=("Ada",), metadata={})
            yield quality.Batch(directory, [example], {("full_prefill", example.example_id): [number]}, {(arm, example.example_id): arm for arm in ("vanilla_prefill", "infoflow_kv_50")})

    rows = list(quality.serve(LLM(), batches(), arms=["full_prefill", "vanilla_prefill", "infoflow_kv_50"], sampling=lambda transfer: transfer, max_model_len=257))

    assert [transfer for _, transfer in asked] == [None, "vanilla_prefill", "infoflow_kv_50"] * 2 and len({salt for salt, _ in asked}) == 6
    assert [(row["score"], round(row["f1"], 3)) for row in rows[:3]] == [(1.0, 1.0), (0.0, 0.667), (1.0, 1.0)]
    assert "text" not in rows[0] and not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="no room for a whole answer"):
        next(quality.serve(LLM(), batches(), arms=["full_prefill"], sampling=lambda transfer: transfer, max_model_len=256))


def test_a_request_that_did_not_load_or_recompute_fails_the_run():
    quality = _module("development_quality")

    def load(method, success=True):
        return {"event": "load_request", "success": success, "cache_state_attestation": {"cache_method": method}}

    def recompute(method, tokens):
        return {"cache_method": method, "success": True, "recomputed_tokens": tokens, "context_tokens": 100}

    arms = ["full_prefill", "vanilla_prefill", "infoflow_kv_25"]
    telemetry = [load("vanilla_prefill"), load("vanilla_prefill"), load("infoflow_kv_25"), load("infoflow_kv_25"), recompute("infoflow_kv_25", 25), recompute("infoflow_kv_25", 24)]

    assert quality.served_as_asked(telemetry, arms, 2)["recomputed_share"] == {"infoflow_kv_25": [0.24, 0.25]}
    for broken in (telemetry[1:], [load("vanilla_prefill", False), *telemetry[1:]], telemetry[:-1], [*telemetry, recompute("vanilla_prefill", 5)]):
        with pytest.raises(SystemExit):
            quality.served_as_asked(broken, arms, 2)


def test_local_positions_change_only_where_later_documents_are_read():
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    training = _module("attuner_training")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    model = transformers.Qwen3ForCausalLM(config).eval().to(torch.float32)
    prompt = torch.randint(0, 97, (40,), generator=torch.Generator().manual_seed(1)).tolist()
    true, local = training.load_harness(HARNESS), training.load_harness(HARNESS)
    training.encode_documents_locally(local)
    example = true.Example("two", prompt, [12, 30])

    for (key, value), (local_key, local_value) in zip(true.vanilla_cache(model, example, None), local.vanilla_cache(model, example, None), strict=True):
        assert torch.allclose(value, local_value, atol=1e-5) and torch.allclose(key[..., :12, :], local_key[..., :12, :], atol=1e-6)
        assert not torch.allclose(key[..., 12:, :], local_key[..., 12:, :], atol=1e-2)
    alone = local.vanilla_cache(model, true.Example("second", [*prompt[12:30], 1], [18]), None)
    assert torch.allclose(local.vanilla_cache(model, example, None)[0][0][..., 12:, :], alone[0][0], atol=1e-6)

    modules = local.install_q_lora(model, layers=(0, 1))
    assert float(local.kl_loss(model, example, modules, [5, 6, 7])) > 0.0
    assert float(local.kl_loss(model, true.Example("one", prompt, [30]), modules, [5, 6, 7])) < 1e-6


def test_a_training_example_without_a_teacher_answer_stops_the_run(tmp_path):
    pytest.importorskip("torch")
    training = _module("attuner_training")
    harness = training.load_harness(HARNESS)
    (tmp_path / "a.jsonl").write_text(json.dumps({"example_id": "a", "response_token_ids": [1]}) + "\n")
    (tmp_path / "b.jsonl").write_text(json.dumps({"example_id": "b", "response_token_ids": [2]}) + "\n")
    examples = [SimpleNamespace(example_id="a"), SimpleNamespace(example_id="b")]

    assert training.teacher_answers(harness, [tmp_path / "a.jsonl", tmp_path / "b.jsonl"], examples) == {"a": [1], "b": [2]}
    with pytest.raises(SystemExit, match="1 training examples have no teacher answer"):
        training.teacher_answers(harness, [tmp_path / "a.jsonl"], examples)


def test_the_job_runs_each_step_once_and_stops_after_a_failure(tmp_path, monkeypatch):
    job, commands = _module("development_job"), []

    class Node:
        def __init__(self, wheel, local, label):
            self.python, self.local, self.log, self.versions, self.gpu = "python", local, local / "job.log", {}, "test"
            self.log.write_text("log")

        def trainer(self):
            return "trainer-python"

        def base_checkpoint(self):
            return self.local / "base"

        def run(self, command, env=None):
            commands.append((command, env or {}))
            if "merge" in command:
                output = Path(command[command.index("--output-dir") + 1])
                output.mkdir()
                (output / "cachet-reader-adapter.json").write_text("{}")
            elif command[1].endswith("bad.py"):
                raise RuntimeError("no memory")
            else:
                output = Path(command[command.index("--output") + 1])
                (output / "adapter.pt" if output.is_dir() else output).write_bytes(b"result")

    monkeypatch.setattr(job, "Node", Node)
    files = {}
    for name in ("cachet.whl", "train.py", "bad.py", "quality.py", "harness.py", "a.npz", "a.json", "t1.jsonl", "t2.jsonl", "in.jsonl", "adapter.pt", "adapter_config.json"):
        (tmp_path / name).write_text(name)
        files[name] = f"{tmp_path / name}={hashlib.sha256(name.encode()).hexdigest()}"
    trained = {"script": files["train.py"], "harness": files["harness.py"], "tokens": files["a.npz"], "ids": files["a.json"], "teachers": files["t1.jsonl"], "teachers-added": files["t2.jsonl"]}
    train = {"name": "local", "kind": "train", "dataset": "train-hotpotqa", "positions": "local", "files": trained}
    scored = {"script": files["quality.py"], "input": files["in.jsonl"], "adapter.pt": files["adapter.pt"], "adapter_config.json": files["adapter_config.json"]}
    score = {"name": "score", "kind": "quality", "dataset": "hotpotqa", "arms": "attuner", "end": 5, "merge": {"source": "test", "document_positions": "segment_start"}, "files": scored, "files_env": {"X": "input"}}
    volume = tmp_path / "volume"

    def run(*steps):
        return job.main(["--run-label", "t", "--output-dir", str(volume), "--wheel", files["cachet.whl"], "--local-root", str(tmp_path / "node"), *(value for step in steps for value in ("--step", json.dumps(step)))])

    assert run(train, score) == 0
    (training, _), (merge, _), (quality, env) = commands
    assert training[0] == "trainer-python" and training.count("--teachers") == 2 and training[training.index("--positions") + 1] == "local"
    assert merge[-2:] == ["--document-positions", "segment_start"] and quality[-2:] == ["--end", "5"] and "--served-revision" not in quality
    assert Path(env["X"]).name == "in.jsonl"
    complete = json.loads((volume / "score" / "complete.json").read_text())
    assert set(complete["files"]) == {"cachet-reader-adapter.json", "rows.jsonl"} and (volume / "local" / "adapter.pt").read_bytes() == b"result"

    assert run(train, score) == 0 and len(commands) == 3
    with pytest.raises(RuntimeError):
        run({**train, "name": "bad", "files": {**trained, "script": files["bad.py"]}})
    assert "RuntimeError: no memory" in (volume / "STOP").read_text()
    with pytest.raises(SystemExit, match="not started"):
        run(train)
