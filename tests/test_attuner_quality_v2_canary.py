from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "attuner-quality-v2-canary"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"attuner_canary_{name}", EVIDENCE_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def test_attuner_canary_plan_matches_the_readme_and_license():
    plan = _plan()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert plan["model"]["revision"] in readme
    assert plan["geometry"] == "true_positions"
    assert set(plan["training_data"]["untrained"]) == {"niah", "biography"}
    assert "the 95% interval of mean(Attuner − Vanilla KV) of the primary metric (paired by example, per-dataset adapter) lies above 0" in readme
    assert "Phase 1B is capped at 80 GPU-hours" in readme
    assert plan["harness_license"]["sha256"] == hashlib.sha256((EVIDENCE_DIR / "ATTUNER_LICENSE").read_bytes()).hexdigest()
    assert (EVIDENCE_DIR / "ATTUNER_LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")
    assert sum(plan["canary"]["examples"].values()) == 654


def test_attuner_canary_job_runs_the_planned_steps_and_arms():
    job, plan = _load("canary_job"), _plan()
    kwargs = {"harness": "h.py", "model": "m", "data": "d", "out": "o"}
    pilot = job.step_commands("teachers_pilot", **kwargs)
    teachers = job.step_commands("teachers", **kwargs)
    train = job.step_commands("train", **kwargs)
    canary = job.step_commands("canary", **kwargs)

    assert job.MODEL_REVISION == plan["model"]["revision"]
    assert [argv[argv.index("--limit") + 1] for _, argv in pilot] == ["100", "100"]
    assert all("--limit" not in argv for _, argv in teachers)
    assert [argv[argv.index("--output") + 1] for _, argv in pilot] == [argv[argv.index("--output") + 1] for _, argv in teachers]
    assert {label: argv[argv.index("--datasets") + 1].split(",") for label, argv in train} == {
        f"train-{name}": datasets for name, datasets in plan["adapters"].items()
    }
    arms = {(argv[argv.index("--datasets") + 1].removeprefix("canary-"), argv[argv.index("--arm") + 1],
             argv[argv.index("--adapter") + 1].rsplit("/", 1)[-1] if "--adapter" in argv else None) for _, argv in canary}
    expected = {(dataset, arm, None) for arm in ("full", "vanilla") for dataset in plan["canary"]["arms"][arm]}
    expected |= {(dataset, "attuner", adapter) for dataset, adapter in plan["canary"]["arms"]["attuner"].items() if adapter}
    expected |= {(dataset, "attuner", adapter) for dataset, adapter in plan["canary"]["arms"]["attuner_mixed"].items()}
    assert arms == expected
    assert job.child_env({"OPENSSL_FORCE_FIPS_MODE": "0", "PYTHONPATH": "x"}, Path("/tmp")).get("OPENSSL_FORCE_FIPS_MODE") is None
    with pytest.raises(ValueError):
        job.step_commands("setup", **kwargs)


def test_attuner_training_sample_is_fixed_and_tokens_must_compose(monkeypatch):
    builder, plan = _load("build_training_data"), _plan()
    ids = [f"q{index:05d}" for index in range(5000)]

    assert (builder.TRAIN_EXAMPLES, builder.SAMPLE_SEED) == (
        plan["training_data"]["examples_per_dataset"],
        plan["training_data"]["sample_seed"],
    )
    assert builder.sample_ids(ids) == builder.sample_ids(list(reversed(ids)))
    assert len(builder.sample_ids(ids)) == 4000
    with pytest.raises(ValueError):
        builder.sample_ids(ids + ids[:1])

    class Tokenizer:
        def __call__(self, text, add_special_tokens):
            return {"input_ids": [ord(character) for character in text]}

    example = type("Example", (), {"dataset": "hotpotqa", "example_id": "e"})()
    monkeypatch.setattr(builder, "build_prefill_prompt", lambda _: "ABCDEFG")
    monkeypatch.setattr(builder, "benchmark_cache_prefix_segments", lambda _: (("0", "ABC"), ("1", "DE")))
    assert builder.example_tokens(Tokenizer(), example) == ([65, 66, 67, 68, 69, 70, 71], [3, 5])
    monkeypatch.setattr(builder, "benchmark_cache_prefix_segments", lambda _: (("0", "ABC"), ("1", "XE")))
    with pytest.raises(ValueError, match="do not compose"):
        builder.example_tokens(Tokenizer(), example)
    monkeypatch.setattr(builder, "benchmark_cache_prefix_segments", lambda _: (("0", "ABCDEFG"),))
    with pytest.raises(ValueError, match="no live suffix"):
        builder.example_tokens(Tokenizer(), example)


def test_attuner_harness_pins_the_recipe_and_validates_segments():
    pytest.importorskip("torch")
    harness, plan = _load("attuner_cachet"), _plan()
    recipe = plan["recipe"]

    assert (harness.RANK, harness.ALPHA, list(harness.LAYERS), harness.LEARNING_RATE, harness.WEIGHT_DECAY) == (
        recipe["rank"], recipe["alpha"], recipe["layers"], recipe["learning_rate"], recipe["weight_decay"])
    assert (harness.GLOBAL_BATCH, harness.EPOCHS, harness.SEED, harness.MAX_GRAD_NORM, harness.MAX_NEW_TOKENS) == (
        recipe["global_batch"], recipe["epochs"], recipe["seed"], recipe["max_grad_norm"], recipe["max_new_tokens"])
    assert harness.Example("e", list(range(10)), [3, 7]).cached_length == 7
    for ends in ([], [0, 4], [4, 4], [3, 10], [6, 3]):
        with pytest.raises(ValueError):
            harness.Example("e", list(range(10)), ends)


def test_attuner_harness_student_matches_vanilla_and_full_prefill_where_it_must():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    harness = _load("attuner_cachet")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    model = transformers.Qwen3ForCausalLM(config).eval().to(torch.float32)
    prompt = torch.randint(0, 97, (40,), generator=torch.Generator().manual_seed(1)).tolist()
    single, multi = harness.Example("one", prompt, [30]), harness.Example("two", prompt, [12, 30])

    full, _ = harness.prompt_state(model, single, "full", None)
    vanilla, _ = harness.prompt_state(model, single, "vanilla", None)
    modules = harness.install_q_lora(model, layers=(0, 1))

    assert torch.allclose(full, vanilla, atol=1e-5, rtol=0)
    assert float(harness.kl_loss(model, single, modules, [5, 6, 7])) < 1e-6
    assert float(harness.kl_loss(model, multi, modules, [5, 6, 7])) > 0.0


def test_attuner_vllm_canary_plan_matches_its_readme_and_the_transformers_canary():
    vllm_dir = EVIDENCE_DIR.parent / "attuner-vllm-canary"
    plan = json.loads((vllm_dir / "campaign-plan.json").read_text(encoding="utf-8"))
    readme = " ".join((vllm_dir / "README.md").read_text(encoding="utf-8").split())
    canary = _plan()

    assert "Status: **complete; `engine_validation` and `live_canary` passed.**" in readme
    assert plan["model"] == canary["model"]
    assert plan["bootstrap"] == canary["bootstrap"]
    for dataset in ("hotpotqa", "musique"):
        assert plan["data"]["inputs_sha256"][dataset] == canary["canary"]["inputs_sha256"][dataset]
        assert plan["data"]["inputs_sha256"][dataset] in readme
    assert [job["id"] for job in plan["jobs"]] == [
        "smoke-layerwise", "smoke-serial", "vanilla-hotpotqa", "attuner-hotpotqa", "vanilla-musique", "attuner-musique",
    ]
    assert all(job["checkpoint"] == job["dataset"] for job in plan["jobs"] if job["cache_method"] == "attuner")
    assert plan["decisions"]["live_canary"]["transformers_reference"]["max_abs_point_difference"] == 0.05
    assert "the point difference is within ±0.05" in readme
    assert plan["budget"]["phase_gpu_hours_cap"] == canary["budget"]["phase_gpu_hours_cap"] == 80


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "attuner-quality-v2-canary.json").read_text(encoding="utf-8"))


def test_attuner_canary_record_recomputes_exactly_and_the_readme_cites_it():
    verifier, record = _load("verify_attuner_canary"), _record()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert verifier.verify(record) == []
    assert record["decision"] == "attuner_beats_vanilla" and record["criteria"]["attuner_beats_vanilla"]["passed"] is True
    assert "Status: **complete; G1 passed.**" in readme
    assert f"`{record['closed_record_sha256']}`" in readme
    assert record["pre_registration_commit"] in readme
    assert record["bootstrap"]["seed"] == _plan()["bootstrap"]["seed"]
    for dataset in ("hotpotqa", "musique"):
        difference = record["datasets"][dataset]["primary"]["differences"]["attuner_minus_vanilla"]
        assert f"+{difference['point']:.3f} [+{difference['ci95'][0]:.3f}, +{difference['ci95'][1]:.3f}]" in readme


def test_attuner_canary_record_keeps_no_text():
    record = _record()
    allowed = {"example_id", "documents", "prompt_tokens", "prompt_sha256_16", "scores", "exploratory_scores", "parser",
               "completion_tokens", "finish", "output_sha256_16"}
    for dataset, cell in record["datasets"].items():
        for example in cell["examples"]:
            assert set(example) <= allowed, dataset
            assert all(len(value) == 16 for value in example["output_sha256_16"].values())


def test_attuner_canary_verifier_rejects_altered_scores_decisions_and_seals():
    verifier, record = _load("verify_attuner_canary"), _record()

    altered = json.loads(json.dumps(record))
    example = altered["datasets"]["musique"]["examples"][0]
    example["scores"]["attuner"] = 1.0 - example["scores"]["attuner"]
    assert "musique/primary/attuner: mean or interval differs from the examples" in verifier.verify(altered, bootstrap_intervals=False)
    flipped = {**record, "decision": "attuner_does_not_beat_vanilla"}
    assert any(issue.startswith("decision must be") for issue in verifier.verify(flipped, bootstrap_intervals=False))
    unsealed = {**record, "run_hours": record["run_hours"] + 1}
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap_intervals=False)
    truncated = json.loads(json.dumps(record))
    truncated["datasets"]["niah"]["examples"] = truncated["datasets"]["niah"]["examples"][:-1]
    assert "niah: record must hold 54 distinct examples" in verifier.verify(truncated, bootstrap_intervals=False)
