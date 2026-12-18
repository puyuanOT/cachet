from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "attuner-upstream-reproduction"


def _job():
    spec = importlib.util.spec_from_file_location("attuner_job", EVIDENCE_DIR / "attuner_job.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def test_attuner_plan_and_job_pin_the_same_upstream_model_and_data():
    plan, job = _plan(), _job()

    assert (plan["upstream"]["commit"], plan["model"]["id"], plan["model"]["revision"]) == (
        job.UPSTREAM_COMMIT,
        job.MODEL_ID,
        job.MODEL_REVISION,
    )
    assert plan["datasets"]["musique"]["sha256"] == job.MUSIQUE_SHA256
    assert plan["datasets"]["musique"]["fallback"] == f"{job.MUSIQUE_MIRROR}@{job.MUSIQUE_MIRROR_REVISION}"
    assert plan["steps"] == list(job.STEPS)
    assert plan["ablation_patch"]["sha256"] == hashlib.sha256((EVIDENCE_DIR / "pic_pos_attuner.patch").read_bytes()).hexdigest()
    assert plan["model"]["enable_thinking"] is False


def test_attuner_plan_targets_and_rule_match_the_readme():
    plan = _plan()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    targets = plan["paper_targets"]["values"]

    assert "Status: **pre-registered; runs pending.**" in readme
    for method in ("full", "pic", "attuner"):
        for dataset in ("musique", "personamem_v2", "theoremqa", "champ"):
            assert f"{targets[method][dataset]:.2f}" in readme
    assert plan["decision"] == {
        "attuner_musique_f1_max_distance_from_paper": 3.0,
        "full_prefill_max_distance_from_paper": {"musique": 3.0, "personamem_v2": 3.0},
        "musique_attuner_minus_pic_interval_low_above": 0.0,
    }
    assert "the 95% interval of mean(Attuner − PIC) F1, paired by example, lies above 0" in readme
    assert "more than 1.5 below the PIC adapter's" in readme
    assert "BigCodeBench, Table 2's third in-domain task, is not evaluated" in readme
    assert "capped at 100 GPU-hours" in readme
    assert set(plan["evaluation"]["datasets"]) == {"musique", "personamem_v2", "theoremqa", "champ"}


def test_attuner_job_steps_run_upstream_commands_without_bigcodebench_evaluation():
    job = _job()
    model = "/local_disk0/attuner-repro/upstream/models/Qwen3-4B"
    pilot = job.step_commands("pilot", model)
    train = job.step_commands("train", model)
    evaluation = job.step_commands("eval", model)
    ablation = job.step_commands("train_pos", model) + job.step_commands("eval_pos", model)

    assert [label for label, _, _ in pilot] == ["pilot-musique", "pilot-timing"]
    assert pilot[0][2][pilot[0][2].index("--limit") + 1] == "500"
    assert pilot[0][2][pilot[0][2].index("--methods") + 1] == "full,pic"
    assert train[0][2][:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", "-m"]
    assert all("bigcodebench" not in " ".join(argv) for _, _, argv in pilot + evaluation)
    assert {argv[argv.index("--methods") + 1] for _, _, argv in evaluation} == {"full,pic", "position_oracle", "pic_attuner"}
    assert all(copy == "upstream" for _, copy, _ in pilot + train + evaluation)
    assert all(copy == "pos" for _, copy, _ in ablation)
    assert ablation[1][2][ablation[1][2].index("--methods") + 1] == "pic_pos_attuner"
    assert all(argv[argv.index("--model") + 1] == model for _, _, argv in pilot + train + evaluation + ablation)
    with pytest.raises(ValueError):
        job.step_commands("setup", model)


@pytest.mark.parametrize(("value", "seen"), [("0", None), ("1", "1")])
def test_attuner_job_env_drops_only_a_zero_fips_override_and_shadows_only_for_the_patched_copy(tmp_path, value, seen):
    job = _job()
    base = {"OPENSSL_FORCE_FIPS_MODE": value, "PYTHONPATH": "/elsewhere", "PATH": "/usr/bin"}

    unpatched = job.child_env(base, tmp_path)
    patched = job.child_env(base, tmp_path, tmp_path / "upstream-pos")

    assert unpatched.get("OPENSSL_FORCE_FIPS_MODE") == seen
    assert "PYTHONPATH" not in unpatched
    assert patched["PYTHONPATH"].split(":") == [str(tmp_path / "upstream-pos" / "src"), str(tmp_path / "upstream-pos")]
    assert unpatched["HF_HOME"] == str(tmp_path / "hf") and unpatched["PATH"] == "/usr/bin"


def test_attuner_job_keeps_scores_but_no_answers_or_ground_truth():
    job = _job()
    rows = job.score_rows(
        {
            "details": [
                {"instance_id": "a", "correct": True, "extracted_answer": "42", "ground_truth": "42", "skill_annotations": ["s"]},
                {"instance_id": "b", "correct": False, "answer_em": 0.0, "answer_f1": 0.5},
            ]
        }
    )

    assert rows == [{"instance_id": "a", "correct": True}, {"instance_id": "b", "correct": False, "answer_em": 0.0, "answer_f1": 0.5}]


def test_attuner_personamem_subset_is_a_fixed_random_thousand_in_file_order(tmp_path):
    job, plan = _job(), _plan()
    spec = plan["evaluation"]["personamem_v2_subset"]
    lines = [json.dumps({"instance_id": f"persona-{index:04d}", "messages": [index]}) for index in range(5000)]
    prepared = tmp_path / "personamem_v2"
    prepared.mkdir()
    (prepared / "test.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    subset = job.personamem_subset_lines(lines)
    first = job.apply_personamem_subset(prepared)
    second = job.apply_personamem_subset(prepared)

    assert (spec["size"], spec["seed"], spec["source_examples"]) == (
        job.PERSONAMEM_SUBSET_SIZE,
        job.PERSONAMEM_SUBSET_SEED,
        job.PERSONAMEM_EXAMPLES,
    )
    assert plan["evaluation"]["datasets"]["personamem_v2"] == len(subset) == 1000
    assert subset == [line for line in lines if line in set(subset)]
    assert (prepared / "test.jsonl").read_text(encoding="utf-8") == "".join(line + "\n" for line in subset)
    assert (prepared / "test.full.jsonl").read_text(encoding="utf-8") == "".join(line + "\n" for line in lines)
    assert first == second and first["examples"] == 1000
    with pytest.raises(SystemExit):
        job.personamem_subset_lines(lines[:-1])


def test_attuner_ablation_patch_only_adds_the_pic_pos_student():
    patch = (EVIDENCE_DIR / "pic_pos_attuner.patch").read_text(encoding="utf-8")
    files = re.findall(r"^diff --git a/(\S+) b/", patch, flags=re.MULTILINE)
    removed = [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]
    added = [line for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]

    assert files == ["configs/qwen3_4b_pic_pos.yaml", "src/attuner/config.py", "src/attuner/runtime.py", "src/attuner/train.py"]
    assert len(removed) == 6
    assert all("pic_attuner" in line or "position_oracle" in line for line in removed)
    assert "+  student_method: pic_pos_attuner" in added
    assert any('runtime.config["training"].get("student_method", "pic_attuner")' in line for line in added)
