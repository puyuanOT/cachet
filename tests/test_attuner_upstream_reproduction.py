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

    assert "Status: **complete; Attuner's Qwen3-4B result reproduced, and the next phase trains on true positions.**" in readme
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


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_attuner_reproduction", EVIDENCE_DIR / "verify_attuner_reproduction.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_record(verifier, values: dict[str, float]) -> dict:
    plan = _plan()
    scores = {}
    for dataset, count in plan["evaluation"]["datasets"].items():
        entry = {"metric": "answer_f1" if dataset == "musique" else "correct", "ids": [f"{dataset}-{index}" for index in range(count)]}
        for method in verifier.expected_methods(plan, dataset):
            entry[method] = [values.get(f"{dataset}:{method}", values[method])] * count
        scores[dataset] = entry
    ids = sorted(scores["personamem_v2"]["ids"])
    record = {
        "record_type": verifier.RECORD_TYPE,
        "plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest(),
        "scores": scores,
        "data": {"personamem_subset": {"ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()}},
        "runs": [{"hours": 1.25}, {"hours": 2.5}],
        "diagnostic_hours": 0.25,
        "bootstrap": {"resamples": 50, "seed": plan["bootstrap"]["seed"]},
    }
    record["derived"] = verifier.derive(record, plan, resamples=50)
    record["closed_record_sha256"] = ""
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    return record


_AT_PAPER = {
    "full": 0.6101,
    "pic": 0.4869,
    "pic_attuner": 0.5806,
    "position_oracle": 0.5,
    "pic_pos_attuner": 0.58,
    "personamem_v2:full": 0.5328,
}


def test_attuner_verifier_reproduces_a_record_at_the_papers_numbers():
    verifier = _verifier()
    record = _synthetic_record(verifier, _AT_PAPER)

    assert verifier.verify(record) == []
    assert record["derived"]["upstream_reproduction"] == "reproduced"
    assert record["derived"]["geometry"] == "true_positions"
    assert record["derived"]["run_hours"] == 4.0
    assert record["derived"]["comparisons"]["musique:pic_attuner-pic"] == {"mean_difference": 9.37, "ci95": [9.37, 9.37]}


def test_attuner_verifier_applies_each_criterion_and_the_geometry_rule():
    verifier = _verifier()
    far_full = _synthetic_record(verifier, {**_AT_PAPER, "personamem_v2:full": 0.49})
    no_gain = _synthetic_record(verifier, {**_AT_PAPER, "pic_attuner": 0.4869, "musique:pic_pos_attuner": 0.4869})
    local = _synthetic_record(verifier, {**_AT_PAPER, "musique:pic_pos_attuner": 0.565})

    assert far_full["derived"]["criteria"]["full_prefill_within_tolerance"] is False
    assert far_full["derived"]["upstream_reproduction"] == "not_reproduced"
    assert no_gain["derived"]["criteria"]["musique_attuner_minus_pic_above_zero"] is False
    assert no_gain["derived"]["criteria"]["attuner_musique_within_tolerance"] is False
    assert local["derived"]["geometry"] == "local_positions"


def test_attuner_verifier_rejects_altered_scores_subsets_and_seals():
    import copy

    verifier = _verifier()
    record = _synthetic_record(verifier, _AT_PAPER)

    altered = copy.deepcopy(record)
    altered["scores"]["musique"]["pic"][0] = 1.0
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "derived means differs from the values recomputed from the record" in verifier.verify(altered, bootstrap=False)

    resampled = copy.deepcopy(record)
    resampled["scores"]["personamem_v2"]["ids"][0] = "another-persona"
    resampled["closed_record_sha256"] = verifier.closed_sha256(resampled)
    assert verifier.verify(resampled, bootstrap=False) == ["PersonaMem-v2 examples differ from the recorded subset"]

    unsealed = copy.deepcopy(record)
    unsealed["diagnostic_hours"] = 9.0
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "attuner-upstream-reproduction.json").read_text(encoding="utf-8"))


def test_attuner_record_recomputes_its_point_values_and_decision():
    verifier = _verifier()
    record = _record()

    assert verifier.verify(record, bootstrap=False) == []
    assert record["derived"]["upstream_reproduction"] == "reproduced"
    assert record["derived"]["geometry"] == "true_positions"
    assert all(record["derived"]["criteria"].values())


def test_attuner_record_matches_the_readme_and_keeps_no_text():
    record = _record()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    serialized = json.dumps(record)

    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme and all(commit in readme for commit in record["amendment_commits"])
    assert "Decision: `upstream_reproduction`: **reproduced**." in readme
    assert f"{record['derived']['run_hours']:.2f} of its 100 GPU-hours" in readme
    assert record["derived"]["run_hours"] <= _plan()["budget"]["gpu_hours_cap"]
    assert [run["label"] for run in record["runs"]] == ["1a-r1", "1a-r2", "1a-r3", "1a-r4"]
    for forbidden in ("raw_output", "extracted_answer", "ground_truth", "prompt_token_ids", "messages", "opentable", "1216-052918"):
        assert forbidden not in serialized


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
