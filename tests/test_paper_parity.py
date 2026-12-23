"""Tests of the paper comparison's plan and Attuner's retraining driver."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "paper-parity"
BASE_DRIVER = APPENDIX / "attuner-upstream-reproduction" / "attuner_job.py"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("attuner_retrain_job", EVIDENCE_DIR / "attuner_retrain_job.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_plan_pins_its_references_and_phase_1as_sources():
    attuner, earlier = PLAN["attuner"], json.loads((APPENDIX / "attuner-upstream-reproduction" / "campaign-plan.json").read_text(encoding="utf-8"))
    assert attuner["base_driver_sha256"] == _sha(BASE_DRIVER)
    assert attuner["phase_1a_record_sha256"] == _sha(APPENDIX / attuner["phase_1a_record"])
    assert attuner["upstream_archive_sha256"] == earlier["upstream"]["archive_sha256"]
    assert attuner["patch_sha256"] == _sha(APPENDIX / "attuner-upstream-reproduction" / "pic_pos_attuner.patch")
    assert attuner["model"] == f"{earlier['model']['id']}@{earlier['model']['revision']}"
    for method in ("kv_packet", "infoflow_kv"):
        assert PLAN[method]["reference_record_sha256"] == _sha(APPENDIX / PLAN[method]["reference_record"])
    assert {"data/prepared/mixed12k/train.jsonl", "data/prepared/musique/test.jsonl"} <= attuner["prepared_data_sha256"].keys()


def test_the_readme_states_the_plans_rules():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    rule = PLAN["pass_rule"]
    assert (rule["full_prefill_max_abs_mean_difference"], rule["method_interval_within_per_dataset"], rule["method_interval_within_pooled"]) == (0.03, 0.05, 0.03)
    for phrase in (
        "full prefill by more than 0.03 on a dataset", "lies within ±0.05 on every dataset and within ±0.03 over all of the method's datasets together",
        "Cachet also chooses is at least 0.9", "wider than ±0.025 on 500 examples", "within 3.0 of the paper's 58.06",
        "by at least 0.15 with a 95% interval that excludes 0", "10,000 paired bootstrap resamples of examples, with seed 20261223",
        "capped at 100 GPU-hours", "passes 80", "at most six at once", "read back with a matching SHA-256", "nothing is tuned on them",
    ):
        assert phrase in readme, phrase
    assert PLAN["budget"]["cap_gpu_hours"] == 100 and PLAN["budget"]["projection_stop_gpu_hours"] == 80


def test_the_gap_questions_are_quality_v2s_and_the_quoted_shares_recompute():
    upstream = json.loads((APPENDIX / PLAN["infoflow_kv"]["reference_record"]).read_text(encoding="utf-8"))["secondary"]["nosink"]
    for dataset, share in (("hotpotqa", 0.89), ("musique", 0.96)):
        scores = upstream[dataset]
        assert len(scores["ids"]) == PLAN["gap"]["questions"][dataset] == 199
        full, plain, method = (sum(scores[arm]) / 199 for arm in ("baseline", "no_recompute", "guided_recompute_norm"))
        assert (method - plain) / (full - plain) == pytest.approx(share, abs=0.006)


def test_shards_cover_each_source_once(driver):
    assert sum(driver.SOURCES.values()) == 12000
    for total in driver.SOURCES.values():
        assert sum(driver.shard_size(total, shard, 4) for shard in range(4)) == total
    assert [driver.shard_size(10, shard, 4) for shard in range(4)] == [3, 3, 2, 2]


def test_prepared_data_must_be_phase_1as(driver):
    expected = PLAN["attuner"]["prepared_data_sha256"]
    driver.check_prepared_data({**expected, "data/raw/other": "x"}, expected)
    with pytest.raises(SystemExit, match="musique/train.jsonl"):
        driver.check_prepared_data({**expected, "data/prepared/musique/train.jsonl": "0" * 64}, expected)


def test_keep_fails_when_the_volume_copy_differs(driver, tmp_path, monkeypatch):
    local = tmp_path / "adapter.pt"
    local.write_bytes(b"weights")
    assert driver.keep(local, tmp_path / "volume" / "adapter.pt") == {"path": "adapter.pt", "bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}
    monkeypatch.setattr(driver.shutil, "copyfile", lambda source, target: Path(target).write_bytes(b"weight"))
    with pytest.raises(SystemExit, match="does not match"):
        driver.keep(local, tmp_path / "volume" / "again.pt")


@pytest.fixture
def campaign(driver, tmp_path, monkeypatch):
    """The driver with the base driver's node work stubbed: upstream commands write what upstream would."""

    commands: list[list[str]] = []
    fail: set[str] = set()

    def load_base(path, expected_sha256):
        assert expected_sha256 == PLAN["attuner"]["base_driver_sha256"]
        spec = importlib.util.spec_from_file_location("attuner_job", path)
        base = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, base)
        spec.loader.exec_module(base)
        base.setup = lambda job: None
        base.prepare = lambda job: job.status.update(data_sha256=PLAN["attuner"]["prepared_data_sha256"])
        base.collect_scores = lambda job, label, copy, argv: (job.out / "scores" / f"{label}.json").write_text("{}")

        def sh(job, cmd, *, log, cwd=None, env=None):
            argv = cmd[1:]
            commands.append(argv)
            option = lambda name: argv[argv.index(name) + 1]  # noqa: E731
            if "--worker" in argv:
                if option("--datasets") in fail:
                    return 1
                name, shard, shards = option("--datasets"), int(option("--shard")), int(option("--shards"))
                part = Path(cwd) / driver.TEACHERS / name / "parts" / f"{shard}.jsonl"
                part.parent.mkdir(parents=True, exist_ok=True)
                done = len(part.read_text().splitlines()) if part.exists() else 0
                with part.open("a") as handle:
                    for index in range(done, driver.shard_size(driver.SOURCES[name], shard, shards)):
                        handle.write(json.dumps({"instance_id": f"{name}-{shard}-{index}"}) + "\n")
            elif "--collect" in argv:
                for name in driver.SOURCES:
                    parts = sorted((Path(cwd) / driver.TEACHERS / name / "parts").glob("*.jsonl"))
                    merged = Path(cwd) / driver.MERGED_TEACHERS / f"{name}.jsonl"
                    merged.parent.mkdir(parents=True, exist_ok=True)
                    merged.write_text("".join(part.read_text() for part in parts))
            elif "attuner.train" in argv:
                output = Path(cwd) / option("--output")
                (output / "adapter").mkdir(parents=True)
                for name in ("adapter/adapter.pt", "adapter/adapter_config.json", "summary.json", "run_manifest.json"):
                    (output / name).write_text(name)
            else:
                assert (Path(cwd) / option("--adapter") / "adapter.pt").exists()
                predictions = Path(cwd) / option("--output") / option("--methods") / "musique" / "predictions.jsonl"
                predictions.parent.mkdir(parents=True)
                predictions.write_text("{}\n")
            return 0

        base.Job.sh = sh
        return base

    monkeypatch.setattr(driver, "load_base", load_base)
    monkeypatch.setattr(driver, "SOURCES", {"musique": 10, "bigcodebench": 9, "personamem_v2": 8})

    def run(step: str, label: str, *, shard: int = 0, node: str = "") -> int:
        return driver.main([
            "--step", step, "--run-label", label, "--output-dir", str(tmp_path / "volume" / "runs" / label), "--keep-dir", str(tmp_path / "volume" / "kept"),
            "--plan", str(EVIDENCE_DIR / "campaign-plan.json"), "--base-driver", str(BASE_DRIVER), "--upstream-archive", "unused", "--patch", "unused",
            "--shard", str(shard), "--shards", "2", "--local-root", str(tmp_path / f"node-{node or label}"), "--mirror-interval-s", "3600",
        ])

    return SimpleNamespace(run=run, commands=commands, fail=fail, kept=tmp_path / "volume" / "kept", runs=tmp_path / "volume" / "runs")


def test_collection_resumes_on_a_new_node_and_training_keeps_every_output(driver, campaign):
    # A lost node left four of shard 0's five MuSiQue answers on the Volume.
    part = campaign.kept / "teachers" / "parts" / "musique" / "0.jsonl"
    part.parent.mkdir(parents=True)
    part.write_text("".join(json.dumps({"instance_id": f"earlier-{index}"}) + "\n" for index in range(4)))

    assert campaign.run("collect_shard", "teachers-0", shard=0) == 0
    assert campaign.run("collect_shard", "teachers-1", shard=1) == 0
    assert [json.loads(line)["instance_id"] for line in part.read_text().splitlines()] == [f"earlier-{index}" for index in range(4)] + ["musique-0-4"]
    manifest = json.loads((campaign.kept / "teachers" / "shard-0-of-2.json").read_text())
    assert manifest["files"]["musique"] == {"answers": 5, "bytes": part.stat().st_size, "path": "0.jsonl", "sha256": _sha(part)}

    for step, name, method in (("train_local", "local-positions", "pic_attuner"), ("train_true", "true-positions", "pic_pos_attuner")):
        assert campaign.run(step, name) == 0
        kept = campaign.kept / "adapters" / name
        files = json.loads((kept / "manifest.json").read_text())["files"]
        assert files["adapter/adapter.pt"]["sha256"] == _sha(kept / "adapter" / "adapter.pt")
        assert (kept / "musique-predictions.jsonl").exists()
        assert campaign.commands[-1][campaign.commands[-1].index("--methods") + 1] == method
        status = json.loads((campaign.runs / name / "status.json").read_text())
        assert status["phase"] == "complete" and set(status["steps"]) >= {"merge-teachers", f"eval-{name}"}
    assert {name: len((campaign.kept / "teachers" / "merged" / f"{name}.jsonl").read_text().splitlines()) for name in driver.SOURCES} == driver.SOURCES


def test_a_failed_job_keeps_its_retries_from_starting(campaign):
    campaign.fail.add("bigcodebench")
    with pytest.raises(SystemExit, match="collect-bigcodebench-0 failed with 1"):
        campaign.run("collect_shard", "teachers-0")
    # The answers finished before the failure are on the Volume.
    assert len((campaign.kept / "teachers" / "parts" / "musique" / "0.jsonl").read_text().splitlines()) == 5
    ran = len(campaign.commands)
    with pytest.raises(SystemExit, match="teachers-0 not started: teachers-0 failed: SystemExit: collect-bigcodebench-0 failed with 1"):
        campaign.run("collect_shard", "teachers-0", node="replacement")
    assert len(campaign.commands) == ran


def test_training_refuses_a_teacher_part_that_changed(campaign):
    for shard in (0, 1):
        campaign.run("collect_shard", f"teachers-{shard}", shard=shard)
    with (campaign.kept / "teachers" / "parts" / "personamem_v2" / "1.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(SystemExit, match="differs from the SHA-256 its manifest records"):
        campaign.run("train_local", "local-positions")
