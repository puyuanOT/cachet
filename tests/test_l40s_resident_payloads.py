from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "vllm-0300-l40s-resident-payloads"
SOURCE_PLAN = APPENDIX / "vllm-0300-bf16-latency" / "campaign-plan.json"
DATASETS = ("biography", "hotpotqa", "musique", "niah")


def _runner():
    spec = importlib.util.spec_from_file_location("resident_same_node_runner", EVIDENCE_DIR / "same_node_runner.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def test_resident_plan_runs_each_dataset_once_in_balanced_order_with_the_16k_inputs():
    plan = _plan()
    source = json.loads(SOURCE_PLAN.read_text(encoding="utf-8"))
    inputs = {item["dataset"]: item["sha256"] for item in source["inputs"] if item["context_tokens"] == 16384}

    assert plan["source_plan_sha256"] == hashlib.sha256(SOURCE_PLAN.read_bytes()).hexdigest()
    assert {dataset: item["sha256"] for dataset, item in plan["inputs"].items()} == inputs
    assert plan["serving"] == {
        "concurrency": [1, 2, 4],
        "context_tokens": 16384,
        "forced_output_tokens": 256,
        "repeats": 2,
        "warmups_per_arm": 1,
    }
    assert (plan["method"], plan["hardware"]["node_type"], plan["hardware"]["hardware_target"]) == (
        "vanilla",
        "g6e.8xlarge",
        "aws-g6e-l40s",
    )
    jobs = plan["jobs"]
    assert sorted(job["dataset"] for job in jobs) == list(DATASETS)
    assert sorted(tuple(job["passes"]) for job in jobs) == [("cold", "resident")] * 2 + [("resident", "cold")] * 2
    assert all(job["input_sha256"] == inputs[job["dataset"]] for job in jobs)
    assert jobs[0]["job_id"] == plan["pilot"] == "hotpotqa"


def test_resident_readme_pre_registers_the_rule_cap_and_pilot():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert "Status: **pre-registered; runs pending.**" in readme
    assert "if its interval's lower end is above 1, Vanilla KV's TTFT from host RAM beats full prefill's" in readme
    assert "soft cap of 10 run-hours" in readme
    assert "The first job (`hotpotqa`) is a pilot." in readme
    assert "`--release-payload-residency resident`" in readme


def _recording_runner(tmp_path: Path) -> tuple[Path, Path]:
    script = tmp_path / "runner.py"
    log = tmp_path / "log.txt"
    script.write_text(
        "import pathlib, sys\n"
        "root, benchmark_id = pathlib.Path(sys.argv[2]), sys.argv[4]\n"
        "seen = sorted(path.name for path in root.iterdir() if path.name.startswith('cachet-vllm-smoke-'))\n"
        f"open({str(log)!r}, 'a').write(benchmark_id + ':' + ','.join(seen) + '\\n')\n"
        "local_dir = root / ('cachet-vllm-smoke-' + benchmark_id)\n"
        "(local_dir / 'handoffs').mkdir(parents=True)\n"
        "(local_dir / 'handoffs' / 'payload.kvpack').write_bytes(b'x')\n"
        "raise SystemExit(1 if benchmark_id == 'fail' else 0)\n",
        encoding="utf-8",
    )
    return script, log


def _pass(root: Path, benchmark_id: str) -> str:
    return json.dumps(["--local-root", str(root), "--benchmark-id", benchmark_id, "--benchmark-repeats", "2"])


def test_resident_runner_removes_each_pass_local_dir_once_it_succeeds(tmp_path, capsys):
    runner = _runner()
    root = tmp_path / "local_disk0"
    (root / "hf-cache").mkdir(parents=True)
    script, log = _recording_runner(tmp_path)

    exit_code = runner.main(
        [
            "--runner",
            str(script),
            "--remove-local-dir-after-each-pass",
            *("--pass-json", _pass(root, "a")),
            *("--pass-json", _pass(root, "b")),
        ]
    )

    assert exit_code == 0
    assert log.read_text(encoding="utf-8").split() == ["a:", "b:"]
    assert sorted(path.name for path in root.iterdir()) == ["hf-cache"]
    out = capsys.readouterr().out
    assert f"removed {root / 'cachet-vllm-smoke-a'}" in out and f"removed {root / 'cachet-vllm-smoke-b'}" in out


def test_resident_runner_keeps_every_local_dir_without_the_option(tmp_path):
    runner = _runner()
    root = tmp_path / "local_disk0"
    root.mkdir()
    script, log = _recording_runner(tmp_path)

    runner.main(["--runner", str(script), "--pass-json", _pass(root, "a"), "--pass-json", _pass(root, "b")])

    assert log.read_text(encoding="utf-8").split() == ["a:", "b:cachet-vllm-smoke-a"]


def test_resident_runner_stops_at_a_failing_pass_and_keeps_its_dir(tmp_path):
    runner = _runner()
    root = tmp_path / "local_disk0"
    root.mkdir()
    script, log = _recording_runner(tmp_path)

    with pytest.raises(subprocess.CalledProcessError):
        runner.main(
            [
                "--runner",
                str(script),
                "--remove-local-dir-after-each-pass",
                *("--pass-json", _pass(root, "fail")),
                *("--pass-json", _pass(root, "never")),
            ]
        )
    assert log.read_text(encoding="utf-8").split() == ["fail:"]
    assert (root / "cachet-vllm-smoke-fail" / "handoffs" / "payload.kvpack").is_file()


def test_resident_runner_checks_every_pass_before_running_any(tmp_path):
    runner = _runner()
    script, log = _recording_runner(tmp_path)

    with pytest.raises(ValueError, match="plain --benchmark-id"):
        runner.main(
            [
                "--runner",
                str(script),
                "--remove-local-dir-after-each-pass",
                *("--pass-json", _pass(tmp_path, "a")),
                *("--pass-json", json.dumps(["--local-root", str(tmp_path)])),
            ]
        )
    assert not log.exists()


@pytest.mark.parametrize(("value", "seen"), [("0", "unset"), ("1", "1")])
def test_resident_runner_drops_openssl_force_fips_mode_only_when_it_is_zero(tmp_path, monkeypatch, value, seen):
    runner = _runner()
    script = tmp_path / "runner.py"
    log = tmp_path / "log.txt"
    script.write_text(
        "import os\n"
        f"open({str(log)!r}, 'a').write(os.environ.get('OPENSSL_FORCE_FIPS_MODE', 'unset'))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENSSL_FORCE_FIPS_MODE", value)

    runner.main(["--runner", str(script), "--pass-json", '["a"]'])

    assert log.read_text(encoding="utf-8") == seen


def test_resident_runner_script_exits_without_systemexit_when_every_pass_succeeds(tmp_path):
    script = tmp_path / "runner.py"
    script.write_text("raise SystemExit(0)\n", encoding="utf-8")
    probe = (
        "import runpy, sys\n"
        f"sys.argv = ['same_node_runner.py', '--runner', {str(script)!r}, '--pass-json', '[\"a\"]']\n"
        "try:\n"
        f"    runpy.run_path({str(EVIDENCE_DIR / 'same_node_runner.py')!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    print('raised', exc.code)\n"
        "else:\n"
        "    print('returned')\n"
    )
    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "returned"
