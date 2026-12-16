from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "vllm-0300-bf16-latency-l40s"
SOURCE_PLAN = APPENDIX / "vllm-0300-bf16-latency" / "campaign-plan.json"
DATASETS = ("biography", "hotpotqa", "musique", "niah")


def _runner():
    spec = importlib.util.spec_from_file_location("l40s_same_node_runner", EVIDENCE_DIR / "same_node_runner.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def test_l40s_plan_runs_each_dataset_once_per_length_in_balanced_order_with_the_latency_inputs():
    plan = _plan()
    source = json.loads(SOURCE_PLAN.read_text(encoding="utf-8"))
    inputs = {
        str(item["context_tokens"]): {} for item in source["inputs"] if item["context_tokens"] in (16384, 32768)
    }
    for item in source["inputs"]:
        if str(item["context_tokens"]) in inputs:
            inputs[str(item["context_tokens"])][item["dataset"]] = item["sha256"]

    assert plan["source_plan_sha256"] == hashlib.sha256(SOURCE_PLAN.read_bytes()).hexdigest()
    assert {
        context: {dataset: item["sha256"] for dataset, item in by_dataset.items()}
        for context, by_dataset in plan["inputs"].items()
    } == inputs
    assert plan["hardware"] == {
        "gpu_memory_utilization": 0.7,
        "hardware_target": "aws-g6e-l40s",
        "node_type": "g6e.8xlarge",
    }
    assert plan["serving"] == {
        "concurrency": {"16384": [1, 2, 4], "32768": [1, 2]},
        "forced_output_tokens": 256,
        "repeats": 2,
        "warmups_per_arm": 1,
    }
    nodes = plan["nodes"]
    assert len({node["node_id"] for node in nodes}) == len(nodes) == 8
    for context in (16384, 32768):
        at_length = [node for node in nodes if node["context_tokens"] == context]
        assert sorted(node["dataset"] for node in at_length) == list(DATASETS)
        assert sorted(tuple(node["passes"]) for node in at_length) == [
            ("kv_packet", "vanilla"),
            ("kv_packet", "vanilla"),
            ("vanilla", "kv_packet"),
            ("vanilla", "kv_packet"),
        ]
    for dataset in DATASETS:
        orders = {tuple(node["passes"]) for node in nodes if node["dataset"] == dataset}
        assert orders == {("kv_packet", "vanilla"), ("vanilla", "kv_packet")}
    assert all(node["input_sha256"] == inputs[str(node["context_tokens"])][node["dataset"]] for node in nodes)
    assert nodes[0]["node_id"] == plan["pilot"] == "hotpotqa-32k"
    assert nodes[0]["context_tokens"] == 32768


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_bf16_latency_l40s", EVIDENCE_DIR / "verify_bf16_latency_l40s.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "bf16-latency-l40s.json").read_text(encoding="utf-8"))


def test_l40s_record_recomputes_its_point_values():
    assert _verifier().verify(_record(), bootstrap=False) == []


def test_l40s_record_interpretation_is_the_one_the_readme_reports():
    record = _record()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    interpretations = {cell_id: cell["derived"]["interpretation"] for cell_id, cell in record["cells"].items()}

    assert interpretations == dict.fromkeys(
        ("16384-c1", "16384-c2", "16384-c4", "32768-c1", "32768-c2"), "no_cost_beyond_3_percent"
    )
    assert "Interpretation: **KV Packet has no TTFT cost beyond 3% against Vanilla KV in any cell on an L40S**" in readme
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    attempts = {node["node_id"]: [attempt["outcome"] for attempt in node["attempts"]] for node in record["nodes"]}
    assert attempts["hotpotqa-32k"] == ["capacity"] * 7 + ["success"]
    assert all(outcomes == ["success"] for node_id, outcomes in attempts.items() if node_id != "hotpotqa-32k")


def test_l40s_record_keeps_no_text():
    serialized = json.dumps(_record())
    for forbidden in ("output_text", "expected_answer", "prompt_text", "query", "single_user_name", "run_page_url", "@opentable"):
        assert forbidden not in serialized


def test_l40s_verifier_rejects_altered_rows_checks_and_seals():
    import copy

    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    altered["cells"]["32768-c2"]["requests"]["niah-32k"]["kv_packet"][0][verifier.CACHE_TTFT] += 5.0
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "cells differs from the values derived from the record" in verifier.verify(altered, bootstrap=False)

    failed = copy.deepcopy(record)
    next(node for node in failed["nodes"] if node["node_id"] == "musique-16k")["levels"]["4"]["vanilla"]["l40s"] = False
    failed["closed_record_sha256"] = verifier.closed_sha256(failed)
    assert "musique-16k vanilla c4 did not pass its checks" in verifier.verify(failed, bootstrap=False)

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["node_type"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)


def test_l40s_readme_keeps_the_pre_registered_rule_budget_and_pilot():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert "`kv-packet-latency-l40s`, capped at 25" in readme
    assert "The first node (`hotpotqa-32k`) is a pilot." in readme
    assert "lower end is at least 0.97" in readme
    assert "16K at concurrency 4 and 32K at concurrency 2, are primary" in readme
    assert "`--remove-previous-local-dir`" in readme


def test_l40s_runner_runs_each_pass_in_order_with_the_release_runner():
    runner = _runner()

    commands = runner.pass_commands(
        "dbfs:/Volumes/c/s/v/runner.py", [json.dumps(["--benchmark-id", "a"]), json.dumps(["--benchmark-id", "b"])]
    )

    assert commands == [
        [sys.executable, "/dbfs/Volumes/c/s/v/runner.py", "--benchmark-id", "a"],
        [sys.executable, "/dbfs/Volumes/c/s/v/runner.py", "--benchmark-id", "b"],
    ]


@pytest.mark.parametrize("raw", ["[]", "{}", '["a", 1]', '"a"'])
def test_l40s_runner_rejects_a_pass_that_is_not_an_argument_list(raw):
    with pytest.raises(ValueError, match="non-empty JSON array of strings"):
        _runner().pass_commands("/Volumes/c/s/v/runner.py", [raw])


def test_l40s_runner_finds_each_pass_local_dir_from_the_release_runner_arguments():
    runner = _runner()

    assert runner.pass_local_dir(["--benchmark-repeats", "2", "--benchmark-id", "node_a_vanilla"]) == Path(
        "/local_disk0/cachet-vllm-smoke-node_a_vanilla"
    )
    assert runner.pass_local_dir(["--local-root", "/tmp/x", "--benchmark-id", "b"]) == Path(
        "/tmp/x/cachet-vllm-smoke-b"
    )
    for argv in (["--benchmark-repeats", "2"], ["--benchmark-id", "../x"], ["--benchmark-id", ".."]):
        with pytest.raises(ValueError, match="plain --benchmark-id"):
            runner.pass_local_dir(argv)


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


def test_l40s_runner_removes_the_previous_pass_local_dir_before_each_later_pass(tmp_path, capsys):
    runner = _runner()
    root = tmp_path / "local_disk0"
    (root / "hf-cache").mkdir(parents=True)
    script, log = _recording_runner(tmp_path)

    exit_code = runner.main(
        ["--runner", str(script), "--remove-previous-local-dir", "--pass-json", _pass(root, "a"), "--pass-json", _pass(root, "b")]
    )

    assert exit_code == 0
    assert log.read_text(encoding="utf-8").split() == ["a:", "b:"]
    assert sorted(path.name for path in root.iterdir()) == ["cachet-vllm-smoke-b", "hf-cache"]
    assert f"removed {root / 'cachet-vllm-smoke-a'}" in capsys.readouterr().out


def test_l40s_runner_keeps_every_pass_local_dir_without_the_option(tmp_path):
    runner = _runner()
    root = tmp_path / "local_disk0"
    root.mkdir()
    script, log = _recording_runner(tmp_path)

    runner.main(["--runner", str(script), "--pass-json", _pass(root, "a"), "--pass-json", _pass(root, "b")])

    assert log.read_text(encoding="utf-8").split() == ["a:", "b:cachet-vllm-smoke-a"]


def test_l40s_runner_stops_at_the_first_failing_pass_without_removing_its_dir(tmp_path):
    runner = _runner()
    root = tmp_path / "local_disk0"
    root.mkdir()
    script, log = _recording_runner(tmp_path)

    with pytest.raises(subprocess.CalledProcessError):
        runner.main(
            [
                "--runner",
                str(script),
                "--remove-previous-local-dir",
                *("--pass-json", _pass(root, "fail")),
                *("--pass-json", _pass(root, "never")),
            ]
        )
    assert log.read_text(encoding="utf-8").split() == ["fail:"]
    assert (root / "cachet-vllm-smoke-fail" / "handoffs" / "payload.kvpack").is_file()


def test_l40s_runner_checks_every_pass_before_running_any(tmp_path):
    runner = _runner()
    script, log = _recording_runner(tmp_path)

    with pytest.raises(ValueError, match="plain --benchmark-id"):
        runner.main(
            [
                "--runner",
                str(script),
                "--remove-previous-local-dir",
                *("--pass-json", _pass(tmp_path, "a")),
                *("--pass-json", json.dumps(["--local-root", str(tmp_path)])),
            ]
        )
    assert not log.exists()


def test_l40s_runner_script_exits_without_systemexit_when_every_pass_succeeds(tmp_path):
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
