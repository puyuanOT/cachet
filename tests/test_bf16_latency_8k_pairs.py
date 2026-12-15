from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "vllm-0300-bf16-latency-8k-pairs"
SOURCE_PLAN = APPENDIX / "vllm-0300-bf16-latency" / "campaign-plan.json"


def _runner():
    spec = importlib.util.spec_from_file_location("same_node_runner", EVIDENCE_DIR / "same_node_runner.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def _verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_bf16_latency_8k_pairs", EVIDENCE_DIR / "verify_bf16_latency_8k_pairs.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "bf16-latency-8k-pairs.json").read_text(encoding="utf-8"))


def test_pairs_record_recomputes_its_point_values():
    assert _verifier().verify(_record(), bootstrap=False) == []


def test_pairs_record_interpretation_is_the_one_the_readme_reports():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    interpretations = {level: item["derived"]["interpretation"] for level, item in record["levels"].items()}
    assert interpretations == {"1": "no_cost_beyond_3_percent", "2": "no_cost_beyond_3_percent", "4": "no_cost_beyond_3_percent"}
    assert "KV Packet has no 8K TTFT cost beyond 3% on the same disk" in readme
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    attempts = {node["node_id"]: [attempt["outcome"] for attempt in node["attempts"]] for node in record["nodes"]}
    assert attempts["hotpotqa-1"][-1] == "wrapper_exit"
    assert all(outcomes[-1] == "success" for node_id, outcomes in attempts.items() if node_id != "hotpotqa-1")


def test_pairs_record_keeps_no_text():
    serialized = json.dumps(_record())
    for forbidden in ("output_text", "expected_answer", "prompt_text", "query", "single_user_name", "run_page_url", "@opentable"):
        assert forbidden not in serialized


def test_pairs_verifier_rejects_altered_rows_checks_and_seals():
    import copy

    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    altered["levels"]["1"]["requests"]["musique-2"]["kv_packet"][0][verifier.CACHE_TTFT] += 5.0
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "levels differs from the values derived from the record" in verifier.verify(altered, bootstrap=False)

    failed = copy.deepcopy(record)
    next(node for node in failed["nodes"] if node["node_id"] == "niah-2")["levels"]["4"]["kv_packet"]["gate_ok"] = False
    failed["closed_record_sha256"] = verifier.closed_sha256(failed)
    assert "niah-2 kv_packet c4 did not pass its checks" in verifier.verify(failed, bootstrap=False)

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["node_type"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)


def test_pairs_plan_runs_each_dataset_on_two_nodes_in_both_orders_with_the_8k_inputs():
    plan = _plan()
    source = json.loads(SOURCE_PLAN.read_text(encoding="utf-8"))
    inputs = {item["dataset"]: item["sha256"] for item in source["inputs"] if item["context_tokens"] == 8192}

    assert plan["source_plan_sha256"] == hashlib.sha256(SOURCE_PLAN.read_bytes()).hexdigest()
    assert {dataset: item["sha256"] for dataset, item in plan["inputs"].items()} == inputs
    assert plan["serving"] == {
        "concurrency": [1, 2, 4],
        "context_tokens": 8192,
        "forced_output_tokens": 256,
        "repeats": 2,
        "warmups_per_arm": 1,
    }
    nodes = plan["nodes"]
    assert len({node["node_id"] for node in nodes}) == len(nodes) == 8
    for dataset in inputs:
        orders = sorted(tuple(node["passes"]) for node in nodes if node["dataset"] == dataset)
        assert orders == [("kv_packet", "vanilla"), ("vanilla", "kv_packet")]
    assert all(node["input_sha256"] == inputs[node["dataset"]] for node in nodes)


def test_same_node_runner_runs_each_pass_in_order_with_the_release_runner():
    runner = _runner()

    commands = runner.pass_commands("dbfs:/Volumes/c/s/v/runner.py", [json.dumps(["--benchmark-id", "a"]), json.dumps(["--benchmark-id", "b"])])

    assert commands == [
        [sys.executable, "/dbfs/Volumes/c/s/v/runner.py", "--benchmark-id", "a"],
        [sys.executable, "/dbfs/Volumes/c/s/v/runner.py", "--benchmark-id", "b"],
    ]
    assert runner.pass_commands("/Volumes/c/s/v/runner.py", ['["x"]'])[0][1] == "/Volumes/c/s/v/runner.py"


@pytest.mark.parametrize("raw", ["[]", "{}", '["a", 1]', '"a"'])
def test_same_node_runner_rejects_a_pass_that_is_not_an_argument_list(raw):
    with pytest.raises(ValueError, match="non-empty JSON array of strings"):
        _runner().pass_commands("/Volumes/c/s/v/runner.py", [raw])


def test_same_node_runner_script_exits_without_systemexit_when_every_pass_succeeds(tmp_path):
    import subprocess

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


def test_same_node_runner_stops_at_the_first_failing_pass(tmp_path, monkeypatch):
    runner = _runner()
    script = tmp_path / "runner.py"
    log = tmp_path / "log.txt"
    script.write_text(
        "import sys\n"
        f"open({str(log)!r}, 'a').write(sys.argv[1] + '\\n')\n"
        "raise SystemExit(1 if sys.argv[1] == 'fail' else 0)\n",
        encoding="utf-8",
    )

    with pytest.raises(Exception):
        runner.main(["--runner", str(script), "--pass-json", '["ok"]', "--pass-json", '["fail"]', "--pass-json", '["never"]'])
    assert log.read_text(encoding="utf-8").split() == ["ok", "fail"]
