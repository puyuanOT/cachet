from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "vllm-0300-bf16-latency"


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_bf16_latency", EVIDENCE_DIR / "verify_bf16_latency.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "bf16-latency.json").read_text(encoding="utf-8"))


def test_bf16_latency_record_recomputes_its_point_values():
    assert _verifier().verify(_record(), bootstrap=False) == []


def test_bf16_latency_record_covers_every_planned_job_and_cell():
    verifier = _verifier()
    record = _record()
    plan = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))
    assert {job["job_id"] for job in record["jobs"]} == {job["job_id"] for job in plan["jobs"]}
    assert set(record["cells"]) == set(verifier.cell_ids(plan)) == {
        "8192-c1",
        "8192-c2",
        "8192-c4",
        "16384-c1",
        "16384-c2",
        "32768-c1",
    }
    assert set(record["wheels"]) == {record["pre_registration_commit"], record["amendment_commit"]}
    reruns = {job["job_id"] for job in record["jobs"] if job["wheel_commit"] == record["amendment_commit"]}
    assert reruns == {"kv_packet-niah-32k", "vanilla-hotpotqa-32k", "vanilla-biography-32k", "vanilla-niah-32k"}
    assert all(job["interleaved"] for job in record["jobs"] if job["job_id"] in reruns or job["context_tokens"] != 32768)


def test_bf16_latency_readme_cites_the_record_and_both_commits():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    assert record["amendment_commit"] in readme


def test_bf16_latency_record_keeps_no_text():
    serialized = json.dumps(_record())
    for forbidden in ("output_text", "expected_answer", "prompt_text", "query", "single_user_name", "run_page_url", "@opentable"):
        assert forbidden not in serialized


def test_bf16_latency_verifier_rejects_altered_rows_jobs_and_seals():
    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    altered["cells"]["8192-c1"]["requests"]["kv_packet"]["hotpotqa"][0][verifier.CACHE_TTFT] += 5.0
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "cells differs from the values derived from the record" in verifier.verify(altered, bootstrap=False)

    missing = copy.deepcopy(record)
    missing["cells"]["32768-c1"]["requests"]["vanilla"]["niah"].pop()
    missing["closed_record_sha256"] = verifier.closed_sha256(missing)
    assert "32768-c1 vanilla niah must hold every example and repeat once" in verifier.verify(missing, bootstrap=False)

    failed = copy.deepcopy(record)
    next(job for job in failed["jobs"] if job["job_id"] == "kv_packet-hotpotqa-8k")["levels"]["4"]["gate_ok"] = False
    failed["closed_record_sha256"] = verifier.closed_sha256(failed)
    assert "kv_packet-hotpotqa-8k c4 did not pass its checks" in verifier.verify(failed, bootstrap=False)

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["node_type"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)
