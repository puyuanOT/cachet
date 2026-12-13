from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

from document_kv_cache.methods import MethodValidationStatus, method_spec
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.quality_v2 import (
    validate_quality_v2_readme_region,
    validate_quality_v2_report_record,
)

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
EVIDENCE_DIR = BENCHMARKS / "appendix" / "vllm-0300-bf16-quality-v2"


def _verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_bf16_quality_v2", EVIDENCE_DIR / "verify_bf16_quality_v2.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "kv-packet-vanilla-paired.json").read_text(encoding="utf-8"))


def _report(method: str) -> dict:
    return json.loads((EVIDENCE_DIR / _verifier().REPORTS[method]).read_text(encoding="utf-8"))


def test_bf16_paired_record_recomputes_its_point_values_and_decision():
    assert _verifier().verify(_record(), bootstrap=False) == []


def test_bf16_reports_validate_and_match_their_readme_regions():
    readme = (BENCHMARKS / "README.md").read_text(encoding="utf-8")
    for method, region in _verifier().REPORT_REGIONS.items():
        report = _report(method)
        validate_quality_v2_report_record(report)
        validate_quality_v2_readme_region(
            readme, report, markers=(f"<!-- {region}:begin -->", f"<!-- {region}:end -->")
        )


def test_kv_packet_publication_evidence_follows_the_preregistered_decision():
    decision = _record()["decision"]
    lifecycle = method_spec(CacheGenerationMethod.KV_PACKET).lifecycle
    assert lifecycle.publication_evidence is MethodValidationStatus(decision["publication_evidence"])


def test_bf16_rows_and_jobs_cover_the_campaign_plan():
    verifier = _verifier()
    record = _record()
    plan = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))
    for dataset, size in verifier.EXAMPLES.items():
        assert len(record["datasets"][dataset]["rows"]) == size
    assert {(job["method"], job["chunk_id"]) for job in record["jobs"]} == {
        (method, chunk["chunk_id"]) for chunk in plan["chunks"] for method in verifier.METHODS
    }


def test_bf16_readme_cites_the_record_reports_and_decision():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme
    for cited in record["reports"].values():
        assert cited["closed_record_sha256"] in readme
    assert f"`publication_evidence`: **{record['decision']['publication_evidence']}**" in readme


def test_bf16_paired_record_keeps_no_text():
    serialized = json.dumps(_record())
    for forbidden in ("output_text", "expected_answer", "prompt", "query", "single_user_name", "run_page_url", "@opentable"):
        assert forbidden not in serialized


def test_bf16_verifier_rejects_altered_rows_jobs_and_seals():
    verifier = _verifier()
    record = _record()
    kv_packet = verifier.ARMS.index("kv_packet")

    altered = copy.deepcopy(record)
    entry = altered["datasets"]["hotpotqa"]["rows"][0][2][kv_packet]
    entry[verifier.SCORE] = 1 - entry[verifier.SCORE]
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "hotpotqa: kv_packet primary scores differ from the kv_packet report" in verifier.verify(altered, bootstrap=False)

    short_load = copy.deepcopy(record)
    next(job for job in short_load["jobs"] if job["method"] == "kv_packet")["loads_covering_whole_prefix"] -= 1
    short_load["closed_record_sha256"] = verifier.closed_sha256(short_load)
    assert "decision differs from the values derived from the record" in verifier.verify(short_load, bootstrap=False)

    missing = copy.deepcopy(record)
    missing["jobs"].pop()
    missing["closed_record_sha256"] = verifier.closed_sha256(missing)
    assert "jobs must be one per cache method and plan chunk" in verifier.verify(missing, bootstrap=False)

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["node_type"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)
