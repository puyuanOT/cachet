from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

from document_kv_cache.methods import MethodValidationStatus, UpstreamReproductionStatus, method_spec
from document_kv_cache.models import CacheGenerationMethod

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "kv-packet-upstream-reproduction"


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_reproduction", EVIDENCE_DIR / "verify_reproduction.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "kv-packet-upstream-reproduction.json").read_text(encoding="utf-8"))


def test_reproduction_record_recomputes_exactly():
    assert _verifier().verify(_record(), bootstrap=True) == []


def test_kv_packet_lifecycle_follows_the_reproduction_decision():
    spec = method_spec(CacheGenerationMethod.KV_PACKET)
    decision = _record()["decision"]["upstream_reproduction"]
    assert spec.lifecycle.upstream_reproduction == UpstreamReproductionStatus(decision)
    assert spec.lifecycle.engine_validation is MethodValidationStatus.NOT_RUN


def test_reproduction_readme_cites_the_record():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    assert f"`{record['decision']['upstream_reproduction']}`" in readme


def test_reproduction_record_keeps_no_text():
    record = _record()
    for run in (*record["runs"], *record["reruns"]):
        for cell in run["datasets"].values():
            for example in cell["examples"]:
                assert set(example) == {"example_sha256", "full_recompute", "kv_packet", "no_recompute"}
    serialized = json.dumps(record)
    for forbidden in ("raw_prediction", "prediction", "gold", "single_user_name", "run_page_url"):
        assert f'"{forbidden}"' not in serialized


def test_verifier_rejects_altered_counts_and_decisions():
    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    altered["runs"][0]["datasets"]["niah"]["examples"][0]["kv_packet"][0] += 1
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert any("totals differ" in issue for issue in verifier.verify(altered, bootstrap=False))

    flipped = copy.deepcopy(record)
    flipped["decision"]["upstream_reproduction"] = (
        "not_reproduced" if record["decision"]["upstream_reproduction"] == "reproduced" else "reproduced"
    )
    flipped["closed_record_sha256"] = verifier.closed_sha256(flipped)
    assert any(issue.startswith("decision must be") for issue in verifier.verify(flipped, bootstrap=False))

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["gpu"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)

    restated = copy.deepcopy(record)
    restated["criteria"]["agreement_with_upstream"]["tolerance"] = 0.2
    restated["closed_record_sha256"] = verifier.closed_sha256(restated)
    assert "criteria differ from the values derived from the runs" in verifier.verify(restated, bootstrap=False)


def test_verifier_checks_the_committed_harness(tmp_path):
    verifier = _verifier()
    for name in ("kvp_recorder.py", "kvp_repro_job.py"):
        (tmp_path / name).write_bytes((EVIDENCE_DIR / name).read_bytes())
    assert verifier.verify(_record(), bootstrap=False, harness_dir=tmp_path) == []
    (tmp_path / "kvp_recorder.py").write_text("# edited\n", encoding="utf-8")
    assert "kvp_recorder.py does not match the recorded SHA-256" in verifier.verify(
        _record(), bootstrap=False, harness_dir=tmp_path
    )
