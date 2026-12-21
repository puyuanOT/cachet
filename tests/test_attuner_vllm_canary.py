from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

from document_kv_cache.methods import MethodValidationStatus, method_spec
from document_kv_cache.models import CacheGenerationMethod

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "attuner-vllm-canary"


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_attuner_vllm_canary", EVIDENCE_DIR / "verify_attuner_vllm_canary.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "attuner-vllm-canary.json").read_text(encoding="utf-8"))


def test_attuner_vllm_canary_record_recomputes_its_point_values_and_engine_validation():
    assert _verifier().verify(_record(), bootstrap=False) == []


def test_attuner_lifecycle_follows_the_vllm_canary_decisions():
    spec = method_spec(CacheGenerationMethod.ATTUNER)
    decisions = _record()["decisions"]
    assert spec.lifecycle.engine_validation is MethodValidationStatus(decisions["engine_validation"])
    assert spec.lifecycle.live_canary is MethodValidationStatus(decisions["live_canary"])


def test_attuner_vllm_canary_rows_are_the_preregistered_examples_in_every_arm():
    verifier = _verifier()
    record = _record()
    for dataset, size in verifier.EXAMPLES.items():
        rows = record["datasets"][dataset]["rows"]
        assert len(rows) == size
        assert all(len(row) == 3 + len(verifier.ARMS) + 1 for row in rows)
    assert len(record["smoke"]["rows"]) == verifier.SMOKE_EXAMPLES
    assert [job["name"] for job in record["jobs"]] == [job["id"] for job in json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text())["jobs"]]


def test_attuner_vllm_canary_readme_cites_the_record_checkpoints_and_decisions():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    for field, decision in record["decisions"].items():
        assert f"`{field}`: **{decision}**" in readme
    for checkpoint in record["setting"]["checkpoints"].values():
        assert checkpoint["merged_checkpoint_sha256"] in readme
        assert checkpoint["method_config_digest"] in readme


def test_attuner_vllm_canary_record_keeps_no_text():
    record = _record()
    serialized = json.dumps(record)
    for forbidden in ("output_text", "expected_answer", "prompt", "single_user_name", "run_page_url", "@opentable"):
        assert forbidden not in serialized.replace("prompt_sha256", "")
    for cell in record["datasets"].values():
        for row in cell["rows"]:
            assert len(row[1]) == 16
            assert all(len(entry[5]) == 16 for entry in row[3:-1])


def test_attuner_vllm_canary_verifier_rejects_altered_scores_loads_checkpoints_and_digests():
    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    entry = altered["datasets"]["hotpotqa"]["rows"][0][3 + verifier.ARMS.index("attuner")]
    entry[0] = 1.0 - entry[0]
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "datasets differs from the values derived from the rows" in verifier.verify(altered, bootstrap=False)

    short_load = copy.deepcopy(record)
    for job in short_load["jobs"]:
        if job["name"] == "attuner-musique":
            job["loads_covering_whole_prefix"] -= 1
    short_load["closed_record_sha256"] = verifier.closed_sha256(short_load)
    assert "engine_validation differs from the values derived from the rows" in verifier.verify(short_load, bootstrap=False)

    other_checkpoint = copy.deepcopy(record)
    for job in other_checkpoint["jobs"]:
        if job["name"] == "attuner-hotpotqa":
            job["served_checkpoint_sha256"] = other_checkpoint["setting"]["checkpoints"]["musique"]["merged_checkpoint_sha256"]
    other_checkpoint["closed_record_sha256"] = verifier.closed_sha256(other_checkpoint)
    assert "engine_validation differs from the values derived from the rows" in verifier.verify(other_checkpoint, bootstrap=False)
    assert verifier.engine_validation(other_checkpoint)["every_attuner_artifact_names_its_served_checkpoint"] is False

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["node_type"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)
