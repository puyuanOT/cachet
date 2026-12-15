from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

from document_kv_cache.methods import MethodValidationStatus, UpstreamReproductionStatus, method_spec
from document_kv_cache.models import CacheGenerationMethod

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "kv-packet-quality-v2-canary"


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_canary", EVIDENCE_DIR / "verify_canary.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "kv-packet-quality-v2-canary.json").read_text(encoding="utf-8"))


def test_canary_record_recomputes_exactly():
    assert _verifier().verify(_record(), bootstrap=True) == []


def test_transformers_canary_is_not_engine_validation():
    spec = method_spec(CacheGenerationMethod.KV_PACKET)
    vllm_canary = json.loads(
        (EVIDENCE_DIR.parent / "kv-packet-vllm-canary" / "kv-packet-vllm-canary.json").read_text(encoding="utf-8")
    )
    assert spec.lifecycle.upstream_reproduction is UpstreamReproductionStatus.REPRODUCED
    assert spec.lifecycle.engine_validation is MethodValidationStatus(vllm_canary["decisions"]["engine_validation"])
    assert spec.lifecycle.live_canary is MethodValidationStatus(vllm_canary["decisions"]["live_canary"])


def test_canary_readme_cites_the_record():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    assert record["generator_commit"] in readme
    assert f"`{record['decision']}`" in readme


def test_canary_exploratory_f1_recomputes_and_stays_outside_the_decision():
    verifier = _verifier()
    record = _record()
    assert record["exploratory"]["metrics"] == {"hotpotqa": "f1", "musique": "answer_f1"}
    for dataset, cell in record["datasets"].items():
        if dataset not in record["exploratory"]["metrics"]:
            assert "exploratory" not in cell
            continue
        examples = [{"scores": example["exploratory"]} for example in verifier.scored_examples(cell)]
        means = verifier.arm_means(examples)
        intervals = verifier.bootstrap_intervals(
            examples, resamples=record["bootstrap"]["resamples"], seed=record["bootstrap"]["seed"]
        )
        exploratory = cell["exploratory"]
        assert exploratory["metric"] == record["exploratory"]["metrics"][dataset]
        assert exploratory["arms"] == {arm: {"mean": means[arm], "ci95": intervals[arm]} for arm in verifier.ARMS}
        assert exploratory["differences"] == {
            name: {"point": round(means[left] - means[right], 6), "ci95": intervals[name]}
            for name, (left, right) in verifier.DIFFERENCES.items()
        }
    stripped = copy.deepcopy(record)
    for cell in stripped["datasets"].values():
        cell.pop("exploratory", None)
    assert verifier.derive_criteria(stripped) == record["criteria"]


def test_canary_record_keeps_no_text():
    record = _record()
    arms = set(_verifier().ARMS)
    for dataset, cell in record["datasets"].items():
        per_arm = ["scores", "parser", "completion_tokens", "hit_cap"]
        if dataset in record["exploratory"]["metrics"]:
            per_arm.append("exploratory")
        for example in cell["examples"]:
            assert set(example) == {"example_id", "example_sha256", "documents", "prompt_tokens", "aligned", *per_arm}
            for field in per_arm:
                assert set(example[field]) == (arms if example["aligned"] else set())
    serialized = json.dumps(record)
    for forbidden in ("output_text", "extracted_answer", "prompt", "answer", "gold", "single_user_name", "run_page_url"):
        assert f'"{forbidden}"' not in serialized


def test_verifier_rejects_altered_scores_and_decisions():
    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    example = next(e for e in altered["datasets"]["musique"]["examples"] if e["aligned"])
    example["scores"]["kv_packet"] = 1.0 - example["scores"]["kv_packet"]
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "musique/kv_packet: mean differs from the examples" in verifier.verify(altered, bootstrap=False)

    flipped = copy.deepcopy(record)
    flipped["decision"] = (
        "kv_packet_does_not_beat_vanilla" if record["decision"] == "kv_packet_beats_vanilla" else "kv_packet_beats_vanilla"
    )
    flipped["closed_record_sha256"] = verifier.closed_sha256(flipped)
    assert any(issue.startswith("decision must be") for issue in verifier.verify(flipped, bootstrap=False))

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["gpu"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)

    restated = copy.deepcopy(record)
    restated["criteria"]["fidelity"]["key_tolerance"] = 0.2
    restated["closed_record_sha256"] = verifier.closed_sha256(restated)
    assert "criteria differ from the values derived from the record" in verifier.verify(restated, bootstrap=False)

    truncated = copy.deepcopy(record)
    truncated["datasets"]["niah"]["examples"].pop()
    truncated["closed_record_sha256"] = verifier.closed_sha256(truncated)
    assert "niah: record must hold 200 examples" in verifier.verify(truncated, bootstrap=False)


def test_verifier_checks_the_committed_harness(tmp_path):
    verifier = _verifier()
    for name in ("kvp_canary.py", "kvp_canary_job.py"):
        (tmp_path / name).write_bytes((EVIDENCE_DIR / name).read_bytes())
    assert verifier.verify(_record(), bootstrap=False, harness_dir=tmp_path) == []
    (tmp_path / "kvp_canary.py").write_text("# edited\n", encoding="utf-8")
    assert "kvp_canary.py does not match the recorded SHA-256" in verifier.verify(
        _record(), bootstrap=False, harness_dir=tmp_path
    )
