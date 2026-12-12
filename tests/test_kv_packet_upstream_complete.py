from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "kv-packet-upstream-complete"


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_complete", EVIDENCE_DIR / "verify_complete.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    return json.loads((EVIDENCE_DIR / "kv-packet-upstream-complete.json").read_text(encoding="utf-8"))


def test_complete_record_recomputes_its_estimates_and_comparisons():
    assert _verifier().verify(_record(), bootstrap=False) == []


def test_complete_record_covers_every_example_of_every_dataset():
    verifier = _verifier()
    record = _record()
    for dataset, size in verifier.COMPLETE_SIZES.items():
        cell = record["datasets"][dataset]
        assert cell["complete_examples"] == size
        assert cell["examples"] + len(cell["skipped"]) == size
        assert verifier.shards_tile(record["shards"], dataset)
    assert [item["index"] for item in record["datasets"]["hotpot_qa"]["skipped"]] == [
        2148, 2572, 3321, 4884, 5449, 5526, 5601, 5685, 6301, 6972
    ]


def test_complete_readme_cites_the_record():
    record = _record()
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme


def test_complete_record_keeps_no_text():
    record = _record()
    for cell in record["datasets"].values():
        for row in cell["rows"]:
            assert len(row) == 5
            assert isinstance(row[0], int) and len(row[1]) == 16
            assert all(len(counts) == 3 and all(isinstance(value, int) for value in counts) for counts in row[2:])
    serialized = json.dumps(record)
    for forbidden in ("raw_prediction", "prediction", "gold", "single_user_name", "run_page_url"):
        assert f'"{forbidden}"' not in serialized


def test_verifier_rejects_altered_counts_gaps_and_harness(tmp_path):
    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    altered["datasets"]["musique"]["rows"][3][3][0] += 1
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "musique/kv_packet: tp differs from the examples" in verifier.verify(altered, bootstrap=False)

    gap = copy.deepcopy(record)
    gap["datasets"]["biography"]["rows"].pop(700)
    gap["closed_record_sha256"] = verifier.closed_sha256(gap)
    assert "biography: every example must be scored or skipped exactly once" in verifier.verify(gap, bootstrap=False)

    unsealed = copy.deepcopy(record)
    unsealed["setting"]["hardware"]["gpu"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed, bootstrap=False)

    result_file = copy.deepcopy(record)
    shard = next(item for item in result_file["shards"] if item["source"] == "complete")
    shard["upstream_result_f1"]["no_recompute"] += 0.001
    result_file["closed_record_sha256"] = verifier.closed_sha256(result_file)
    label = f"{shard['dataset']} {shard['start']}-{shard['end']}/no_recompute"
    assert f"{label}: upstream's result file F1 differs from the examples" in verifier.verify(result_file, bootstrap=False)

    for name in ("kvp_recorder.py", "kvp_repro_job.py"):
        (tmp_path / name).write_bytes((EVIDENCE_DIR / name).read_bytes())
    assert verifier.verify(record, bootstrap=False, harness_dir=tmp_path) == []
    (tmp_path / "kvp_recorder.py").write_text("# edited\n", encoding="utf-8")
    assert "kvp_recorder.py does not match the recorded SHA-256" in verifier.verify(
        record, bootstrap=False, harness_dir=tmp_path
    )
