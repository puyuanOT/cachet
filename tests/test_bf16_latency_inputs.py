from __future__ import annotations

import importlib.util
import json
from pathlib import Path

EVIDENCE_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix" / "vllm-0300-bf16-latency"
QUALITY_V2_INPUTS = {
    "biography": "b18adf6bd29b9776465c34ddccbab02e2e0242544a9b26e76edf404cabcac1e0",
    "hotpotqa": "c871d8536c48e8db5e39e2215ae5e9eb37260dbc4eb871816e2049f1863ae2dc",
    "musique": "f1404c3ccef4b1df8954525efc95f09ce26e4cbf39747372c06f452fd9d13c6a",
    "niah": "d6c2c9d988e1417c1434cc565602a4b2c4334f87808e96e7eed98caad69f2c39",
}


def _builder():
    spec = importlib.util.spec_from_file_location("build_latency_inputs", EVIDENCE_DIR / "build_latency_inputs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plan() -> dict:
    return json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def test_latency_plan_has_one_job_per_method_dataset_and_length_at_the_cells_that_fit():
    builder = _builder()
    plan = _plan()

    assert plan["record_type"] == builder.PLAN_RECORD_TYPE
    assert plan["sources"] == QUALITY_V2_INPUTS
    assert {(item["dataset"], item["context_tokens"]) for item in plan["inputs"]} == {
        (dataset, target) for dataset in builder.DATASETS for target in builder.TARGETS
    }
    assert all(item["examples"] == 32 and item["documents_per_example"] == builder.TARGETS[item["context_tokens"]] for item in plan["inputs"])
    digests = {(item["dataset"], item["context_tokens"]): item["sha256"] for item in plan["inputs"]}
    jobs = plan["jobs"]
    assert len({job["job_id"] for job in jobs}) == len(jobs) == 24
    for job in jobs:
        assert job["method"] in builder.METHODS
        assert job["concurrency"] == list(builder.CONCURRENCY[job["context_tokens"]])
        assert job["input_sha256"] == digests[(job["dataset"], job["context_tokens"])]
    assert plan["serving"] == {
        "concurrency": {"8192": [1, 2, 4], "16384": [1, 2], "32768": [1]},
        "forced_output_tokens": 256,
        "repeats": 2,
        "warmups_per_arm": 1,
    }
    assert all(len(ids) == 32 for ids in plan["selection"]["example_ids"].values())


def test_latency_readme_cites_every_input_digest():
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    for item in _plan()["inputs"]:
        assert item["sha256"] in readme


def test_latency_record_cuts_the_text_into_padded_documents_and_drops_niah_cell_metadata():
    builder = _builder()
    row = {
        "dataset": "niah",
        "example_id": "niah-1",
        "query": "What is the number?",
        "documents": [{"document_id": "haystack", "text": "one two three four five six seven"}],
        "metadata": {"niah_cell_id": "niah-8k-depth-10", "needle_text": "x", "source": "synthetic"},
    }

    record = builder.latency_record(row, 8192, builder._source_words(row), [1, 2, 3, 4])

    assert record["example_id"] == "niah-1-latency-8192"
    assert [document["text"] for document in record["documents"]] == [
        "one two x",
        "three four x x",
        "five x x x",
        "six seven x x x x",
    ]
    assert record["metadata"] == {
        "latency_context_tokens": "8192",
        "latency_segments": "4",
        "latency_source_example_id": "niah-1",
        "latency_transformation": builder.TRANSFORMATION,
        "source": "synthetic",
    }


def test_latency_sources_are_ranked_by_their_domain_separated_digest():
    builder = _builder()
    rows = [
        {"example_id": f"niah-{index}", "metadata": {"context_token_target": "8192" if index % 2 else "16384"}}
        for index in range(80)
    ]

    chosen = builder.select_sources(rows, "niah")

    assert len(chosen) == 32
    assert all(row["metadata"]["context_token_target"] == "8192" for row in chosen)
    ranks = [builder._selection_rank("niah", row["example_id"]) for row in chosen]
    assert ranks == sorted(ranks)
    assert max(ranks) < min(builder._selection_rank("niah", row["example_id"]) for row in rows[1::2] if row not in chosen)
