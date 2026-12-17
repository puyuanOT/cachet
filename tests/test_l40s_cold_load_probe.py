from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "vllm-0300-l40s-cold-load-probe"
SLOT = 1 << 20


def _probe():
    spec = importlib.util.spec_from_file_location("l40s_cold_load_probe", EVIDENCE_DIR / "cold_load_probe.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny(probe):
    return probe.Layout(total_tokens=600, num_layers=2)


def test_probe_reads_the_pieces_the_layerwise_loader_reads(tmp_path):
    pytest.importorskip("torch")
    from vllm_kv_injection.cold_load import LayerwiseJob

    probe = _probe()
    layout = _tiny(probe)
    payloads = probe.write_payloads(tmp_path, layout, 3)
    items = [SimpleNamespace(sidecar=p.sidecar, whole_payload=True, token_start=0, token_count=layout.total_tokens) for p in payloads]
    fake_job = SimpleNamespace(items=items, num_layers=layout.num_layers, io=SimpleNamespace(pool=SimpleNamespace(slot_bytes=SLOT)))
    per_layer = layout.bytes_per_layer_token
    loader_pieces = [
        (piece.item_index, piece.offset, (piece.token_end - piece.token_start) * per_layer)
        for piece in LayerwiseJob._pieces(fake_job)
    ]

    plan = probe.piece_plan(layout, 3, payloads[0].sidecar.layer_chunk_tokens, slot_bytes=SLOT)

    assert plan == loader_pieces
    assert len(plan) == layout.num_layers * 3 * 3
    assert sum(nbytes for _, _, nbytes in plan) == 3 * layout.payload_bytes


def test_probe_job_injects_every_layer_with_rope_into_each_items_blocks(tmp_path):
    torch = pytest.importorskip("torch")
    from document_kv_cache.rope import apply_rope_to_keys
    from vllm_kv_injection.cold_load import ColdLoadIO

    probe = _probe()
    layout = _tiny(probe)
    payloads = probe.write_payloads(tmp_path, layout, 3)
    device = torch.device("cpu")
    loader = probe.Loader(torch, device, layout)
    io = ColdLoadIO(device=device, readers=2, slot_bytes=SLOT)
    try:
        result = loader.job(io, payloads)
    finally:
        io.executor.shutdown(wait=True)

    chunks_per_layer = -(-layout.total_tokens // payloads[0].sidecar.layer_chunk_tokens)
    assert [item["chunks"] for item in result["items"]] == [layout.num_layers * chunks_per_layer] * 3
    assert [item["bytes"] for item in result["items"]] == [layout.payload_bytes] * 3
    assert result["job_s"] > 0 and result["wall_s"] > 0
    layer, position = 1, 2
    size = layout.total_tokens * layout.bytes_per_layer_token
    raw = payloads[position].shadow.read_bytes()[layer * size : (layer + 1) * size]
    values = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(layout.total_tokens, 2, layout.kv_heads, layout.head_dim)
    keys = apply_rope_to_keys(values[:, 0], rope_theta=probe.ROPE_THETA, rotary_dim=layout.head_dim, cos=loader.cos, sin=loader.sin)
    slots = loader.slots[position]
    cache = loader.cache_layers[layer][slots // layout.block_size, :, slots % layout.block_size]
    assert torch.equal(cache[..., : layout.head_dim].view(torch.int16), keys.view(torch.int16))
    assert torch.equal(cache[..., layout.head_dim :].view(torch.int16), values[:, 1].contiguous().view(torch.int16))


def test_probe_loader_runs_every_condition_for_each_reader_count(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    probe = _probe()
    layout = _tiny(probe)
    payloads = probe.write_payloads(tmp_path, layout, 6)
    prepared = []
    monkeypatch.setattr(probe, "make_cold", lambda paths: prepared.append(("cold", len(paths))))
    monkeypatch.setattr(probe, "make_warm", lambda paths: prepared.append(("warm", len(paths))))

    jobs = probe.run_loader(torch, torch.device("cpu"), payloads, layout, readers=(2, 3), repeats=2, slot_bytes=SLOT)

    assert [(job["readers"], len(job["files"]), job["cache"]) for job in jobs] == [
        (readers, items, cache) for readers in (2, 3) for _ in range(2) for items, cache in probe.CONDITIONS
    ]
    assert prepared == [(cache, items) for _ in range(4) for items, cache in probe.CONDITIONS]
    assert all(len(set(job["files"])) == len(job["files"]) for job in jobs)


def test_probe_disk_read_covers_every_byte_of_each_shadow(tmp_path):
    pytest.importorskip("torch")
    probe = _probe()
    layout = _tiny(probe)
    payloads = probe.write_payloads(tmp_path, layout, 3)

    run = probe.raw_read([payload.shadow for payload in payloads], layout, threads=2, chunk_tokens=payloads[0].sidecar.layer_chunk_tokens)

    assert run["bytes"] == 3 * layout.payload_bytes
    assert run["files"] == 3 and run["threads"] == 2 and run["wall_s"] > 0


def _jobs(one: float, three: float, readers: int, cache: str) -> list[dict]:
    item = {"read_s": 0.064, "hash_s": 0.01, "chunks": 64, "pieces": 4, "bytes": 1}
    return [
        {"readers": readers, "cache": cache, "files": list(range(items)), "job_s": seconds, "items": [item] * items}
        for items, seconds in ((1, one), (3, three))
        for _ in range(3)
    ]


@pytest.mark.parametrize(
    ("cold_three", "warm_three", "readers32_three", "disk_three", "expected"),
    [
        (3.1, 1.6, 3.0, 1.6, {"anomaly": "reproduced", "warm_reads_scale_linearly": True, "more_readers_scale_linearly": False, "disk_alone_superlinear": False}),
        (1.6, 1.6, 1.6, 4.0, {"anomaly": "not_reproduced", "warm_reads_scale_linearly": True, "more_readers_scale_linearly": True, "disk_alone_superlinear": True}),
        (2.0, 2.5, 1.7, 1.6, {"anomaly": "partly_reproduced", "warm_reads_scale_linearly": False, "more_readers_scale_linearly": True, "disk_alone_superlinear": False}),
    ],
)
def test_probe_summary_applies_the_pre_registered_rule(cold_three, warm_three, readers32_three, disk_three, expected):
    probe = _probe()
    jobs = [
        *_jobs(0.5, cold_three, 8, "cold"),
        *_jobs(0.5, warm_three, 8, "warm"),
        *_jobs(0.5, cold_three, 16, "cold"),
        *_jobs(0.5, warm_three, 16, "warm"),
        *_jobs(0.5, readers32_three, 32, "cold"),
        *_jobs(0.5, warm_three, 32, "warm"),
    ]
    raw = [{"threads": threads, "files": files, "wall_s": seconds} for threads in (8, 24) for files, seconds in ((1, 0.5), (3, disk_three))]

    summary = probe.summarize(raw, jobs)

    assert summary["interpretation"] == expected
    assert summary["loader"]["8"]["cold"]["scaling"] == round(cold_three / 1.5, 6)
    assert summary["loader"]["8"]["cold"]["read_ms_per_chunk_three"] == 1.0
    assert summary["disk"]["8"]["ratio"] == round(disk_three / 1.5, 6)


def test_probe_cold_and_warm_files_have_no_or_every_page_resident(tmp_path):
    probe = _probe()
    path = tmp_path / "file.bin"
    path.write_bytes(os.urandom(8 << 20))
    os.sync()
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    if probe.residency(path)[0]:
        pytest.skip("this filesystem keeps evicted pages resident")

    probe.make_warm([path])
    assert probe.residency(path)[0] == probe.residency(path)[1]
    probe.make_cold([path])
    assert probe.residency(path)[0] == 0


def test_probe_needs_its_wheel_and_path_outside_measure(tmp_path):
    with pytest.raises(ValueError, match="--package-wheel-uri and --probe-path"):
        _probe().main(["--output-dir", str(tmp_path)])


def test_probe_installs_the_serving_stacks_torch_and_virtualenv_builds():
    from document_kv_cache.serving_env import (
        TORCH_CONSTRAINT,
        VIRTUALENV_BOOTSTRAP_SHA256,
        VIRTUALENV_BOOTSTRAP_URL,
        VLLM_PYTORCH_INDEX_URL,
    )

    probe = _probe()
    assert (probe.TORCH_CONSTRAINT, probe.TORCH_INDEX_URL) == (TORCH_CONSTRAINT, VLLM_PYTORCH_INDEX_URL)
    assert (probe.VIRTUALENV_URL, probe.VIRTUALENV_SHA256) == (VIRTUALENV_BOOTSTRAP_URL, VIRTUALENV_BOOTSTRAP_SHA256)


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_cold_load_probe", EVIDENCE_DIR / "verify_cold_load_probe.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _record() -> dict:
    import json

    return json.loads((EVIDENCE_DIR / "cold-load-probe.json").read_text(encoding="utf-8"))


def test_probe_record_holds_every_condition_and_recomputes_its_summary():
    assert _verifier().verify(_record()) == []


def test_probe_record_reading_is_the_one_the_readme_reports():
    record = _record()
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert record["summary"]["interpretation"] == {
        "anomaly": "partly_reproduced",
        "warm_reads_scale_linearly": True,
        "more_readers_scale_linearly": False,
        "disk_alone_superlinear": False,
    }
    assert "the probe reproduces the serving slowdown in part (S = 1.43 at 8 readers from disk)" in readme
    assert record["closed_record_sha256"] in readme
    assert record["pre_registration_commit"] in readme
    assert [attempt["outcome"] for attempt in record["attempts"]] == ["capacity", "setup_failed_before_measurement", "success"]


def test_probe_record_keeps_no_cluster_or_user_identity():
    import json

    serialized = json.dumps(_record())
    for forbidden in ("pliu", "@opentable", "single_user_name", "1216-052918", "stdout", "run_page_url"):
        assert forbidden not in serialized


def test_probe_verifier_rejects_altered_jobs_missing_conditions_and_seals():
    import copy

    verifier = _verifier()
    record = _record()

    altered = copy.deepcopy(record)
    altered["summary"]["loader"]["8"]["cold"]["scaling"] = 1.0
    altered["closed_record_sha256"] = verifier.closed_sha256(altered)
    assert "summary differs from the values derived from the record" in verifier.verify(altered)

    shifted = copy.deepcopy(record)
    for job in shifted["loader"]:
        if job["readers"] == 8 and job["cache"] == "cold" and len(job["files"]) == 1:
            job["job_s"] *= 2
    shifted["closed_record_sha256"] = verifier.closed_sha256(shifted)
    assert "summary differs from the values derived from the record" in verifier.verify(shifted)

    missing = copy.deepcopy(record)
    missing["loader"] = missing["loader"][1:]
    missing["closed_record_sha256"] = verifier.closed_sha256(missing)
    assert "loader jobs must be every pre-registered condition, repeated in full" in verifier.verify(missing)

    unsealed = copy.deepcopy(record)
    unsealed["environment"]["gpu"] = "other"
    assert "closed_record_sha256 does not match the record" in verifier.verify(unsealed)


def test_probe_readme_keeps_the_pre_registered_rule_budget_and_conditions():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())

    assert "`kv-packet-cold-load-probe`, capped at 4" in readme
    assert "at least 1.5" in readme and "below 1.2" in readme
    assert "8, 16, and 32 readers" in readme
