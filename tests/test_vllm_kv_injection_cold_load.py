from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_kv_cache.benchmark_runner import _PageCacheEvictor
from document_kv_cache.benchmarks import DOCUMENT_KV_PAYLOAD_URI_PARAM
from document_kv_cache.engine import EngineReadyRequest
from document_kv_cache.engine_adapters import (
    build_engine_adapter_request,
    build_engine_kv_connector_actions,
    build_engine_kv_injection_plan,
    engine_adapter_request_to_record,
    view_engine_adapter_payload,
    vllm_adapter_spec,
)
from document_kv_cache.engine_protocol import PayloadChunkChecksum
from vllm_kv_injection import cold_load, vllm_native_provider
from vllm_kv_injection.cold_load import (
    ColdLoadIO,
    ColdLoadSidecar,
    LayerwiseItem,
    LayerwiseJob,
    build_cold_load_sidecar,
    chunk_hasher,
    cold_load_sidecar_path,
    layer_major_path,
    parallel_to_device,
    partial_load_tokens,
    payload_chunk_checksum,
    pipelined_to_device,
    read_cold_load_sidecar,
)
from vllm_kv_injection.protocol import KVCacheHandle, KVLayout, KVSegment
from vllm_kv_injection.vllm_dynamic_connector import DocumentKVConnector
from vllm_kv_injection.vllm_native_provider import (
    DocumentKVHandoffLoad,
    DocumentKVNativeProvider,
)

torch = pytest.importorskip("torch")

NUM_LAYERS = 2
BYTES_PER_TOKEN = 8
TOTAL_TOKENS = 5
PAYLOAD = bytes(range(1, TOTAL_TOKENS * BYTES_PER_TOKEN + 1))
SHAPE = {"total_tokens": TOTAL_TOKENS, "num_layers": NUM_LAYERS, "bytes_per_token": BYTES_PER_TOKEN}
CHUNK_CHECKSUM = payload_chunk_checksum(PAYLOAD, **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2)


def layout() -> KVLayout:
    return KVLayout(
        model_id="tiny-test-model",
        lora_id="base",
        layout_version="standard-v1",
        dtype="int8",
        num_layers=NUM_LAYERS,
        block_size=2,
        bytes_per_token=BYTES_PER_TOKEN,
        num_query_heads=1,
        num_kv_heads=1,
        head_size=2,
        kv_stride_bytes=2,
    )


def uri_load(payload_path, *, chunk_checksum: PayloadChunkChecksum | None = CHUNK_CHECKSUM) -> DocumentKVHandoffLoad:
    handle = KVCacheHandle(
        request_id="req-1",
        handle_uri="document-kv://req-1",
        layout=layout(),
        segments=(
            KVSegment("doc-a", "document_static", "static", 0, 2, 0, 16),
            KVSegment("doc-a", "document_chunk", "chunk-a", 2, 1, 16, 8),
            KVSegment("doc-a", "document_chunk", "chunk-b", 3, 2, 24, 16),
        ),
        total_tokens=TOTAL_TOKENS,
        total_bytes=len(PAYLOAD),
        cache_method="full_prefix_prefill",
    )
    request = EngineReadyRequest(handle=handle, payload=PAYLOAD, estimated_gpu_bytes=len(PAYLOAD))
    record = engine_adapter_request_to_record(
        build_engine_adapter_request(request, spec=vllm_adapter_spec()),
        payload_uri="disk:/tmp/cachet-req-1.kv",
    )
    plan = build_engine_kv_injection_plan(record, expected_backend="vllm")
    actions = build_engine_kv_connector_actions(plan, view_engine_adapter_payload(record, PAYLOAD))
    actions = replace(
        actions,
        reservation=replace(actions.reservation, payload_checksum=hashlib.sha256(PAYLOAD).hexdigest()),
    )
    return DocumentKVHandoffLoad(actions=actions, payload_uri=str(payload_path), payload_chunk_checksum=chunk_checksum)


class StaticSource:
    def __init__(self, load: DocumentKVHandoffLoad) -> None:
        self.load = load

    def get_load(self, request):
        del request
        return self.load


class AllocatedBlocks:
    def __init__(self, block_ids: list[int]) -> None:
        self.block_ids = block_ids

    def get_block_ids(self):
        return (self.block_ids,)


def scheduler_output(block_ids: list[int]):
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req-1", block_ids=(block_ids,))],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
    )


def small_io(monkeypatch, slot_bytes: int = 16) -> None:
    monkeypatch.setattr(
        vllm_native_provider,
        "ColdLoadIO",
        lambda *, device, readers: ColdLoadIO(device=device, readers=readers, slot_bytes=slot_bytes),
    )


def write_payload(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "req-1.kv"
    path.write_bytes(PAYLOAD)
    return path


def layer_major_bytes(payload: bytes) -> bytes:
    per_layer = BYTES_PER_TOKEN // NUM_LAYERS
    return b"".join(
        payload[token * BYTES_PER_TOKEN + layer * per_layer : token * BYTES_PER_TOKEN + (layer + 1) * per_layer]
        for layer in range(NUM_LAYERS)
        for token in range(TOTAL_TOKENS)
    )


def build_sidecar(path) -> ColdLoadSidecar:
    return build_cold_load_sidecar(
        path,
        total_tokens=TOTAL_TOKENS,
        num_layers=NUM_LAYERS,
        bytes_per_token=BYTES_PER_TOKEN,
        expected_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
        token_chunk_tokens=2,
        layer_chunk_tokens=2,
    )


def test_sidecar_records_chunk_digests_and_writes_layer_major_shadow(tmp_path):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)

    assert sidecar.payload_sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert sidecar.token_chunk_sha256 == tuple(
        hashlib.sha256(PAYLOAD[start : start + 2 * BYTES_PER_TOKEN]).hexdigest()
        for start in range(0, len(PAYLOAD), 2 * BYTES_PER_TOKEN)
    )
    shadow = layer_major_path(path, sidecar).read_bytes()
    assert shadow == layer_major_bytes(PAYLOAD)
    per_layer_bytes = TOTAL_TOKENS * BYTES_PER_TOKEN // NUM_LAYERS
    for layer in range(NUM_LAYERS):
        layer_bytes = shadow[layer * per_layer_bytes : (layer + 1) * per_layer_bytes]
        assert sidecar.layer_chunk_sha256[layer] == tuple(
            hashlib.sha256(layer_bytes[start : start + 2 * 4]).hexdigest() for start in range(0, len(layer_bytes), 8)
        )
    assert sidecar.chunk_checksum() == CHUNK_CHECKSUM
    assert read_cold_load_sidecar(
        path,
        payload_sha256=sidecar.payload_sha256,
        payload_chunk_checksum=CHUNK_CHECKSUM,
        **SHAPE,
    ) == sidecar


def test_sidecar_without_a_shadow_still_records_layer_digests(tmp_path):
    path = write_payload(tmp_path)

    sidecar = build_cold_load_sidecar(path, **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2, write_layer_major=False)

    assert sidecar.layer_major_file is None
    assert sidecar.chunk_checksum() == CHUNK_CHECKSUM
    assert not (tmp_path / f"{path.name}{cold_load.LAYER_MAJOR_SUFFIX}").exists()


def test_payload_chunk_checksum_is_the_same_for_merged_and_segmented_bytes():
    default_sizes = payload_chunk_checksum(PAYLOAD, **SHAPE)

    assert payload_chunk_checksum((PAYLOAD[:13], b"", PAYLOAD[13:]), **SHAPE) == default_sizes
    assert (default_sizes.token_chunk_tokens, default_sizes.layer_chunk_tokens) == (64, 256)
    assert payload_chunk_checksum(
        [PAYLOAD[:3], PAYLOAD[3:21], PAYLOAD[21:]], **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2
    ) == CHUNK_CHECKSUM
    assert default_sizes.sha256 != CHUNK_CHECKSUM.sha256
    with pytest.raises(ValueError, match="expected 5"):
        payload_chunk_checksum(PAYLOAD[:-BYTES_PER_TOKEN], **SHAPE)
    with pytest.raises(ValueError, match="exactly 5 tokens"):
        payload_chunk_checksum(PAYLOAD + bytes(BYTES_PER_TOKEN), **SHAPE)


def test_sidecar_is_bound_to_the_handoff_checksum(tmp_path):
    path = write_payload(tmp_path)
    build_sidecar(path)

    with pytest.raises(ValueError, match="does not match the handoff payload_checksum"):
        read_cold_load_sidecar(path, payload_sha256="0" * 64, payload_chunk_checksum=CHUNK_CHECKSUM, **SHAPE)
    with pytest.raises(ValueError, match="require a handoff payload_checksum"):
        read_cold_load_sidecar(path, payload_sha256="", payload_chunk_checksum=CHUNK_CHECKSUM, **SHAPE)
    with pytest.raises(ValueError, match="does not match the handoff payload_checksum"):
        build_cold_load_sidecar(path, expected_sha256="0" * 64, **SHAPE)


def test_sidecar_is_verified_against_the_handoff_payload_chunk_checksum(tmp_path):
    path = write_payload(tmp_path)
    build_sidecar(path)
    payload_sha256 = hashlib.sha256(PAYLOAD).hexdigest()

    with pytest.raises(ValueError, match="require a handoff payload_chunk_checksum"):
        read_cold_load_sidecar(path, payload_sha256=payload_sha256, payload_chunk_checksum=None, **SHAPE)
    with pytest.raises(ValueError, match="digests do not match the handoff payload_chunk_checksum"):
        read_cold_load_sidecar(
            path,
            payload_sha256=payload_sha256,
            payload_chunk_checksum=replace(CHUNK_CHECKSUM, sha256="0" * 64),
            **SHAPE,
        )
    with pytest.raises(ValueError, match="digests do not match the handoff payload_chunk_checksum"):
        read_cold_load_sidecar(
            path,
            payload_sha256=payload_sha256,
            payload_chunk_checksum=payload_chunk_checksum(PAYLOAD, **SHAPE),
            **SHAPE,
        )


def test_reader_rejects_a_sidecar_rewritten_for_modified_payload_bytes(tmp_path):
    path = write_payload(tmp_path)
    build_sidecar(path)
    modified = bytearray(PAYLOAD)
    modified[20] ^= 0xFF
    path.write_bytes(bytes(modified))
    forged = build_cold_load_sidecar(path, **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2).to_record()
    forged["payload_sha256"] = hashlib.sha256(PAYLOAD).hexdigest()
    cold_load_sidecar_path(path).write_text(json.dumps(forged), encoding="utf-8")

    with pytest.raises(ValueError, match="digests do not match the handoff payload_chunk_checksum"):
        read_cold_load_sidecar(
            path,
            payload_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
            payload_chunk_checksum=CHUNK_CHECKSUM,
            **SHAPE,
        )


def test_sidecar_builder_takes_chunk_sizes_from_the_expected_chunk_checksum(tmp_path):
    path = write_payload(tmp_path)

    sidecar = build_cold_load_sidecar(path, **SHAPE, expected_chunk_checksum=CHUNK_CHECKSUM)

    assert (sidecar.token_chunk_tokens, sidecar.layer_chunk_tokens) == (2, 2)
    assert sidecar.chunk_checksum() == CHUNK_CHECKSUM


def test_sidecar_builder_refuses_bytes_that_do_not_match_the_expected_chunk_checksum(tmp_path):
    path = write_payload(tmp_path)
    build_sidecar(path)
    shadow = tmp_path / f"{path.name}{cold_load.LAYER_MAJOR_SUFFIX}"
    sidecar_before = cold_load_sidecar_path(path).read_bytes()
    modified = bytearray(PAYLOAD)
    modified[20] ^= 0xFF
    path.write_bytes(bytes(modified))

    with pytest.raises(ValueError, match="does not match the handoff payload_chunk_checksum"):
        build_cold_load_sidecar(path, **SHAPE, expected_chunk_checksum=CHUNK_CHECKSUM)

    assert shadow.read_bytes() == layer_major_bytes(PAYLOAD)
    assert not shadow.with_name(f"{shadow.name}.tmp").exists()
    assert cold_load_sidecar_path(path).read_bytes() == sidecar_before


def test_sidecar_records_need_the_v2_schema_and_layer_digests(tmp_path):
    path = write_payload(tmp_path)
    record = build_sidecar(path).to_record()

    with pytest.raises(ValueError, match="schema must be cachet.cold_load_sidecar.v2"):
        ColdLoadSidecar.from_record({**record, "schema": "cachet.cold_load_sidecar.v1"})
    del record["layer_chunk_sha256"]
    with pytest.raises(KeyError, match="layer_chunk_sha256"):
        ColdLoadSidecar.from_record(record)


@pytest.fixture
def blake3_stand_in(monkeypatch):
    """BLAKE3 is not a test dependency; another 32-byte hash shows where each digest goes."""

    monkeypatch.setitem(sys.modules, "blake3", SimpleNamespace(blake3=hashlib.sha3_256))


def test_a_blake3_sidecar_names_its_digest_and_binds_to_a_blake3_handoff(tmp_path, blake3_stand_in):
    path = write_payload(tmp_path)
    checksum = payload_chunk_checksum(PAYLOAD, **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2, chunk_digest="blake3")
    sidecar = build_cold_load_sidecar(path, **SHAPE, expected_chunk_checksum=checksum)

    assert sidecar.token_chunk_sha256[0] == hashlib.sha3_256(PAYLOAD[: 2 * BYTES_PER_TOKEN]).hexdigest()
    assert sidecar.chunk_checksum() == checksum != CHUNK_CHECKSUM
    record = json.loads(cold_load_sidecar_path(path).read_text())
    assert (record["schema"], record["chunk_digest"]) == ("cachet.cold_load_sidecar.v3", "blake3")
    assert ColdLoadSidecar.from_record(record) == sidecar
    bound = {"payload_sha256": hashlib.sha256(PAYLOAD).hexdigest(), **SHAPE}
    assert read_cold_load_sidecar(path, payload_chunk_checksum=checksum, **bound) == sidecar
    # The same digests relabelled as SHA-256 hash to another value.
    with pytest.raises(ValueError, match="do not match the handoff payload_chunk_checksum"):
        read_cold_load_sidecar(path, payload_chunk_checksum=replace(checksum, chunk_digest="sha256"), **bound)


def test_blake3_digests_are_blake3s():
    blake3 = pytest.importorskip("blake3")
    # The published digest of the empty input.
    assert chunk_hasher("blake3")().hexdigest() == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    assert chunk_hasher("blake3")(memoryview(PAYLOAD)).hexdigest() == blake3.blake3(PAYLOAD).hexdigest()


def test_blake3_without_its_package_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "blake3", None)
    with pytest.raises(RuntimeError, match="need the blake3 package"):
        chunk_hasher("blake3")


def test_sidecar_rejects_shadow_paths_outside_the_payload_directory(tmp_path):
    path = write_payload(tmp_path)
    record = build_sidecar(path).to_record()
    record["layer_major_file"] = "../elsewhere.layer-major"
    cold_load_sidecar_path(path).write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="bare file name"):
        read_cold_load_sidecar(
            path,
            payload_sha256=record["payload_sha256"],
            payload_chunk_checksum=CHUNK_CHECKSUM,
            **SHAPE,
        )


def test_partial_load_tokens_rounds_down_to_whole_blocks():
    assert partial_load_tokens(100, fraction=1.0, block_size=16) == 100
    assert partial_load_tokens(100, fraction=0.75, block_size=16) == 64
    assert partial_load_tokens(10, fraction=0.5, block_size=16) == 0


def test_pipelined_copies_the_kept_range_and_checks_the_whole_file(tmp_path):
    path = write_payload(tmp_path)
    io = ColdLoadIO(device=None, readers=1, slot_bytes=7)
    destination = torch.zeros(16, dtype=torch.uint8)

    stats = pipelined_to_device(
        path,
        payload_bytes=len(PAYLOAD),
        keep_start=8,
        keep_end=24,
        expected_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
        io=io,
        destination=destination,
    )

    assert bytes(destination.tolist()) == PAYLOAD[8:24]
    assert stats["bytes_read"] == len(PAYLOAD)
    assert stats["chunks"] == -(-len(PAYLOAD) // 7)
    with pytest.raises(ValueError, match="checksum does not match"):
        pipelined_to_device(
            path,
            payload_bytes=len(PAYLOAD),
            keep_start=0,
            keep_end=len(PAYLOAD),
            expected_sha256="0" * 64,
            io=io,
            destination=torch.zeros(len(PAYLOAD), dtype=torch.uint8),
        )


def test_pipelined_surfaces_reader_errors(tmp_path):
    path = write_payload(tmp_path)
    io = ColdLoadIO(device=None, readers=1, slot_bytes=7)

    with pytest.raises(ValueError, match="ended before the expected byte count"):
        pipelined_to_device(
            path,
            payload_bytes=len(PAYLOAD) + 8,
            keep_start=0,
            keep_end=8,
            expected_sha256="",
            io=io,
            destination=torch.zeros(8, dtype=torch.uint8),
        )


def test_parallel_reads_only_the_chunks_covering_the_token_range(tmp_path):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)
    io = ColdLoadIO(device=None, readers=3, slot_bytes=16)
    destination = torch.zeros(2 * BYTES_PER_TOKEN, dtype=torch.uint8)

    stats = parallel_to_device(path, sidecar=sidecar, token_start=1, token_count=2, io=io, destination=destination)

    assert bytes(destination.tolist()) == PAYLOAD[8:24]
    assert stats["chunks"] == 2
    assert stats["bytes_read"] == 4 * BYTES_PER_TOKEN


def test_parallel_whole_payload_reads_every_chunk_but_copies_only_the_range(tmp_path):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)
    io = ColdLoadIO(device=None, readers=3, slot_bytes=16)
    destination = torch.zeros(4 * BYTES_PER_TOKEN, dtype=torch.uint8)

    stats = parallel_to_device(
        path,
        sidecar=sidecar,
        token_start=0,
        token_count=4,
        io=io,
        destination=destination,
        whole_payload=True,
    )

    assert bytes(destination.tolist()) == PAYLOAD[:32]
    assert stats["chunks"] == 3
    assert stats["bytes_read"] == len(PAYLOAD)


def test_parallel_rejects_a_chunk_that_does_not_match_its_digest(tmp_path):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)
    corrupted = bytearray(PAYLOAD)
    corrupted[20] ^= 0xFF
    path.write_bytes(bytes(corrupted))
    io = ColdLoadIO(device=None, readers=2, slot_bytes=16)

    with pytest.raises(ValueError, match="chunk 1 does not match"):
        parallel_to_device(
            path,
            sidecar=sidecar,
            token_start=0,
            token_count=TOTAL_TOKENS,
            io=io,
            destination=torch.zeros(len(PAYLOAD), dtype=torch.uint8),
        )
    assert parallel_to_device(
        path,
        sidecar=sidecar,
        token_start=4,
        token_count=1,
        io=io,
        destination=torch.zeros(BYTES_PER_TOKEN, dtype=torch.uint8),
    )["chunks"] == 1


def test_layerwise_job_hands_each_layer_to_inject_and_releases_waiters(tmp_path):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)
    received: dict[int, bytes] = {}
    lock = threading.Lock()

    def inject(layer: int, layer_bytes) -> None:
        with lock:
            received[layer] = bytes(layer_bytes.tolist())

    item = LayerwiseItem(
        request_id="req-1",
        shadow_path=layer_major_path(path, sidecar),
        sidecar=sidecar,
        token_start=1,
        token_count=3,
        inject=inject,
    )
    job = LayerwiseJob([item], num_layers=NUM_LAYERS, io=ColdLoadIO(device=None, readers=2, slot_bytes=8))
    for layer in range(NUM_LAYERS):
        job.wait_layer(layer)
    assert job.wait() is None

    per_layer = BYTES_PER_TOKEN // NUM_LAYERS
    for layer in range(NUM_LAYERS):
        assert received[layer] == b"".join(
            PAYLOAD[token * BYTES_PER_TOKEN + layer * per_layer : token * BYTES_PER_TOKEN + (layer + 1) * per_layer]
            for token in range(1, 4)
        )
    assert item.stats["bytes_read"] == NUM_LAYERS * 4 * per_layer
    assert job.telemetry()["first_layer_ready_ns"] is not None


def test_layerwise_job_failure_reaches_the_waiting_layer(tmp_path):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)
    shadow = layer_major_path(path, sidecar)
    corrupted = bytearray(shadow.read_bytes())
    per_layer = BYTES_PER_TOKEN // NUM_LAYERS
    corrupted[(TOTAL_TOKENS + 3) * per_layer] ^= 0xFF  # layer 1, token 3
    shadow.write_bytes(bytes(corrupted))
    item = LayerwiseItem(
        request_id="req-1",
        shadow_path=shadow,
        sidecar=sidecar,
        token_start=0,
        token_count=4,
        inject=lambda layer, layer_bytes: None,
    )
    job = LayerwiseJob([item], num_layers=NUM_LAYERS, io=ColdLoadIO(device=None, readers=2, slot_bytes=8))

    with pytest.raises(RuntimeError, match="layer-wise document KV load failed"):
        job.wait_layer(NUM_LAYERS - 1)
    assert isinstance(job.wait(), ValueError)


def load_through_connector(
    tmp_path,
    monkeypatch,
    *,
    strategy: str,
    fraction: str | None = None,
    forward_context=None,
    wait_layers: bool = True,
    chunk_checksum: PayloadChunkChecksum | None = CHUNK_CHECKSUM,
    before_load=None,
    loads: int = 1,
):
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", strategy)
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_READERS", "2")
    if fraction is None:
        monkeypatch.delenv("DOCUMENT_KV_PARTIAL_LOAD_FRACTION", raising=False)
    else:
        monkeypatch.setenv("DOCUMENT_KV_PARTIAL_LOAD_FRACTION", fraction)
    small_io(monkeypatch)
    path = write_payload(tmp_path)
    build_sidecar(path)
    telemetry_path = tmp_path / f"telemetry-{strategy}-{fraction}.jsonl"
    provider = DocumentKVNativeProvider(
        source=StaticSource(uri_load(path, chunk_checksum=chunk_checksum)),
        telemetry_jsonl=str(telemetry_path),
    )
    connector = DocumentKVConnector(provider=provider)
    caches = {
        "layer.0": torch.zeros((8, 1, 2, 4), dtype=torch.int8),
        "layer.1": torch.zeros((8, 1, 2, 4), dtype=torch.int8),
    }
    for load_index in range(loads):
        if before_load is not None:
            before_load(path)
        request = SimpleNamespace(request_id="req-1", num_tokens=7, kv_transfer_params={})
        matched, load_async = connector.get_num_new_matched_tokens(request, 0)
        assert load_async is False
        block_ids = [5, 7][: matched // 2]
        connector.update_state_after_alloc(request, AllocatedBlocks(block_ids), matched)
        meta = connector.build_connector_meta(scheduler_output(block_ids))
        if load_index == 0:
            connector.register_kv_caches(caches)
        connector.bind_connector_metadata(meta)
        connector.start_load_kv(SimpleNamespace() if forward_context is None else forward_context)
        if wait_layers:
            for layer_name in caches:
                connector.wait_for_layer_load(layer_name)
        else:
            assert provider._layerwise_job is None
        connector.wait_for_save()
        connector.clear_connector_metadata()
        if load_index + 1 < loads:
            connector.request_finished(request, block_ids)
    records = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    return matched, caches, records


@pytest.mark.parametrize("strategy", ["split", "pipelined", "parallel", "layerwise"])
def test_cold_load_strategies_inject_the_same_kv_as_the_serial_path(tmp_path, monkeypatch, strategy):
    matched, expected, _ = load_through_connector(tmp_path / "serial", monkeypatch, strategy="serial")
    assert matched == 4
    observed_matched, observed, records = load_through_connector(tmp_path / strategy, monkeypatch, strategy=strategy)

    assert observed_matched == matched
    for layer_name, cache in expected.items():
        assert torch.equal(observed[layer_name], cache)
    (record,) = records
    assert record["success"] is True
    assert record["cold_load"]["strategy"] == strategy
    assert record["cold_load"]["configured_strategy"] == strategy
    assert record["counts"]["layers_loaded"] == NUM_LAYERS


@pytest.mark.parametrize("strategy", ["parallel", "layerwise"])
def test_blake3_loads_inject_the_same_kv_and_reject_every_flipped_byte(tmp_path, monkeypatch, blake3_stand_in, strategy):
    checksum = payload_chunk_checksum(PAYLOAD, **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2, chunk_digest="blake3")

    def load(directory, flip=None):
        def prepare(path):
            sidecar = build_cold_load_sidecar(path, **SHAPE, expected_chunk_checksum=checksum)
            if flip is not None:
                read = path if strategy == "parallel" else layer_major_path(path, sidecar)
                data = bytearray(read.read_bytes())
                data[flip] ^= 1
                read.write_bytes(data)

        return load_through_connector(directory, monkeypatch, strategy=strategy, chunk_checksum=checksum, before_load=prepare)

    _, expected, _ = load_through_connector(tmp_path / "serial", monkeypatch, strategy="serial")
    _, observed, (record,) = load(tmp_path / "clean")
    assert all(torch.equal(observed[name], cache) for name, cache in expected.items())
    assert record["cold_load"]["chunk_digest"] == "blake3"
    for index in range(len(PAYLOAD)):
        with pytest.raises((ValueError, RuntimeError), match="does not match its cold-load digest|load failed"):
            load(tmp_path / f"flip-{index}", flip=index)


def test_layerwise_load_finishes_before_a_full_cuda_graph_replay(tmp_path, monkeypatch):
    _, expected, _ = load_through_connector(tmp_path / "serial", monkeypatch, strategy="serial")
    full_graph = SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="FULL"))

    _, observed, records = load_through_connector(
        tmp_path / "layerwise",
        monkeypatch,
        strategy="layerwise",
        forward_context=full_graph,
        wait_layers=False,
    )

    for layer_name, cache in expected.items():
        assert torch.equal(observed[layer_name], cache)
    (record,) = records
    assert record["success"] is True


def test_serial_telemetry_has_no_cold_load_block_by_default(tmp_path, monkeypatch):
    _, _, records = load_through_connector(tmp_path, monkeypatch, strategy="serial")

    assert "cold_load" not in records[0]
    assert "page_cache_evict" not in records[0]["timings_ns"]


@pytest.mark.parametrize("strategy", ["serial", "split", "pipelined", "parallel", "layerwise"])
def test_page_cache_eviction_time_is_recorded_for_every_strategy(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("DOCUMENT_KV_EVICT_PAGE_CACHE", "1")

    _, _, records = load_through_connector(tmp_path, monkeypatch, strategy=strategy)

    (record,) = [record for record in records if record.get("event") == "load_request"]
    assert record["success"] is True
    assert record["cache_state_attestation"]["eviction_requested"] is True
    assert record["timings_ns"]["page_cache_evict"] > 0


@pytest.mark.parametrize("strategy", ["serial", "split", "pipelined", "parallel", "layerwise"])
def test_full_loads_attest_a_cold_read_of_the_whole_payload(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("DOCUMENT_KV_EVICT_PAGE_CACHE", "1")

    matched, _, records = load_through_connector(tmp_path, monkeypatch, strategy=strategy)

    assert matched < TOTAL_TOKENS
    (record,) = [record for record in records if record.get("event") == "load_request"]
    attestation = record["cache_state_attestation"]
    assert attestation["bytes_read"] == attestation["expected_bytes"] == len(PAYLOAD)
    assert attestation["cold_read_attested"] is True


def evict_like_the_benchmark_runner(path: Path) -> None:
    request = SimpleNamespace(
        arm=SimpleNamespace(requires_cachet_handoff=True),
        kv_transfer_params={DOCUMENT_KV_PAYLOAD_URI_PARAM: str(path)},
    )
    _PageCacheEvictor()(request)


requires_page_cache_control = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "posix_fadvise"),
    reason="page-cache eviction and mincore residency are Linux-only",
)


@requires_page_cache_control
@pytest.mark.parametrize("strategy", ["serial", "split", "pipelined", "parallel", "layerwise"])
def test_external_eviction_attests_reads_the_runner_evicted(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("DOCUMENT_KV_EVICT_PAGE_CACHE", "external")
    provider_evictions: list[int] = []
    monkeypatch.setattr(vllm_native_provider, "_evict_file_from_page_cache", provider_evictions.append)

    _, _, records = load_through_connector(
        tmp_path,
        monkeypatch,
        strategy=strategy,
        before_load=evict_like_the_benchmark_runner,
    )

    assert provider_evictions == []
    (record,) = [record for record in records if record.get("event") == "load_request"]
    attestation = record["cache_state_attestation"]
    assert attestation["page_cache_eviction"] == "external"
    assert attestation["page_cache_residency"]["resident_pages"] == 0
    assert attestation["cold_read_attested"] is True
    assert "page_cache_evict" not in record["timings_ns"]
    assert record["timings_ns"]["page_cache_check"] > 0


@requires_page_cache_control
@pytest.mark.parametrize("strategy", ["serial", "split", "pipelined", "parallel", "layerwise"])
def test_external_eviction_attests_a_payload_the_same_server_loads_again(tmp_path, monkeypatch, strategy):
    # A release warmup and its measured request load the same payload in one
    # server; the runner's eviction cannot drop pages the server still maps.
    monkeypatch.setenv("DOCUMENT_KV_EVICT_PAGE_CACHE", "external")

    _, _, records = load_through_connector(
        tmp_path,
        monkeypatch,
        strategy=strategy,
        before_load=evict_like_the_benchmark_runner,
        loads=2,
    )

    attestations = [
        record["cache_state_attestation"] for record in records if record.get("event") == "load_request"
    ]
    assert [attestation["page_cache_residency"]["resident_pages"] for attestation in attestations] == [0, 0]
    assert [attestation["cold_read_attested"] for attestation in attestations] == [True, True]


@requires_page_cache_control
@pytest.mark.parametrize("strategy", ["serial", "split", "pipelined", "parallel", "layerwise"])
def test_external_eviction_does_not_attest_a_read_nobody_evicted(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("DOCUMENT_KV_EVICT_PAGE_CACHE", "external")

    _, _, records = load_through_connector(tmp_path, monkeypatch, strategy=strategy)

    (record,) = [record for record in records if record.get("event") == "load_request"]
    attestation = record["cache_state_attestation"]
    assert attestation["eviction_requested"] is True
    assert attestation["eviction_succeeded"] is False
    assert attestation["page_cache_residency"]["resident_pages"] > 0
    assert attestation["cold_read_attested"] is False


@pytest.mark.parametrize("strategy", ["serial", "parallel", "layerwise"])
def test_partial_loads_inject_only_the_leading_blocks(tmp_path, monkeypatch, strategy):
    _, full, _ = load_through_connector(tmp_path / "full", monkeypatch, strategy="serial")
    matched, partial, records = load_through_connector(
        tmp_path / strategy,
        monkeypatch,
        strategy=strategy,
        fraction="0.5",
    )

    assert matched == 2
    for layer_name, cache in partial.items():
        assert torch.equal(cache[5], full[layer_name][5])
        assert not cache[7].any()
    (record,) = records
    assert record["counts"]["source_token_start"] == 0
    assert record["counts"]["token_count"] == 2
    assert record["cold_load"]["partial_load_fraction"] == 0.5
    expected_bytes_read = len(PAYLOAD) if strategy == "serial" else 2 * BYTES_PER_TOKEN
    assert record["cache_state_attestation"]["bytes_read"] == expected_bytes_read


def bound_connector(load: DocumentKVHandoffLoad, monkeypatch, *, strategy: str):
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", strategy)
    small_io(monkeypatch)
    connector = DocumentKVConnector(provider=DocumentKVNativeProvider(source=StaticSource(load)))
    request = SimpleNamespace(request_id="req-1", num_tokens=7, kv_transfer_params={})
    matched, _ = connector.get_num_new_matched_tokens(request, 0)
    connector.update_state_after_alloc(request, AllocatedBlocks([5, 7]), matched)
    meta = connector.build_connector_meta(scheduler_output([5, 7]))
    caches = {
        "layer.0": torch.zeros((8, 1, 2, 4), dtype=torch.int8),
        "layer.1": torch.zeros((8, 1, 2, 4), dtype=torch.int8),
    }
    connector.register_kv_caches(caches)
    connector.bind_connector_metadata(meta)
    return connector, caches


def test_streamed_strategy_refuses_a_sidecar_for_other_bytes(tmp_path, monkeypatch):
    path = write_payload(tmp_path)
    sidecar = build_sidecar(path)
    record = sidecar.to_record()
    record["payload_sha256"] = "0" * 64
    cold_load.cold_load_sidecar_path(path).write_text(json.dumps(record), encoding="utf-8")
    connector, _ = bound_connector(uri_load(path), monkeypatch, strategy="parallel")

    with pytest.raises(ValueError, match="does not match the handoff payload_checksum"):
        connector.start_load_kv(SimpleNamespace())
    assert connector.get_block_ids_with_load_errors() == {5, 7}


@pytest.mark.parametrize("strategy", ["parallel", "layerwise"])
def test_chunked_strategies_refuse_a_sidecar_rewritten_for_modified_payload_bytes(tmp_path, monkeypatch, strategy):
    path = write_payload(tmp_path)
    build_sidecar(path)
    modified = bytearray(PAYLOAD)
    modified[20] ^= 0xFF
    path.write_bytes(bytes(modified))
    forged = build_cold_load_sidecar(path, **SHAPE, token_chunk_tokens=2, layer_chunk_tokens=2).to_record()
    forged["payload_sha256"] = hashlib.sha256(PAYLOAD).hexdigest()
    cold_load_sidecar_path(path).write_text(json.dumps(forged), encoding="utf-8")
    connector, caches = bound_connector(uri_load(path), monkeypatch, strategy=strategy)

    with pytest.raises(ValueError, match="digests do not match the handoff payload_chunk_checksum"):
        connector.start_load_kv(SimpleNamespace())
    assert connector.get_block_ids_with_load_errors() == {5, 7}
    assert not any(cache.any() for cache in caches.values())


@pytest.mark.parametrize("strategy", ["parallel", "layerwise"])
def test_chunked_strategies_need_a_handoff_payload_chunk_checksum(tmp_path, monkeypatch, strategy):
    path = write_payload(tmp_path)
    build_sidecar(path)
    connector, _ = bound_connector(uri_load(path, chunk_checksum=None), monkeypatch, strategy=strategy)

    with pytest.raises(ValueError, match="require a handoff payload_chunk_checksum"):
        connector.start_load_kv(SimpleNamespace())
    assert connector.get_block_ids_with_load_errors() == {5, 7}


@pytest.mark.parametrize("strategy", ["serial", "split", "pipelined"])
def test_whole_payload_strategies_do_not_need_a_payload_chunk_checksum(tmp_path, monkeypatch, strategy):
    _, expected, _ = load_through_connector(tmp_path / "with", monkeypatch, strategy=strategy)

    _, observed, records = load_through_connector(
        tmp_path / "without",
        monkeypatch,
        strategy=strategy,
        chunk_checksum=None,
    )

    assert records[0]["success"] is True
    for layer_name, cache in expected.items():
        assert torch.equal(observed[layer_name], cache)


def test_load_requests_keep_the_payload_chunk_checksum_when_pickled(tmp_path, monkeypatch):
    import pickle

    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", "parallel")
    connector = DocumentKVConnector(provider=DocumentKVNativeProvider(source=StaticSource(uri_load(tmp_path / "req-1.kv"))))
    request = SimpleNamespace(request_id="req-1", num_tokens=7, kv_transfer_params={})
    matched, _ = connector.get_num_new_matched_tokens(request, 0)
    connector.update_state_after_alloc(request, AllocatedBlocks([5, 7]), matched)

    (load,) = pickle.loads(pickle.dumps(connector.build_connector_meta(scheduler_output([5, 7])))).loads

    assert load.payload_chunk_checksum == CHUNK_CHECKSUM


def test_step_timing_records_gpu_phases_for_steps_with_loads(tmp_path, monkeypatch):
    class FakeEvent:
        clock = 0.0

        def __init__(self, enable_timing=False):
            assert enable_timing is True
            self.at = None

        def record(self, stream=None):
            del stream
            FakeEvent.clock += 2.5
            self.at = FakeEvent.clock

        def query(self):
            return self.at is not None

        def elapsed_time(self, other):
            return other.at - self.at

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    telemetry_path = tmp_path / "telemetry.jsonl"
    provider = DocumentKVNativeProvider(
        source=StaticSource(uri_load(write_payload(tmp_path))),
        telemetry_jsonl=str(telemetry_path),
    )
    connector = DocumentKVConnector(provider=provider)
    request = SimpleNamespace(request_id="req-1", num_tokens=7, kv_transfer_params={})
    matched, _ = connector.get_num_new_matched_tokens(request, 0)
    connector.update_state_after_alloc(request, AllocatedBlocks([5, 7]), matched)
    meta = connector.build_connector_meta(scheduler_output([5, 7]))
    provider._kv_caches = {"layer.0": SimpleNamespace(device=SimpleNamespace(type="cuda"))}

    provider._begin_step_timing(meta.loads)
    provider._mark_step_load_done()
    provider._end_step_timing()
    provider._flush_step_timings()

    (record,) = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines()]
    assert record["record_type"] == "document_kv.vllm_native_provider_step.v1"
    assert record["request_ids"] == ["req-1"]
    assert record["token_counts"] == [4]
    assert record["gpu_ms"] == {"start_load_kv_to_load_done": 2.5, "load_done_to_forward_end": 2.5, "step": 5.0}
    assert provider._pending_step_timings == []


def test_cold_load_strategy_env_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", "teleport")
    with pytest.raises(ValueError, match="DOCUMENT_KV_COLD_LOAD_STRATEGY"):
        DocumentKVNativeProvider(source=StaticSource(None))  # type: ignore[arg-type]


def test_cold_load_cli_writes_sidecars_for_manifest_payloads(tmp_path, monkeypatch, capsys):
    path = write_payload(tmp_path)
    load = uri_load(path)
    captured: list[str] = []

    class Source:
        def get_load(self, request):
            captured.append(request.kv_transfer_params["document_kv.handoff_json"])
            return load

    monkeypatch.setattr(vllm_native_provider, "KVTransferParamsDocumentKVSource", Source)
    monkeypatch.setattr(
        "document_kv_cache.benchmark_handoffs.read_benchmark_handoff_manifest_json",
        lambda manifest_path: SimpleNamespace(
            entries=(
                SimpleNamespace(
                    request_id="req-1",
                    kv_transfer_params=lambda: {"document_kv.handoff_json": str(tmp_path / "req-1.json")},
                ),
            )
        ),
    )

    assert cold_load.main(["--manifest", str(tmp_path / "manifest.json"), "--workers", "1"]) == 0

    assert captured == [str(tmp_path / "req-1.json")]
    assert json.loads(capsys.readouterr().out)["payloads"] == 1
    sidecar = ColdLoadSidecar.from_record(json.loads(cold_load_sidecar_path(path).read_text(encoding="utf-8")))
    assert sidecar.payload_sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert sidecar.chunk_checksum() == CHUNK_CHECKSUM
    assert layer_major_path(path, sidecar).read_bytes() == layer_major_bytes(PAYLOAD)


def test_cold_load_cli_needs_handoffs_with_a_payload_chunk_checksum(tmp_path, monkeypatch):
    path = write_payload(tmp_path)
    load = uri_load(path, chunk_checksum=None)

    class Source:
        def get_load(self, request):
            del request
            return load

    monkeypatch.setattr(vllm_native_provider, "KVTransferParamsDocumentKVSource", Source)
    monkeypatch.setattr(
        "document_kv_cache.benchmark_handoffs.read_benchmark_handoff_manifest_json",
        lambda manifest_path: SimpleNamespace(
            entries=(SimpleNamespace(request_id="req-1", kv_transfer_params=lambda: {}),)
        ),
    )

    with pytest.raises(ValueError, match="--payload-chunk-checksums"):
        cold_load.main(["--manifest", str(tmp_path / "manifest.json")])
    assert not cold_load_sidecar_path(path).exists()
