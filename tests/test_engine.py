import hashlib
from dataclasses import replace

import pytest

from document_kv_cache import engine
from document_kv_cache.admission import AdmissionQueue
from document_kv_cache.cache import CacheTier, ChunkCache
from document_kv_cache.engine import EngineReadyRequest, build_engine_ready_request, build_handle_from_materialized
from document_kv_cache.engine_protocol import (
    AttentionMechanism,
    KVCacheHandle,
    KVLayout,
    KVSegment,
    KVStorageLayout,
    dtype_byte_width,
)
from document_kv_cache.kvpack import PackChunk, write_kvpack
from document_kv_cache.manifest import InMemoryManifestStore
from document_kv_cache.materializer import KVMaterializer
from document_kv_cache.methods import method_spec
from document_kv_cache.models import CacheGenerationMethod, DocumentChunkType, DocumentKVRequest, KVCacheKey
from document_kv_cache.planner import CachePlanner
from document_kv_cache.service import DocumentKVService
from document_kv_cache.storage import DiskRangeReader


TEST_BYTES_PER_TOKEN = 36 * 8 * 128 * 2
STATIC_TOKEN_COUNT = 2
REVIEW_TOKEN_COUNT = 3
STATIC_PAYLOAD = b"s" * (STATIC_TOKEN_COUNT * TEST_BYTES_PER_TOKEN)
REVIEW_PAYLOAD = b"r" * (REVIEW_TOKEN_COUNT * TEST_BYTES_PER_TOKEN)


class RecordingConnector:
    def __init__(self) -> None:
        self.submitted: list[EngineReadyRequest] = []
        self.released: list[str] = []

    def submit(self, request: EngineReadyRequest) -> None:
        self.submitted.append(request)

    def release(self, request_id: str) -> None:
        self.released.append(request_id)


def key(chunk_type: DocumentChunkType, chunk_id: str) -> KVCacheKey:
    return KVCacheKey.for_document(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        prompt_template_version="v1",
        document_id="doc-a",
        chunk_type=chunk_type,
        chunk_id=chunk_id,
    )


def layout() -> KVLayout:
    return KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="qwen3-v1",
        dtype="int8",
        num_layers=36,
        block_size=16,
        bytes_per_token=TEST_BYTES_PER_TOKEN,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        kv_stride_bytes=128,
        shares_kv_storage=True,
    )


def request() -> DocumentKVRequest:
    return DocumentKVRequest(
        request_id="req-1",
        task_id="qa",
        model_id="qwen3:4b-instruct",
        lora_id="base",
        prompt_template_version="v1",
        document_chunks={"doc-a": ["section-1"]},
    )


def service(
    tmp_path,
    *,
    storage_layout: KVStorageLayout = KVStorageLayout.SHARED_KEY_VALUE,
) -> DocumentKVService:
    refs = write_kvpack(
        tmp_path / "engine.kvpack",
        [
            PackChunk(
                key(DocumentChunkType.DOCUMENT_STATIC, "static"),
                STATIC_PAYLOAD,
                STATIC_TOKEN_COUNT,
                "int8",
                "qwen3-v1",
                storage_layout=storage_layout,
            ),
            PackChunk(
                key(DocumentChunkType.DOCUMENT_CHUNK, "section-1"),
                REVIEW_PAYLOAD,
                REVIEW_TOKEN_COUNT,
                "int8",
                "qwen3-v1",
                storage_layout=storage_layout,
            ),
        ],
        align_bytes=1,
    )
    manifest = InMemoryManifestStore(refs)
    materializer = KVMaterializer(cache=ChunkCache(cpu_max_bytes=1024), reader=DiskRangeReader())
    return DocumentKVService(
        planner=CachePlanner(manifest),
        materializer=materializer,
        admission_queue=AdmissionQueue(max_pending_gpu_bytes=4096),
        kv_gpu_bytes_per_payload_byte=2.0,
    )


def test_a_payload_object_is_hashed_once_and_another_one_is_checked_again(monkeypatch):
    payload, calls = b"abcd" * 4, []
    original = engine._payload_checksum
    monkeypatch.setattr(engine, "_payload_checksum", lambda value: calls.append(value) or original(value))
    segment = KVSegment("doc-a", "document_static", "static", 0, 16, 0, 16)
    handle = KVCacheHandle(
        request_id="req-1", handle_uri="document-kv://req-1", layout=KVLayout(model_id="toy", lora_id="base", layout_version="v1", dtype="int8", num_layers=1, block_size=8, bytes_per_token=1),
        segments=(segment,), total_tokens=16, total_bytes=16, payload_checksum=hashlib.sha256(payload).hexdigest(),
    )
    request = EngineReadyRequest(handle=handle, payload=payload, estimated_gpu_bytes=16)
    for _ in range(3):
        request.validate()
    replace(request, estimated_gpu_bytes=32).validate()
    assert len(calls) == 1 and request == EngineReadyRequest(handle=handle, payload=payload, estimated_gpu_bytes=16)
    # A copy that keeps the digest but brings other bytes is hashed again and rejected.
    with pytest.raises(ValueError, match="Payload checksum does not match KV handle"):
        replace(request, payload=b"abcx" * 4).validate()
    assert len(calls) == 2


def test_build_handle_from_materialized_kv_segments(tmp_path):
    document_service = service(tmp_path)
    plan = document_service.planner.build_plan(request())
    materialized = document_service.materializer.materialize(plan)

    handle = build_handle_from_materialized(
        materialized,
        layout=layout(),
        metadata={"engine": "vllm"},
        cache_method=CacheGenerationMethod.KV_PACKET,
        adapter_ids=("qa-lora",),
    )

    assert handle.request_id == "req-1"
    assert handle.handle_uri == "document-kv://req-1"
    assert handle.total_tokens == 5
    assert handle.total_bytes == len(STATIC_PAYLOAD) + len(REVIEW_PAYLOAD)
    assert handle.metadata == {"engine": "vllm"}
    assert handle.cache_method == "kv_packet"
    assert handle.adapter_ids == ("qa-lora",)
    assert handle.layout.attention_mechanism == AttentionMechanism.GROUPED_QUERY
    assert handle.layout.query_heads_per_kv_head == 4
    assert handle.layout.storage_layout == KVStorageLayout.SHARED_KEY_VALUE
    assert [
        (segment.chunk_type, segment.chunk_id, segment.token_start, segment.byte_start) for segment in handle.segments
    ] == [
        ("document_static", "static", 0, 0),
        ("document_chunk", "section-1", 2, len(STATIC_PAYLOAD)),
    ]

    ready = build_engine_ready_request(
        materialized,
        layout=layout(),
        metadata={"engine": "vllm"},
    )
    assert ready.segment_tiers == materialized.segment_tiers
    assert ready.segment_tiers == (CacheTier.COLD_STORAGE, CacheTier.COLD_STORAGE)
    assert ready.handle.cache_method == "full_prefix_prefill"
    assert ready.reuse_plan is not None
    assert ready.reuse_plan.method_id == "full_prefix_prefill"
    assert method_spec(ready.handle.cache_method).artifact_version == "1"


def test_build_engine_ready_request_resolves_pre_rope_default_to_vanilla(
    tmp_path,
):
    document_service = service(
        tmp_path,
        storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE,
    )
    materialized = document_service.materializer.materialize(
        document_service.planner.build_plan(request())
    )
    pre_rope_layout = replace(
        layout(),
        shares_kv_storage=False,
        storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE,
        pre_rope=True,
        rope_theta=5_000_000.0,
        rope_rotary_dim=128,
        key_position_encoding="pre_rope",
    )

    ready = build_engine_ready_request(materialized, layout=pre_rope_layout)

    assert ready.handle.cache_method == "vanilla_prefill"
    assert ready.reuse_plan is not None
    assert ready.reuse_plan.method_id == "vanilla_prefill"
    assert method_spec(ready.handle.cache_method).artifact_version == "2"

    with pytest.raises(
        ValueError,
        match="stored post-RoPE reuse plans cannot reposition keys",
    ):
        build_engine_ready_request(
            materialized,
            layout=pre_rope_layout,
            cache_method=CacheGenerationMethod.FULL_PREFIX_PREFILL,
        )


def test_build_handle_normalizes_metadata_and_adapter_ids(tmp_path):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))

    handle = build_handle_from_materialized(
        materialized,
        layout=layout(),
        metadata={"engine": "vllm"},
        adapter_ids=(adapter for adapter in ("qa-lora",)),
    )

    assert handle.metadata == {"engine": "vllm"}
    with pytest.raises(TypeError):
        handle.metadata["engine"] = "sglang"  # type: ignore[index]
    assert handle.adapter_ids == ("qa-lora",)


@pytest.mark.parametrize(
    ("field_name", "value", "error_type", "message"),
    [
        ("request_id", 123, ValueError, "request_id must be non-empty"),
        ("handle_uri", "", ValueError, "handle_uri must be non-empty"),
        ("layout", object(), TypeError, "layout must be a KVLayout"),
        ("segments", [], TypeError, "segments must be a tuple"),
        ("segments", ("bad",), TypeError, "segments entries must be KVSegment"),
        ("total_tokens", True, ValueError, "total_tokens must be a non-negative integer"),
        ("total_bytes", -1, ValueError, "total_bytes must be non-negative"),
        ("cache_method", 123, ValueError, "cache_method must be non-empty"),
    ],
)
def test_kv_cache_handle_rejects_invalid_public_fields(tmp_path, field_name, value, error_type, message):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))
    handle = build_handle_from_materialized(materialized, layout=layout())

    with pytest.raises(error_type, match=message):
        replace(handle, **{field_name: value}).validate()


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        ({"metadata": {1: "bad"}}, TypeError, "metadata keys and values"),
        ({"metadata": {"ok": 1}}, TypeError, "metadata keys and values"),
        ({"metadata": []}, TypeError, "metadata must be a mapping"),
        ({"adapter_ids": "lora"}, TypeError, "adapter_ids must be an ordered iterable"),
        ({"adapter_ids": {"lora": "ignored"}}, TypeError, "adapter_ids must be an ordered iterable"),
        ({"adapter_ids": {"lora"}}, TypeError, "adapter_ids must be an ordered iterable"),
        ({"adapter_ids": (1,)}, ValueError, "adapter_ids entries"),
        ({"adapter_ids": ("lora", "lora")}, ValueError, "adapter_ids entries must be unique"),
    ],
)
def test_build_handle_rejects_invalid_metadata_and_adapter_ids(tmp_path, kwargs, error_type, message):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))

    with pytest.raises(error_type, match=message):
        build_handle_from_materialized(materialized, layout=layout(), **kwargs)


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("document_id", "", "segment.document_id must be non-empty"),
        ("chunk_type", object(), "segment.chunk_type must be non-empty"),
        ("chunk_id", "", "segment.chunk_id must be non-empty"),
        ("token_start", True, "segment.token_start must be a non-negative integer"),
        ("token_count", -1, "segment.token_count must be non-negative"),
        ("byte_start", "0", "segment.byte_start must be a non-negative integer"),
        ("byte_length", -1, "segment.byte_length must be non-negative"),
        ("content_hash", object(), "segment.content_hash must be a string"),
    ],
)
def test_kv_segment_validation_rejects_invalid_public_fields(field_name, value, message):
    segment = KVSegment(
        document_id="doc-a",
        chunk_type="document_chunk",
        chunk_id="section-1",
        token_start=0,
        token_count=1,
        byte_start=0,
        byte_length=TEST_BYTES_PER_TOKEN,
        content_hash="hash",
    )

    with pytest.raises(ValueError, match=message):
        replace(segment, **{field_name: value}).validate()


def test_service_prepares_engine_ready_request_with_segmented_payload(tmp_path):
    prepared = service(tmp_path).prepare_for_engine(
        request(),
        layout=layout(),
        handle_uri="sglang://req-1",
        metadata={"engine": "sglang"},
        segmented=True,
    )

    assert prepared.request_id == "req-1"
    assert prepared.handle.handle_uri == "sglang://req-1"
    assert prepared.payload == (STATIC_PAYLOAD, REVIEW_PAYLOAD)
    assert prepared.estimated_gpu_bytes == 2 * (len(STATIC_PAYLOAD) + len(REVIEW_PAYLOAD))
    assert prepared.handle.metadata == {"engine": "sglang"}
    assert prepared.handle.cache_method == "full_prefix_prefill"
    assert prepared.segment_tiers == (CacheTier.COLD_STORAGE, CacheTier.COLD_STORAGE)


def test_service_prepares_and_submits_engine_ready_request(tmp_path):
    connector = RecordingConnector()
    ready = service(tmp_path).prepare_and_submit_to_engine(
        request(),
        connector=connector,
        layout=layout(),
        metadata={"engine": "vllm"},
        adapter_ids=("selection-lora",),
        segmented=True,
    )

    assert connector.submitted == [ready]
    assert ready.payload == (STATIC_PAYLOAD, REVIEW_PAYLOAD)
    assert ready.handle.metadata == {"engine": "vllm"}
    assert ready.handle.adapter_ids == ("selection-lora",)
    assert connector.released == []


def test_build_handle_rejects_layout_metadata_mismatches(tmp_path):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))

    with pytest.raises(ValueError, match="model_id"):
        build_handle_from_materialized(materialized, layout=replace(layout(), model_id="qwen3.5"))
    with pytest.raises(ValueError, match="dtype"):
        build_handle_from_materialized(materialized, layout=replace(layout(), dtype="fp8"))
    with pytest.raises(ValueError, match="storage_layout"):
        build_handle_from_materialized(
            materialized,
            layout=replace(layout(), shares_kv_storage=False, storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE),
        )
    with pytest.raises(ValueError, match="bytes_per_token"):
        build_handle_from_materialized(
            materialized,
            layout=replace(layout(), bytes_per_token=3),
        )


@pytest.mark.parametrize(
    ("multiplier", "error_type", "message"),
    [
        (True, TypeError, "kv_gpu_bytes_per_payload_byte must be numeric"),
        ("1.0", TypeError, "kv_gpu_bytes_per_payload_byte must be numeric"),
        (10**400, ValueError, "kv_gpu_bytes_per_payload_byte must be finite"),
        (float("nan"), ValueError, "kv_gpu_bytes_per_payload_byte must be finite"),
        (float("inf"), ValueError, "kv_gpu_bytes_per_payload_byte must be finite"),
        (-1.0, ValueError, "kv_gpu_bytes_per_payload_byte must be non-negative"),
    ],
)
def test_build_engine_ready_request_rejects_invalid_gpu_multiplier(tmp_path, multiplier, error_type, message):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))

    with pytest.raises(error_type, match=message):
        build_engine_ready_request(
            materialized,
            layout=layout(),
            kv_gpu_bytes_per_payload_byte=multiplier,
        )


def test_build_engine_ready_request_rejects_nonfinite_gpu_estimate(tmp_path):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))

    with pytest.raises(ValueError, match="estimated_gpu_bytes must be finite"):
        build_engine_ready_request(
            materialized,
            layout=layout(),
            kv_gpu_bytes_per_payload_byte=1e308,
        )


@pytest.mark.parametrize(
    ("estimated_gpu_bytes", "message"),
    [
        (True, "estimated_gpu_bytes must be an integer"),
        (1.0, "estimated_gpu_bytes must be an integer"),
        ("1", "estimated_gpu_bytes must be an integer"),
        (-1, "estimated_gpu_bytes must be non-negative"),
    ],
)
def test_engine_ready_request_validates_estimated_gpu_bytes(tmp_path, estimated_gpu_bytes, message):
    document_service = service(tmp_path)
    materialized = document_service.materializer.materialize(document_service.planner.build_plan(request()))
    handle = build_handle_from_materialized(materialized, layout=layout())
    ready = EngineReadyRequest(
        handle=handle,
        payload=materialized.payload,
        estimated_gpu_bytes=estimated_gpu_bytes,
        segment_tiers=materialized.segment_tiers,
    )

    with pytest.raises(ValueError, match=message):
        ready.validate()


@pytest.mark.parametrize(
    ("multiplier", "error_type", "message"),
    [
        (True, TypeError, "kv_gpu_bytes_per_payload_byte must be numeric"),
        ("1.0", TypeError, "kv_gpu_bytes_per_payload_byte must be numeric"),
        (10**400, ValueError, "kv_gpu_bytes_per_payload_byte must be finite"),
        (float("nan"), ValueError, "kv_gpu_bytes_per_payload_byte must be finite"),
        (float("inf"), ValueError, "kv_gpu_bytes_per_payload_byte must be finite"),
        (-1.0, ValueError, "kv_gpu_bytes_per_payload_byte must be non-negative"),
    ],
)
def test_service_rejects_invalid_gpu_multiplier(tmp_path, multiplier, error_type, message):
    refs = write_kvpack(
        tmp_path / "engine.kvpack",
        [
            PackChunk(
                key(DocumentChunkType.DOCUMENT_STATIC, "static"),
                STATIC_PAYLOAD,
                STATIC_TOKEN_COUNT,
                "int8",
                "qwen3-v1",
                storage_layout=KVStorageLayout.SHARED_KEY_VALUE,
            )
        ],
        align_bytes=1,
    )

    with pytest.raises(error_type, match=message):
        DocumentKVService(
            planner=CachePlanner(InMemoryManifestStore(refs)),
            materializer=KVMaterializer(cache=ChunkCache(cpu_max_bytes=1024), reader=DiskRangeReader()),
            admission_queue=AdmissionQueue(max_pending_gpu_bytes=4096),
            kv_gpu_bytes_per_payload_byte=multiplier,
        )


def test_layout_validation_rejects_invalid_gqa_shape():
    bad_layout = KVLayout(
        model_id="qwen3",
        lora_id="base",
        layout_version="v1",
        dtype="int8",
        num_layers=32,
        block_size=16,
        bytes_per_token=32 * 8 * 128 * 2,
        num_query_heads=30,
        num_kv_heads=8,
        head_size=128,
        kv_stride_bytes=128,
    )

    with pytest.raises(ValueError, match="divisible"):
        bad_layout.validate()


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("model_id", object(), "model_id must be non-empty"),
        ("lora_id", object(), "lora_id must be non-empty"),
        ("layout_version", object(), "layout_version must be non-empty"),
        ("dtype", object(), "dtype must be non-empty"),
        ("num_layers", True, "num_layers must be a positive integer"),
        ("block_size", 16.0, "block_size must be a positive integer"),
        ("bytes_per_token", "73728", "bytes_per_token must be a positive integer"),
        ("num_query_heads", True, "num_query_heads must be a positive integer"),
        ("num_kv_heads", 8.0, "num_kv_heads must be a positive integer"),
        ("head_size", "128", "head_size must be a positive integer"),
        ("kv_stride_bytes", False, "kv_stride_bytes must be a positive integer"),
        ("shares_kv_storage", 1, "shares_kv_storage must be a boolean"),
    ],
)
def test_layout_validation_rejects_invalid_primitive_field_types(field_name, value, message):
    with pytest.raises(ValueError, match=message):
        replace(layout(), **{field_name: value}).validate()


def test_dtype_byte_width_rejects_non_string_dtype():
    with pytest.raises(ValueError, match="dtype must be a string"):
        dtype_byte_width(1)  # type: ignore[arg-type]


def test_layout_validation_rejects_inconsistent_geometry_byte_math():
    with pytest.raises(ValueError, match="does not match layout geometry"):
        replace(layout(), bytes_per_token=TEST_BYTES_PER_TOKEN - 1).validate()


def test_layout_validation_accepts_padded_kv_stride_when_byte_math_matches():
    padded_bytes_per_token = 36 * 8 * 256 * 2
    padded_layout = replace(layout(), kv_stride_bytes=256, bytes_per_token=padded_bytes_per_token)

    assert padded_layout.expected_bytes_per_token == padded_bytes_per_token
    padded_layout.validate()


def test_layout_validation_rejects_inconsistent_padded_kv_stride_byte_math():
    with pytest.raises(ValueError, match="does not match layout geometry"):
        replace(layout(), kv_stride_bytes=256).validate()


def test_layout_validation_rejects_invalid_kv_stride_padding():
    with pytest.raises(ValueError, match="smaller than"):
        replace(layout(), kv_stride_bytes=64).validate()
    with pytest.raises(ValueError, match="multiple"):
        replace(
            layout(),
            dtype="bf16",
            kv_stride_bytes=257,
            bytes_per_token=36 * 8 * 257 * 2,
        ).validate()


def test_layout_validation_rejects_conflicting_storage_layout():
    with pytest.raises(ValueError, match="shares_kv_storage"):
        replace(layout(), storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE).validate()
    with pytest.raises(ValueError, match="storage_layout"):
        replace(layout(), shares_kv_storage=False, storage_layout=KVStorageLayout.SHARED_KEY_VALUE).validate()
    with pytest.raises(ValueError, match="qwen3-v1"):
        replace(layout(), shares_kv_storage=False, storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE).validate()
    with pytest.raises(ValueError, match="Unsupported storage_layout"):
        replace(layout(), storage_layout="packed").validate()


def test_layout_validation_rejects_incomplete_shared_kv_shape():
    bad_layout = KVLayout(
        model_id="qwen3",
        lora_id="base",
        layout_version="v1",
        dtype="int8",
        num_layers=32,
        block_size=16,
        bytes_per_token=32 * 8 * 128 * 2,
        num_query_heads=32,
        shares_kv_storage=True,
    )

    with pytest.raises(ValueError, match="required together"):
        bad_layout.validate()
