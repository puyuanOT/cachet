"""Attach Cachet handoff metadata to prepared V1 benchmark JSONL rows."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import os
import string
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from document_kv_cache.artifact_identity import (
    UNRESOLVED_IDENTITY,
    method_config_digest as compute_method_config_digest,
)
from document_kv_cache.benchmark_runner import _validate_benchmark_jsonl_record, load_benchmark_jsonl
from document_kv_cache.benchmarks import (
    BENCHMARK_CACHE_ARTIFACT_PREFIX,
    DEFAULT_V1_LORA_ID,
    DEFAULT_V1_MODEL_ID,
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_HANDOFF_RECORD_PARAM,
    DOCUMENT_KV_ARTIFACT_ID_PARAM,
    DOCUMENT_KV_CACHE_METHOD_PARAM,
    DOCUMENT_KV_DOCUMENT_WRAP_PARAM,
    DOCUMENT_KV_PAYLOAD_URI_PARAM,
    DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM,
    DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM,
    DOCUMENT_KV_REQUEST_ID_PARAM,
    DOCUMENT_KV_RUNTIME_PREFIX_TEXT_PARAM,
    DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM,
    BenchmarkDocumentWrap,
    DatasetScorer,
    DatasetScorerRegistry,
    benchmark_cache_artifact_stem,
    benchmark_cache_request,
    benchmark_cache_source_document,
    benchmark_served_prompt,
    is_token_id_sequence,
    validate_v1_dataset,
)
from document_kv_cache.engine import EngineReadyRequest
from document_kv_cache.engine_protocol import (
    DEFAULT_PAYLOAD_CHUNK_DIGEST,
    PAYLOAD_CHUNK_DIGESTS,
    SCALED_INT8_DTYPE,
    KVCacheHandle,
    KVKeyPositionEncoding,
    KVLayout,
    KVPayloadAxisOrder,
    KVStorageLayout,
    kv_payload_axis_order_from_value,
    validate_payload_chunk_digest,
)
from document_kv_cache.engine_adapters import (
    EngineAdapterSpec,
    ServingBackend,
    build_engine_adapter_request,
    read_engine_adapter_request_json,
    sglang_adapter_spec,
    validate_engine_adapter_request_record,
    vllm_adapter_spec,
)
from document_kv_cache.reuse_contract import ArtifactEncoding, PrefixCoverage, RuntimeOperationHandlerRegistry
from document_kv_cache.selective_recompute import selection_needs_question
from document_kv_cache.engine_probe import _validate_local_payload_uri, write_engine_adapter_handoff_bundle
from document_kv_cache.kv_scale_table import KV_SCALE_TABLE_ENV, scaled_layout_version
from document_kv_cache.manifest import InMemoryManifestStore
from document_kv_cache.model_profiles import layout_for_model
from document_kv_cache.models import (
    CacheGenerationMethod,
    ChunkRef,
)
from document_kv_cache.methods import (
    CACHET_ARTIFACT_EXECUTION,
    PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY,
    MethodRegistry,
    default_method_registry,
)
from document_kv_cache.quality_v2 import (
    QUALITY_V2_PROMPT_TEMPLATE_VERSION,
    quality_v2_scorer_registry,
)
from document_kv_cache.storage import local_path
from document_kv_cache.workflow import (
    CacheBuildConfig,
    CacheGenerationResult,
    DocumentKVWorkflow,
    KVChunkGenerator,
    SourceDocument,
)
from sglang_kv_injection.hicache_keys import sglang_hicache_page_keys
from vllm_kv_injection.cold_load import payload_chunk_checksum


BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE = "document_kv.benchmark_handoffs.v1"
BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION = 3
_TEMPLATE_FIELDS = frozenset({"dataset", "example_id"})
_BUNDLE_TEMPLATE_FIELDS = frozenset({"dataset", "example_id", "artifact_stem"})
_DEFAULT_BUNDLE_SHARD_FILENAME = "cachet-benchmark.kvpack"
_MANUAL_LAYOUT_REQUIRED_FIELDS = ("layout_version", "dtype", "num_layers", "block_size", "bytes_per_token")
_MANUAL_LAYOUT_TRIGGER_FIELDS = (
    "num_layers",
    "bytes_per_token",
    "num_query_heads",
    "num_kv_heads",
    "head_size",
)
_MANIFEST_KEYS = frozenset({"record_type", "schema_version", "entries"})
_ENTRY_KEYS = frozenset(
    {
        "dataset",
        "example_id",
        "request_id",
        "handoff_json",
        "handoff_record",
        "payload_uri",
        "prompt_text_mode",
        "runtime_prefix_text",
        "sglang_hicache_page_keys",
        "cache_method",
        "artifact_id",
        "document_wrap",
        "question_token_ids",
    }
)

__all__ = [
    "BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE",
    "BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION",
    "BenchmarkHandoffEntry",
    "BenchmarkHandoffManifest",
    "BenchmarkHandoffBundleResult",
    "build_benchmark_handoff_manifest_from_jsonl",
    "benchmark_handoff_manifest_from_record",
    "benchmark_handoff_manifest_to_record",
    "generate_benchmark_handoff_bundles",
    "enrich_benchmark_jsonl_with_handoffs",
    "enrich_benchmark_records_with_handoffs",
    "load_benchmark_kv_chunk_generator",
    "read_benchmark_handoff_manifest_json",
    "write_benchmark_handoff_manifest_json",
    "bundle_main",
    "manifest_main",
    "main",
]


_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class BenchmarkHandoffEntry:
    """One Cachet handoff source keyed to a benchmark example.

    ``question_token_ids`` is set only for methods whose token selector reads the
    question (InfoFlow KV): the example's query alone, without its prompt template.
    """

    dataset: str
    example_id: str
    request_id: str
    handoff_json: str | None = None
    handoff_record: Mapping[str, Any] | None = None
    payload_uri: str | None = None
    prompt_text_mode: str = "logical"
    runtime_prefix_text: str = ""
    sglang_hicache_page_keys: Sequence[str] = ()
    cache_method: str = ""
    artifact_id: str = ""
    document_wrap: BenchmarkDocumentWrap | None = None
    question_token_ids: Sequence[int] = ()

    def __post_init__(self) -> None:
        _required_string(self.dataset, field_name="dataset")
        _required_string(self.example_id, field_name="example_id")
        _required_string(self.request_id, field_name="request_id")
        handoff_json = self.handoff_json
        handoff_record = self.handoff_record
        if handoff_json is None and handoff_record is None:
            raise ValueError("handoff entry must include handoff_json or handoff_record")
        if handoff_json is not None and handoff_record is not None:
            raise ValueError("handoff entry must include only one of handoff_json or handoff_record")
        if handoff_json is not None:
            object.__setattr__(
                self,
                "handoff_json",
                _required_string(handoff_json, field_name="handoff_json"),
            )
        if handoff_record is not None:
            normalized_record = _json_object(handoff_record, field_name="handoff_record")
            validate_engine_adapter_request_record(
                normalized_record,
                require_external_payload_uri=self.payload_uri is None,
            )
            if normalized_record.get("request_id") != self.request_id:
                raise ValueError("handoff_record.request_id must match request_id")
            if self.payload_uri is None:
                _validate_handoff_record_payload_uri(normalized_record, field_name="handoff_record.payload_source.uri")
            object.__setattr__(self, "handoff_record", normalized_record)
        if self.payload_uri is not None:
            object.__setattr__(
                self,
                "payload_uri",
                _runtime_payload_uri(self.payload_uri, field_name="payload_uri"),
            )
        if self.prompt_text_mode not in {"logical", "runtime"}:
            raise ValueError("prompt_text_mode must be 'logical' or 'runtime'")
        if not isinstance(self.runtime_prefix_text, str):
            raise TypeError("runtime_prefix_text must be a string")
        if self.runtime_prefix_text and self.prompt_text_mode != "runtime":
            raise ValueError("runtime_prefix_text requires prompt_text_mode='runtime'")
        page_keys = _string_tuple(self.sglang_hicache_page_keys, field_name="sglang_hicache_page_keys")
        object.__setattr__(self, "sglang_hicache_page_keys", page_keys)
        for field_name in ("cache_method", "artifact_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
        if self.document_wrap is not None and not isinstance(self.document_wrap, BenchmarkDocumentWrap):
            raise TypeError("document_wrap must be a BenchmarkDocumentWrap or None")
        if self.question_token_ids and not is_token_id_sequence(self.question_token_ids):
            raise ValueError("question_token_ids must be a list of token ids")
        object.__setattr__(self, "question_token_ids", tuple(self.question_token_ids))

    @property
    def key(self) -> tuple[str, str]:
        return (self.dataset, self.example_id)

    def kv_transfer_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            DOCUMENT_KV_REQUEST_ID_PARAM: self.request_id,
            DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM: self.prompt_text_mode,
        }
        if self.handoff_json is not None:
            params[DOCUMENT_KV_HANDOFF_JSON_PARAM] = self.handoff_json
        else:
            assert self.handoff_record is not None
            params[DOCUMENT_KV_HANDOFF_RECORD_PARAM] = dict(self.handoff_record)
        if self.payload_uri is not None:
            params[DOCUMENT_KV_PAYLOAD_URI_PARAM] = self.payload_uri
        if self.runtime_prefix_text:
            params[DOCUMENT_KV_RUNTIME_PREFIX_TEXT_PARAM] = self.runtime_prefix_text
        if self.sglang_hicache_page_keys:
            params[DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM] = list(self.sglang_hicache_page_keys)
        if self.cache_method:
            params[DOCUMENT_KV_CACHE_METHOD_PARAM] = self.cache_method
        if self.artifact_id:
            params[DOCUMENT_KV_ARTIFACT_ID_PARAM] = self.artifact_id
        if self.document_wrap is not None:
            params[DOCUMENT_KV_DOCUMENT_WRAP_PARAM] = self.document_wrap.to_record()
        if self.question_token_ids:
            params[DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM] = list(self.question_token_ids)
        return params


@dataclass(frozen=True, slots=True)
class BenchmarkHandoffManifest:
    """Validated manifest of Cachet handoffs for prepared benchmark examples."""

    entries: tuple[BenchmarkHandoffEntry, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not entries:
            raise ValueError("handoff manifest entries must contain at least one item")
        for index, entry in enumerate(entries):
            if not isinstance(entry, BenchmarkHandoffEntry):
                raise TypeError(f"entries[{index}] must be a BenchmarkHandoffEntry")
        _entries_by_key(entries)
        object.__setattr__(self, "entries", entries)


@dataclass(frozen=True, slots=True)
class BenchmarkHandoffBundleResult:
    """Artifacts produced when prepared benchmark rows are materialized as Cachet handoffs."""

    manifest: BenchmarkHandoffManifest
    cache_generation: CacheGenerationResult
    shard_uri: str
    handoff_json_paths: tuple[str, ...]
    payload_uris: tuple[str, ...]
    cache_refs: tuple[ChunkRef, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, BenchmarkHandoffManifest):
            raise TypeError("manifest must be a BenchmarkHandoffManifest")
        if not isinstance(self.cache_generation, CacheGenerationResult):
            raise TypeError("cache_generation must be a CacheGenerationResult")
        object.__setattr__(self, "shard_uri", _required_string(self.shard_uri, field_name="shard_uri"))
        handoff_json_paths = _string_tuple(self.handoff_json_paths, field_name="handoff_json_paths")
        payload_uris = _string_tuple(self.payload_uris, field_name="payload_uris")
        cache_refs = tuple(self.cache_refs)
        for index, ref in enumerate(cache_refs):
            if not isinstance(ref, ChunkRef):
                raise TypeError(f"cache_refs[{index}] must be a ChunkRef")
        if len(handoff_json_paths) != len(self.manifest.entries):
            raise ValueError("handoff_json_paths must match manifest entry count")
        if len(payload_uris) != len(self.manifest.entries):
            raise ValueError("payload_uris must match manifest entry count")
        object.__setattr__(self, "handoff_json_paths", handoff_json_paths)
        object.__setattr__(self, "payload_uris", payload_uris)
        object.__setattr__(self, "cache_refs", cache_refs)


@dataclass(frozen=True, slots=True)
class _BenchmarkHandoffBundleTarget:
    example: Any
    request: Any
    handoff_json: str
    payload_uri: str


def benchmark_handoff_manifest_from_record(record: Mapping[str, Any]) -> BenchmarkHandoffManifest:
    """Parse a closed JSON manifest record into a validated manifest."""

    if not isinstance(record, Mapping):
        raise TypeError("handoff manifest must be an object")
    unexpected = sorted(str(key) for key in record if key not in _MANIFEST_KEYS)
    if unexpected:
        raise ValueError(f"handoff manifest has unsupported keys: {unexpected}")
    if record.get("record_type") != BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE:
        raise ValueError(f"record_type must be {BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE!r}")
    schema_version = record.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError(
            f"schema_version must be {BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION}"
        )
    raw_entries = record.get("entries")
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes, bytearray)):
        raise ValueError("entries must be an array")
    entries = tuple(
        _entry_from_record(entry, index=index)
        for index, entry in enumerate(raw_entries)
    )
    return BenchmarkHandoffManifest(entries=entries)


def benchmark_handoff_manifest_to_record(manifest: BenchmarkHandoffManifest) -> dict[str, Any]:
    """Serialize a validated manifest to its stable JSON record."""

    if not isinstance(manifest, BenchmarkHandoffManifest):
        raise TypeError("manifest must be a BenchmarkHandoffManifest")
    return {
        "record_type": BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE,
        "schema_version": BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION,
        "entries": [
            _entry_to_record(entry)
            for entry in manifest.entries
        ],
    }


def read_benchmark_handoff_manifest_json(path: str | Path) -> BenchmarkHandoffManifest:
    """Read a benchmark handoff manifest JSON file."""

    try:
        record = json.loads(local_path(str(path)).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"handoff manifest JSON is invalid: {exc.msg}") from exc
    return benchmark_handoff_manifest_from_record(record)


def write_benchmark_handoff_manifest_json(
    manifest: BenchmarkHandoffManifest,
    path: str | Path,
) -> None:
    """Write a stable benchmark handoff manifest JSON file."""

    output_path = local_path(str(path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(benchmark_handoff_manifest_to_record(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_benchmark_handoff_manifest_from_jsonl(
    input_jsonl: str | Path,
    *,
    handoff_json_template: str,
    dataset: str | None = None,
    payload_uri_template: str | None = None,
    sglang_hicache_page_keys_json_template: str | None = None,
    expected_backend: ServingBackend | str | None = None,
    allow_missing: bool = False,
) -> BenchmarkHandoffManifest:
    """Build a strict handoff manifest by joining benchmark rows to handoff JSON files."""

    default_dataset = _default_dataset(dataset)
    entries: list[BenchmarkHandoffEntry] = []
    seen_record_keys: set[tuple[str, str]] = set()
    missing_keys: list[tuple[str, str]] = []
    for line_number, record in _iter_jsonl(input_jsonl):
        key = _record_key(record, default_dataset=default_dataset, line_number=line_number)
        if key in seen_record_keys:
            raise ValueError(f"Duplicate benchmark input rows for {_format_keys((key,))}")
        seen_record_keys.add(key)
        row_dataset, example_id = key
        handoff_json = _format_benchmark_handoff_template(
            handoff_json_template,
            dataset=row_dataset,
            example_id=example_id,
            field_name="handoff_json_template",
        )
        try:
            handoff_record = read_engine_adapter_request_json(
                handoff_json,
                expected_backend=expected_backend,
                require_external_payload_uri=payload_uri_template is None,
            )
        except FileNotFoundError as exc:
            if allow_missing:
                missing_keys.append(key)
                continue
            raise ValueError(f"Missing handoff JSON for {_format_keys((key,))}: {handoff_json}") from exc
        payload_uri = (
            _format_benchmark_handoff_template(
                payload_uri_template,
                dataset=row_dataset,
                example_id=example_id,
                field_name="payload_uri_template",
            )
            if payload_uri_template is not None
            else _payload_uri_from_handoff_record(handoff_record)
        )
        sglang_hicache_page_keys = _sglang_hicache_page_keys_from_template(
            sglang_hicache_page_keys_json_template,
            dataset=row_dataset,
            example_id=example_id,
        )
        cache_method, artifact_id = _handoff_identity(handoff_record)
        entries.append(
            BenchmarkHandoffEntry(
                dataset=row_dataset,
                example_id=example_id,
                request_id=_required_string(handoff_record.get("request_id"), field_name="handoff_record.request_id"),
                handoff_json=handoff_json,
                payload_uri=payload_uri,
                sglang_hicache_page_keys=sglang_hicache_page_keys,
                cache_method=cache_method,
                artifact_id=artifact_id,
            )
        )
    if missing_keys and not allow_missing:
        raise ValueError("Missing handoff JSON for " + _format_keys(missing_keys))
    return BenchmarkHandoffManifest(entries=tuple(entries))


def generate_benchmark_handoff_bundles(
    input_jsonl: str | Path,
    *,
    output_dir: str | Path,
    generator: KVChunkGenerator,
    layout: KVLayout,
    dataset: str | None = None,
    limit: int | None = None,
    backend: ServingBackend | str = ServingBackend.VLLM,
    manifest_json: str | Path | None = None,
    shard_uri: str | Path | None = None,
    handoff_json_template: str | None = None,
    payload_uri_template: str | None = None,
    model_id: str | None = None,
    lora_id: str | None = None,
    prompt_template_version: str | None = None,
    cache_method: CacheGenerationMethod | str | None = None,
    method_version: str | None = None,
    method_config_digest: str | None = None,
    model_revision: str = UNRESOLVED_IDENTITY,
    tokenizer_id: str | None = None,
    tokenizer_revision: str = UNRESOLVED_IDENTITY,
    generator_family: str = "transformers",
    generator_version: str = UNRESOLVED_IDENTITY,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    storage_layout: KVStorageLayout | str | None = None,
    segmented: bool = False,
    align_bytes: int = 4096,
    kv_gpu_bytes_per_payload_byte: float | None = None,
    sglang_hicache_page_size: int | None = None,
    prefix: str = BENCHMARK_CACHE_ARTIFACT_PREFIX,
    segment_per_document: bool = False,
    payload_chunk_checksums: bool = False,
    payload_chunk_digest: str = DEFAULT_PAYLOAD_CHUNK_DIGEST,
    bundle_workers: int = 4,
    disk_root: str | Path | None = None,
    uc_volume_root: str | Path | None = None,
    require_artifact_contract: bool = True,
    method_registry: MethodRegistry | None = None,
    adapter_spec: EngineAdapterSpec | None = None,
    operation_handlers: RuntimeOperationHandlerRegistry | None = None,
    scorer_registry: DatasetScorerRegistry | None = None,
) -> BenchmarkHandoffBundleResult:
    """Generate Cachet handoff JSON/payload bundles for prepared benchmark rows.

    The caller supplies the KV chunk generator. The CLI intentionally has no
    built-in fake generator so benchmark evidence cannot silently use placeholder
    bytes.

    With ``segment_per_document`` each multi-document example is materialized as one
    KV chunk per document, so the handoff assembles N document segments instead of a
    single monolithic prefix chunk (single-document examples are unchanged).

    With ``payload_chunk_checksums`` each vLLM handoff records the
    ``payload_chunk_checksum``, over ``payload_chunk_digest`` digests (``blake3`` or
    ``sha256``), that the ``parallel`` and ``layerwise`` cold-load
    strategies verify their sidecars against.

    Each row's cached prefix comes from its scorer's prompt, using the Quality v2
    registry unless ``scorer_registry`` is supplied, so the handoff matches the
    prompt the benchmark runner serves.
    """

    if type(segment_per_document) is not bool:
        raise TypeError("segment_per_document must be a boolean")
    if type(payload_chunk_checksums) is not bool:
        raise TypeError("payload_chunk_checksums must be a boolean")
    validate_payload_chunk_digest(payload_chunk_digest)
    if type(bundle_workers) is not int or bundle_workers <= 0:
        raise ValueError("bundle_workers must be a positive integer")
    if payload_chunk_digest != DEFAULT_PAYLOAD_CHUNK_DIGEST and not payload_chunk_checksums:
        raise ValueError("payload_chunk_digest requires payload_chunk_checksums")
    if scorer_registry is None:
        scorer_registry = quality_v2_scorer_registry()
    if not isinstance(scorer_registry, DatasetScorerRegistry):
        raise TypeError("scorer_registry must be a DatasetScorerRegistry or None")
    resolved_cache_method = (
        CacheGenerationMethod.VANILLA_PREFILL
        if cache_method is None and segment_per_document
        else CacheGenerationMethod.FULL_PREFIX_PREFILL
        if cache_method is None
        else cache_method
    )
    registry = default_method_registry() if method_registry is None else method_registry
    if not isinstance(registry, MethodRegistry):
        raise TypeError("method_registry must be a MethodRegistry or None")
    method = registry.get(
        resolved_cache_method,
        require_implemented=require_artifact_contract,
    )
    if method.execution_kind != CACHET_ARTIFACT_EXECUTION:
        raise ValueError(
            f"Method {method.method_id!r} is engine-native and cannot generate Cachet handoff bundles"
        )
    method.validate_handoff_generation_mode(
        segment_per_document=segment_per_document
    )

    _validate_generator(generator)
    wrap_document = None
    if method.handoff_topology == PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY:
        wrap_document = getattr(generator, "wrap_text", None)
        if not callable(wrap_document):
            raise TypeError(
                f"Method {method.method_id!r} needs a generator with wrap_text for its document segments"
            )
    adapter_identity = getattr(generator, "adapter_identity", None) if method.requires_adapter_identity else None
    if method.requires_adapter_identity and adapter_identity is None:
        raise ValueError(f"Method {method.method_id!r} needs a generator with an adapter_identity")
    document_wrap = None if wrap_document is None else _generator_document_wrap(generator, adapter_identity)
    if not isinstance(layout, KVLayout):
        raise TypeError("layout must be a KVLayout")
    layout.validate()
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    backend = _backend_from_value(backend)
    sglang_hicache_page_size = _optional_positive_int(
        sglang_hicache_page_size,
        field_name="sglang_hicache_page_size",
    )
    if sglang_hicache_page_size is not None and backend != ServingBackend.SGLANG:
        raise ValueError("sglang_hicache_page_size requires backend='sglang'")
    if payload_chunk_checksums:
        if backend != ServingBackend.VLLM:
            raise ValueError("payload_chunk_checksums requires backend='vllm'")
        if kv_payload_axis_order_from_value(layout.payload_axis_order) != KVPayloadAxisOrder.TOKEN_MAJOR:
            raise ValueError("payload_chunk_checksums requires a token_major payload layout")
        if method.artifact_format.encoding != ArtifactEncoding.RAW_KV:
            raise ValueError("payload_chunk_checksums requires a raw_kv artifact format")
    output_base = _bundle_output_base(output_dir)
    shard_uri_text = _default_bundle_shard_uri(output_base, shard_uri=shard_uri)
    resolved_model_id = _optional_string(model_id, default=layout.model_id, field_name="model_id")
    resolved_lora_id = _optional_string(lora_id, default=layout.lora_id, field_name="lora_id")
    scorer_prompt_versions = {
        scorer.prompt_template_version
        for _dataset, scorer in scorer_registry.entries
        if scorer.prompt_template_version
    }
    if len(scorer_prompt_versions) > 1:
        raise ValueError(
            "scorer_registry must use one shared prompt_template_version for "
            "a handoff bundle"
        )
    scorer_prompt_version = next(
        iter(scorer_prompt_versions),
        QUALITY_V2_PROMPT_TEMPLATE_VERSION,
    )
    resolved_template_version = (
        scorer_prompt_version
        if prompt_template_version is None
        else _required_string(
            prompt_template_version,
            field_name="prompt_template_version",
        )
    )
    if scorer_prompt_versions and resolved_template_version != scorer_prompt_version:
        raise ValueError(
            "prompt_template_version must match the scorer-owned prompt template"
        )
    resolved_method_version = method.artifact_version if method_version is None else method_version
    resolved_method_config_digest = (
        compute_method_config_digest(getattr(generator, "method_config", {}))
        if method_config_digest is None
        else method_config_digest
    )
    if resolved_model_id != layout.model_id:
        raise ValueError("model_id must match layout.model_id")
    if resolved_lora_id != layout.lora_id:
        raise ValueError("lora_id must match layout.lora_id")
    if getattr(generator, "pre_rope", False):
        # The generator captured keys before rotary; stamp the layout so injection
        # re-ropes at the true offset. rope_theta is read from the model config
        # (authoritative), making the handoff self-describing.
        layout = dataclasses.replace(
            layout,
            pre_rope=True,
            rope_theta=getattr(generator, "rope_theta", None),
            rope_rotary_dim=getattr(generator, "rope_rotary_dim", None),
            key_position_encoding=KVKeyPositionEncoding.PRE_ROPE,
            shares_kv_storage=False,
            storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE,
        )
        layout.validate()
    bind_layout = getattr(generator, "bind_layout", None)
    if callable(bind_layout):
        bind_layout(layout)
    resolved_adapter_spec = (
        _adapter_spec(backend) if adapter_spec is None else adapter_spec
    )
    if not isinstance(resolved_adapter_spec, EngineAdapterSpec):
        raise TypeError("adapter_spec must be an EngineAdapterSpec or None")
    if resolved_adapter_spec.backend != backend:
        raise ValueError("adapter_spec.backend must match backend")
    reuse_plan = method.reuse_plan()
    needs_question = selection_needs_question(reuse_plan)
    resolved_adapter_spec.validate_reuse_plan(
        reuse_plan,
        layout=layout,
        operation_handlers=operation_handlers,
        method_registry=registry,
    )
    resolved_storage_layout = layout.storage_layout if storage_layout is None else storage_layout
    if resolved_storage_layout is None:
        raise ValueError("storage_layout must be provided by the layout or caller")
    config = CacheBuildConfig(
        model_id=resolved_model_id,
        lora_id=resolved_lora_id,
        prompt_template_version=resolved_template_version,
        dtype=layout.dtype,
        layout_version=layout.layout_version,
        cache_method=resolved_cache_method,
        storage_layout=resolved_storage_layout,
        payload_axis_order=layout.payload_axis_order,
        method_version=resolved_method_version,
        method_config_digest=resolved_method_config_digest,
        model_revision=model_revision,
        tokenizer_id=tokenizer_id,
        tokenizer_revision=tokenizer_revision,
        generator_family=generator_family,
        generator_version=generator_version,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        artifact_format_id=method.artifact_format.format_id,
        artifact_format_version=method.artifact_format.version,
        runtime_kv_dtype=layout.dtype,
        adapter_identity=adapter_identity,
    )
    if config.storage_layout != layout.storage_layout:
        raise ValueError("storage_layout must match layout.storage_layout")
    if kv_payload_axis_order_from_value(config.payload_axis_order) != layout.payload_axis_order:
        raise ValueError("payload_axis_order must match layout.payload_axis_order")
    _require_generator_identity_matches(generator, config)

    examples = load_benchmark_jsonl(
        input_jsonl,
        dataset=dataset,
        limit=limit,
        require_dataset=dataset is not None,
    )
    if not examples:
        raise ValueError("input_jsonl must contain at least one benchmark row")
    _validate_unique_benchmark_examples(examples)
    example_scorers: tuple[DatasetScorer, ...] = tuple(
        scorer_registry.get(example.dataset) for example in examples
    )
    source_documents = tuple(
        benchmark_cache_source_document(
            example,
            prefix=prefix,
            segment_per_document=segment_per_document,
            scorer=scorer,
            wrap_document=wrap_document,
        )
        for example, scorer in zip(examples, example_scorers, strict=True)
    )
    for example, scorer, source_document in zip(
        examples,
        example_scorers,
        source_documents,
        strict=True,
    ):
        served_prompt = benchmark_served_prompt(example, scorer=scorer, wrap_document=wrap_document)
        if document_wrap is not None and served_prompt != benchmark_served_prompt(
            example, scorer=scorer, wrap_document=document_wrap.wrap_text
        ):
            raise ValueError(
                f"{example.dataset}/{example.example_id}: the generator's wrap_text does not match "
                "its placeholder and adapter slot counts"
            )
        _validate_handoff_source_token_composition(
            generator,
            source_document=source_document,
            logical_prompt=served_prompt,
            dataset=example.dataset,
            example_id=example.example_id,
        )
    bundle_targets = _benchmark_handoff_bundle_targets(
        examples,
        output_base=output_base,
        handoff_json_template=handoff_json_template,
        payload_uri_template=payload_uri_template,
        model_id=resolved_model_id,
        lora_id=resolved_lora_id,
        prompt_template_version=resolved_template_version,
        prefix=prefix,
        segment_per_document=segment_per_document,
        scorers=example_scorers,
        wrap_document=wrap_document,
    )
    _validate_bundle_output_artifact_paths(
        bundle_targets,
        input_jsonl=input_jsonl,
        manifest_json=manifest_json,
        shard_uri=shard_uri_text,
        disk_root=disk_root,
        uc_volume_root=uc_volume_root,
    )
    runtime_metadata: list[tuple[tuple[str, ...], str]] = []
    for _target, source_document in zip(
        bundle_targets,
        source_documents,
        strict=True,
    ):
        sglang_page_keys = _sglang_hicache_page_keys_for_handoff(
            generator,
            layout=layout,
            source_document=source_document,
            page_size=sglang_hicache_page_size,
        )
        # A complete-coverage method leaves no cached tail for the engine to recompute.
        runtime_prefix_text = (
            ""
            if method.prefix_coverage == PrefixCoverage.COMPLETE
            else _runtime_prefix_text_for_handoff(
                generator,
                layout=layout,
                source_document=source_document,
            )
        )
        runtime_metadata.append(
            (sglang_page_keys, runtime_prefix_text)
        )

    manifest_store = InMemoryManifestStore()
    workflow = DocumentKVWorkflow.with_storage(
        manifest=manifest_store,
        disk_root=disk_root,
        uc_volume_root=uc_volume_root,
        method_registry=registry,
    )
    cache_generation = workflow.generate_cache(
        documents=source_documents,
        generator=generator,
        config=config,
        shard_uri=shard_uri_text,
        align_bytes=align_bytes,
        require_registered_method=require_artifact_contract,
        generate_ahead=True,
    )

    def prepare(target: _BenchmarkHandoffBundleTarget) -> EngineReadyRequest:
        return workflow.prepare_for_engine(
            target.request,
            layout=layout,
            metadata={
                "cachet.benchmark.dataset": target.example.dataset,
                "cachet.benchmark.example_id": target.example.example_id,
            },
            cache_method=cache_generation.cache_method,
            training_artifacts=cache_generation.training_artifacts,
            segmented=segmented,
            kv_gpu_bytes_per_payload_byte=kv_gpu_bytes_per_payload_byte,
            require_registered_method=require_artifact_contract,
        )

    def write(target: _BenchmarkHandoffBundleTarget, ready: EngineReadyRequest) -> KVCacheHandle:
        if payload_chunk_checksums:
            handle = ready.handle
            ready = dataclasses.replace(
                ready,
                handle=dataclasses.replace(
                    handle,
                    payload_chunk_checksum=payload_chunk_checksum(
                        ready.payload,
                        total_tokens=handle.total_tokens,
                        num_layers=handle.layout.num_layers,
                        bytes_per_token=handle.layout.bytes_per_token,
                        chunk_digest=payload_chunk_digest,
                    ),
                ),
            )
        write_engine_adapter_handoff_bundle(
            build_engine_adapter_request(
                ready,
                spec=resolved_adapter_spec,
                operation_handlers=operation_handlers,
                method_registry=registry,
            ),
            target.handoff_json,
            payload_uri=target.payload_uri,
            require_external_payload_uri=True,
            adapter_spec=resolved_adapter_spec,
            operation_handlers=operation_handlers,
            method_registry=registry,
        )
        return ready.handle

    handles = list(_in_order(write, ((target, prepare(target)) for target in bundle_targets), workers=bundle_workers))
    entries = [
        BenchmarkHandoffEntry(
            dataset=target.example.dataset,
            example_id=target.example.example_id,
            request_id=target.request.request_id,
            handoff_json=target.handoff_json,
            payload_uri=target.payload_uri,
            prompt_text_mode="runtime",
            runtime_prefix_text=runtime_prefix_text,
            sglang_hicache_page_keys=sglang_page_keys,
            cache_method=handle.cache_method,
            artifact_id="" if handle.artifact_identity is None else handle.artifact_identity.artifact_id,
            document_wrap=document_wrap,
            question_token_ids=_token_ids_for_generator(generator, target.example.query) if needs_question else (),
        )
        for target, handle, (sglang_page_keys, runtime_prefix_text) in zip(bundle_targets, handles, runtime_metadata, strict=True)
    ]
    handoff_json_paths = [target.handoff_json for target in bundle_targets]
    payload_uris = [target.payload_uri for target in bundle_targets]

    manifest = BenchmarkHandoffManifest(entries=tuple(entries))
    if manifest_json is not None:
        write_benchmark_handoff_manifest_json(manifest, manifest_json)
    return BenchmarkHandoffBundleResult(
        manifest=manifest,
        cache_generation=cache_generation,
        shard_uri=shard_uri_text,
        handoff_json_paths=tuple(handoff_json_paths),
        payload_uris=tuple(payload_uris),
        cache_refs=tuple(cache_generation.refs),
    )


def _in_order(function: Callable[..., _T], items: Iterable[tuple[Any, ...]], *, workers: int) -> Iterator[_T]:
    """``function(*item)`` on ``workers`` threads, in order, holding at most that many items besides the next."""

    with ThreadPoolExecutor(workers, thread_name_prefix="cachet-handoff") as pool:
        pending: deque[Future[_T]] = deque()
        for item in items:
            pending.append(pool.submit(function, *item))
            # The items hold whole payloads; keep none of them longer than its thread does.
            del item
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def load_benchmark_kv_chunk_generator(factory_path: str) -> KVChunkGenerator:
    """Load a user-provided ``KVChunkGenerator`` factory from ``module:callable``."""

    module_name, attribute_name = _split_factory_path(
        _required_string(factory_path, field_name="generator_factory")
    )
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute_name)
    candidate = factory
    if isinstance(candidate, type):
        candidate = candidate()
    elif not hasattr(candidate, "generate"):
        if not callable(candidate):
            raise TypeError("generator_factory must reference a KVChunkGenerator or zero-argument factory")
        candidate = candidate()
    _validate_generator(candidate)
    return candidate


def enrich_benchmark_jsonl_with_handoffs(
    input_jsonl: str | Path,
    manifest_json: str | Path,
    output_jsonl: str | Path,
    *,
    dataset: str | None = None,
    overwrite: bool = False,
    allow_missing: bool = False,
    allow_unmatched: bool = False,
    arm_id: str | None = None,
) -> int:
    """Attach manifest handoffs to benchmark JSONL and write validated output."""

    manifest = read_benchmark_handoff_manifest_json(manifest_json)
    records = tuple(record for _, record in _iter_jsonl(input_jsonl))
    enriched = enrich_benchmark_records_with_handoffs(
        records,
        manifest,
        dataset=dataset,
        overwrite=overwrite,
        allow_missing=allow_missing,
        allow_unmatched=allow_unmatched,
        arm_id=arm_id,
    )
    return _write_enriched_benchmark_jsonl(enriched, output_jsonl)


def enrich_benchmark_records_with_handoffs(
    records: Iterable[Mapping[str, Any]],
    manifest: BenchmarkHandoffManifest,
    *,
    dataset: str | None = None,
    overwrite: bool = False,
    allow_missing: bool = False,
    allow_unmatched: bool = False,
    arm_id: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return benchmark records enriched with manifest-provided handoffs."""

    default_dataset = _default_dataset(dataset)
    target_arm_id = (
        None
        if arm_id is None
        else _required_string(arm_id, field_name="arm_id")
    )
    by_key = _entries_by_key(manifest.entries)
    used_keys: set[tuple[str, str]] = set()
    seen_record_keys: set[tuple[str, str]] = set()
    missing_keys: list[tuple[str, str]] = []
    enriched_records: list[dict[str, Any]] = []

    for line_number, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"Record line {line_number} must be an object")
        key = _record_key(record, default_dataset=default_dataset, line_number=line_number)
        if key in seen_record_keys:
            raise ValueError(f"Duplicate benchmark input rows for {_format_keys((key,))}")
        seen_record_keys.add(key)
        entry = by_key.get(key)
        if entry is None:
            missing_keys.append(key)
            enriched_records.append(dict(record))
            continue
        if target_arm_id is None:
            if "kv_transfer_params" in record and not overwrite:
                raise ValueError(
                    f"Record line {line_number} already has kv_transfer_params; "
                    "pass overwrite=True to replace it"
                )
        else:
            existing_arm_params = _validated_arm_handoff_params(
                record.get("arm_kv_transfer_params", {}),
                line_number=line_number,
            )
            if target_arm_id in existing_arm_params and not overwrite:
                raise ValueError(
                    f"Record line {line_number} already has arm_kv_transfer_params "
                    f"for {target_arm_id!r}; pass overwrite=True to replace it"
                )
        used_keys.add(key)
        enriched = dict(record)
        if "dataset" not in enriched and default_dataset is not None:
            enriched["dataset"] = default_dataset
        if target_arm_id is None:
            enriched["kv_transfer_params"] = entry.kv_transfer_params()
        else:
            arm_params = {
                existing_arm_id: dict(existing_params)
                for existing_arm_id, existing_params in _validated_arm_handoff_params(
                    record.get("arm_kv_transfer_params", {}),
                    line_number=line_number,
                ).items()
            }
            arm_params[target_arm_id] = entry.kv_transfer_params()
            enriched["arm_kv_transfer_params"] = arm_params
        _validate_benchmark_jsonl_record(
            enriched,
            dataset=default_dataset,
            record_index=line_number,
            require_dataset=default_dataset is not None,
        )
        enriched_records.append(enriched)

    if missing_keys and not allow_missing:
        raise ValueError("Missing handoff manifest entries for " + _format_keys(missing_keys))
    unmatched_keys = sorted(set(by_key).difference(used_keys))
    if unmatched_keys and not allow_unmatched:
        raise ValueError("Unmatched handoff manifest entries for " + _format_keys(unmatched_keys))
    return tuple(enriched_records)


_GENERATOR_IDENTITY_FIELDS = ("model_revision", "tokenizer_revision", "generator_family", "generator_version")


def _generator_document_wrap(generator: KVChunkGenerator, adapter_identity: Any) -> BenchmarkDocumentWrap:
    placeholder = getattr(generator, "placeholder", None)
    if adapter_identity is None or not isinstance(placeholder, str):
        raise TypeError("a generator that wraps documents must declare its placeholder and adapter_identity")
    return BenchmarkDocumentWrap(
        placeholder=placeholder,
        header_slots=adapter_identity.header_slots,
        trailer_slots=adapter_identity.trailer_slots,
    )


def _require_generator_identity_matches(generator: KVChunkGenerator, config: CacheBuildConfig) -> None:
    """Reject a resolved artifact identity the generator did not actually load.

    Generators that do not declare an identity field are not checked for it.
    """

    for field_name in _GENERATOR_IDENTITY_FIELDS:
        declared = getattr(generator, field_name, None)
        stamped = getattr(config, field_name)
        if declared is None or stamped == UNRESOLVED_IDENTITY or declared == stamped:
            continue
        raise ValueError(
            f"{field_name} {stamped!r} does not match the generator's {declared!r}; "
            "configure the generator with the same identity the artifacts claim"
        )


def _validated_arm_handoff_params(
    value: object,
    *,
    line_number: int,
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise TypeError(
            f"Record line {line_number} arm_kv_transfer_params must be an object"
        )
    normalized: dict[str, Mapping[str, Any]] = {}
    for arm_id, params in value.items():
        if not isinstance(arm_id, str) or not arm_id:
            raise ValueError(
                f"Record line {line_number} arm_kv_transfer_params arm ids "
                "must be non-empty strings"
            )
        if not isinstance(params, Mapping):
            raise TypeError(
                f"Record line {line_number} arm_kv_transfer_params[{arm_id!r}] "
                "must be an object"
            )
        normalized[arm_id] = params
    return normalized


def _write_enriched_benchmark_jsonl(
    records: Sequence[Mapping[str, Any]],
    output_jsonl: str | Path,
) -> int:
    """Write already-validated rows without dropping per-arm handoff fields."""

    target = Path(output_jsonl)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            json.dumps(dict(record), sort_keys=True) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    return len(records)


def bundle_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Cachet handoff bundles for prepared V1 benchmark JSONL.")
    parser.add_argument("--input-jsonl", required=True, help="Prepared benchmark JSONL whose rows need handoffs.")
    parser.add_argument("--output-dir", required=True, help="Local output directory for default bundle artifacts.")
    parser.add_argument(
        "--output-manifest-json",
        "--manifest-json",
        dest="manifest_json",
        required=True,
        help="Benchmark handoff manifest JSON output path.",
    )
    parser.add_argument(
        "--generator-factory",
        required=True,
        help="User-provided KVChunkGenerator object or zero-argument factory, as module:attribute.",
    )
    parser.add_argument("--dataset", help="Default dataset for JSONL rows without a dataset field.")
    parser.add_argument("--limit", type=int, help="Optional maximum number of input rows to process.")
    parser.add_argument("--backend", choices=[backend.value for backend in ServingBackend], default=ServingBackend.VLLM.value)
    parser.add_argument("--shard-uri", help="Intermediate kvpack shard URI. Defaults under --output-dir.")
    parser.add_argument(
        "--handoff-json-template",
        help="Handoff JSON path template. Supports {dataset}, {example_id}, and {artifact_stem}.",
    )
    parser.add_argument(
        "--payload-uri-template",
        help="Payload URI template. Supports {dataset}, {example_id}, and {artifact_stem}.",
    )
    parser.add_argument("--model-id", default=DEFAULT_V1_MODEL_ID)
    parser.add_argument("--lora-id", default=DEFAULT_V1_LORA_ID)
    parser.add_argument("--prompt-template-version", default=QUALITY_V2_PROMPT_TEMPLATE_VERSION)
    parser.add_argument(
        "--cache-method",
        choices=sorted(
            spec.method_id
            for spec in default_method_registry().specs.values()
            if spec.execution_kind == CACHET_ARTIFACT_EXECUTION
        ),
        help=(
            "KV reuse method identity. Defaults to full_prefix_prefill for monolithic "
            "artifacts and vanilla_prefill with --segment-per-document."
        ),
    )
    parser.add_argument("--method-version", help="Override the registered method artifact version.")
    parser.add_argument(
        "--method-config-json",
        help="JSON object whose canonical digest is included in artifact identity.",
    )
    parser.add_argument("--model-revision", default=UNRESOLVED_IDENTITY)
    parser.add_argument("--tokenizer-id")
    parser.add_argument("--tokenizer-revision", default=UNRESOLVED_IDENTITY)
    parser.add_argument("--generator-family", default="transformers")
    parser.add_argument("--generator-version", default=UNRESOLVED_IDENTITY)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--layout-version", help="Override the built-in model profile layout version.")
    parser.add_argument(
        "--dtype",
        help=(
            f"Override the built-in model profile dtype. {SCALED_INT8_DTYPE} stores one byte per number, with the "
            f"scale table {KV_SCALE_TABLE_ENV} names (see document_kv_cache.kv_scale_table)."
        ),
    )
    parser.add_argument("--num-layers", type=int, help="Manual layout layer count for custom models.")
    parser.add_argument("--block-size", type=int, help="Override the built-in model profile block size.")
    parser.add_argument("--bytes-per-token", type=int, help="Manual layout bytes per token for custom models.")
    parser.add_argument("--num-query-heads", type=int)
    parser.add_argument("--num-kv-heads", type=int)
    parser.add_argument("--head-size", type=int)
    parser.add_argument("--kv-stride-bytes", type=int)
    parser.add_argument("--shares-kv-storage", action="store_true")
    parser.add_argument("--storage-layout", choices=[layout.value for layout in KVStorageLayout])
    parser.add_argument(
        "--payload-axis-order",
        choices=[order.value for order in KVPayloadAxisOrder],
        default=KVPayloadAxisOrder.TOKEN_MAJOR.value,
        help=(
            "Outer-axis order of the serialized KV payload. Use 'layer_major' for "
            "LMCache-style per-layer streaming; defaults to 'token_major'."
        ),
    )
    parser.add_argument("--segmented", action="store_true", help="Write segmented payload handoffs.")
    parser.add_argument("--align-bytes", type=int, default=4096)
    parser.add_argument("--kv-gpu-bytes-per-payload-byte", type=float)
    parser.add_argument(
        "--sglang-hicache-page-size",
        type=int,
        help=(
            "When set, compute SGLang HiCache page keys for each materialized "
            "cache prefix using this page size and include them in the manifest."
        ),
    )
    parser.add_argument("--prefix", default=BENCHMARK_CACHE_ARTIFACT_PREFIX)
    parser.add_argument(
        "--segment-per-document",
        action="store_true",
        help=(
            "Build one KV chunk per document for multi-document examples so the handoff "
            "assembles N document segments instead of one monolithic prefix chunk."
        ),
    )
    parser.add_argument(
        "--payload-chunk-checksums",
        action="store_true",
        help=(
            "Record each vLLM handoff's payload_chunk_checksum, which the parallel and "
            "layerwise cold-load strategies require to verify their sidecars."
        ),
    )
    parser.add_argument(
        "--payload-chunk-digest",
        choices=PAYLOAD_CHUNK_DIGESTS,
        default=DEFAULT_PAYLOAD_CHUNK_DIGEST,
        help="Hash of each payload chunk (default %(default)s). blake3 costs the loader less CPU time and needs the blake3 package.",
    )
    parser.add_argument("--disk-root", help="Optional disk root for relative kvpack shard URIs.")
    parser.add_argument("--uc-volume-root", help="Optional UC Volume root for relative kvpack shard URIs.")
    parser.add_argument(
        "--allow-uncontracted-artifact",
        action="store_true",
        help=(
            "Debug-only escape hatch for generators that do not stamp ArtifactIdentity, "
            "TokenContract, and payload hashes. Such bundles are not publication-ready."
        ),
    )
    parser.add_argument(
        "--artifact-identity-output-json",
        help=(
            "Write the bundle's ArtifactIdentity record here for benchmark_runner "
            "--artifact-identity-json publication gating."
        ),
    )
    try:
        args = parser.parse_args(argv)
        layout = _bundle_layout_from_args(args)
        generator = load_benchmark_kv_chunk_generator(args.generator_factory)
        method_config_digest = (
            None
            if args.method_config_json is None
            else compute_method_config_digest(
                _json_object(
                    json.loads(args.method_config_json),
                    field_name="method_config_json",
                )
            )
        )
        result = generate_benchmark_handoff_bundles(
            args.input_jsonl,
            output_dir=args.output_dir,
            generator=generator,
            layout=layout,
            dataset=args.dataset,
            limit=args.limit,
            backend=args.backend,
            manifest_json=args.manifest_json,
            shard_uri=args.shard_uri,
            handoff_json_template=args.handoff_json_template,
            payload_uri_template=args.payload_uri_template,
            model_id=args.model_id,
            lora_id=args.lora_id,
            prompt_template_version=args.prompt_template_version,
            cache_method=args.cache_method,
            method_version=args.method_version,
            method_config_digest=method_config_digest,
            model_revision=args.model_revision,
            tokenizer_id=args.tokenizer_id,
            tokenizer_revision=args.tokenizer_revision,
            generator_family=args.generator_family,
            generator_version=args.generator_version,
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            storage_layout=args.storage_layout,
            segmented=args.segmented,
            align_bytes=args.align_bytes,
            kv_gpu_bytes_per_payload_byte=args.kv_gpu_bytes_per_payload_byte,
            sglang_hicache_page_size=args.sglang_hicache_page_size,
            prefix=args.prefix,
            segment_per_document=args.segment_per_document,
            payload_chunk_checksums=args.payload_chunk_checksums,
            payload_chunk_digest=args.payload_chunk_digest,
            disk_root=args.disk_root,
            uc_volume_root=args.uc_volume_root,
            require_artifact_contract=not args.allow_uncontracted_artifact,
        )
        if args.artifact_identity_output_json is not None:
            identity = result.cache_generation.artifact_identity
            if identity is None:
                raise ValueError(
                    "--artifact-identity-output-json requires a generator that stamps ArtifactIdentity"
                )
            identity_path = local_path(args.artifact_identity_output_json)
            identity_path.parent.mkdir(parents=True, exist_ok=True)
            identity_path.write_text(
                json.dumps(identity.to_record(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            json.dumps(
                {
                    "ok": True,
                    "entries": len(result.manifest.entries),
                    "cache_refs": len(result.cache_refs),
                    "shard_uri": result.shard_uri,
                    "manifest_json": args.manifest_json,
                    "cache_method": result.cache_generation.cache_method.value
                    if isinstance(result.cache_generation.cache_method, CacheGenerationMethod)
                    else result.cache_generation.cache_method,
                    "artifact_id": result.cache_generation.artifact_id,
                },
                sort_keys=True,
            )
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, sort_keys=True))
        return 1
    return 0


def _bundle_layout_from_args(args: argparse.Namespace) -> KVLayout:
    if _uses_manual_layout(args):
        missing = tuple(field for field in _MANUAL_LAYOUT_REQUIRED_FIELDS if getattr(args, field) is None)
        if missing:
            required_flags = ", ".join(_field_to_flag(field) for field in _MANUAL_LAYOUT_REQUIRED_FIELDS)
            missing_flags = ", ".join(_field_to_flag(field) for field in missing)
            raise ValueError(
                "Manual benchmark layout requires "
                f"{required_flags}; missing {missing_flags}. "
                "Omit manual geometry to use the built-in model profile."
            )
        return KVLayout(
            model_id=args.model_id,
            lora_id=args.lora_id,
            layout_version=args.layout_version,
            dtype=args.dtype,
            num_layers=args.num_layers,
            block_size=args.block_size,
            bytes_per_token=args.bytes_per_token,
            num_query_heads=args.num_query_heads,
            num_kv_heads=args.num_kv_heads,
            head_size=args.head_size,
            kv_stride_bytes=args.kv_stride_bytes,
            shares_kv_storage=args.shares_kv_storage,
            storage_layout=args.storage_layout,
            payload_axis_order=args.payload_axis_order,
        )
    try:
        layout_version = args.layout_version
        if args.dtype == SCALED_INT8_DTYPE and layout_version is None:
            table_path = os.environ.get(KV_SCALE_TABLE_ENV, "").strip()
            if not table_path:
                raise ValueError(f"--dtype {SCALED_INT8_DTYPE} needs {KV_SCALE_TABLE_ENV} to name a scale table")
            layout_version = scaled_layout_version(layout_for_model(args.model_id).layout_version, table_path)
        return layout_for_model(
            args.model_id,
            dtype=args.dtype,
            lora_id=args.lora_id,
            block_size=args.block_size,
            layout_version=layout_version,
            kv_stride_bytes=args.kv_stride_bytes,
            shares_kv_storage=True if args.shares_kv_storage else None,
            storage_layout=args.storage_layout,
            payload_axis_order=args.payload_axis_order,
        )
    except KeyError as exc:
        required_flags = ", ".join(_field_to_flag(field) for field in _MANUAL_LAYOUT_REQUIRED_FIELDS)
        raise ValueError(
            f"Unknown model profile {args.model_id!r}; pass complete manual layout flags: {required_flags}"
        ) from exc


def _uses_manual_layout(args: argparse.Namespace) -> bool:
    return any(getattr(args, field) is not None for field in _MANUAL_LAYOUT_TRIGGER_FIELDS)


def _field_to_flag(field: str) -> str:
    return "--" + field.replace("_", "-")


def manifest_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a Cachet benchmark handoff manifest from handoff JSON files.")
    parser.add_argument("--input-jsonl", required=True, help="Prepared benchmark JSONL whose rows need handoffs.")
    parser.add_argument(
        "--handoff-json-template",
        required=True,
        help="Format template for handoff JSON paths. Supports {dataset} and {example_id}.",
    )
    parser.add_argument(
        "--output-json",
        "--output-manifest-json",
        dest="output_json",
        required=True,
        help="Benchmark handoff manifest JSON output path.",
    )
    parser.add_argument("--dataset", help="Default dataset for JSONL rows without a dataset field.")
    parser.add_argument(
        "--payload-uri-template",
        help="Optional payload URI override template. Supports {dataset} and {example_id}.",
    )
    parser.add_argument(
        "--sglang-hicache-page-keys-json-template",
        help=(
            "Optional JSON array template for SGLang HiCache page keys. "
            "Supports {dataset} and {example_id}."
        ),
    )
    parser.add_argument("--expected-backend", choices=[backend.value for backend in ServingBackend])
    parser.add_argument("--allow-missing", action="store_true", help="Skip rows whose handoff JSON is absent.")
    try:
        args = parser.parse_args(argv)
        manifest = build_benchmark_handoff_manifest_from_jsonl(
            args.input_jsonl,
            handoff_json_template=args.handoff_json_template,
            dataset=args.dataset,
            payload_uri_template=args.payload_uri_template,
            sglang_hicache_page_keys_json_template=args.sglang_hicache_page_keys_json_template,
            expected_backend=args.expected_backend,
            allow_missing=args.allow_missing,
        )
        write_benchmark_handoff_manifest_json(manifest, args.output_json)
        print(json.dumps({"ok": True, "entries": len(manifest.entries)}, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, sort_keys=True))
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Attach Cachet handoff metadata to V1 benchmark JSONL.")
    parser.add_argument("--input-jsonl", required=True, help="Prepared benchmark JSONL to enrich.")
    parser.add_argument(
        "--manifest-json",
        "--handoff-manifest-json",
        dest="manifest_json",
        required=True,
        help="Benchmark handoff manifest JSON.",
    )
    parser.add_argument("--output-jsonl", required=True, help="Validated enriched JSONL output path.")
    parser.add_argument("--dataset", help="Default dataset for JSONL rows without a dataset field.")
    parser.add_argument(
        "--arm-id",
        help=(
            "Attach params under arm_kv_transfer_params[ARM_ID] for N-way runs. "
            "Without this option, write unscoped single-arm kv_transfer_params."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing kv_transfer_params.")
    parser.add_argument("--allow-missing", action="store_true", help="Leave rows without manifest entries unchanged.")
    parser.add_argument("--allow-unmatched", action="store_true", help="Permit manifest entries unused by the input JSONL.")
    try:
        args = parser.parse_args(argv)
        count = enrich_benchmark_jsonl_with_handoffs(
            args.input_jsonl,
            args.manifest_json,
            args.output_jsonl,
            dataset=args.dataset,
            overwrite=args.overwrite,
            allow_missing=args.allow_missing,
            allow_unmatched=args.allow_unmatched,
            arm_id=args.arm_id,
        )
        print(json.dumps({"ok": True, "records": count}, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, sort_keys=True))
        return 1
    return 0


def _entry_from_record(record: object, *, index: int) -> BenchmarkHandoffEntry:
    if not isinstance(record, Mapping):
        raise ValueError(f"entries[{index}] must be an object")
    unexpected = sorted(str(key) for key in record if key not in _ENTRY_KEYS)
    if unexpected:
        raise ValueError(f"entries[{index}] has unsupported keys: {unexpected}")
    return BenchmarkHandoffEntry(
        dataset=_required_string(record.get("dataset"), field_name=f"entries[{index}].dataset"),
        example_id=_required_string(record.get("example_id"), field_name=f"entries[{index}].example_id"),
        request_id=_required_string(record.get("request_id"), field_name=f"entries[{index}].request_id"),
        handoff_json=record.get("handoff_json"),
        handoff_record=record.get("handoff_record"),
        payload_uri=record.get("payload_uri"),
        prompt_text_mode=_optional_string(
            record.get("prompt_text_mode"),
            default="logical",
            field_name=f"entries[{index}].prompt_text_mode",
        ),
        runtime_prefix_text=_optional_string(
            record.get("runtime_prefix_text"),
            default="",
            field_name=f"entries[{index}].runtime_prefix_text",
        ),
        sglang_hicache_page_keys=record.get("sglang_hicache_page_keys", ()),
        cache_method=_optional_string(
            record.get("cache_method"),
            default="",
            field_name=f"entries[{index}].cache_method",
        ),
        artifact_id=_optional_string(
            record.get("artifact_id"),
            default="",
            field_name=f"entries[{index}].artifact_id",
        ),
        document_wrap=(
            None
            if record.get("document_wrap") is None
            else BenchmarkDocumentWrap.from_record(record["document_wrap"])
        ),
        question_token_ids=record.get("question_token_ids") or (),
    )


def _entry_to_record(entry: BenchmarkHandoffEntry) -> dict[str, Any]:
    record: dict[str, Any] = {
        "dataset": entry.dataset,
        "example_id": entry.example_id,
        "request_id": entry.request_id,
    }
    if entry.handoff_json is not None:
        record["handoff_json"] = entry.handoff_json
    if entry.handoff_record is not None:
        record["handoff_record"] = dict(entry.handoff_record)
    if entry.payload_uri is not None:
        record["payload_uri"] = entry.payload_uri
    if entry.prompt_text_mode != "logical":
        record["prompt_text_mode"] = entry.prompt_text_mode
    if entry.runtime_prefix_text:
        record["runtime_prefix_text"] = entry.runtime_prefix_text
    if entry.sglang_hicache_page_keys:
        record["sglang_hicache_page_keys"] = list(entry.sglang_hicache_page_keys)
    if entry.cache_method:
        record["cache_method"] = entry.cache_method
    if entry.artifact_id:
        record["artifact_id"] = entry.artifact_id
    if entry.document_wrap is not None:
        record["document_wrap"] = entry.document_wrap.to_record()
    if entry.question_token_ids:
        record["question_token_ids"] = list(entry.question_token_ids)
    return record


def _entries_by_key(entries: Iterable[BenchmarkHandoffEntry]) -> dict[tuple[str, str], BenchmarkHandoffEntry]:
    by_key: dict[tuple[str, str], BenchmarkHandoffEntry] = {}
    duplicates: list[tuple[str, str]] = []
    for entry in entries:
        if entry.key in by_key:
            duplicates.append(entry.key)
            continue
        by_key[entry.key] = entry
    if duplicates:
        raise ValueError("Duplicate handoff manifest entries for " + _format_keys(duplicates))
    return by_key


def _payload_uri_from_handoff_record(record: Mapping[str, Any]) -> str:
    payload_source = record.get("payload_source")
    if not isinstance(payload_source, Mapping):
        raise ValueError("handoff_record.payload_source must be an object")
    return _runtime_payload_uri(payload_source.get("uri"), field_name="handoff_record.payload_source.uri")


def _handoff_identity(record: Mapping[str, Any]) -> tuple[str, str]:
    handle = record.get("handle")
    if not isinstance(handle, Mapping):
        raise ValueError("handoff_record.handle must be an object")
    cache_method = _required_string(
        handle.get("cache_method"),
        field_name="handoff_record.handle.cache_method",
    )
    artifact_record = handle.get("artifact_identity")
    if artifact_record is None:
        return cache_method, ""
    if not isinstance(artifact_record, Mapping):
        raise ValueError("handoff_record.handle.artifact_identity must be an object")
    from document_kv_cache.artifact_identity import ArtifactIdentity

    artifact = ArtifactIdentity.from_record(artifact_record)
    if artifact.method_id != cache_method:
        raise ValueError("handoff artifact method does not match handle.cache_method")
    return cache_method, artifact.artifact_id


def _sglang_hicache_page_keys_from_template(
    template: str | None,
    *,
    dataset: str,
    example_id: str,
) -> tuple[str, ...]:
    if template is None:
        return ()
    path = _format_benchmark_handoff_template(
        template,
        dataset=dataset,
        example_id=example_id,
        field_name="sglang_hicache_page_keys_json_template",
    )
    try:
        decoded = json.loads(local_path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing SGLang HiCache page-key JSON for {dataset}/{example_id}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"SGLang HiCache page-key JSON is invalid for {dataset}/{example_id}: {exc.msg}") from exc
    if isinstance(decoded, Mapping):
        if DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM in decoded:
            decoded = decoded[DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM]
        elif "sglang_hicache_page_keys" in decoded:
            decoded = decoded["sglang_hicache_page_keys"]
        else:
            raise ValueError(
                "SGLang HiCache page-key JSON object must include "
                f"{DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM!r} or 'sglang_hicache_page_keys'"
            )
    return _string_tuple(decoded, field_name=f"sglang_hicache_page_keys_json[{dataset}/{example_id}]")


def _sglang_hicache_page_keys_for_handoff(
    generator: object,
    *,
    layout: KVLayout,
    source_document: SourceDocument,
    page_size: int | None,
) -> tuple[str, ...]:
    if page_size is None:
        return ()
    if page_size != layout.block_size:
        raise ValueError("sglang_hicache_page_size must match layout.block_size")
    token_ids = _token_ids_for_generator(
        generator,
        "".join(chunk.text for chunk in source_document.chunks),
    )
    full_page_token_count = (len(token_ids) // page_size) * page_size
    if full_page_token_count == 0:
        raise ValueError("SGLang benchmark handoff source document must contain at least one full HiCache page")
    return tuple(
        sglang_hicache_page_keys(
            token_ids[:full_page_token_count],
            page_size=page_size,
        )
    )


def _runtime_prefix_text_for_handoff(
    generator: object,
    *,
    layout: KVLayout,
    source_document: SourceDocument,
) -> str:
    tokenizer = getattr(generator, "tokenizer", None)
    decode = getattr(tokenizer, "decode", None)
    if tokenizer is None or not callable(decode):
        return ""
    token_ids = _token_ids_for_generator(
        generator,
        "".join(chunk.text for chunk in source_document.chunks),
    )
    tail_token_count = len(token_ids) % layout.block_size
    if tail_token_count == 0:
        return ""
    return _decode_token_ids_for_generator(generator, token_ids[-tail_token_count:])


def _validate_handoff_source_token_composition(
    generator: object,
    *,
    source_document: SourceDocument,
    logical_prompt: str,
    dataset: str,
    example_id: str,
) -> None:
    """Fail before generation when chunk tokens are not a prompt prefix."""

    if getattr(generator, "tokenizer", None) is None:
        return
    cached_token_ids = tuple(
        token_id
        for chunk in source_document.chunks
        for token_id in _token_ids_for_generator(generator, chunk.text)
    )
    logical_token_ids = _token_ids_for_generator(generator, logical_prompt)
    if (
        len(cached_token_ids) >= len(logical_token_ids)
        or logical_token_ids[: len(cached_token_ids)] != cached_token_ids
    ):
        mismatch_index = next(
            (
                index
                for index, (cached, logical) in enumerate(
                    zip(cached_token_ids, logical_token_ids, strict=False)
                )
                if cached != logical
            ),
            min(len(cached_token_ids), len(logical_token_ids)),
        )
        raise ValueError(
            "benchmark handoff source tokens must compose to an exact leading "
            f"prefix of the logical prompt for {dataset}/{example_id}; "
            f"first mismatch at token {mismatch_index}"
        )


def _token_ids_for_generator(generator: object, text: str) -> tuple[int, ...]:
    tokenizer = getattr(generator, "tokenizer", None)
    if tokenizer is None:
        raise TypeError(
            "benchmark token metadata generation requires generator.tokenizer"
        )
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=bool(getattr(generator, "add_special_tokens", False)),
    )
    if isinstance(encoded, Mapping):
        input_ids = encoded.get("input_ids")
    else:
        input_ids = getattr(encoded, "input_ids", None)
    if input_ids is None:
        raise ValueError("benchmark tokenizer output must include input_ids")
    return _flatten_token_ids(input_ids)


def _decode_token_ids_for_generator(generator: object, token_ids: Sequence[int]) -> str:
    tokenizer = getattr(generator, "tokenizer", None)
    if tokenizer is None:
        raise TypeError("benchmark token metadata generation requires generator.tokenizer")
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise TypeError("benchmark token metadata generation requires tokenizer.decode")
    try:
        decoded = decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        decoded = decode(list(token_ids), skip_special_tokens=False)
    if not isinstance(decoded, str):
        raise TypeError("tokenizer.decode must return a string")
    return decoded


def _flatten_token_ids(value: object) -> tuple[int, ...]:
    flattened: list[int] = []
    _append_token_ids(flattened, value)
    if not flattened:
        raise ValueError(
            "benchmark token metadata tokenizer must return at least one token id"
        )
    return tuple(flattened)


def _append_token_ids(flattened: list[int], value: object) -> None:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    reshape = getattr(value, "reshape", None)
    if callable(reshape):
        try:
            value = reshape(-1)
        except TypeError:
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError("SGLang HiCache page-key token ids must be integers")
    if isinstance(value, Sequence):
        for item in value:
            _append_token_ids(flattened, item)
        return
    if type(value) is not int:
        raise ValueError("SGLang HiCache page-key token ids must be integers")
    flattened.append(value)


def _format_benchmark_handoff_template(
    template: str,
    *,
    dataset: str,
    example_id: str,
    field_name: str,
) -> str:
    return _format_benchmark_template(
        template,
        field_name=field_name,
        supported_fields=_TEMPLATE_FIELDS,
        values={"dataset": dataset, "example_id": example_id},
    )


def _format_benchmark_bundle_template(
    template: str,
    *,
    dataset: str,
    example_id: str,
    artifact_stem: str,
    field_name: str,
) -> str:
    return _format_benchmark_template(
        template,
        field_name=field_name,
        supported_fields=_BUNDLE_TEMPLATE_FIELDS,
        values={"dataset": dataset, "example_id": example_id, "artifact_stem": artifact_stem},
    )


def _format_benchmark_template(
    template: str,
    *,
    field_name: str,
    supported_fields: frozenset[str],
    values: Mapping[str, str],
) -> str:
    _validate_benchmark_template(template, field_name=field_name, supported_fields=supported_fields)
    try:
        value = template.format(**values)
    except KeyError as exc:
        raise ValueError(f"{field_name} has unsupported placeholder {exc.args[0]!r}") from exc
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{field_name} is not a valid format template: {exc}") from exc
    return _required_string(value, field_name=field_name)


def _validate_benchmark_template(
    template: str,
    *,
    field_name: str,
    supported_fields: frozenset[str],
) -> None:
    try:
        parts = tuple(string.Formatter().parse(template))
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid format template: {exc}") from exc
    for _literal_text, placeholder, format_spec, conversion in parts:
        if placeholder is None:
            continue
        if placeholder not in supported_fields:
            supported = " and ".join(f"{{{field}}}" for field in sorted(supported_fields))
            raise ValueError(
                f"{field_name} supports only {supported} placeholders; "
                f"got {{{placeholder}}}"
            )
        if format_spec or conversion is not None:
            supported = " and ".join(f"{{{field}}}" for field in sorted(supported_fields))
            raise ValueError(
                f"{field_name} supports only plain {supported} placeholders"
            )


def _iter_jsonl(path: str | Path) -> Iterable[tuple[int, Mapping[str, Any]]]:
    with local_path(str(path)).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Benchmark JSONL line {line_number} is not valid JSON: {exc.msg}") from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"Benchmark JSONL line {line_number} must be an object")
            yield line_number, record


def _default_dataset(dataset: str | None) -> str | None:
    if dataset is None:
        return None
    validate_v1_dataset(_required_string(dataset, field_name="dataset"))
    return dataset


def _record_key(
    record: Mapping[str, Any],
    *,
    default_dataset: str | None,
    line_number: int,
) -> tuple[str, str]:
    dataset = record.get("dataset", default_dataset)
    if dataset != default_dataset and default_dataset is not None:
        raise ValueError(
            f"Record line {line_number} dataset {dataset!r} does not match expected {default_dataset!r}"
        )
    validate_v1_dataset(_required_string(dataset, field_name=f"Record line {line_number} dataset"))
    example_id = _required_string(
        record.get("example_id"),
        field_name=f"Record line {line_number} example_id",
    )
    return dataset, example_id


def _format_keys(keys: Iterable[tuple[str, str]]) -> str:
    return ", ".join(f"{dataset}/{example_id}" for dataset, example_id in sorted(set(keys)))


def _benchmark_handoff_bundle_targets(
    examples: Sequence[Any],
    *,
    output_base: Path,
    handoff_json_template: str | None,
    payload_uri_template: str | None,
    model_id: str,
    lora_id: str,
    prompt_template_version: str,
    prefix: str,
    segment_per_document: bool = False,
    scorers: Sequence[DatasetScorer | None] | None = None,
    wrap_document: Callable[[str], str] | None = None,
) -> tuple[_BenchmarkHandoffBundleTarget, ...]:
    targets: list[_BenchmarkHandoffBundleTarget] = []
    resolved_scorers = (
        tuple(None for _example in examples)
        if scorers is None
        else tuple(scorers)
    )
    if len(resolved_scorers) != len(examples):
        raise ValueError("scorers must contain one entry per benchmark example")
    for example, scorer in zip(examples, resolved_scorers, strict=True):
        artifact_stem = benchmark_cache_artifact_stem(example, prefix=prefix)
        request = benchmark_cache_request(
            example,
            model_id=model_id,
            lora_id=lora_id,
            prompt_template_version=prompt_template_version,
            prefix=prefix,
            segment_per_document=segment_per_document,
            scorer=scorer,
            wrap_document=wrap_document,
        )
        targets.append(
            _BenchmarkHandoffBundleTarget(
                example=example,
                request=request,
                handoff_json=_bundle_handoff_json(
                    output_base,
                    handoff_json_template=handoff_json_template,
                    dataset=example.dataset,
                    example_id=example.example_id,
                    artifact_stem=artifact_stem,
                ),
                payload_uri=_bundle_payload_uri(
                    output_base,
                    payload_uri_template=payload_uri_template,
                    dataset=example.dataset,
                    example_id=example.example_id,
                    artifact_stem=artifact_stem,
                ),
            )
        )
    return tuple(targets)


def _validate_bundle_output_artifact_paths(
    targets: Sequence[_BenchmarkHandoffBundleTarget],
    *,
    input_jsonl: str | Path,
    manifest_json: str | Path | None,
    shard_uri: str,
    disk_root: str | Path | None,
    uc_volume_root: str | Path | None,
) -> None:
    named_paths: list[tuple[str, Path]] = [
        ("input_jsonl", _artifact_local_path(input_jsonl)),
        (
            "shard_uri",
            _shard_artifact_local_path(
                shard_uri,
                disk_root=disk_root,
                uc_volume_root=uc_volume_root,
            ),
        ),
    ]
    if manifest_json is not None:
        named_paths.append(("manifest_json", _artifact_local_path(manifest_json)))
    for target in targets:
        key = f"{target.example.dataset}/{target.example.example_id}"
        named_paths.extend(
            (
                (f"handoff_json for {key}", _artifact_local_path(target.handoff_json)),
                (f"payload_uri for {key}", _artifact_local_path(target.payload_uri)),
            )
        )
    duplicates = _duplicate_artifact_paths(named_paths)
    if duplicates:
        raise ValueError("Benchmark handoff bundle artifact paths collide: " + "; ".join(duplicates))


def _duplicate_artifact_paths(named_paths: Iterable[tuple[str, Path]]) -> tuple[str, ...]:
    seen: dict[Path, str] = {}
    duplicates: list[str] = []
    for label, path in named_paths:
        previous = seen.get(path)
        if previous is None:
            seen[path] = label
            continue
        duplicates.append(f"{label} collides with {previous} at {path}")
    return tuple(duplicates)


def _artifact_local_path(uri: str | Path, *, root: str | Path | None = None) -> Path:
    return Path(local_path(str(uri), root=root)).expanduser().resolve(strict=False)


def _shard_artifact_local_path(
    shard_uri: str,
    *,
    disk_root: str | Path | None,
    uc_volume_root: str | Path | None,
) -> Path:
    root: str | Path | None
    if _is_relative_artifact_uri(shard_uri):
        root = uc_volume_root if uc_volume_root is not None else disk_root
    elif shard_uri.startswith("disk:"):
        root = disk_root
    elif shard_uri.startswith("uc-volume:") or shard_uri == "/Volumes" or shard_uri.startswith("/Volumes/"):
        root = uc_volume_root
    else:
        root = None
    return _artifact_local_path(shard_uri, root=root)


def _is_relative_artifact_uri(uri: str) -> bool:
    return ":" not in uri and not Path(uri).is_absolute()


def _adapter_spec(backend: ServingBackend) -> Any:
    if backend == ServingBackend.VLLM:
        return vllm_adapter_spec()
    if backend == ServingBackend.SGLANG:
        return sglang_adapter_spec()
    raise ValueError(f"Unsupported backend {backend!r}")


def _backend_from_value(value: ServingBackend | str) -> ServingBackend:
    try:
        return value if isinstance(value, ServingBackend) else ServingBackend(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"backend must be one of {[backend.value for backend in ServingBackend]}") from exc


def _bundle_output_base(output_dir: str | Path) -> Path:
    return Path(local_path(str(output_dir))).expanduser().resolve(strict=False)


def _default_bundle_shard_uri(output_base: Path, *, shard_uri: str | Path | None) -> str:
    if shard_uri is not None:
        return _required_string(str(shard_uri), field_name="shard_uri")
    return str(output_base / _DEFAULT_BUNDLE_SHARD_FILENAME)


def _bundle_handoff_json(
    output_base: Path,
    *,
    handoff_json_template: str | None,
    dataset: str,
    example_id: str,
    artifact_stem: str,
) -> str:
    template = handoff_json_template or str(output_base / "{dataset}" / "{artifact_stem}.handoff.json")
    return _format_benchmark_bundle_template(
        template,
        dataset=dataset,
        example_id=example_id,
        artifact_stem=artifact_stem,
        field_name="handoff_json_template",
    )


def _bundle_payload_uri(
    output_base: Path,
    *,
    payload_uri_template: str | None,
    dataset: str,
    example_id: str,
    artifact_stem: str,
) -> str:
    template = payload_uri_template or str(output_base / "{dataset}" / "{artifact_stem}.kv")
    payload_uri = _format_benchmark_bundle_template(
        template,
        dataset=dataset,
        example_id=example_id,
        artifact_stem=artifact_stem,
        field_name="payload_uri_template",
    )
    _validate_local_payload_uri(payload_uri)
    return payload_uri


def _split_factory_path(factory_path: str) -> tuple[str, str]:
    if ":" in factory_path:
        module_name, attribute_name = factory_path.split(":", maxsplit=1)
    else:
        module_name, _, attribute_name = factory_path.rpartition(".")
    if not module_name or not attribute_name:
        raise ValueError("generator_factory must use 'module:callable' or 'module.callable' syntax")
    return module_name, attribute_name


def _validate_generator(generator: object) -> None:
    if not hasattr(generator, "generate") or not callable(getattr(generator, "generate")):
        raise TypeError("generator must implement KVChunkGenerator.generate")


def _validate_unique_benchmark_examples(examples: Sequence[Any]) -> None:
    seen: set[tuple[str, str]] = set()
    duplicates: list[tuple[str, str]] = []
    for example in examples:
        key = (example.dataset, example.example_id)
        if key in seen:
            duplicates.append(key)
            continue
        seen.add(key)
    if duplicates:
        raise ValueError("Duplicate benchmark input rows for " + _format_keys(duplicates))


def _optional_string(value: str | None, *, default: str, field_name: str) -> str:
    if value is None:
        return default
    return _required_string(value, field_name=field_name)


def _optional_positive_int(value: int | None, *, field_name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _string_tuple(values: Iterable[str], *, field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{field_name} must be a sequence of strings")
    try:
        normalized = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be a sequence of strings") from exc
    for index, value in enumerate(normalized):
        _required_string(value, field_name=f"{field_name}[{index}]")
    return normalized


def _required_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _runtime_payload_uri(value: object, *, field_name: str) -> str:
    uri = _required_string(value, field_name=field_name)
    try:
        _validate_local_payload_uri(uri)
    except ValueError as exc:
        raise ValueError(f"{field_name}: {exc}") from exc
    return uri


def _validate_handoff_record_payload_uri(record: Mapping[str, Any], *, field_name: str) -> None:
    payload_source = record.get("payload_source")
    if not isinstance(payload_source, Mapping):
        raise ValueError("handoff_record.payload_source must be an object")
    _runtime_payload_uri(payload_source.get("uri"), field_name=field_name)


def _json_object(value: Mapping[str, Any], *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be an object")
    normalized: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name} keys must be non-empty strings")
        normalized[key] = _json_value(item, field_name=f"{field_name}.{key}")
    return normalized


def _json_value(value: Any, *, field_name: str) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be JSON-compatible")
        return value
    if isinstance(value, Mapping):
        return _json_object(value, field_name=field_name)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
        return [_json_value(item, field_name=f"{field_name}[{index}]") for index, item in enumerate(value)]
    raise ValueError(f"{field_name} must be JSON-compatible")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
