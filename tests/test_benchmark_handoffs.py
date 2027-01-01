import hashlib
import json
import threading

import pytest

import document_kv_cache.benchmark_handoffs as public_benchmark_handoffs
from document_kv_cache.artifact_identity import TokenContract
from document_kv_cache.benchmark_handoffs import (
    BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE,
    BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION,
    BenchmarkHandoffBundleResult,
    BenchmarkHandoffEntry,
    BenchmarkHandoffManifest,
    build_benchmark_handoff_manifest_from_jsonl,
    benchmark_handoff_manifest_from_record,
    benchmark_handoff_manifest_to_record,
    enrich_benchmark_jsonl_with_handoffs,
    enrich_benchmark_records_with_handoffs,
    generate_benchmark_handoff_bundles,
    load_benchmark_kv_chunk_generator,
    read_benchmark_handoff_manifest_json,
)
from document_kv_cache.benchmark_runner import (
    BenchmarkGeneration,
    BenchmarkManifestContext,
    load_benchmark_jsonl,
    run_benchmark_suite,
)
from document_kv_cache.benchmarks import (
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_HANDOFF_RECORD_PARAM,
    DOCUMENT_KV_PAYLOAD_URI_PARAM,
    DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM,
    DOCUMENT_KV_REQUEST_ID_PARAM,
    DOCUMENT_KV_RUNTIME_PREFIX_TEXT_PARAM,
    DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM,
    BenchmarkArm,
    BenchmarkPromptParts,
    BenchmarkSuite,
    DatasetScorer,
    DatasetScorerRegistry,
    benchmark_cache_source_document,
    build_prompt_parts,
)
from document_kv_cache.engine import EngineReadyRequest
from document_kv_cache.engine_adapters import (
    build_engine_adapter_request,
    build_engine_kv_injection_plan,
    engine_adapter_request_to_record,
    vllm_adapter_spec,
)
from document_kv_cache.engine_protocol import KVCacheHandle, KVLayout, KVSegment
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.model_profiles import layout_for_model
from document_kv_cache.methods import (
    CACHET_CONNECTOR_MODE,
    DOCUMENT_KV_CACHE_ARM,
    HandoffTopologySpec,
    MethodSpec,
    default_method_registry,
)
from document_kv_cache.models import CacheGenerationMethod, KVCacheKey
from document_kv_cache.quality_v2 import (
    QUALITY_V2_PROMPT_TEMPLATE_VERSION,
    quality_v2_prompt_parts,
)
from document_kv_cache.reference_method import (
    REFERENCE_METHOD_ID,
    register as register_reference_method,
)
from document_kv_cache.storage import local_path
from sglang_kv_injection.hicache_keys import sglang_hicache_page_keys
from vllm_kv_injection.cold_load import payload_chunk_checksum


class AlignedGenerator:
    def generate(self, *, document, chunk, config, training_artifacts=None):
        payload = f"{document.document_id}:{chunk.chunk_id}:{chunk.text}".encode("utf-8")
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
            ),
            payload=payload,
            token_count=len(payload),
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


class PreRopeAlignedGenerator(AlignedGenerator):
    pre_rope = True
    rope_theta = 5_000_000.0
    rope_rotary_dim = 4

    def generate(self, **kwargs):
        chunk = super().generate(**kwargs)
        return PackChunk(
            key=chunk.key,
            payload=b"p" * (chunk.token_count * 16),
            token_count=chunk.token_count,
            dtype=chunk.dtype,
            layout_version=chunk.layout_version,
            storage_layout=chunk.storage_layout,
        )


class StrictAlignedGenerator:
    pre_rope = False

    def __init__(self, layout):
        self.layout = layout

    def generate(self, *, document, chunk, config, training_artifacts=None):
        del training_artifacts
        token_ids = tuple(chunk.text.encode("utf-8")) or (0,)
        payload = b"q" * (len(token_ids) * self.layout.bytes_per_token)
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
                content_hash=hashlib.sha256(payload).hexdigest(),
                artifact_identity=config.artifact_identity_for(self.layout),
                token_contract=TokenContract.from_token_ids(
                    token_ids,
                    tokenizer_id=config.tokenizer_id,
                    tokenizer_revision=config.tokenizer_revision,
                    add_special_tokens=False,
                    prompt_template_version=config.prompt_template_version,
                ),
            ),
            payload=payload,
            token_count=len(token_ids),
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


class StrictPreRopeGenerator(StrictAlignedGenerator):
    pre_rope = True
    rope_theta = 5_000_000.0
    rope_rotary_dim = 4


def custom_dataset_score(_context):
    return {"score": 1.0}


def custom_dataset_prompt(_example):
    return BenchmarkPromptParts(
        system_prompt="CUSTOM SYSTEM",
        document_context="CUSTOM PREFIX WITH EVIDENCE",
        user_prompt="CUSTOM SUFFIX QUESTION",
    )


class PageKeyTokenizer:
    def __call__(self, text, *, return_tensors, add_special_tokens):
        assert return_tensors == "pt"
        assert add_special_tokens is False
        return {"input_ids": [[ord(character) for character in text]]}


class PageKeyGenerator:
    tokenizer = PageKeyTokenizer()
    add_special_tokens = False

    def generate(self, *, document, chunk, config, training_artifacts=None):
        token_ids = self.tokenizer(
            chunk.text,
            return_tensors="pt",
            add_special_tokens=self.add_special_tokens,
        )["input_ids"][0]
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
            ),
            payload=b"\0" * len(token_ids),
            token_count=len(token_ids),
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


class PreRopePageKeyGenerator(PageKeyGenerator):
    pre_rope = True
    rope_theta = 5_000_000.0
    rope_rotary_dim = 4

    def generate(self, **kwargs):
        chunk = super().generate(**kwargs)
        return PackChunk(
            key=chunk.key,
            payload=b"p" * (chunk.token_count * 16),
            token_count=chunk.token_count,
            dtype=chunk.dtype,
            layout_version=chunk.layout_version,
            storage_layout=chunk.storage_layout,
        )


class RuntimeTailTokenizer(PageKeyTokenizer):
    def decode(self, token_ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is False
        assert clean_up_tokenization_spaces is False
        return "".join(chr(token_id) for token_id in token_ids)


class RuntimeTailGenerator(PageKeyGenerator):
    tokenizer = RuntimeTailTokenizer()


class CachedBoundaryMergingTokenizer:
    """Model the pinned tokenizer's closing-delimiter/newline merge."""

    merged_text = '"]\n\n'
    merged_token_id = 1_000_000

    def __call__(self, text, *, return_tensors, add_special_tokens):
        assert return_tensors == "pt"
        assert add_special_tokens is False
        token_ids = []
        cursor = 0
        while cursor < len(text):
            if text.startswith(self.merged_text, cursor):
                token_ids.append(self.merged_token_id)
                cursor += len(self.merged_text)
            else:
                token_ids.append(ord(text[cursor]))
                cursor += 1
        return {"input_ids": [token_ids]}


class CachedBoundaryMergingGenerator(PageKeyGenerator):
    tokenizer = CachedBoundaryMergingTokenizer()


class PreRopeCachedBoundaryMergingGenerator(PreRopePageKeyGenerator):
    tokenizer = CachedBoundaryMergingTokenizer()


class CrossBoundaryMergingTokenizer(CachedBoundaryMergingTokenizer):
    """Remain non-compositional by merging cached and online text together."""

    merged_text = "\n\nQuestion:"


class CrossBoundaryMergingGenerator(PageKeyGenerator):
    tokenizer = CrossBoundaryMergingTokenizer()


class PreRopeCrossBoundaryMergingGenerator(PreRopePageKeyGenerator):
    tokenizer = CrossBoundaryMergingTokenizer()


GENERATOR_MODULE_SOURCE = """
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.models import KVCacheKey


class Generator:
    def generate(self, *, document, chunk, config, training_artifacts=None):
        payload = chunk.text.encode("utf-8")
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
            ),
            payload=payload,
            token_count=len(payload),
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


def factory():
    return Generator()
"""

PAGE_KEY_GENERATOR_MODULE_SOURCE = """
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.models import KVCacheKey


class Tokenizer:
    def __call__(self, text, *, return_tensors, add_special_tokens):
        assert return_tensors == "pt"
        assert add_special_tokens is False
        return {"input_ids": [[ord(character) for character in text]]}


class Generator:
    tokenizer = Tokenizer()
    add_special_tokens = False

    def generate(self, *, document, chunk, config, training_artifacts=None):
        token_ids = self.tokenizer(
            chunk.text,
            return_tensors="pt",
            add_special_tokens=self.add_special_tokens,
        )["input_ids"][0]
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
            ),
            payload=b"q" * len(token_ids),
            token_count=len(token_ids),
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


def factory():
    return Generator()
"""

PROFILE_GENERATOR_MODULE_SOURCE = """
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.models import KVCacheKey


class Generator:
    def generate(self, *, document, chunk, config, training_artifacts=None):
        payload = b"q" * 73728
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
            ),
            payload=payload,
            token_count=1,
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


def factory():
    return Generator()
"""


def write_generator_module(tmp_path, module_name):
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(GENERATOR_MODULE_SOURCE, encoding="utf-8")
    return module_path


def write_profile_generator_module(tmp_path, module_name):
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(PROFILE_GENERATOR_MODULE_SOURCE, encoding="utf-8")
    return module_path


def write_page_key_generator_module(tmp_path, module_name):
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(PAGE_KEY_GENERATOR_MODULE_SOURCE, encoding="utf-8")
    return module_path


def tiny_layout():
    return KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )


def tiny_pre_rope_layout():
    return KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-pre-rope-v1",
        dtype="float16",
        num_layers=1,
        block_size=8,
        bytes_per_token=16,
        num_query_heads=1,
        num_kv_heads=1,
        head_size=4,
        kv_stride_bytes=8,
        storage_layout="separate_key_value",
        pre_rope=True,
        rope_theta=5_000_000.0,
        rope_rotary_dim=4,
    )


def record(example_id="bio-1", *, dataset="biography", kv_transfer_params=None):
    row = {
        "dataset": dataset,
        "example_id": example_id,
        "query": "Who wrote notes?",
        "expected_answer": "Ada Lovelace",
        "documents": [
            {
                "document_id": "ada",
                "title": "Ada",
                "text": "Ada Lovelace wrote notes on the Analytical Engine.",
            }
        ],
    }
    if kv_transfer_params is not None:
        row["kv_transfer_params"] = kv_transfer_params
    return row


def multi_document_record(example_id="multi-1", *, dataset="hotpotqa", document_count=3):
    return {
        "dataset": dataset,
        "example_id": example_id,
        "query": "Which document mentions the analytical engine?",
        "expected_answer": "Ada Lovelace",
        "documents": [
            {
                "document_id": f"doc-{index}",
                "title": f"Doc {index}",
                "text": f"Passage {index} about subject {index} and the analytical engine.",
            }
            for index in range(document_count)
        ],
    }


def manifest(*entries):
    return BenchmarkHandoffManifest(entries=tuple(entries))


def entry(example_id="bio-1", *, request_id="cachet-bio-1", **kwargs):
    return BenchmarkHandoffEntry(
        dataset="biography",
        example_id=example_id,
        request_id=request_id,
        handoff_json=f"/Volumes/catalog/schema/volume/cachet/{request_id}.handoff.json",
        payload_uri=f"uc-volume:/catalog/schema/volume/cachet/{request_id}.kv",
        **kwargs,
    )


def inline_handoff_record(*, request_id="cachet-bio-1", payload_uri=None):
    layout = KVLayout(
        model_id="tiny-test-model",
        lora_id="base",
        layout_version="standard-v1",
        dtype="int8",
        num_layers=1,
        block_size=2,
        bytes_per_token=4,
    )
    handle = KVCacheHandle(
        request_id=request_id,
        handle_uri=f"document-kv://{request_id}",
        layout=layout,
        segments=(KVSegment("doc-1", "document_static", "static", 0, 1, 0, 4),),
        total_tokens=1,
        total_bytes=4,
        cache_method="full_prefix_prefill",
    )
    ready = EngineReadyRequest(handle=handle, payload=b"data", estimated_gpu_bytes=4)
    adapter_request = build_engine_adapter_request(ready, spec=vllm_adapter_spec())
    return engine_adapter_request_to_record(
        adapter_request,
        payload_uri=payload_uri or f"disk:/tmp/{request_id}.kv",
    )


def write_handoff_json(path, *, request_id="cachet-bio-1", payload_uri=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(inline_handoff_record(request_id=request_id, payload_uri=payload_uri)),
        encoding="utf-8",
    )


def test_enrich_benchmark_jsonl_with_handoffs_writes_loadable_rows(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    manifest_path = tmp_path / "handoffs.json"
    output_path = tmp_path / "bio.enriched.jsonl"
    input_path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    handoffs = manifest(entry())
    manifest_path.write_text(
        json.dumps(benchmark_handoff_manifest_to_record(handoffs)),
        encoding="utf-8",
    )

    count = enrich_benchmark_jsonl_with_handoffs(input_path, manifest_path, output_path)
    loaded = load_benchmark_jsonl(output_path, dataset="biography", require_dataset=True)

    assert count == 1
    assert loaded[0].kv_transfer_params == {
        DOCUMENT_KV_REQUEST_ID_PARAM: "cachet-bio-1",
        DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM: "logical",
        DOCUMENT_KV_HANDOFF_JSON_PARAM: "/Volumes/catalog/schema/volume/cachet/cachet-bio-1.handoff.json",
        DOCUMENT_KV_PAYLOAD_URI_PARAM: "uc-volume:/catalog/schema/volume/cachet/cachet-bio-1.kv",
    }


def test_handoff_manifest_carries_sglang_hicache_page_keys(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    manifest_path = tmp_path / "handoffs.json"
    output_path = tmp_path / "bio.enriched.jsonl"
    input_path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    handoffs = manifest(entry(sglang_hicache_page_keys=("page-a", "page-b")))
    manifest_path.write_text(
        json.dumps(benchmark_handoff_manifest_to_record(handoffs)),
        encoding="utf-8",
    )

    count = enrich_benchmark_jsonl_with_handoffs(input_path, manifest_path, output_path)
    loaded = load_benchmark_jsonl(output_path, dataset="biography", require_dataset=True)

    assert count == 1
    assert loaded[0].kv_transfer_params[DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM] == ["page-a", "page-b"]
    assert benchmark_handoff_manifest_to_record(handoffs)["entries"][0]["sglang_hicache_page_keys"] == [
        "page-a",
        "page-b",
    ]


def test_build_manifest_from_jsonl_reads_handoff_records(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("bio-1")) + "\n" + json.dumps(record("bio-2")) + "\n",
        encoding="utf-8",
    )
    first_handoff = tmp_path / "handoffs" / "biography" / "bio-1.handoff.json"
    second_handoff = tmp_path / "handoffs" / "biography" / "bio-2.handoff.json"
    write_handoff_json(first_handoff, request_id="cachet-bio-1")
    write_handoff_json(second_handoff, request_id="cachet-bio-2")

    handoffs = build_benchmark_handoff_manifest_from_jsonl(
        input_path,
        handoff_json_template=str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
        expected_backend="vllm",
    )

    assert benchmark_handoff_manifest_to_record(handoffs)["entries"] == [
        {
            "dataset": "biography",
            "example_id": "bio-1",
            "request_id": "cachet-bio-1",
            "handoff_json": str(first_handoff),
            "payload_uri": "disk:/tmp/cachet-bio-1.kv",
            "cache_method": "full_prefix_prefill",
        },
        {
            "dataset": "biography",
            "example_id": "bio-2",
            "request_id": "cachet-bio-2",
            "handoff_json": str(second_handoff),
            "payload_uri": "disk:/tmp/cachet-bio-2.kv",
            "cache_method": "full_prefix_prefill",
        },
    ]


def test_build_manifest_from_jsonl_can_override_payload_uri(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    handoff_path = tmp_path / "handoffs" / "biography" / "bio-1.handoff.json"
    write_handoff_json(
        handoff_path,
        request_id="cachet-bio-1",
        payload_uri="s3://bucket/cachet-bio-1.kv",
    )

    handoffs = build_benchmark_handoff_manifest_from_jsonl(
        input_path,
        handoff_json_template=str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
        payload_uri_template="disk:/tmp/cachet/{dataset}/{example_id}.kv",
    )

    assert handoffs.entries[0].payload_uri == "disk:/tmp/cachet/biography/bio-1.kv"


def test_build_manifest_from_jsonl_reads_sglang_page_key_json_template(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    handoff_path = tmp_path / "handoffs" / "biography" / "bio-1.handoff.json"
    page_keys_path = tmp_path / "page-keys" / "biography" / "bio-1.json"
    write_handoff_json(handoff_path, request_id="cachet-bio-1")
    page_keys_path.parent.mkdir(parents=True, exist_ok=True)
    page_keys_path.write_text(
        json.dumps({DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM: ["page-a", "page-b"]}),
        encoding="utf-8",
    )

    handoffs = build_benchmark_handoff_manifest_from_jsonl(
        input_path,
        handoff_json_template=str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
        sglang_hicache_page_keys_json_template=str(tmp_path / "page-keys" / "{dataset}" / "{example_id}.json"),
    )

    assert handoffs.entries[0].sglang_hicache_page_keys == ("page-a", "page-b")


def test_handoff_entry_rejects_malformed_sglang_page_keys():
    with pytest.raises(TypeError, match="sglang_hicache_page_keys must be a sequence"):
        entry(sglang_hicache_page_keys="page-a")


def test_build_manifest_from_jsonl_rejects_missing_handoff_by_default(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing handoff JSON for biography/bio-1"):
        build_benchmark_handoff_manifest_from_jsonl(
            input_path,
            handoff_json_template=str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
        )


def test_build_manifest_from_jsonl_can_skip_missing_handoffs(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("bio-1")) + "\n" + json.dumps(record("bio-2")) + "\n",
        encoding="utf-8",
    )
    write_handoff_json(
        tmp_path / "handoffs" / "biography" / "bio-2.handoff.json",
        request_id="cachet-bio-2",
    )

    handoffs = build_benchmark_handoff_manifest_from_jsonl(
        input_path,
        handoff_json_template=str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
        allow_missing=True,
    )

    assert [entry.example_id for entry in handoffs.entries] == ["bio-2"]


def test_build_manifest_from_jsonl_rejects_backend_mismatch(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    write_handoff_json(tmp_path / "handoffs" / "biography" / "bio-1.handoff.json")

    with pytest.raises(ValueError, match="does not match expected_backend"):
        build_benchmark_handoff_manifest_from_jsonl(
            input_path,
            handoff_json_template=str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
            expected_backend="sglang",
        )


def test_generate_benchmark_handoff_bundles_writes_payloads_manifest_and_handoffs(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("Bio Example/1")) + "\n" + json.dumps(record("bio-2")) + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "bundle-manifest.json"
    layout = KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=AlignedGenerator(),
        layout=layout,
        manifest_json=manifest_path,
        align_bytes=1,
        require_artifact_contract=False,
    )

    assert isinstance(result, BenchmarkHandoffBundleResult)
    assert result.cache_generation.chunk_count == 2
    assert len(result.cache_refs) == 2
    assert (tmp_path / "bundles" / "cachet-benchmark.kvpack").exists()
    assert read_benchmark_handoff_manifest_json(manifest_path).entries == result.manifest.entries
    assert [entry.example_id for entry in result.manifest.entries] == ["Bio Example/1", "bio-2"]
    for index, entry in enumerate(result.manifest.entries):
        assert entry.request_id.startswith("cachet-biography-")
        assert entry.handoff_json is not None
        assert entry.payload_uri is not None
        assert "Bio Example/1" not in entry.handoff_json
        assert "Bio Example/1" not in entry.payload_uri
        assert entry.payload_uri == result.payload_uris[index]
        handoff_path = tmp_path / "bundles" / "biography" / f"{entry.request_id}.handoff.json"
        payload_path = tmp_path / "bundles" / "biography" / f"{entry.request_id}.kv"
        assert handoff_path.exists()
        assert payload_path.exists()
        handoff_record = json.loads(handoff_path.read_text(encoding="utf-8"))
        assert handoff_record["backend"] == "vllm"
        assert handoff_record["request_id"] == entry.request_id
        assert handoff_record["payload_source"]["uri"] == str(payload_path)
        assert handoff_record["handle"]["layout"]["bytes_per_token"] == 1
        assert handoff_record["handle"]["total_bytes"] == payload_path.stat().st_size
        assert "payload_chunk_checksum" not in handoff_record["handle"]


def toy_one_byte_layout() -> KVLayout:
    return KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )


@pytest.mark.parametrize(("options", "digest"), (({}, "blake3"), ({"payload_chunk_digest": "sha256"}, "sha256")))
def test_generate_benchmark_handoff_bundles_can_record_payload_chunk_checksums(tmp_path, options, digest):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("bio-1")) + "\n" + json.dumps(record("bio-2")) + "\n",
        encoding="utf-8",
    )

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=AlignedGenerator(),
        layout=toy_one_byte_layout(),
        align_bytes=1,
        require_artifact_contract=False,
        payload_chunk_checksums=True,
        **options,
    )

    checksums = []
    for entry in result.manifest.entries:
        handoff_record = json.loads(
            (tmp_path / "bundles" / "biography" / f"{entry.request_id}.handoff.json").read_text(encoding="utf-8")
        )
        payload = (tmp_path / "bundles" / "biography" / f"{entry.request_id}.kv").read_bytes()
        expected = payload_chunk_checksum(
            payload,
            total_tokens=handoff_record["handle"]["total_tokens"],
            num_layers=1,
            bytes_per_token=1,
            chunk_digest=digest,
        )
        assert handoff_record["handle"]["payload_chunk_checksum"] == expected.to_record()
        assert build_engine_kv_injection_plan(handoff_record, expected_backend="vllm").payload_chunk_checksum == expected
        checksums.append(expected.sha256)
    assert len(set(checksums)) == 2


def test_handoffs_are_written_in_order_with_a_bounded_number_in_memory():
    lock, waiting, held, most = threading.Lock(), threading.Event(), 0, 0

    def prepare():
        nonlocal held, most
        for index in range(9):
            with lock:
                held += 1
                most = max(most, held)
            yield (index,)

    def write(index):
        nonlocal held
        # The first item finishes last; the results still come back in order.
        waiting.wait(5) if index == 0 else None
        if index == 2:
            waiting.set()
        with lock:
            held -= 1
        return index * 10

    assert list(public_benchmark_handoffs._in_order(write, prepare(), workers=3)) == [index * 10 for index in range(9)]
    assert most <= 4

    def fail(index):
        if index == 1:
            raise ValueError("handoff 1")
        return index

    with pytest.raises(ValueError, match="handoff 1"):
        list(public_benchmark_handoffs._in_order(fail, ((index,) for index in range(5)), workers=2))


def test_generate_benchmark_handoff_bundles_records_payload_chunk_checksums_only_for_vllm(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="payload_chunk_checksums requires backend='vllm'"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=toy_one_byte_layout(),
            backend="sglang",
            align_bytes=1,
            require_artifact_contract=False,
            payload_chunk_checksums=True,
        )
    with pytest.raises(ValueError, match="payload_chunk_digest requires payload_chunk_checksums"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=toy_one_byte_layout(),
            payload_chunk_digest="sha256",
        )
    with pytest.raises(TypeError, match="payload_chunk_checksums must be a boolean"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=toy_one_byte_layout(),
            align_bytes=1,
            require_artifact_contract=False,
            payload_chunk_checksums="yes",
        )
    assert not (tmp_path / "bundles").exists()


@pytest.mark.parametrize("declared_revision", ["unresolved", "other-revision"])
def test_generate_benchmark_handoff_bundles_rejects_identity_the_generator_did_not_load(
    tmp_path, declared_revision
):
    input_path = tmp_path / "biography.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    generator = AlignedGenerator()
    generator.model_revision = declared_revision

    with pytest.raises(ValueError, match="model_revision 'pinned-revision' does not match the generator's"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=generator,
            layout=tiny_layout(),
            align_bytes=1,
            require_artifact_contract=False,
            model_revision="pinned-revision",
        )
    assert not (tmp_path / "bundles").exists()

    generator.model_revision = "pinned-revision"
    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=generator,
        layout=tiny_layout(),
        align_bytes=1,
        require_artifact_contract=False,
        model_revision="pinned-revision",
    )
    assert result.cache_generation.chunk_count == 1


def test_custom_dataset_handoff_uses_the_runner_scorer_prompt_prefix(tmp_path):
    input_path = tmp_path / "custom.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "dataset": "custom_qa",
                "example_id": "custom-1",
                "documents": [
                    {"document_id": "custom-doc", "text": "Custom evidence."}
                ],
                "query": "Custom question?",
                "answer": "Custom answer",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    scorer = DatasetScorer(
        scorer_id="custom.qa",
        version="1",
        metric_names=("score",),
        score_function=custom_dataset_score,
        plugin_path="tests.test_benchmark_handoffs:custom_dataset_score",
        prompt_function=custom_dataset_prompt,
        prompt_plugin_path=(
            "tests.test_benchmark_handoffs:custom_dataset_prompt"
        ),
        prompt_template_version="custom-prompt-v1",
    )
    registry = DatasetScorerRegistry().register("custom_qa", scorer)
    example = load_benchmark_jsonl(input_path)[0]
    expected_parts = scorer.prompt_parts(example)

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=AlignedGenerator(),
        layout=tiny_layout(),
        scorer_registry=registry,
        align_bytes=1,
        require_artifact_contract=False,
    )

    entry = result.manifest.entries[0]
    assert entry.dataset == "custom_qa"
    assert benchmark_handoff_manifest_from_record(
        benchmark_handoff_manifest_to_record(result.manifest)
    ) == result.manifest
    payload_path = tmp_path / "bundles" / "custom_qa" / f"{entry.request_id}.kv"
    assert payload_path.read_bytes().endswith(
        expected_parts.cache_prefix_text.encode("utf-8")
    )

    class CaptureEngine:
        def __init__(self) -> None:
            self.logical_prompt = ""

        def generate(self, request):
            self.logical_prompt = request.logical_prompt_text
            return BenchmarkGeneration(
                output_text="Custom answer",
                prompt_tokens=4,
                completion_tokens=2,
                ttft_seconds=0.1,
                time_to_completion_seconds=0.2,
            )

    engine = CaptureEngine()
    arm = BenchmarkArm(
        arm_id="custom-baseline",
        uses_cache=False,
        description="custom baseline",
    )
    run_benchmark_suite(
        BenchmarkSuite(
            suite_id="custom-suite",
            examples=(example,),
            datasets=("custom_qa",),
        ),
        {arm.arm_id: engine},
        arms=(arm,),
        scorer_registry=registry,
        manifest_context=BenchmarkManifestContext(
            prompt_template_version="custom-prompt-v1"
        ),
    )
    assert engine.logical_prompt == expected_parts.prefill_prompt
    assert engine.logical_prompt.startswith(expected_parts.cache_prefix_text)

    with pytest.raises(ValueError, match="scorer-owned prompt template"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "wrong-template",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            scorer_registry=registry,
            prompt_template_version="wrong-template",
            align_bytes=1,
            require_artifact_contract=False,
        )


def test_default_handoff_caches_the_quality_v2_prompt_the_runner_serves(tmp_path):
    input_path = tmp_path / "hotpotqa.jsonl"
    input_path.write_text(json.dumps(multi_document_record()) + "\n", encoding="utf-8")
    example = load_benchmark_jsonl(input_path)[0]
    serving_parts = quality_v2_prompt_parts(example)

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=AlignedGenerator(),
        layout=tiny_layout(),
        align_bytes=1,
        require_artifact_contract=False,
    )

    entry = result.manifest.entries[0]
    assert [ref.key.prompt_template_version for ref in result.cache_refs] == [
        QUALITY_V2_PROMPT_TEMPLATE_VERSION
    ]
    payload_path = tmp_path / "bundles" / "hotpotqa" / f"{entry.request_id}.kv"
    assert payload_path.read_bytes().endswith(
        serving_parts.cache_prefix_text.encode("utf-8")
    )

    class CaptureEngine:
        def __init__(self) -> None:
            self.requests = []

        def generate(self, request):
            self.requests.append(request)
            return BenchmarkGeneration(
                output_text="<final_answer>Ada Lovelace</final_answer>",
                prompt_tokens=4,
                completion_tokens=2,
                ttft_seconds=0.1,
                time_to_completion_seconds=0.2,
            )

    engine = CaptureEngine()
    arm = BenchmarkArm(arm_id="baseline", uses_cache=False, description="baseline")
    run_benchmark_suite(
        BenchmarkSuite(
            suite_id="default-prompt-suite",
            examples=(example,),
            datasets=("hotpotqa",),
        ),
        {arm.arm_id: engine},
        arms=(arm,),
    )

    served = engine.requests[0]
    assert served.prompt_parts == serving_parts
    assert served.logical_prompt_text.startswith(serving_parts.cache_prefix_text)


def test_default_handoff_rejects_a_prompt_template_other_than_quality_v2(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="scorer-owned prompt template"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            prompt_template_version="v2-final-answer",
            align_bytes=1,
            require_artifact_contract=False,
        )
    assert not (tmp_path / "bundles").exists()


def test_bundle_generation_uses_injected_registry_and_strict_contract(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    layout = tiny_layout()
    registry = register_reference_method(default_method_registry())

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=StrictAlignedGenerator(layout),
        layout=layout,
        cache_method=REFERENCE_METHOD_ID,
        method_registry=registry,
        align_bytes=1,
    )

    assert result.cache_generation.reuse_plan is not None
    assert result.cache_generation.reuse_plan.method_id == REFERENCE_METHOD_ID
    entry = result.manifest.entries[0]
    assert entry.handoff_json is not None
    handoff = json.loads(
        (tmp_path / "bundles" / "biography" / f"{entry.request_id}.handoff.json").read_text(
            encoding="utf-8"
        )
    )
    assert handoff["reuse_plan"]["method_id"] == REFERENCE_METHOD_ID
    assert handoff["reuse_plan"]["capability_id"]


def test_generate_benchmark_handoff_bundles_rejects_layer_major_payload_axis_order(
    tmp_path,
):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    layout = KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
        payload_axis_order="layer_major",
    )

    with pytest.raises(ValueError, match="payload axis order 'layer_major'"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=layout,
            align_bytes=1,
            require_artifact_contract=False,
        )

    assert not (tmp_path / "bundles").exists()


def test_generate_benchmark_handoff_bundles_segments_multi_document_handle(tmp_path):
    document_count = 3
    input_path = tmp_path / "hotpot.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=document_count)) + "\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "bundle-manifest.json"

    example = load_benchmark_jsonl(input_path)[0]
    segmented_source = benchmark_cache_source_document(example, segment_per_document=True)
    assert len(segmented_source.chunks) == document_count

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=PreRopeAlignedGenerator(),
        layout=tiny_pre_rope_layout(),
        manifest_json=manifest_path,
        segment_per_document=True,
        align_bytes=1,
        require_artifact_contract=False,
    )

    entry = result.manifest.entries[0]
    handoff_path = tmp_path / "bundles" / "hotpotqa" / f"{entry.request_id}.handoff.json"
    handoff_record = json.loads(handoff_path.read_text(encoding="utf-8"))

    assert len(handoff_record["handle"]["segments"]) == document_count
    assert handoff_record["payload_source"]["segment_count"] == document_count


@pytest.mark.parametrize(
    ("cache_method", "segment_per_document"),
    [
        (CacheGenerationMethod.VANILLA_PREFILL, False),
        (CacheGenerationMethod.FULL_PREFIX_PREFILL, True),
    ],
)
def test_generate_benchmark_handoffs_rejects_method_topology_before_writes(
    tmp_path,
    cache_method,
    segment_per_document,
):
    input_path = tmp_path / "hotpot.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=3)) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "bundles"
    manifest_path = tmp_path / "manifest.json"

    with pytest.raises(ValueError, match="requires handoff topology"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=output_dir,
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            manifest_json=manifest_path,
            cache_method=cache_method,
            segment_per_document=segment_per_document,
            align_bytes=1,
        )

    assert not output_dir.exists()
    assert not manifest_path.exists()


@pytest.mark.parametrize(
    ("cache_method", "segment_per_document", "expected_segments"),
    [
        (CacheGenerationMethod.FULL_PREFIX_PREFILL, False, 1),
        (CacheGenerationMethod.VANILLA_PREFILL, True, 3),
    ],
)
def test_generate_benchmark_handoffs_accepts_declared_method_topology(
    tmp_path,
    cache_method,
    segment_per_document,
    expected_segments,
):
    input_path = tmp_path / f"{cache_method.value}.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=3)) + "\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / cache_method.value
    vanilla = cache_method is CacheGenerationMethod.VANILLA_PREFILL
    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=output_dir,
        generator=PreRopeAlignedGenerator() if vanilla else AlignedGenerator(),
        layout=tiny_pre_rope_layout() if vanilla else tiny_layout(),
        cache_method=cache_method,
        segment_per_document=segment_per_document,
        align_bytes=1,
        require_artifact_contract=False,
    )

    entry = result.manifest.entries[0]
    handoff_path = output_dir / "hotpotqa" / f"{entry.request_id}.handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    assert len(handoff["handle"]["segments"]) == expected_segments


def test_strict_vanilla_stamps_pre_rope_identity_and_absolute_layout(
    tmp_path,
):
    input_path = tmp_path / "hotpot.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=3)) + "\n",
        encoding="utf-8",
    )
    layout = tiny_pre_rope_layout()

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "vanilla",
        generator=StrictPreRopeGenerator(layout),
        layout=layout,
        cache_method=CacheGenerationMethod.VANILLA_PREFILL,
        segment_per_document=True,
        align_bytes=1,
    )

    identity = result.cache_generation.artifact_identity
    assert identity is not None
    assert identity.method_id == "vanilla_prefill"
    assert identity.method_version == "2"
    assert identity.key_position_encoding == "pre_rope"
    assert identity.rope_theta == 5_000_000.0
    assert identity.rope_rotary_dim == 4
    entry = result.manifest.entries[0]
    handoff = json.loads(
        (
            tmp_path
            / "vanilla"
            / "hotpotqa"
            / f"{entry.request_id}.handoff.json"
        ).read_text(encoding="utf-8")
    )
    handoff_layout = handoff["handle"]["layout"]
    assert handoff_layout["key_position_encoding"] == "pre_rope"
    assert handoff_layout["rope_theta"] == 5_000_000.0
    assert handoff_layout["rope_rotary_dim"] == 4
    assert len(handoff["handle"]["segments"]) == 3


def test_strict_vanilla_rejects_v1_artifact_version_before_writes(tmp_path):
    input_path = tmp_path / "hotpot.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=2)) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "stale-v1"
    layout = tiny_pre_rope_layout()

    with pytest.raises(ValueError, match="method_version '1'.*artifact_version '2'"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=output_dir,
            generator=StrictPreRopeGenerator(layout),
            layout=layout,
            cache_method=CacheGenerationMethod.VANILLA_PREFILL,
            method_version="1",
            segment_per_document=True,
            align_bytes=1,
        )

    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("cache_method", "segment_per_document", "expected_segments"),
    [
        (CacheGenerationMethod.FULL_PREFIX_PREFILL, False, 1),
        (CacheGenerationMethod.VANILLA_PREFILL, True, 3),
    ],
)
def test_generate_benchmark_handoffs_owns_token_merge_boundary_on_cached_prefix(
    tmp_path,
    cache_method,
    segment_per_document,
    expected_segments,
):
    input_path = tmp_path / f"{cache_method.value}.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=3)) + "\n",
        encoding="utf-8",
    )
    vanilla = cache_method is CacheGenerationMethod.VANILLA_PREFILL
    generator = (
        PreRopeCachedBoundaryMergingGenerator()
        if vanilla
        else CachedBoundaryMergingGenerator()
    )

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / cache_method.value,
        generator=generator,
        layout=tiny_pre_rope_layout() if vanilla else tiny_layout(),
        cache_method=cache_method,
        segment_per_document=segment_per_document,
        align_bytes=1,
        require_artifact_contract=False,
    )

    example = load_benchmark_jsonl(input_path)[0]
    source_document = benchmark_cache_source_document(
        example,
        segment_per_document=segment_per_document,
    )
    cached_token_ids = tuple(
        token_id
        for chunk in source_document.chunks
        for token_id in generator.tokenizer(
            chunk.text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0]
    )
    logical_token_ids = tuple(
        generator.tokenizer(
            build_prompt_parts(example).prefill_prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0]
    )
    assert cached_token_ids == logical_token_ids[: len(cached_token_ids)]
    assert source_document.chunks[-1].text.endswith("\n\n")

    entry = result.manifest.entries[0]
    handoff_path = (
        tmp_path
        / cache_method.value
        / "hotpotqa"
        / f"{entry.request_id}.handoff.json"
    )
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    assert len(handoff["handle"]["segments"]) == expected_segments


@pytest.mark.parametrize(
    ("cache_method", "segment_per_document"),
    [
        (CacheGenerationMethod.FULL_PREFIX_PREFILL, False),
        (CacheGenerationMethod.VANILLA_PREFILL, True),
    ],
)
@pytest.mark.parametrize("backend", ("vllm", "sglang"))
def test_generate_benchmark_handoffs_rejects_noncompositional_token_boundary(
    tmp_path,
    cache_method,
    segment_per_document,
    backend,
):
    input_path = tmp_path / f"{cache_method.value}.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=3)) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / cache_method.value
    vanilla = cache_method is CacheGenerationMethod.VANILLA_PREFILL

    with pytest.raises(
        ValueError,
        match="source tokens must compose to an exact leading prefix",
    ):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=output_dir,
            generator=(
                PreRopeCrossBoundaryMergingGenerator()
                if vanilla
                else CrossBoundaryMergingGenerator()
            ),
            layout=(
                tiny_pre_rope_layout() if vanilla else tiny_layout()
            ),
            backend=backend,
            cache_method=cache_method,
            segment_per_document=segment_per_document,
            align_bytes=1,
            require_artifact_contract=False,
        )
    assert not output_dir.exists()


def test_generate_benchmark_handoffs_supports_custom_unconstrained_topology(tmp_path):
    input_path = tmp_path / "custom.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=2)) + "\n",
        encoding="utf-8",
    )
    custom = MethodSpec(
        method="custom.paired_windows",
        display_name="Custom paired windows",
        arm_id=DOCUMENT_KV_CACHE_ARM,
        connector_mode=CACHET_CONNECTOR_MODE,
        pre_rope=False,
        selective_recompute=False,
        implemented=True,
        generator_factory="document_kv_cache.reference_method:build_generator",
        handoff_topology=HandoffTopologySpec(
            topology_id="custom.paired_windows",
            segment_per_document=None,
        ),
        description="Custom method owns its physical window topology.",
    )
    registry = default_method_registry().with_spec(custom)

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "custom-bundles",
        generator=StrictAlignedGenerator(tiny_layout()),
        layout=tiny_layout(),
        cache_method=custom.method_id,
        method_registry=registry,
        segment_per_document=True,
        align_bytes=1,
    )

    assert len(result.manifest.entries) == 1


def test_generate_benchmark_handoff_bundles_keeps_single_segment_by_default(tmp_path):
    input_path = tmp_path / "hotpot.jsonl"
    input_path.write_text(
        json.dumps(multi_document_record(document_count=3)) + "\n",
        encoding="utf-8",
    )

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=AlignedGenerator(),
        layout=tiny_layout(),
        align_bytes=1,
        require_artifact_contract=False,
    )

    entry = result.manifest.entries[0]
    handoff_path = tmp_path / "bundles" / "hotpotqa" / f"{entry.request_id}.handoff.json"
    handoff_record = json.loads(handoff_path.read_text(encoding="utf-8"))

    assert len(handoff_record["handle"]["segments"]) == 1


def test_generate_benchmark_handoff_bundles_records_runtime_prefix_tail(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    layout = KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=RuntimeTailGenerator(),
        layout=layout,
        align_bytes=1,
        require_artifact_contract=False,
    )

    source_document = benchmark_cache_source_document(load_benchmark_jsonl(input_path)[0])
    cache_prefix_text = source_document.chunks[0].text
    expected_tail_tokens = len(cache_prefix_text) % layout.block_size
    expected_tail = cache_prefix_text[-expected_tail_tokens:] if expected_tail_tokens else ""
    assert result.manifest.entries[0].runtime_prefix_text == expected_tail
    assert result.manifest.entries[0].prompt_text_mode == "runtime"

    enriched = enrich_benchmark_records_with_handoffs((record("bio-1"),), result.manifest)
    assert enriched[0]["kv_transfer_params"][DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM] == "runtime"
    assert enriched[0]["kv_transfer_params"][DOCUMENT_KV_RUNTIME_PREFIX_TEXT_PARAM] == expected_tail
    manifest_record = benchmark_handoff_manifest_to_record(result.manifest)
    assert manifest_record["entries"][0]["prompt_text_mode"] == "runtime"
    assert manifest_record["entries"][0]["runtime_prefix_text"] == expected_tail
    round_tripped = benchmark_handoff_manifest_from_record(manifest_record)
    assert round_tripped.entries[0].prompt_text_mode == "runtime"
    assert round_tripped.entries[0].runtime_prefix_text == expected_tail


def test_generate_benchmark_handoff_bundles_can_emit_sglang_records(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    layout = KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=AlignedGenerator(),
        layout=layout,
        backend="sglang",
        align_bytes=1,
        require_artifact_contract=False,
    )

    handoff_path = tmp_path / "bundles" / "biography" / f"{result.manifest.entries[0].request_id}.handoff.json"
    handoff_record = json.loads(handoff_path.read_text(encoding="utf-8"))
    assert handoff_record["backend"] == "sglang"
    assert handoff_record["connector_package"] == "sglang"


def test_generate_sglang_handoff_bundles_can_emit_hicache_page_keys(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "bundle-manifest.json"
    layout = tiny_layout()

    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=PageKeyGenerator(),
        layout=layout,
        backend="sglang",
        manifest_json=manifest_path,
        sglang_hicache_page_size=layout.block_size,
        align_bytes=1,
        require_artifact_contract=False,
    )

    example = load_benchmark_jsonl(input_path)[0]
    source_document = benchmark_cache_source_document(example)
    token_ids = PageKeyTokenizer()(
        source_document.chunks[0].text,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"][0]
    assert len(token_ids) % layout.block_size != 0
    full_page_token_ids = token_ids[: (len(token_ids) // layout.block_size) * layout.block_size]
    expected_page_keys = sglang_hicache_page_keys(
        full_page_token_ids,
        page_size=layout.block_size,
    )
    entry = result.manifest.entries[0]

    assert entry.sglang_hicache_page_keys == expected_page_keys
    persisted_entry = read_benchmark_handoff_manifest_json(manifest_path).entries[0]
    assert persisted_entry.sglang_hicache_page_keys == expected_page_keys

    output_path = tmp_path / "bio.enriched.jsonl"
    enrich_benchmark_jsonl_with_handoffs(input_path, manifest_path, output_path)
    enriched = load_benchmark_jsonl(output_path)[0]
    assert enriched.kv_transfer_params[DOCUMENT_KV_SGLANG_HICACHE_PAGE_KEYS_PARAM] == list(
        expected_page_keys
    )


def test_generate_sglang_handoff_page_keys_requires_tokenizer(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(TypeError, match="requires generator.tokenizer"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            backend="sglang",
            sglang_hicache_page_size=tiny_layout().block_size,
            align_bytes=1,
        )


def test_generate_sglang_handoff_page_keys_requires_layout_block_size(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must match layout.block_size"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=PageKeyGenerator(),
            layout=tiny_layout(),
            backend="sglang",
            sglang_hicache_page_size=4,
            align_bytes=1,
        )


def test_generate_sglang_handoff_page_keys_requires_sglang_backend(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="requires backend='sglang'"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=PageKeyGenerator(),
            layout=tiny_layout(),
            backend="vllm",
            sglang_hicache_page_size=tiny_layout().block_size,
            align_bytes=1,
        )


def test_generate_benchmark_handoff_bundles_rejects_duplicate_input_rows(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("bio-1")) + "\n" + json.dumps(record("bio-1")) + "\n",
        encoding="utf-8",
    )
    layout = KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )

    with pytest.raises(ValueError, match="Duplicate benchmark input rows for biography/bio-1"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=layout,
            align_bytes=1,
        )


def test_generate_benchmark_handoff_bundles_rejects_duplicate_handoff_paths_before_writes(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("bio-1")) + "\n" + json.dumps(record("bio-2")) + "\n",
        encoding="utf-8",
    )
    handoff_path = tmp_path / "same.handoff.json"

    with pytest.raises(ValueError, match="handoff_json for biography/bio-2 collides"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            handoff_json_template=str(handoff_path),
            align_bytes=1,
        )

    assert not handoff_path.exists()
    assert not (tmp_path / "bundles" / "cachet-benchmark.kvpack").exists()


def test_generate_benchmark_handoff_bundles_rejects_duplicate_payload_paths_before_writes(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(
        json.dumps(record("bio-1")) + "\n" + json.dumps(record("bio-2")) + "\n",
        encoding="utf-8",
    )
    payload_path = tmp_path / "same.kv"

    with pytest.raises(ValueError, match="payload_uri for biography/bio-2 collides"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            payload_uri_template=str(payload_path),
            align_bytes=1,
        )

    assert not payload_path.exists()
    assert not (tmp_path / "bundles" / "cachet-benchmark.kvpack").exists()


def test_generate_benchmark_handoff_bundles_rejects_handoff_payload_manifest_and_shard_collisions(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    collision_path = tmp_path / "collision"

    with pytest.raises(ValueError, match="payload_uri for biography/bio-1 collides with handoff_json"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            handoff_json_template=str(collision_path),
            payload_uri_template=str(collision_path),
            align_bytes=1,
        )
    with pytest.raises(ValueError, match="handoff_json for biography/bio-1 collides with manifest_json"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            manifest_json=collision_path,
            handoff_json_template=str(collision_path),
            align_bytes=1,
        )
    with pytest.raises(ValueError, match="handoff_json for biography/bio-1 collides with shard_uri"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            shard_uri=collision_path,
            handoff_json_template=str(collision_path),
            align_bytes=1,
        )
    with pytest.raises(ValueError, match="shard_uri collides with input_jsonl"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=tiny_layout(),
            shard_uri=input_path,
            align_bytes=1,
        )

    assert not collision_path.exists()


def test_generate_benchmark_handoff_bundles_requires_generator_and_matching_model(tmp_path):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    layout = KVLayout(
        model_id="qwen3:4b-instruct",
        lora_id="base",
        layout_version="toy-one-byte-v1",
        dtype="int8",
        num_layers=1,
        block_size=8,
        bytes_per_token=1,
    )

    with pytest.raises(TypeError, match="generator must implement KVChunkGenerator.generate"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=object(),
            layout=layout,
        )
    with pytest.raises(ValueError, match="model_id must match layout.model_id"):
        generate_benchmark_handoff_bundles(
            input_path,
            output_dir=tmp_path / "bundles",
            generator=AlignedGenerator(),
            layout=layout,
            model_id="other-model",
        )


def test_load_benchmark_kv_chunk_generator_accepts_zero_arg_factory(tmp_path, monkeypatch):
    write_generator_module(tmp_path, "fixture_generator")
    monkeypatch.syspath_prepend(str(tmp_path))

    generator = load_benchmark_kv_chunk_generator("fixture_generator:factory")

    assert generator.__class__.__name__ == "Generator"


def test_load_benchmark_kv_chunk_generator_accepts_generator_class(tmp_path, monkeypatch):
    write_generator_module(tmp_path, "fixture_generator_class")
    monkeypatch.syspath_prepend(str(tmp_path))

    generator = load_benchmark_kv_chunk_generator("fixture_generator_class:Generator")

    assert generator.__class__.__name__ == "Generator"


def test_bundle_main_writes_manifest_from_generator_factory(tmp_path, monkeypatch, capsys):
    write_generator_module(tmp_path, "cli_generator")
    monkeypatch.syspath_prepend(str(tmp_path))
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "handoffs.json"

    exit_code = public_benchmark_handoffs.bundle_main(
        [
            "--input-jsonl",
            str(input_path),
            "--output-dir",
            str(tmp_path / "bundles"),
            "--output-manifest-json",
            str(manifest_path),
            "--generator-factory",
            "cli_generator:factory",
            "--layout-version",
            "toy-one-byte-v1",
            "--dtype",
            "int8",
            "--num-layers",
            "1",
            "--block-size",
            "8",
            "--bytes-per-token",
            "1",
            "--align-bytes",
            "1",
            "--allow-uncontracted-artifact",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["ok"] is True
    assert output["entries"] == 1
    assert output["cache_refs"] == 1
    assert output["manifest_json"] == str(manifest_path)
    assert read_benchmark_handoff_manifest_json(manifest_path).entries[0].example_id == "bio-1"


def test_bundle_main_can_record_payload_chunk_checksums(tmp_path, monkeypatch, capsys):
    write_generator_module(tmp_path, "chunk_checksum_cli_generator")
    monkeypatch.syspath_prepend(str(tmp_path))
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "handoffs.json"

    exit_code = public_benchmark_handoffs.bundle_main(
        [
            "--input-jsonl",
            str(input_path),
            "--output-dir",
            str(tmp_path / "bundles"),
            "--output-manifest-json",
            str(manifest_path),
            "--generator-factory",
            "chunk_checksum_cli_generator:factory",
            "--layout-version",
            "toy-one-byte-v1",
            "--dtype",
            "int8",
            "--num-layers",
            "1",
            "--block-size",
            "8",
            "--bytes-per-token",
            "1",
            "--align-bytes",
            "1",
            "--allow-uncontracted-artifact",
            "--payload-chunk-checksums",
        ]
    )

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    (entry,) = read_benchmark_handoff_manifest_json(manifest_path).entries
    assert entry.handoff_json is not None
    handle = json.loads(local_path(entry.handoff_json).read_text(encoding="utf-8"))["handle"]
    assert entry.payload_uri is not None
    assert handle["payload_chunk_checksum"] == payload_chunk_checksum(
        local_path(entry.payload_uri).read_bytes(),
        total_tokens=handle["total_tokens"],
        num_layers=1,
        bytes_per_token=1,
        chunk_digest="blake3",
    ).to_record()


def test_bundle_main_can_write_sglang_hicache_page_keys(tmp_path, monkeypatch, capsys):
    write_page_key_generator_module(tmp_path, "page_key_cli_generator")
    monkeypatch.syspath_prepend(str(tmp_path))
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "handoffs.json"

    exit_code = public_benchmark_handoffs.bundle_main(
        [
            "--input-jsonl",
            str(input_path),
            "--output-dir",
            str(tmp_path / "bundles"),
            "--output-manifest-json",
            str(manifest_path),
            "--generator-factory",
            "page_key_cli_generator:factory",
            "--backend",
            "sglang",
            "--layout-version",
            "toy-one-byte-v1",
            "--dtype",
            "int8",
            "--num-layers",
            "1",
            "--block-size",
            "8",
            "--bytes-per-token",
            "1",
            "--sglang-hicache-page-size",
            "8",
            "--align-bytes",
            "1",
            "--allow-uncontracted-artifact",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    entry = read_benchmark_handoff_manifest_json(manifest_path).entries[0]

    assert exit_code == 0
    assert output["ok"] is True
    assert len(entry.sglang_hicache_page_keys) > 0
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["entries"][0][
        "sglang_hicache_page_keys"
    ] == list(entry.sglang_hicache_page_keys)


def test_bundle_main_defaults_to_builtin_model_profile_layout(tmp_path, monkeypatch, capsys):
    write_profile_generator_module(tmp_path, "profile_cli_generator")
    monkeypatch.syspath_prepend(str(tmp_path))
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "handoffs.json"

    exit_code = public_benchmark_handoffs.bundle_main(
        [
            "--input-jsonl",
            str(input_path),
            "--output-dir",
            str(tmp_path / "bundles"),
            "--output-manifest-json",
            str(manifest_path),
            "--generator-factory",
            "profile_cli_generator:factory",
            "--align-bytes",
            "1",
            "--allow-uncontracted-artifact",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    entry = read_benchmark_handoff_manifest_json(manifest_path).entries[0]
    handoff_path = tmp_path / "bundles" / "biography" / f"{entry.request_id}.handoff.json"
    handoff_record = json.loads(handoff_path.read_text(encoding="utf-8"))
    expected_layout = layout_for_model("qwen3:4b-instruct")

    assert exit_code == 0
    assert output["ok"] is True
    assert handoff_record["handle"]["layout"]["layout_version"] == expected_layout.layout_version
    assert handoff_record["handle"]["layout"]["num_layers"] == expected_layout.num_layers
    assert handoff_record["handle"]["layout"]["num_query_heads"] == expected_layout.num_query_heads
    assert handoff_record["handle"]["layout"]["num_kv_heads"] == expected_layout.num_kv_heads
    assert handoff_record["handle"]["layout"]["bytes_per_token"] == expected_layout.bytes_per_token
    assert handoff_record["handle"]["layout"]["storage_layout"] == "shared_key_value"
    assert handoff_record["handle"]["total_tokens"] == 1
    assert handoff_record["handle"]["total_bytes"] == expected_layout.bytes_per_token


def test_bundle_main_rejects_layer_major_payload_axis_order(
    tmp_path,
    monkeypatch,
    capsys,
):
    write_generator_module(tmp_path, "axis_cli_generator")
    monkeypatch.syspath_prepend(str(tmp_path))
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")
    manifest_path = tmp_path / "handoffs.json"

    exit_code = public_benchmark_handoffs.bundle_main(
        [
            "--input-jsonl",
            str(input_path),
            "--output-dir",
            str(tmp_path / "bundles"),
            "--output-manifest-json",
            str(manifest_path),
            "--generator-factory",
            "axis_cli_generator:factory",
            "--layout-version",
            "toy-one-byte-v1",
            "--dtype",
            "int8",
            "--num-layers",
            "1",
            "--block-size",
            "8",
            "--bytes-per-token",
            "1",
            "--payload-axis-order",
            "layer_major",
            "--align-bytes",
            "1",
            "--allow-uncontracted-artifact",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert output["ok"] is False
    assert "payload axis order 'layer_major'" in output["error"]
    assert not manifest_path.exists()


def test_bundle_main_rejects_partial_manual_layout(tmp_path, monkeypatch, capsys):
    write_generator_module(tmp_path, "partial_cli_generator")
    monkeypatch.syspath_prepend(str(tmp_path))
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    exit_code = public_benchmark_handoffs.bundle_main(
        [
            "--input-jsonl",
            str(input_path),
            "--output-dir",
            str(tmp_path / "bundles"),
            "--output-manifest-json",
            str(tmp_path / "handoffs.json"),
            "--generator-factory",
            "partial_cli_generator:factory",
            "--num-layers",
            "1",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert output["error_type"] == "ValueError"
    assert "Manual benchmark layout requires" in output["error"]


@pytest.mark.parametrize(
    ("template", "error"),
    (
        ("{dataset[0]}/{example_id}.handoff.json", "supports only"),
        ("{dataset.__class__}/{example_id}.handoff.json", "supports only"),
        ("{dataset!r}/{example_id}.handoff.json", "plain"),
        ("{dataset:>10}/{example_id}.handoff.json", "plain"),
    ),
)
def test_build_manifest_from_jsonl_rejects_non_plain_template_fields(tmp_path, template, error):
    input_path = tmp_path / "bio.jsonl"
    input_path.write_text(json.dumps(record("bio-1")) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        build_benchmark_handoff_manifest_from_jsonl(
            input_path,
            handoff_json_template=template,
        )


def test_benchmark_handoff_manifest_record_is_stable():
    handoff_record = inline_handoff_record(request_id="cachet-bio-1")
    handoffs = manifest(
        BenchmarkHandoffEntry(
            dataset="biography",
            example_id="bio-1",
            request_id="cachet-bio-1",
            handoff_record=handoff_record,
        )
    )

    assert benchmark_handoff_manifest_to_record(handoffs) == {
        "record_type": BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE,
        "schema_version": BENCHMARK_HANDOFF_MANIFEST_SCHEMA_VERSION,
        "entries": [
            {
                "dataset": "biography",
                "example_id": "bio-1",
                "request_id": "cachet-bio-1",
                "handoff_record": handoff_record,
            }
        ],
    }


@pytest.mark.parametrize("schema_version", [1, 2])
def test_benchmark_handoff_manifest_rejects_earlier_schema_versions(schema_version):
    with pytest.raises(ValueError, match="schema_version must be 3"):
        benchmark_handoff_manifest_from_record(
            {
                "record_type": BENCHMARK_HANDOFF_MANIFEST_RECORD_TYPE,
                "schema_version": schema_version,
                "entries": [
                    {
                        "dataset": "biography",
                        "example_id": "bio-1",
                        "request_id": "cachet-bio-1",
                        "handoff_json": "/Volumes/catalog/schema/volume/cachet/cachet-bio-1.handoff.json",
                    }
                ],
            }
        )


def test_enrich_records_rejects_duplicate_manifest_entries():
    with pytest.raises(ValueError, match="Duplicate handoff manifest entries for biography/bio-1"):
        manifest(entry(), entry())


def test_manifest_entry_rejects_runtime_unreadable_payload_uri():
    with pytest.raises(ValueError, match="payload_uri: payload_uri must be an absolute path"):
        BenchmarkHandoffEntry(
            dataset="biography",
            example_id="bio-1",
            request_id="cachet-bio-1",
            handoff_json="/Volumes/catalog/schema/volume/cachet/cachet-bio-1.handoff.json",
            payload_uri="not-a-uri-or-absolute-path",
        )


def test_enrich_records_rejects_duplicate_input_rows():
    with pytest.raises(ValueError, match="Duplicate benchmark input rows for biography/bio-1"):
        enrich_benchmark_records_with_handoffs(
            [record("bio-1"), record("bio-1")],
            manifest(entry("bio-1")),
        )


def test_enrich_records_rejects_missing_manifest_entries_by_default():
    with pytest.raises(ValueError, match="Missing handoff manifest entries for biography/bio-2"):
        enrich_benchmark_records_with_handoffs(
            [record("bio-1"), record("bio-2")],
            manifest(entry("bio-1")),
        )


def test_enrich_records_rejects_unmatched_manifest_entries_by_default():
    with pytest.raises(ValueError, match="Unmatched handoff manifest entries for biography/bio-2"):
        enrich_benchmark_records_with_handoffs(
            [record("bio-1")],
            manifest(entry("bio-1"), entry("bio-2", request_id="cachet-bio-2")),
            allow_missing=True,
        )


def test_enrich_records_rejects_existing_kv_transfer_params_without_overwrite():
    existing = {
        DOCUMENT_KV_REQUEST_ID_PARAM: "existing",
        DOCUMENT_KV_HANDOFF_JSON_PARAM: "/tmp/existing.handoff.json",
    }

    with pytest.raises(ValueError, match="already has kv_transfer_params"):
        enrich_benchmark_records_with_handoffs(
            [record(kv_transfer_params=existing)],
            manifest(entry()),
        )


def test_enrich_records_overwrites_existing_kv_transfer_params_when_requested():
    existing = {
        DOCUMENT_KV_REQUEST_ID_PARAM: "existing",
        DOCUMENT_KV_HANDOFF_JSON_PARAM: "/tmp/existing.handoff.json",
    }

    enriched = enrich_benchmark_records_with_handoffs(
        [record(kv_transfer_params=existing)],
        manifest(entry()),
        overwrite=True,
    )

    assert enriched[0]["kv_transfer_params"][DOCUMENT_KV_REQUEST_ID_PARAM] == "cachet-bio-1"


def test_enrich_records_merges_handoffs_for_distinct_cache_arms():
    first = enrich_benchmark_records_with_handoffs(
        [record()],
        manifest(entry(request_id="cachet-vanilla")),
        arm_id="document_kv_cache:vanilla_prefill",
    )
    enriched = enrich_benchmark_records_with_handoffs(
        first,
        manifest(entry(request_id="cachet-reference")),
        arm_id="document_kv_cache:cpu_reference",
    )

    assert "kv_transfer_params" not in enriched[0]
    arm_params = enriched[0]["arm_kv_transfer_params"]
    assert set(arm_params) == {
        "document_kv_cache:vanilla_prefill",
        "document_kv_cache:cpu_reference",
    }
    assert (
        arm_params["document_kv_cache:vanilla_prefill"][DOCUMENT_KV_REQUEST_ID_PARAM]
        == "cachet-vanilla"
    )
    assert (
        arm_params["document_kv_cache:cpu_reference"][DOCUMENT_KV_REQUEST_ID_PARAM]
        == "cachet-reference"
    )

    with pytest.raises(ValueError, match="already has arm_kv_transfer_params"):
        enrich_benchmark_records_with_handoffs(
            enriched,
            manifest(entry()),
            arm_id="document_kv_cache:vanilla_prefill",
        )


def test_sequential_arm_enrichment_write_reload_preserves_all_arms(tmp_path):
    input_path = tmp_path / "input.jsonl"
    first_manifest = tmp_path / "first.manifest.json"
    second_manifest = tmp_path / "second.manifest.json"
    intermediate = tmp_path / "intermediate.jsonl"
    output = tmp_path / "output.jsonl"
    input_path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    first_manifest.write_text(
        json.dumps(
            benchmark_handoff_manifest_to_record(
                manifest(entry(request_id="cachet-vanilla"))
            )
        ),
        encoding="utf-8",
    )
    second_manifest.write_text(
        json.dumps(
            benchmark_handoff_manifest_to_record(
                manifest(entry(request_id="cachet-reference"))
            )
        ),
        encoding="utf-8",
    )

    enrich_benchmark_jsonl_with_handoffs(
        input_path,
        first_manifest,
        intermediate,
        arm_id="document_kv_cache:vanilla_prefill",
    )
    enrich_benchmark_jsonl_with_handoffs(
        intermediate,
        second_manifest,
        output,
        arm_id="document_kv_cache:cpu_reference",
    )

    written = json.loads(output.read_text(encoding="utf-8"))
    assert set(written["arm_kv_transfer_params"]) == {
        "document_kv_cache:vanilla_prefill",
        "document_kv_cache:cpu_reference",
    }
    loaded = load_benchmark_jsonl(output)
    assert set(loaded[0].arm_kv_transfer_params) == set(
        written["arm_kv_transfer_params"]
    )


def test_inline_handoff_record_must_match_manifest_request_id():
    with pytest.raises(ValueError, match="handoff_record.request_id must match request_id"):
        BenchmarkHandoffEntry(
            dataset="biography",
            example_id="bio-1",
            request_id="cachet-bio-1",
            handoff_record=inline_handoff_record(request_id="different"),
        )


def test_inline_handoff_record_rejects_runtime_unreadable_embedded_payload_uri():
    with pytest.raises(ValueError, match="handoff_record.payload_source.uri"):
        BenchmarkHandoffEntry(
            dataset="biography",
            example_id="bio-1",
            request_id="cachet-bio-1",
            handoff_record=inline_handoff_record(
                request_id="cachet-bio-1",
                payload_uri="s3://bucket/cachet-bio-1.kv",
            ),
        )


def test_inline_handoff_record_accepts_runtime_readable_payload_override():
    handoff_record = inline_handoff_record(
        request_id="cachet-bio-1",
        payload_uri="s3://bucket/cachet-bio-1.kv",
    )

    entry = BenchmarkHandoffEntry(
        dataset="biography",
        example_id="bio-1",
        request_id="cachet-bio-1",
        handoff_record=handoff_record,
        payload_uri="disk:/tmp/cachet-bio-1.kv",
    )

    assert entry.kv_transfer_params()[DOCUMENT_KV_PAYLOAD_URI_PARAM] == "disk:/tmp/cachet-bio-1.kv"


def test_inline_handoff_entry_builds_kv_transfer_params():
    handoff_record = inline_handoff_record(request_id="cachet-bio-1")
    enriched = enrich_benchmark_records_with_handoffs(
        [record()],
        manifest(
            BenchmarkHandoffEntry(
                dataset="biography",
                example_id="bio-1",
                request_id="cachet-bio-1",
                handoff_record=handoff_record,
            )
        ),
    )

    assert enriched[0]["kv_transfer_params"] == {
        DOCUMENT_KV_REQUEST_ID_PARAM: "cachet-bio-1",
        DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM: "logical",
        DOCUMENT_KV_HANDOFF_RECORD_PARAM: handoff_record,
    }


def test_main_writes_enriched_jsonl(tmp_path, capsys):
    input_path = tmp_path / "bio.jsonl"
    manifest_path = tmp_path / "handoffs.json"
    output_path = tmp_path / "bio.enriched.jsonl"
    input_path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    manifest_path.write_text(
        json.dumps(benchmark_handoff_manifest_to_record(manifest(entry()))),
        encoding="utf-8",
    )

    exit_code = public_benchmark_handoffs.main(
        [
            "--input-jsonl",
            str(input_path),
            "--manifest-json",
            str(manifest_path),
            "--output-jsonl",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "records": 1}
    assert load_benchmark_jsonl(output_path, dataset="biography", require_dataset=True)


def test_manifest_main_writes_manifest_json(tmp_path, capsys):
    input_path = tmp_path / "bio.jsonl"
    output_path = tmp_path / "handoffs.json"
    handoff_path = tmp_path / "handoffs" / "biography" / "bio-1.handoff.json"
    input_path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    write_handoff_json(handoff_path)

    exit_code = public_benchmark_handoffs.manifest_main(
        [
            "--input-jsonl",
            str(input_path),
            "--handoff-json-template",
            str(tmp_path / "handoffs" / "{dataset}" / "{example_id}.handoff.json"),
            "--expected-backend",
            "vllm",
            "--output-json",
            str(output_path),
        ]
    )

    handoffs = read_benchmark_handoff_manifest_json(output_path)

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "entries": 1}
    assert handoffs.entries[0].handoff_json == str(handoff_path)
