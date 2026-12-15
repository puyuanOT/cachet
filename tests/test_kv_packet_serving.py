from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from document_kv_cache.artifact_identity import TokenContract
from document_kv_cache.benchmark_handoffs import (
    benchmark_handoff_manifest_from_record,
    benchmark_handoff_manifest_to_record,
    enrich_benchmark_records_with_handoffs,
    generate_benchmark_handoff_bundles,
)
from document_kv_cache.benchmark_runner import (
    BenchmarkEngineRequest,
    BenchmarkGeneration,
    load_benchmark_jsonl,
    run_benchmark_suite,
)
from document_kv_cache.benchmarks import (
    DOCUMENT_KV_CACHE_METHOD_PARAM,
    DOCUMENT_KV_DOCUMENT_WRAP_PARAM,
    BenchmarkDocumentWrap,
    BenchmarkSuite,
    baseline_prefill_arm,
    benchmark_cache_prefix_segments,
    benchmark_served_prompt,
    method_benchmark_arm,
)
from document_kv_cache.openai_compatible import OpenAICompatibleCompletionEngine, OpenAICompatibleEngineConfig
from document_kv_cache.quality_v2 import quality_v2_scorer_registry
from document_kv_cache.engine_adapters import ServingBackend, read_engine_adapter_request_json
from document_kv_cache.engine_protocol import KVKeyPositionEncoding, KVLayout, KVStorageLayout
from document_kv_cache.kv_packet import (
    KVPacketAdapter,
    KVPacketChunkGenerator,
    compute_document_kv,
    kv_packet_adapter_digest,
)
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.rope import apply_rope_to_keys
from document_kv_cache.transformers_generator import TransformersKVChunkGenerator
from vllm_kv_injection.vllm_dynamic_connector import DocumentKVConnector
from vllm_kv_injection.vllm_native_provider import (
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DocumentKVNativeProvider,
    build_document_kv_provider,
)

torch = pytest.importorskip("torch")

ROPE_THETA = 1_000_000.0
HEAD_DIM = 4
HIDDEN = 6
LAYERS = 2
BLOCK_SIZE = 16
PLACEHOLDER = "<P>"
PLACEHOLDER_ID = 31
HEADER, TRAILER = 3, 2


class PlaceholderTokenizer:
    """Character tokenizer that keeps ``<P>`` as one token, like Qwen3's ``<|fim_pad|>``."""

    def ids(self, text: str) -> list[int]:
        ids: list[int] = []
        index = 0
        while index < len(text):
            if text.startswith(PLACEHOLDER, index):
                ids.append(PLACEHOLDER_ID)
                index += len(PLACEHOLDER)
            else:
                ids.append(ord(text[index]) % 29 + 1)
                index += 1
        return ids

    def __call__(self, text: str, *, return_tensors: str, add_special_tokens: bool):
        ids = self.ids(text)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def decode(self, ids, **_kwargs) -> str:
        return "".join(PLACEHOLDER if token == PLACEHOLDER_ID else "?" for token in ids)


def _rotated(key, start: int = 0):
    positions = torch.arange(start, start + key.shape[2])
    token_major = key[0].transpose(0, 1)
    return (
        apply_rope_to_keys(token_major, positions, rope_theta=ROPE_THETA, rotary_dim=HEAD_DIM)
        .transpose(0, 1)
        .unsqueeze(0)
    )


@pytest.fixture
def model(monkeypatch):
    module = ModuleType("tests_kv_packet_serving_fake_qwen")

    def apply_rotary_pos_emb(query, key, *_args, **_kwargs):
        return query, _rotated(key)

    module.apply_rotary_pos_emb = apply_rotary_pos_emb
    monkeypatch.setitem(sys.modules, module.__name__, module)
    seeds = torch.Generator().manual_seed(0)

    class QwenLikeModel:
        config = SimpleNamespace(rope_theta=ROPE_THETA, head_dim=HEAD_DIM)

        def __init__(self) -> None:
            self.embedding = torch.nn.Embedding(32, HIDDEN)
            self.key_projections = [torch.randn(HIDDEN, HEAD_DIM, generator=seeds) for _ in range(LAYERS)]

        def get_input_embeddings(self):
            return self.embedding

        def parameters(self):
            return self.embedding.parameters()

        def __call__(self, *, inputs_embeds, position_ids, attention_mask, use_cache):
            layers = []
            for projection in self.key_projections:
                pre_key = (inputs_embeds @ projection).unsqueeze(1)
                _, post_key = module.apply_rotary_pos_emb(torch.zeros_like(pre_key), pre_key)
                layers.append((post_key, pre_key + 100.0))
            return SimpleNamespace(past_key_values=tuple(layers))

    QwenLikeModel.__module__ = module.__name__
    return QwenLikeModel()


def _layout() -> KVLayout:
    stride = HEAD_DIM * 4
    return KVLayout(
        model_id="tiny-model",
        lora_id="base",
        layout_version="tiny-v1",
        dtype="float32",
        num_layers=LAYERS,
        block_size=BLOCK_SIZE,
        bytes_per_token=LAYERS * stride * 2,
        num_query_heads=1,
        num_kv_heads=1,
        head_size=HEAD_DIM,
        kv_stride_bytes=stride,
        shares_kv_storage=False,
        storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE,
        payload_axis_order="token_major",
        pre_rope=True,
        rope_theta=ROPE_THETA,
        rope_rotary_dim=HEAD_DIM,
        key_position_encoding=KVKeyPositionEncoding.PRE_ROPE,
    )


def _generator(model) -> KVPacketChunkGenerator:
    header = torch.randn(HEADER, HIDDEN, generator=torch.Generator().manual_seed(1))
    trailer = torch.randn(TRAILER, HIDDEN, generator=torch.Generator().manual_seed(2))
    adapter = KVPacketAdapter(header=header, trailer=trailer, sha256=kv_packet_adapter_digest(header, trailer))
    base = TransformersKVChunkGenerator(
        model=model,
        tokenizer=PlaceholderTokenizer(),
        layout=_layout(),
        model_id="tiny-model",
        pre_rope=True,
    )
    return KVPacketChunkGenerator(base, adapter, adapter_source="test-adapter.pt", placeholder=PLACEHOLDER)


def _hotpot_record(document_count: int = 3) -> dict[str, object]:
    return {
        "dataset": "hotpotqa",
        "example_id": "multi-1",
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


def _generate_handoff(tmp_path, generator, *, document_count: int = 3, backend=ServingBackend.VLLM):
    input_path = tmp_path / "hotpot.jsonl"
    input_path.write_text(json.dumps(_hotpot_record(document_count)) + "\n", encoding="utf-8")
    result = generate_benchmark_handoff_bundles(
        input_path,
        output_dir=tmp_path / "bundles",
        generator=generator,
        layout=_layout(),
        backend=backend,
        cache_method=CacheGenerationMethod.KV_PACKET,
        segment_per_document=True,
        align_bytes=1,
    )
    example = load_benchmark_jsonl(input_path)[0]
    return result, example


def test_kv_packet_segments_are_a_preamble_and_wrapped_documents(tmp_path, model):
    generator = _generator(model)
    example = load_benchmark_jsonl_from_record(tmp_path, _hotpot_record())

    segments = benchmark_cache_prefix_segments(example, wrap_document=generator.wrap_text)
    vanilla = benchmark_cache_prefix_segments(example)

    assert [chunk_id for chunk_id, _ in segments] == ["cache_prefix-preamble", "cache_prefix-0", "cache_prefix-1", "cache_prefix-2"]
    preamble = segments[0][1]
    assert vanilla[0][1] == preamble + segments[1][1][len(PLACEHOLDER) * HEADER : -len(PLACEHOLDER) * TRAILER]
    for (_, wrapped), (_, plain) in zip(segments[2:], vanilla[1:], strict=True):
        assert wrapped == PLACEHOLDER * HEADER + plain + PLACEHOLDER * TRAILER
    served = benchmark_served_prompt(example, wrap_document=generator.wrap_text)
    assert served.startswith("".join(text for _, text in segments))
    assert served.count(PLACEHOLDER) == 3 * (HEADER + TRAILER)


def test_kv_packet_handoff_covers_every_slot_with_token_contracts(tmp_path, model):
    generator = _generator(model)

    result, example = _generate_handoff(tmp_path, generator)

    entry = result.manifest.entries[0]
    assert entry.cache_method == "kv_packet"
    assert entry.runtime_prefix_text == ""
    record = read_engine_adapter_request_json(entry.handoff_json, expected_backend=ServingBackend.VLLM)
    handle_segments = record["handle"]["segments"]
    assert len(handle_segments) == 4
    served_ids = PlaceholderTokenizer().ids(benchmark_served_prompt(example, wrap_document=generator.wrap_text))
    cursor = 0
    for segment in handle_segments:
        contract = TokenContract.from_record(segment["token_contract"])
        assert segment["token_start"] == cursor
        assert contract.verifies(served_ids[cursor : cursor + segment["token_count"]])
        cursor += segment["token_count"]
    assert cursor < len(served_ids)
    assert served_ids[:cursor].count(PLACEHOLDER_ID) == 3 * (HEADER + TRAILER)
    assert record["reuse_plan"]["prefix_coverage"] == "complete"
    identity = result.cache_generation.artifact_identity
    assert identity is not None and identity.adapter == generator.adapter_identity


def test_kv_packet_handoffs_reject_sglang_and_unwrapping_generators(tmp_path, model):
    generator = _generator(model)
    with pytest.raises(ValueError, match="prefix coverage 'complete'"):
        _generate_handoff(tmp_path, generator, backend=ServingBackend.SGLANG)

    with pytest.raises(TypeError, match="wrap_text"):
        _generate_handoff(tmp_path, generator._base)


class _RecordingEngine:
    def __init__(self) -> None:
        self.requests: list[BenchmarkEngineRequest] = []

    def generate(self, request: BenchmarkEngineRequest) -> BenchmarkGeneration:
        self.requests.append(request)
        return BenchmarkGeneration(
            output_text="<final_answer>Ada Lovelace</final_answer>",
            prompt_tokens=1,
            completion_tokens=1,
            ttft_seconds=0.1,
            time_to_completion_seconds=0.2,
        )


def _served_requests(tmp_path, model):
    generator = _generator(model)
    result, _ = _generate_handoff(tmp_path, generator)
    (row,) = enrich_benchmark_records_with_handoffs([_hotpot_record()], result.manifest)
    example = load_benchmark_jsonl_from_record(tmp_path, row)
    baseline, kv_packet = baseline_prefill_arm(), method_benchmark_arm("kv_packet", arm_id="kv_packet")
    engine = _RecordingEngine()
    run = run_benchmark_suite(
        BenchmarkSuite(suite_id="kv-packet-prompt", examples=(example,)),
        {baseline.arm_id: engine, kv_packet.arm_id: engine},
        arms=(baseline, kv_packet),
    )
    requests = {request.arm.arm_id: request for request in engine.requests}
    return generator, result, example, run, requests


def test_kv_packet_handoffs_record_the_wrap_their_served_prompt_needs(tmp_path, model):
    generator = _generator(model)

    result, _ = _generate_handoff(tmp_path, generator)

    entry = result.manifest.entries[0]
    wrap = BenchmarkDocumentWrap(placeholder=PLACEHOLDER, header_slots=HEADER, trailer_slots=TRAILER)
    assert entry.document_wrap == wrap
    assert entry.kv_transfer_params()[DOCUMENT_KV_DOCUMENT_WRAP_PARAM] == wrap.to_record()
    assert benchmark_handoff_manifest_from_record(benchmark_handoff_manifest_to_record(result.manifest)) == result.manifest
    with pytest.raises(ValueError, match="exactly placeholder, header_slots, and trailer_slots"):
        BenchmarkDocumentWrap.from_record({**wrap.to_record(), "extra": 1})
    with pytest.raises(ValueError, match="at least one slot"):
        BenchmarkDocumentWrap(placeholder=PLACEHOLDER, header_slots=0, trailer_slots=0)


def test_kv_packet_arm_posts_the_wrapped_prompt_and_pairs_on_the_logical_one(tmp_path, model):
    generator, _, example, run, requests = _served_requests(tmp_path, model)

    scorer = quality_v2_scorer_registry().get("hotpotqa")
    baseline, kv_packet = requests["baseline_prefill"], requests["kv_packet"]
    assert baseline.physical_prompt_text is None
    assert baseline.served_prompt_text == baseline.logical_prompt_text
    assert kv_packet.logical_prompt_text == baseline.logical_prompt_text
    assert kv_packet.served_prompt_text == benchmark_served_prompt(
        example, scorer=scorer, wrap_document=generator.wrap_text
    )
    assert kv_packet.physical_prompt_added_tokens == 3 * (HEADER + TRAILER)
    digests = {
        measurement.arm_id: measurement.metadata["logical_prompt_sha256"] for measurement in run.measurements
    }
    assert digests["kv_packet"] == digests["baseline_prefill"]


def test_kv_packet_arm_refuses_handoffs_without_their_wrap(tmp_path, model):
    generator = _generator(model)
    result, _ = _generate_handoff(tmp_path, generator)
    (row,) = enrich_benchmark_records_with_handoffs([_hotpot_record()], result.manifest)
    params = {key: value for key, value in row["kv_transfer_params"].items() if key != DOCUMENT_KV_DOCUMENT_WRAP_PARAM}
    example = load_benchmark_jsonl_from_record(tmp_path, {**row, "kv_transfer_params": params})
    assert params[DOCUMENT_KV_CACHE_METHOD_PARAM] == "kv_packet"
    arm = method_benchmark_arm("kv_packet", arm_id="kv_packet")

    with pytest.raises(ValueError, match="wraps each document, but hotpotqa:multi-1 has no document_kv.document_wrap"):
        run_benchmark_suite(
            BenchmarkSuite(suite_id="kv-packet-prompt", examples=(example,)),
            {arm.arm_id: _RecordingEngine()},
            arms=(arm,),
        )


def test_openai_engine_posts_the_wrapped_prompt_and_counts_logical_tokens_without_slots(tmp_path, model):
    _, _, _, _, requests = _served_requests(tmp_path, model)
    request = requests["kv_packet"]
    engine = OpenAICompatibleCompletionEngine(
        OpenAICompatibleEngineConfig(base_url="http://localhost:8000", prompt_token_accounting="server_usage")
    )

    assert engine._payload(request)["prompt"] == request.served_prompt_text
    tokens, source, metadata = engine._prompt_token_count(request, {"prompt_tokens": 500})
    assert (tokens, source) == (500, "server_usage")
    assert metadata["logical_prompt_tokens"] == str(500 - 3 * (HEADER + TRAILER))
    assert metadata["runtime_prompt_tokens"] == "500"
    assert metadata["physical_prompt_added_tokens"] == str(3 * (HEADER + TRAILER))


def load_benchmark_jsonl_from_record(tmp_path, record):
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return load_benchmark_jsonl(path)[0]


class _Blocks:
    def __init__(self, block_ids: list[int]) -> None:
        self.block_ids = block_ids

    def get_block_ids(self):
        return (self.block_ids,)


def _scheduler_output(request_id: str, block_ids: list[int]):
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=request_id, block_ids=(block_ids,))],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
    )


def _slot(layer, block_id: int, offset: int):
    return layer[block_id, :, offset, :HEAD_DIM], layer[block_id, :, offset, HEAD_DIM:]


class _Served:
    """A generated KV Packet handoff plus the vLLM request that serves it."""

    def __init__(self, tmp_path, model, *, suffix_ids: tuple[int, ...] = ()) -> None:
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.generator = _generator(model)
        result, self.example = _generate_handoff(tmp_path, self.generator)
        self.entry = result.manifest.entries[0]
        self.served_ids = PlaceholderTokenizer().ids(
            benchmark_served_prompt(self.example, wrap_document=self.generator.wrap_text)
        )
        record = read_engine_adapter_request_json(self.entry.handoff_json, expected_backend=ServingBackend.VLLM)
        self.segments = record["handle"]["segments"]
        self.total = sum(segment["token_count"] for segment in self.segments)
        prompt = [*self.served_ids, *suffix_ids]
        self.request = SimpleNamespace(
            request_id=self.entry.request_id,
            num_tokens=len(prompt),
            prompt_token_ids=prompt,
            kv_transfer_params={DOCUMENT_KV_HANDOFF_JSON_PARAM: self.entry.handoff_json},
        )
        block_count = -(-self.total // BLOCK_SIZE)
        self.block_ids = list(range(3, 3 + block_count))
        self.layers = {
            f"model.layers.{index}.self_attn.attn": torch.zeros((3 + block_count + 2, 1, BLOCK_SIZE, 2 * HEAD_DIM))
            for index in range(LAYERS)
        }

    def load(self, connector: DocumentKVConnector, *, computed: int = 0) -> object:
        assert connector.get_num_new_matched_tokens(self.request, computed) == (self.total - computed, False)
        connector.update_state_after_alloc(self.request, _Blocks(self.block_ids), self.total - computed)
        meta = connector.build_connector_meta(_scheduler_output(self.request.request_id, self.block_ids))
        connector.register_kv_caches(self.layers)
        connector.bind_connector_metadata(meta)
        connector.start_load_kv(SimpleNamespace())
        return meta

    def expected_slots(self, model):
        """Each segment's KV computed alone, keys rotated to their absolute positions."""

        tokenizer = PlaceholderTokenizer()
        keys: list[list[object]] = [[] for _ in range(LAYERS)]
        values: list[list[object]] = [[] for _ in range(LAYERS)]
        start = 0
        for segment in benchmark_cache_prefix_segments(self.example, wrap_document=self.generator.wrap_text):
            document_ids, wrapped = self.generator.document_token_ids(tokenizer.ids(segment[1]))
            kv = compute_document_kv(
                model,
                torch.tensor(document_ids),
                adapter=self.generator.adapter if wrapped else None,
            )
            for layer, (key, value) in enumerate(zip(kv.keys_at(start), kv.values, strict=True)):
                keys[layer].append(key[0])
                values[layer].append(value[0])
            start += kv.slot_count
        assert start == self.total
        return [torch.cat(layer) for layer in keys], [torch.cat(layer) for layer in values]


def test_vllm_injects_every_kv_packet_slot_through_the_partial_final_block(tmp_path, model):
    served = _Served(tmp_path, model)
    assert served.total % BLOCK_SIZE != 0
    assert served.served_ids[served.total - TRAILER : served.total] == [PLACEHOLDER_ID] * TRAILER
    connector = DocumentKVConnector(provider=DocumentKVNativeProvider())

    served.load(connector)

    expected_keys, expected_values = served.expected_slots(model)
    for layer_index, layer in enumerate(served.layers.values()):
        for position in range(served.total):
            key, value = _slot(layer, served.block_ids[position // BLOCK_SIZE], position % BLOCK_SIZE)
            assert torch.allclose(key[0], expected_keys[layer_index][position], atol=1e-5), position
            assert torch.equal(value[0], expected_values[layer_index][position]), position
        tail_block = served.block_ids[-1]
        assert not layer[tail_block, :, served.total % BLOCK_SIZE :].any()


def test_vllm_rejects_kv_packet_requests_that_vllm_would_have_to_compute(tmp_path, model, monkeypatch):
    served = _Served(tmp_path / "suffix", model, suffix_ids=(PLACEHOLDER_ID,))
    with pytest.raises(ValueError, match="placeholder after the cached prefix"):
        DocumentKVConnector(provider=DocumentKVNativeProvider()).get_num_new_matched_tokens(served.request, 0)

    served = _Served(tmp_path / "guards", model)
    with pytest.raises(ValueError, match="kv_load_failure_policy='fail'"):
        DocumentKVNativeProvider(kv_load_failure_policy="recompute").get_num_new_matched_tokens(served.request, 0)
    with pytest.raises(ValueError, match="block-aligned local prefix"):
        DocumentKVNativeProvider().get_num_new_matched_tokens(served.request, 3)
    provider = DocumentKVNativeProvider()
    assert provider.get_num_new_matched_tokens(served.request, BLOCK_SIZE) == (served.total - BLOCK_SIZE, False)
    with pytest.raises(ValueError, match="through its last slot"):
        provider.update_state_after_alloc(served.request, _Blocks(served.block_ids), served.total - BLOCK_SIZE - 1)
    monkeypatch.setenv("DOCUMENT_KV_PARTIAL_LOAD_FRACTION", "0.5")
    with pytest.raises(ValueError, match="DOCUMENT_KV_PARTIAL_LOAD_FRACTION=1"):
        DocumentKVNativeProvider().get_num_new_matched_tokens(served.request, 0)


def test_provider_factory_reads_the_vllm_kv_load_failure_policy():
    def config(policy):
        return SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_load_failure_policy=policy))

    assert build_document_kv_provider(vllm_config=config("recompute"), extra_config={}).kv_load_failure_policy == "recompute"
    assert build_document_kv_provider(vllm_config=config("fail"), extra_config={}).kv_load_failure_policy == "fail"
    assert build_document_kv_provider(vllm_config=None, extra_config={}).kv_load_failure_policy is None


def test_vllm_injects_a_preempted_kv_packet_request_again(tmp_path, model):
    served = _Served(tmp_path, model)
    connector = DocumentKVConnector(provider=DocumentKVNativeProvider())
    first = served.load(connector)
    assert first.reset_request_ids == ()
    for layer in served.layers.values():
        layer.zero_()

    resumed = served.load(connector)

    assert resumed.reset_request_ids == (served.request.request_id,)
    expected_keys, _ = served.expected_slots(model)
    first_layer = next(iter(served.layers.values()))
    key, _ = _slot(first_layer, served.block_ids[-1], (served.total - 1) % BLOCK_SIZE)
    assert torch.allclose(key[0], expected_keys[0][served.total - 1], atol=1e-5)
