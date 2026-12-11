from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from document_kv_cache.artifact_identity import TokenContract
from document_kv_cache.benchmark_handoffs import generate_benchmark_handoff_bundles
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import benchmark_cache_prefix_segments, benchmark_served_prompt
from document_kv_cache.engine_adapters import ServingBackend, read_engine_adapter_request_json
from document_kv_cache.engine_protocol import KVKeyPositionEncoding, KVLayout, KVStorageLayout
from document_kv_cache.kv_packet import KVPacketAdapter, KVPacketChunkGenerator, kv_packet_adapter_digest
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.rope import apply_rope_to_keys
from document_kv_cache.transformers_generator import TransformersKVChunkGenerator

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


def load_benchmark_jsonl_from_record(tmp_path, record):
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return load_benchmark_jsonl(path)[0]
