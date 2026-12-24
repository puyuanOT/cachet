from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

import document_kv_cache.attuner as attuner_module
from document_kv_cache.artifact_identity import ADAPTER_KIND_READER_LORA, DOCUMENT_POSITIONS_SEGMENT_START, AdapterIdentity
from document_kv_cache.attuner import READER_ADAPTER_CHECKPOINT_RECORD_TYPE, READER_ADAPTER_SIDECAR, AttunerChunkGenerator
from document_kv_cache.benchmark_handoffs import generate_benchmark_handoff_bundles
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import build_prefill_prompt
from document_kv_cache.engine_adapters import ServingBackend, read_engine_adapter_request_json
from document_kv_cache.engine_protocol import KVKeyPositionEncoding, KVLayout, KVStorageLayout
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

ROPE_THETA, HEAD_DIM, HIDDEN, LAYERS, BLOCK_SIZE = 1_000_000.0, 4, 6, 2, 16


class CharTokenizer:
    def ids(self, text: str) -> list[int]:
        return [ord(character) % 29 + 1 for character in text]

    def __call__(self, text: str, *, return_tensors: str, add_special_tokens: bool):
        ids = self.ids(text)
        return {"input_ids": torch.tensor([ids], dtype=torch.long), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}

    def decode(self, ids, **_kwargs) -> str:
        return "?" * len(ids)


@pytest.fixture
def model(monkeypatch):
    module = ModuleType("tests_attuner_serving_fake_qwen")

    def apply_rotary_pos_emb(query, key, *_args, **_kwargs):
        positions = torch.arange(key.shape[2])
        rotated = apply_rope_to_keys(key[0].transpose(0, 1), positions, rope_theta=ROPE_THETA, rotary_dim=HEAD_DIM)
        return query, rotated.transpose(0, 1).unsqueeze(0)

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

        def __call__(self, *, input_ids=None, inputs_embeds=None, attention_mask=None, use_cache=True, **_kwargs):
            embeds = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
            layers = []
            for projection in self.key_projections:
                pre_key = (embeds @ projection).unsqueeze(1)
                _, post_key = module.apply_rotary_pos_emb(torch.zeros_like(pre_key), pre_key)
                layers.append((post_key, pre_key + 100.0))
            return SimpleNamespace(past_key_values=tuple(layers))

    QwenLikeModel.__module__ = module.__name__
    return QwenLikeModel()


def _layout() -> KVLayout:
    stride = HEAD_DIM * 4
    return KVLayout(
        model_id="tiny-model", lora_id="base", layout_version="tiny-v1", dtype="float32", num_layers=LAYERS,
        block_size=BLOCK_SIZE, bytes_per_token=LAYERS * stride * 2, num_query_heads=1, num_kv_heads=1, head_size=HEAD_DIM,
        kv_stride_bytes=stride, shares_kv_storage=False, storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE,
        payload_axis_order="token_major", pre_rope=True, rope_theta=ROPE_THETA, rope_rotary_dim=HEAD_DIM,
        key_position_encoding=KVKeyPositionEncoding.PRE_ROPE,
    )


def _reader(merged: str = "c" * 64, **overrides) -> AdapterIdentity:
    return AdapterIdentity(
        kind=ADAPTER_KIND_READER_LORA, adapter_sha256="a" * 64, source="test-adapter", train_config_sha256="b" * 64,
        rank=8, alpha=16.0, target_modules=("q_proj",), layers=(0, 1), base_model_id="tiny-model",
        base_model_revision="rev", merged_checkpoint_sha256=merged, **overrides,
    )


def _base(model) -> TransformersKVChunkGenerator:
    return TransformersKVChunkGenerator(model=model, tokenizer=CharTokenizer(), layout=_layout(), model_id="tiny-model",
                                        model_revision="rev", pre_rope=True)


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


class _Served:
    """Generated handoffs for one three-document example plus the vLLM request that serves them."""

    def __init__(self, tmp_path, generator, cache_method: CacheGenerationMethod) -> None:
        record = {
            "dataset": "hotpotqa",
            "example_id": "multi-1",
            "query": "Which document mentions the analytical engine?",
            "expected_answer": "Ada Lovelace",
            "documents": [
                {"document_id": f"doc-{index}", "title": f"Doc {index}", "text": f"Passage {index} about the analytical engine."}
                for index in range(3)
            ],
        }
        tmp_path.mkdir(parents=True, exist_ok=True)
        input_path = tmp_path / "hotpot.jsonl"
        input_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        result = generate_benchmark_handoff_bundles(
            input_path, output_dir=tmp_path / "bundles", generator=generator, layout=_layout(),
            backend=ServingBackend.VLLM, cache_method=cache_method, segment_per_document=True, align_bytes=1,
        )
        example = load_benchmark_jsonl(input_path)[0]
        self.entry = result.manifest.entries[0]
        handoff = read_engine_adapter_request_json(self.entry.handoff_json, expected_backend=ServingBackend.VLLM)
        self.segments = [(segment["token_start"], segment["token_count"]) for segment in handoff["handle"]["segments"]]
        self.total = sum(count for _, count in self.segments)
        prompt = CharTokenizer().ids(build_prefill_prompt(example))
        self.request = SimpleNamespace(
            request_id=self.entry.request_id, num_tokens=len(prompt), prompt_token_ids=prompt,
            kv_transfer_params={DOCUMENT_KV_HANDOFF_JSON_PARAM: self.entry.handoff_json},
        )
        self.block_ids = list(range(3, 3 + -(-self.total // BLOCK_SIZE)))
        self.layers = {
            f"model.layers.{index}.self_attn.attn": torch.zeros((len(self.block_ids) + 5, 1, BLOCK_SIZE, 2 * HEAD_DIM))
            for index in range(LAYERS)
        }

    def load(self, provider: DocumentKVNativeProvider, *, tokens: int) -> None:
        connector = DocumentKVConnector(provider=provider)
        assert connector.get_num_new_matched_tokens(self.request, 0) == (tokens, False)
        connector.update_state_after_alloc(self.request, _Blocks(self.block_ids), tokens)
        meta = connector.build_connector_meta(_scheduler_output(self.request.request_id, self.block_ids))
        connector.register_kv_caches(self.layers)
        connector.bind_connector_metadata(meta)
        connector.start_load_kv(SimpleNamespace())


def test_served_checkpoint_with_the_artifacts_adapter_loads_every_slot_as_vanilla_would(tmp_path, model):
    adapter = _reader()
    attuner = _Served(tmp_path / "attuner", AttunerChunkGenerator(_base(model), adapter), CacheGenerationMethod.ATTUNER)
    vanilla = _Served(tmp_path / "vanilla", _base(model), CacheGenerationMethod.VANILLA_PREFILL)
    assert attuner.total == vanilla.total and attuner.total % BLOCK_SIZE != 0

    whole_blocks = vanilla.total // BLOCK_SIZE * BLOCK_SIZE
    attuner.load(DocumentKVNativeProvider(served_reader_adapter=adapter), tokens=attuner.total)
    vanilla.load(DocumentKVNativeProvider(), tokens=whole_blocks)

    for name, layer in attuner.layers.items():
        vanilla_layer = vanilla.layers[name]
        for position in range(attuner.total):
            block, offset = position // BLOCK_SIZE, position % BLOCK_SIZE
            slot = layer[attuner.block_ids[block], :, offset]
            vanilla_slot = vanilla_layer[vanilla.block_ids[block], :, offset]
            if position < whole_blocks:
                assert torch.equal(slot, vanilla_slot), position
            else:
                assert slot.any() and not vanilla_slot.any(), position
        assert not layer[attuner.block_ids[-1], :, attuner.total % BLOCK_SIZE :].any()


def test_an_adapter_trained_on_local_positions_gets_each_segments_keys_counted_from_its_start(tmp_path, model):
    adapter = _reader(document_positions=DOCUMENT_POSITIONS_SEGMENT_START)
    local = _Served(tmp_path / "local", AttunerChunkGenerator(_base(model), adapter), CacheGenerationMethod.ATTUNER)
    true = _Served(tmp_path / "true", AttunerChunkGenerator(_base(model), _reader()), CacheGenerationMethod.ATTUNER)
    assert local.entry.artifact_id != true.entry.artifact_id
    assert Path(local.entry.payload_uri).read_bytes() == Path(true.entry.payload_uri).read_bytes()
    local.load(DocumentKVNativeProvider(served_reader_adapter=adapter), tokens=local.total)
    true.load(DocumentKVNativeProvider(served_reader_adapter=_reader()), tokens=true.total)

    assert len(local.segments) == 3
    for name, layer in local.layers.items():
        def slots(served, layers, start, count):
            return torch.stack([layers[served.block_ids[position // BLOCK_SIZE], :, position % BLOCK_SIZE] for position in range(start, start + count)])

        for start, count in local.segments:
            mine, theirs = slots(local, layer, start, count), slots(true, true.layers[name], start, count)
            assert torch.equal(mine[..., HEAD_DIM:], theirs[..., HEAD_DIM:])
            # Turning a local key by its segment's start gives the key at its true position.
            turned = apply_rope_to_keys(mine[..., :HEAD_DIM], torch.full((count,), start), rope_theta=ROPE_THETA)
            assert torch.allclose(turned, theirs[..., :HEAD_DIM], atol=1e-4)
            assert (start == 0) == torch.equal(mine[..., :HEAD_DIM], theirs[..., :HEAD_DIM])


def test_reader_adapter_artifacts_need_the_checkpoint_that_merges_their_adapter(tmp_path, model):
    adapter = _reader()
    attuner = _Served(tmp_path / "attuner", AttunerChunkGenerator(_base(model), adapter), CacheGenerationMethod.ATTUNER)
    vanilla = _Served(tmp_path / "vanilla", _base(model), CacheGenerationMethod.VANILLA_PREFILL)

    with pytest.raises(ValueError, match="serves a checkpoint without a reader adapter"):
        DocumentKVNativeProvider().get_num_new_matched_tokens(attuner.request, 0)
    with pytest.raises(ValueError, match="but vLLM serves merged checkpoint d{64}"):
        DocumentKVNativeProvider(served_reader_adapter=_reader("d" * 64)).get_num_new_matched_tokens(attuner.request, 0)
    with pytest.raises(ValueError, match="only artifacts that name that adapter"):
        DocumentKVNativeProvider(served_reader_adapter=adapter).get_num_new_matched_tokens(vanilla.request, 0)
    with pytest.raises(TypeError, match="reader_lora"):
        DocumentKVNativeProvider(
            served_reader_adapter=AdapterIdentity(adapter_sha256="a" * 64, header_slots=1, placeholder_token_id=3, source="s")
        )


def test_provider_factory_reads_the_reader_adapter_of_the_checkpoint_vllm_serves(tmp_path):
    files = {"config.json": "1" * 64}
    adapter = _reader(attuner_module._files_digest(files))
    record = {"record_type": READER_ADAPTER_CHECKPOINT_RECORD_TYPE, "adapter": adapter.to_record(), "files": files}
    (tmp_path / READER_ADAPTER_SIDECAR).write_text(json.dumps(record))

    def config(model: str):
        return SimpleNamespace(model_config=SimpleNamespace(model=model), kv_transfer_config=None)

    assert build_document_kv_provider(vllm_config=config(str(tmp_path)), extra_config={}).served_reader_adapter == adapter
    assert build_document_kv_provider(vllm_config=config("Qwen/Qwen3-4B-Instruct-2507"), extra_config={}).served_reader_adapter is None
    assert build_document_kv_provider(vllm_config=config(str(tmp_path / "missing")), extra_config={}).served_reader_adapter is None
    assert build_document_kv_provider(vllm_config=None, extra_config={}).served_reader_adapter is None
