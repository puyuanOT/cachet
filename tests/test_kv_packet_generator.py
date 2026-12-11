from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

import document_kv_cache.kv_packet as kv_packet_module
from document_kv_cache.artifact_identity import method_config_digest
from document_kv_cache.engine_protocol import KVKeyPositionEncoding, KVLayout, KVStorageLayout
from document_kv_cache.kv_packet import (
    CACHET_KV_PACKET_ADAPTER_PATH_ENV,
    CACHET_KV_PACKET_ADAPTER_SHA256_ENV,
    CACHET_KV_PACKET_ADAPTER_SOURCE_ENV,
    CACHET_KV_PACKET_PLACEHOLDER_ENV,
    KVPacketAdapter,
    KVPacketChunkGenerator,
    build_kv_packet_chunk_generator,
    kv_packet_adapter_digest,
)
from document_kv_cache.manifest import InMemoryManifestStore
from document_kv_cache.methods import method_spec
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.rope import apply_rope_to_keys
from document_kv_cache.transformers_generator import TransformersKVChunkGenerator
from document_kv_cache.workflow import CacheBuildConfig, DocumentKVWorkflow, SourceDocument

torch = pytest.importorskip("torch")

ROPE_THETA = 1_000_000.0
HEAD_DIM = 4
HIDDEN = 6
LAYERS = 2
PLACEHOLDER = "<P>"
PLACEHOLDER_ID = 31


class PlaceholderTokenizer:
    """Character tokenizer that keeps ``<P>`` as one token, like Qwen3's ``<|fim_pad|>``."""

    def __init__(self, atomic: tuple[str, ...] = (PLACEHOLDER,)) -> None:
        self.atomic = atomic

    def ids(self, text: str) -> list[int]:
        ids: list[int] = []
        index = 0
        while index < len(text):
            if any(text.startswith(token, index) for token in self.atomic):
                ids.append(PLACEHOLDER_ID)
                index += len(PLACEHOLDER)
                continue
            ids.append(ord(text[index]) % 29 + 1)
            index += 1
        return ids

    def __call__(self, text: str, *, return_tensors: str, add_special_tokens: bool):
        assert return_tensors == "pt"
        ids = self.ids(text)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }


def _rotated(key):
    positions = torch.arange(key.shape[2])
    token_major = key[0].transpose(0, 1)
    return (
        apply_rope_to_keys(token_major, positions, rope_theta=ROPE_THETA, rotary_dim=HEAD_DIM)
        .transpose(0, 1)
        .unsqueeze(0)
    )


@pytest.fixture
def model(monkeypatch):
    module = ModuleType("tests_kv_packet_generator_fake_qwen")

    def apply_rotary_pos_emb(query, key, *_args, **_kwargs):
        return query, _rotated(key)

    module.apply_rotary_pos_emb = apply_rotary_pos_emb
    monkeypatch.setitem(sys.modules, module.__name__, module)
    generator = torch.Generator().manual_seed(0)

    class QwenLikeModel:
        config = SimpleNamespace(rope_theta=ROPE_THETA, head_dim=HEAD_DIM)

        def __init__(self) -> None:
            self.embedding = torch.nn.Embedding(32, HIDDEN)
            self.key_projections = [torch.randn(HIDDEN, HEAD_DIM, generator=generator) for _ in range(LAYERS)]
            self.calls: list[object] = []

        def get_input_embeddings(self):
            return self.embedding

        def parameters(self):
            return self.embedding.parameters()

        def __call__(self, *, inputs_embeds, position_ids, attention_mask, use_cache):
            self.calls.append(inputs_embeds.clone())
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
        block_size=4,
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


def _adapter(seed: int = 1) -> KVPacketAdapter:
    header = torch.randn(2, HIDDEN, generator=torch.Generator().manual_seed(seed))
    trailer = torch.randn(1, HIDDEN, generator=torch.Generator().manual_seed(seed + 10))
    return KVPacketAdapter(header=header, trailer=trailer, sha256=kv_packet_adapter_digest(header, trailer))


def _generator(model, adapter: KVPacketAdapter | None = None, *, tokenizer=None) -> KVPacketChunkGenerator:
    base = TransformersKVChunkGenerator(
        model=model,
        tokenizer=tokenizer or PlaceholderTokenizer(),
        layout=_layout(),
        model_id="tiny-model",
        pre_rope=True,
    )
    return KVPacketChunkGenerator(base, adapter or _adapter(), adapter_source="test-adapter.pt", placeholder=PLACEHOLDER)


def _config(generator: KVPacketChunkGenerator, **overrides) -> CacheBuildConfig:
    values = {
        "model_id": "tiny-model",
        "lora_id": "base",
        "prompt_template_version": "v1",
        "dtype": "float32",
        "layout_version": "tiny-v1",
        "storage_layout": KVStorageLayout.SEPARATE_KEY_VALUE,
        "payload_axis_order": "token_major",
        "cache_method": CacheGenerationMethod.KV_PACKET,
        "method_config_digest": method_config_digest(generator.method_config),
        "adapter_identity": generator.adapter_identity,
    }
    values.update(overrides)
    return CacheBuildConfig(**values)


def _generate(generator: KVPacketChunkGenerator, text: str, config: CacheBuildConfig | None = None):
    document = SourceDocument.from_text(document_id="doc", text=text, chunk_id="segment")
    return generator.generate(document=document, chunk=document.chunks[0], config=config or _config(generator))


def _slots(chunk) -> object:
    return torch.frombuffer(bytearray(chunk.payload), dtype=torch.float32).reshape(
        chunk.token_count, LAYERS, 2, 1, HEAD_DIM
    )


def test_wrapped_segment_stores_header_document_and_trailer_slots(model):
    generator = _generator(model)
    adapter = generator.adapter
    text = generator.wrap_text("ab")

    chunk = _generate(generator, text)

    served_ids = PlaceholderTokenizer().ids(text)
    assert served_ids == [PLACEHOLDER_ID, PLACEHOLDER_ID, *PlaceholderTokenizer().ids("ab"), PLACEHOLDER_ID]
    assert chunk.token_count == 5
    assert chunk.key.token_contract.verifies(served_ids)
    identity = chunk.key.artifact_identity
    assert identity.method_id == "kv_packet"
    assert identity.key_position_encoding == "pre_rope"
    assert identity.adapter == generator.adapter_identity
    assert identity.adapter.placeholder_token_id == PLACEHOLDER_ID
    assert (identity.adapter.header_slots, identity.adapter.trailer_slots) == (2, 1)

    document_embeds = model.embedding(torch.tensor(PlaceholderTokenizer().ids("ab"))).detach()
    expected_embeds = torch.cat((adapter.header, document_embeds, adapter.trailer))
    assert torch.equal(model.calls[0][0], expected_embeds)
    slots = _slots(chunk)
    for layer, projection in enumerate(model.key_projections):
        pre_key = expected_embeds @ projection
        assert torch.allclose(slots[:, layer, 0, 0], pre_key)
        assert torch.allclose(slots[:, layer, 1, 0], pre_key + 100.0)


def test_segment_without_placeholders_is_a_vanilla_segment(model):
    generator = _generator(model)

    chunk = _generate(generator, "Docs:")

    ids = PlaceholderTokenizer().ids("Docs:")
    assert chunk.token_count == len(ids)
    assert chunk.key.token_contract.verifies(ids)
    assert torch.equal(model.calls[0][0], model.embedding(torch.tensor(ids)).detach())
    assert chunk.key.artifact_identity.adapter == generator.adapter_identity


@pytest.mark.parametrize("text", ["a<P>b", "<P><P>ab", "<P>ab<P>", "<P><P><P>", "<P><P>a<P>b<P>"])
def test_misplaced_placeholders_are_rejected(model, text):
    with pytest.raises(ValueError, match="placeholder only as the adapter"):
        _generate(_generator(model), text)


def test_generator_requires_the_kv_packet_config_and_its_adapter(model):
    generator = _generator(model)
    text = generator.wrap_text("ab")

    with pytest.raises(ValueError, match="kv_packet artifacts only"):
        _generate(generator, text, _config(generator, cache_method=CacheGenerationMethod.VANILLA_PREFILL))
    with pytest.raises(ValueError, match="adapter_identity"):
        _generate(generator, text, _config(generator, adapter_identity=None))
    other = _generator(model, _adapter(seed=5))
    with pytest.raises(ValueError, match="adapter_identity"):
        _generate(generator, text, _config(other))


def test_placeholder_must_tokenize_to_one_id_and_method_config_binds_the_adapter(model):
    with pytest.raises(ValueError, match="one token id"):
        _generator(model, tokenizer=PlaceholderTokenizer(atomic=()))

    first = _generator(model)
    second = _generator(model, _adapter(seed=5))
    assert first.method_config["adapter"] == first.adapter_identity.to_record()
    assert method_config_digest(first.method_config) != method_config_digest(second.method_config)
    assert first.tokenizer is first._base.tokenizer
    assert first.rope_theta == ROPE_THETA


def test_env_factory_requires_a_pinned_adapter(model, monkeypatch, tmp_path):
    adapter = _adapter()
    path = tmp_path / "8_8.pt"
    torch.save({"header": adapter.header.unsqueeze(0), "trailer": adapter.trailer.unsqueeze(0)}, path)
    base = TransformersKVChunkGenerator(
        model=model, tokenizer=PlaceholderTokenizer(), layout=_layout(), model_id="tiny-model", pre_rope=True
    )
    monkeypatch.setattr(kv_packet_module, "_build_transformers_kv_chunk_generator", lambda *, pre_rope: base)
    monkeypatch.setenv(CACHET_KV_PACKET_ADAPTER_PATH_ENV, str(path))
    monkeypatch.setenv(CACHET_KV_PACKET_ADAPTER_SOURCE_ENV, "upstream@abc:8_8.pt")
    monkeypatch.setenv(CACHET_KV_PACKET_PLACEHOLDER_ENV, PLACEHOLDER)

    with pytest.raises(ValueError, match=CACHET_KV_PACKET_ADAPTER_SHA256_ENV):
        build_kv_packet_chunk_generator()
    monkeypatch.setenv(CACHET_KV_PACKET_ADAPTER_SHA256_ENV, "0" * 64)
    with pytest.raises(ValueError, match="digest"):
        build_kv_packet_chunk_generator()
    monkeypatch.setenv(CACHET_KV_PACKET_ADAPTER_SHA256_ENV, adapter.sha256)

    generator = build_kv_packet_chunk_generator()

    assert generator.adapter_identity.adapter_sha256 == adapter.sha256
    assert generator.adapter_identity.source == "upstream@abc:8_8.pt"
    assert generator.placeholder_token_id == PLACEHOLDER_ID


def test_registered_kv_packet_generation_runs_through_the_strict_workflow(model, monkeypatch, tmp_path):
    generator = _generator(model)
    monkeypatch.setattr(kv_packet_module, "build_kv_packet_chunk_generator", lambda: generator)
    created = method_spec(CacheGenerationMethod.KV_PACKET).create_generator()
    document = SourceDocument.from_texts(
        document_id="example",
        chunks={"preamble": "Docs:", "doc-0": generator.wrap_text("ab"), "doc-1": generator.wrap_text("cde")},
    )
    workflow = DocumentKVWorkflow.with_storage(manifest=InMemoryManifestStore())

    result = workflow.generate_cache(
        documents=(document,),
        generator=created,
        config=_config(generator),
        shard_uri=tmp_path / "kv-packet.kvpack",
        align_bytes=1,
    )

    assert [ref.token_count for ref in result.refs] == [5, 5, 6]
    assert result.artifact_identity is not None
    assert result.artifact_identity.adapter == generator.adapter_identity
