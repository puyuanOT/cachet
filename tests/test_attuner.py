from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import document_kv_cache.attuner as attuner_module
from document_kv_cache.artifact_identity import ADAPTER_KIND_READER_LORA, AdapterIdentity, method_config_digest
from document_kv_cache.attuner import (
    CACHET_ATTUNER_CHECKPOINT_ENV,
    CACHET_ATTUNER_CHECKPOINT_SHA256_ENV,
    READER_ADAPTER_CHECKPOINT_RECORD_TYPE,
    READER_ADAPTER_SIDECAR,
    AttunerChunkGenerator,
    attuner_method_config,
    build_attuner_chunk_generator,
    checkpoint_file_digests,
    fold_q_lora,
    merge_attuner_adapter,
    read_reader_adapter_sidecar,
    verify_reader_adapter_checkpoint,
)
from document_kv_cache.engine_protocol import KVKeyPositionEncoding, KVLayout, KVStorageLayout
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.transformers_generator import TransformersKVChunkGenerator
from document_kv_cache.workflow import CacheBuildConfig, SourceDocument

torch = pytest.importorskip("torch")

HIDDEN, Q_OUT, RANK, LAYERS = 6, 8, 2, (0, 1)


def _reader(**overrides) -> AdapterIdentity:
    values = {
        "kind": ADAPTER_KIND_READER_LORA,
        "adapter_sha256": "a" * 64,
        "source": "test-adapter",
        "train_config_sha256": "b" * 64,
        "rank": RANK,
        "alpha": 4.0,
        "target_modules": ("q_proj",),
        "layers": LAYERS,
        "base_model_id": "tiny-model",
        "base_model_revision": "rev",
        "merged_checkpoint_sha256": "c" * 64,
    }
    values.update(overrides)
    return AdapterIdentity(**values)


def _adapter_state(seed: int = 0) -> dict[str, object]:
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for layer in LAYERS:
        state[f"{layer}.q_proj.lora_a"] = torch.randn(RANK, HIDDEN, generator=generator)
        state[f"{layer}.q_proj.lora_b"] = torch.randn(Q_OUT, RANK, generator=generator)
    return state


def test_fold_adds_the_scaled_low_rank_update_to_each_adapted_query_weight():
    weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(Q_OUT, HIDDEN).to(torch.bfloat16),
        "model.layers.1.self_attn.q_proj.weight": torch.randn(Q_OUT, HIDDEN).to(torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(4, HIDDEN).to(torch.bfloat16),
    }
    state = _adapter_state()

    merged = fold_q_lora(weights, state, rank=RANK, alpha=4.0, layers=LAYERS)

    assert set(merged) == {"model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.q_proj.weight"}
    for layer in LAYERS:
        name = f"model.layers.{layer}.self_attn.q_proj.weight"
        expected = weights[name].float() + 2.0 * state[f"{layer}.q_proj.lora_b"] @ state[f"{layer}.q_proj.lora_a"]
        assert merged[name].dtype == torch.bfloat16
        assert torch.equal(merged[name], expected.to(torch.bfloat16))
    assert fold_q_lora({}, state, rank=RANK, alpha=4.0, layers=LAYERS) == {}
    with pytest.raises(ValueError, match="does not match"):
        fold_q_lora({"model.layers.0.self_attn.q_proj.weight": torch.zeros(Q_OUT, HIDDEN + 1)}, state,
                    rank=RANK, alpha=4.0, layers=(0,))
    with pytest.raises(ValueError, match="rank 3"):
        fold_q_lora(weights, state, rank=3, alpha=4.0, layers=(0,))


def _base_checkpoint(path: Path) -> dict[str, object]:
    safetensors = pytest.importorskip("safetensors.torch")
    path.mkdir()
    tensors = {f"model.layers.{layer}.self_attn.q_proj.weight": torch.randn(Q_OUT, HIDDEN).to(torch.bfloat16) for layer in LAYERS}
    tensors["model.embed_tokens.weight"] = torch.randn(10, HIDDEN).to(torch.bfloat16)
    safetensors.save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (path / "tokenizer.json").write_text("{}")
    return tensors


def _adapter_dir(path: Path, **config_overrides) -> Path:
    path.mkdir()
    torch.save(_adapter_state(), path / "adapter.pt")
    config = {"rank": RANK, "alpha": 4.0, "layers": [0, 1], "target": "q_proj", "learning_rate": 0.0002}
    config.update(config_overrides)
    (path / "adapter_config.json").write_text(json.dumps(config))
    return path


def test_merge_reads_the_authors_adapter_config_and_records_local_positions(tmp_path):
    _base_checkpoint(tmp_path / "base")
    ours = _adapter_dir(tmp_path / "ours")
    authors = _adapter_dir(tmp_path / "authors", layer_start=0, layer_end=1)
    config = json.loads((authors / "adapter_config.json").read_text())
    del config["layers"]
    (authors / "adapter_config.json").write_text(json.dumps(config))
    options = {"base_model_id": "tiny-model", "base_model_revision": "rev", "source": "test-adapter"}

    true = merge_attuner_adapter(tmp_path / "base", ours, tmp_path / "true", **options)
    assert attuner_module.main([
        "merge", "--base-dir", str(tmp_path / "base"), "--adapter-dir", str(authors), "--output-dir", str(tmp_path / "local"), "--base-model-id", "tiny-model",
        "--base-model-revision", "rev", "--source", "test-adapter", "--document-positions", "segment_start",
    ]) == 0
    local = verify_reader_adapter_checkpoint(tmp_path / "local")

    assert (local.document_positions, true.document_positions) == ("segment_start", None)
    assert local.layers == true.layers == LAYERS and local.merged_checkpoint_sha256 == true.merged_checkpoint_sha256


def test_merge_writes_folded_weights_and_a_sidecar_that_verifies(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    base_tensors = _base_checkpoint(tmp_path / "base")
    adapter_dir = _adapter_dir(tmp_path / "adapter")
    output = tmp_path / "merged"

    adapter = merge_attuner_adapter(tmp_path / "base", adapter_dir, output, base_model_id="tiny-model",
                                    base_model_revision="rev", source="test-adapter")

    merged = safetensors.load_file(output / "model.safetensors")
    expected = fold_q_lora(base_tensors, _adapter_state(), rank=RANK, alpha=4.0, layers=LAYERS)
    for name, tensor in expected.items():
        assert torch.equal(merged[name], tensor)
    assert torch.equal(merged["model.embed_tokens.weight"], base_tensors["model.embed_tokens.weight"])
    assert (output / "config.json").read_text() == (tmp_path / "base" / "config.json").read_text()
    assert adapter.kind == ADAPTER_KIND_READER_LORA
    assert (adapter.rank, adapter.alpha, adapter.layers, adapter.target_modules) == (RANK, 4.0, LAYERS, ("q_proj",))
    assert adapter.train_config_sha256 == method_config_digest(json.loads((adapter_dir / "adapter_config.json").read_text()))
    sidecar = json.loads((output / READER_ADAPTER_SIDECAR).read_text())
    assert sidecar["record_type"] == READER_ADAPTER_CHECKPOINT_RECORD_TYPE
    assert sidecar["files"] == checkpoint_file_digests(output)
    assert read_reader_adapter_sidecar(output) == adapter
    assert verify_reader_adapter_checkpoint(output, expected_sha256=adapter.merged_checkpoint_sha256) == adapter
    assert read_reader_adapter_sidecar(tmp_path / "base") is None
    assert not (tmp_path / "merged.partial").exists()

    with pytest.raises(ValueError, match="expected"):
        verify_reader_adapter_checkpoint(output, expected_sha256="0" * 64)
    (output / "config.json").write_text(json.dumps({"model_type": "qwen3", "changed": True}))
    with pytest.raises(ValueError, match=r"differ from .*\['config.json'\]"):
        verify_reader_adapter_checkpoint(output)
    with pytest.raises(FileExistsError):
        merge_attuner_adapter(tmp_path / "base", adapter_dir, output, base_model_id="tiny-model",
                              base_model_revision="rev", source="test-adapter")


def test_merge_rejects_adapters_that_do_not_match_their_config(tmp_path):
    pytest.importorskip("safetensors.torch")
    _base_checkpoint(tmp_path / "base")
    kwargs = {"base_model_id": "tiny-model", "base_model_revision": "rev", "source": "test-adapter"}
    with pytest.raises(ValueError, match="target q_proj"):
        merge_attuner_adapter(tmp_path / "base", _adapter_dir(tmp_path / "a1", target="v_proj"), tmp_path / "m1", **kwargs)
    with pytest.raises(ValueError, match="layers adapter_config.json names"):
        merge_attuner_adapter(tmp_path / "base", _adapter_dir(tmp_path / "a2", layers=[0, 2]), tmp_path / "m2", **kwargs)


def test_sidecar_must_be_closed_and_hash_to_the_adapter(tmp_path):
    files = {"config.json": "1" * 64}
    adapter = _reader(merged_checkpoint_sha256=attuner_module._files_digest(files))
    record = {"record_type": READER_ADAPTER_CHECKPOINT_RECORD_TYPE, "adapter": adapter.to_record(), "files": files}
    (tmp_path / READER_ADAPTER_SIDECAR).write_text(json.dumps(record))
    assert read_reader_adapter_sidecar(tmp_path) == adapter

    for bad, message in (
        ({**record, "extra": 1}, "exactly record_type"),
        ({**record, "files": {"config.json": "2" * 64}}, "do not hash"),
        ({**record, "record_type": "other"}, "record_type"),
    ):
        (tmp_path / READER_ADAPTER_SIDECAR).write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=message):
            read_reader_adapter_sidecar(tmp_path)
    (tmp_path / "nested").mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        checkpoint_file_digests(tmp_path)


ROPE_THETA, HEAD_DIM = 1_000_000.0, 4


@pytest.fixture
def model(monkeypatch):
    from document_kv_cache.rope import apply_rope_to_keys

    module = ModuleType("tests_attuner_fake_qwen")

    def apply_rotary_pos_emb(query, key, *_args, **_kwargs):
        positions = torch.arange(key.shape[2])
        token_major = key[0].transpose(0, 1)
        rotated = apply_rope_to_keys(token_major, positions, rope_theta=ROPE_THETA, rotary_dim=HEAD_DIM)
        return query, rotated.transpose(0, 1).unsqueeze(0)

    module.apply_rotary_pos_emb = apply_rotary_pos_emb
    monkeypatch.setitem(sys.modules, module.__name__, module)
    generator = torch.Generator().manual_seed(0)

    class QwenLikeModel:
        config = SimpleNamespace(rope_theta=ROPE_THETA, head_dim=HEAD_DIM)

        def __init__(self) -> None:
            self.embedding = torch.nn.Embedding(32, HIDDEN)
            self.projections = [torch.randn(HIDDEN, HEAD_DIM, generator=generator) for _ in range(2)]

        def get_input_embeddings(self):
            return self.embedding

        def parameters(self):
            return self.embedding.parameters()

        def __call__(self, *, input_ids=None, inputs_embeds=None, attention_mask=None, use_cache=True, **_kwargs):
            embeds = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
            layers = []
            for projection in self.projections:
                pre_key = (embeds @ projection).unsqueeze(1)
                _, post_key = module.apply_rotary_pos_emb(torch.zeros_like(pre_key), pre_key)
                layers.append((post_key, pre_key + 100.0))
            return SimpleNamespace(past_key_values=tuple(layers))

    QwenLikeModel.__module__ = module.__name__
    return QwenLikeModel()


class CharTokenizer:
    def __call__(self, text, *, return_tensors, add_special_tokens):
        ids = [ord(character) % 29 + 1 for character in text]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}


def _base(model, *, revision: str = "rev") -> TransformersKVChunkGenerator:
    stride = HEAD_DIM * 4
    layout = KVLayout(
        model_id="tiny-model", lora_id="base", layout_version="tiny-v1", dtype="float32", num_layers=2, block_size=4,
        bytes_per_token=2 * stride * 2, num_query_heads=1, num_kv_heads=1, head_size=HEAD_DIM, kv_stride_bytes=stride,
        shares_kv_storage=False, storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE, payload_axis_order="token_major",
        pre_rope=True, rope_theta=ROPE_THETA, rope_rotary_dim=HEAD_DIM, key_position_encoding=KVKeyPositionEncoding.PRE_ROPE,
    )
    return TransformersKVChunkGenerator(model=model, tokenizer=CharTokenizer(), layout=layout, model_id="tiny-model",
                                        model_revision=revision, pre_rope=True)


def _config(method: CacheGenerationMethod, adapter: AdapterIdentity | None, digest: str) -> CacheBuildConfig:
    return CacheBuildConfig(
        model_id="tiny-model", lora_id="base", prompt_template_version="v1", dtype="float32", layout_version="tiny-v1",
        storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE, payload_axis_order="token_major", cache_method=method,
        method_config_digest=digest, adapter_identity=adapter, model_revision="rev",
    )


def test_attuner_artifacts_hold_vanilla_bytes_under_an_identity_that_names_the_adapter(model):
    adapter = _reader()
    generator = AttunerChunkGenerator(_base(model), adapter)
    document = SourceDocument.from_text(document_id="doc", text="reader adapters", chunk_id="segment")
    attuner_digest = method_config_digest(attuner_method_config(adapter))

    chunk = generator.generate(document=document, chunk=document.chunks[0],
                               config=_config(CacheGenerationMethod.ATTUNER, adapter, attuner_digest))
    vanilla = _base(model).generate(document=document, chunk=document.chunks[0],
                                    config=_config(CacheGenerationMethod.VANILLA_PREFILL, None, method_config_digest({})))

    assert chunk.payload == vanilla.payload
    identity = chunk.key.artifact_identity
    assert identity.method_id == "attuner" and identity.adapter == adapter
    assert identity.method_config_digest == attuner_digest != vanilla.key.artifact_identity.method_config_digest
    assert identity.artifact_id != vanilla.key.artifact_identity.artifact_id
    assert generator.adapter_identity is adapter and generator.pre_rope is True

    with pytest.raises(ValueError, match="attuner artifacts only"):
        generator.generate(document=document, chunk=document.chunks[0],
                           config=_config(CacheGenerationMethod.VANILLA_PREFILL, adapter, attuner_digest))
    with pytest.raises(ValueError, match="generator's adapter"):
        generator.generate(document=document, chunk=document.chunks[0],
                           config=_config(CacheGenerationMethod.ATTUNER, _reader(adapter_sha256="e" * 64), attuner_digest))
    with pytest.raises(ValueError, match="trained on tiny-model@rev"):
        AttunerChunkGenerator(_base(model, revision="other"), adapter)
    with pytest.raises(ValueError, match="reader_lora"):
        attuner_method_config(AdapterIdentity(adapter_sha256="a" * 64, header_slots=1, placeholder_token_id=3, source="s"))


def test_env_factory_requires_the_merged_checkpoint_and_its_digest(model, monkeypatch, tmp_path):
    files = {"config.json": "1" * 64}
    adapter = _reader(merged_checkpoint_sha256=attuner_module._files_digest(files))
    record = {"record_type": READER_ADAPTER_CHECKPOINT_RECORD_TYPE, "adapter": adapter.to_record(), "files": files}
    (tmp_path / READER_ADAPTER_SIDECAR).write_text(json.dumps(record))
    monkeypatch.setattr(attuner_module, "_build_transformers_kv_chunk_generator", lambda *, pre_rope: _base(model))

    monkeypatch.delenv(CACHET_ATTUNER_CHECKPOINT_ENV, raising=False)
    with pytest.raises(ValueError, match=CACHET_ATTUNER_CHECKPOINT_ENV):
        build_attuner_chunk_generator()
    monkeypatch.setenv(CACHET_ATTUNER_CHECKPOINT_ENV, str(tmp_path))
    monkeypatch.setenv(CACHET_ATTUNER_CHECKPOINT_SHA256_ENV, "0" * 64)
    with pytest.raises(ValueError, match="expected 0000"):
        build_attuner_chunk_generator()
    monkeypatch.setenv(CACHET_ATTUNER_CHECKPOINT_SHA256_ENV, adapter.merged_checkpoint_sha256)
    assert build_attuner_chunk_generator().adapter_identity == adapter
