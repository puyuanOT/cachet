from __future__ import annotations

import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

import cachet.kv_packet as cachet_kv_packet
from document_kv_cache.kv_packet import (
    KVPacketAdapter,
    compute_document_kv,
    kv_packet_adapter_digest,
    load_kv_packet_adapter,
)
from document_kv_cache.rope import apply_rope_to_keys

torch = pytest.importorskip("torch")

ROPE_THETA = 1_000_000.0
HEAD_DIM = 4
HIDDEN = 6
LAYERS = 2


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
    """A Qwen-like model whose attention rotates keys through a module-level hook."""

    module = ModuleType("tests_kv_packet_fake_qwen")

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
            self.calls: list[dict[str, object]] = []

        def get_input_embeddings(self):
            return self.embedding

        def parameters(self):
            return self.embedding.parameters()

        def __call__(self, *, inputs_embeds, position_ids, attention_mask, use_cache):
            assert use_cache is True
            self.calls.append(
                {
                    "inputs_embeds": inputs_embeds.clone(),
                    "position_ids": position_ids.clone(),
                    "attention_mask": attention_mask.clone(),
                }
            )
            layers = []
            for projection in self.key_projections:
                pre_key = (inputs_embeds @ projection).unsqueeze(1)
                _, post_key = module.apply_rotary_pos_emb(torch.zeros_like(pre_key), pre_key)
                layers.append((post_key, pre_key + 100.0))
            return SimpleNamespace(past_key_values=tuple(layers))

        def pre_keys(self, inputs_embeds):
            return [(inputs_embeds @ projection) for projection in self.key_projections]

    QwenLikeModel.__module__ = module.__name__
    return QwenLikeModel()


def _adapter(header_len: int = 2, trailer_len: int = 1, hidden: int = HIDDEN) -> KVPacketAdapter:
    header = torch.randn(header_len, hidden, generator=torch.Generator().manual_seed(1))
    trailer = torch.randn(trailer_len, hidden, generator=torch.Generator().manual_seed(2))
    return KVPacketAdapter(header=header, trailer=trailer, sha256=kv_packet_adapter_digest(header, trailer))


def test_compute_document_kv_wraps_the_document_in_adapter_vectors(model):
    adapter = _adapter()
    ids = torch.tensor([3, 5, 7])

    kv = compute_document_kv(model, ids, adapter=adapter)

    expected_embeds = torch.cat((adapter.header, model.embedding(ids).detach(), adapter.trailer)).unsqueeze(0)
    call = model.calls[0]
    assert torch.equal(call["inputs_embeds"], expected_embeds)
    assert torch.equal(call["position_ids"], torch.arange(6).unsqueeze(0))
    assert torch.equal(call["attention_mask"], torch.ones((1, 6), dtype=torch.long))
    assert (kv.header_len, kv.token_count, kv.trailer_len, kv.slot_count) == (2, 3, 1, 6)
    for layer, pre_key in enumerate(model.pre_keys(expected_embeds[0])):
        assert torch.allclose(kv.keys[layer], pre_key.unsqueeze(0))
        assert torch.allclose(kv.values[layer], pre_key.unsqueeze(0) + 100.0)
    assert (kv.rope_theta, kv.rotary_dim) == (ROPE_THETA, HEAD_DIM)


def test_compute_document_kv_without_an_adapter_is_the_vanilla_computation(model):
    ids = torch.tensor([[4, 9]])

    kv = compute_document_kv(model, ids)

    assert torch.equal(model.calls[0]["inputs_embeds"], model.embedding(ids).detach())
    assert (kv.header_len, kv.token_count, kv.trailer_len, kv.slot_count) == (0, 2, 0, 2)


def test_keys_at_rotates_every_slot_to_its_absolute_position(model):
    kv = compute_document_kv(model, torch.tensor([1, 2, 3]), adapter=_adapter())

    at_zero = kv.keys_at(0)
    at_ten = kv.keys_at(10)

    embeds = model.calls[0]["inputs_embeds"]
    for layer, pre_key in enumerate(model.pre_keys(embeds[0])):
        assert torch.allclose(at_zero[layer], _rotated(pre_key.unsqueeze(0).unsqueeze(0))[0])
        expected = apply_rope_to_keys(
            pre_key.unsqueeze(1), torch.arange(10, 16), rope_theta=ROPE_THETA, rotary_dim=HEAD_DIM
        ).transpose(0, 1)
        assert torch.allclose(at_ten[layer], expected)
    with pytest.raises(ValueError, match="non-negative"):
        kv.keys_at(-1)


def test_compute_document_kv_rejects_mismatched_adapters_and_inputs(model):
    with pytest.raises(ValueError, match="hidden size"):
        compute_document_kv(model, torch.tensor([1, 2]), adapter=_adapter(hidden=HIDDEN - 1))
    with pytest.raises(ValueError, match="one document"):
        compute_document_kv(model, torch.tensor([[1, 2], [3, 4]]))
    with pytest.raises(ValueError, match="one document"):
        compute_document_kv(model, torch.zeros((1, 0), dtype=torch.long))


def test_load_kv_packet_adapter_reads_upstream_wrapper_files(tmp_path):
    header = torch.randn(1, 8, HIDDEN).to(torch.bfloat16)
    trailer = torch.randn(1, 8, HIDDEN).to(torch.bfloat16)
    train_config = {"steps": 10, "loss": "kl", "datasets": ["hotpot_qa"]}
    path = tmp_path / "8_8.pt"
    torch.save({"header": header, "trailer": trailer, "train_config": train_config}, path)

    adapter = load_kv_packet_adapter(path)

    assert (adapter.header_len, adapter.trailer_len, adapter.hidden_size) == (8, 8, HIDDEN)
    assert adapter.header.dtype == torch.bfloat16
    assert torch.equal(adapter.header, header[0])
    assert adapter.sha256 == kv_packet_adapter_digest(header[0], trailer[0])
    canonical = json.dumps(train_config, sort_keys=True, separators=(",", ":"))
    assert adapter.train_config_sha256 == hashlib.sha256(canonical.encode()).hexdigest()
    assert load_kv_packet_adapter(path, expected_sha256=adapter.sha256).sha256 == adapter.sha256
    with pytest.raises(ValueError, match="digest"):
        load_kv_packet_adapter(path, expected_sha256="0" * 64)


def test_load_kv_packet_adapter_rejects_malformed_files(tmp_path):
    missing = tmp_path / "missing.pt"
    torch.save({"header": torch.zeros(1, 2, HIDDEN)}, missing)
    with pytest.raises(ValueError, match="'header' and 'trailer'"):
        load_kv_packet_adapter(missing)

    batched = tmp_path / "batched.pt"
    torch.save({"header": torch.zeros(2, 2, HIDDEN), "trailer": torch.zeros(1, 2, HIDDEN)}, batched)
    with pytest.raises(ValueError, match="header must be shaped"):
        load_kv_packet_adapter(batched)

    mismatched = tmp_path / "mismatched.pt"
    torch.save({"header": torch.zeros(1, 2, HIDDEN), "trailer": torch.zeros(1, 2, HIDDEN + 1)}, mismatched)
    with pytest.raises(ValueError, match="share a hidden size"):
        load_kv_packet_adapter(mismatched)


def test_adapter_digest_tracks_bytes_dtype_and_shape():
    header = torch.ones(2, HIDDEN)
    trailer = torch.zeros(1, HIDDEN)
    digest = kv_packet_adapter_digest(header, trailer)

    assert kv_packet_adapter_digest(header.clone(), trailer.clone()) == digest
    assert kv_packet_adapter_digest(header * 2, trailer) != digest
    assert kv_packet_adapter_digest(header.to(torch.bfloat16), trailer.to(torch.bfloat16)) != digest
    assert kv_packet_adapter_digest(trailer, header) != digest


def test_cachet_facade_reexports_kv_packet():
    assert cachet_kv_packet.compute_document_kv is compute_document_kv
    assert cachet_kv_packet.load_kv_packet_adapter is load_kv_packet_adapter
