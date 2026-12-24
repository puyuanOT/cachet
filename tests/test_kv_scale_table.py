"""One-byte KV payloads: the scale table, the generator that writes them, and the loads that decode them."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

import test_selective_recompute as harness  # noqa: E402
from test_selective_recompute import (  # noqa: E402, F401
    HEAD_DIM,
    INFOFLOW,
    KV_HEADS,
    LAYERS,
    VANILLA,
    Served,
    hf_model,
    served_decoder,
    tiny_scoring_layers,
)

from document_kv_cache import kv_scale_table as tables  # noqa: E402
from document_kv_cache.engine_protocol import scale_table_sha256  # noqa: E402
from vllm_kv_injection.vllm_dynamic_connector import DocumentKVConnector  # noqa: E402

FLOAT_LAYOUT = harness._layout()


def scaled_layout(table_path):
    return replace(
        FLOAT_LAYOUT, dtype="int8_scaled", layout_version=tables.scaled_layout_version(FLOAT_LAYOUT.layout_version, table_path),
        bytes_per_token=FLOAT_LAYOUT.bytes_per_token // 4, kv_stride_bytes=FLOAT_LAYOUT.kv_stride_bytes // 4,
    )


@pytest.fixture
def table(tmp_path, hf_model, monkeypatch):  # noqa: F811
    """A table calibrated on the float payload of the request that the tests store in one byte."""

    served = Served(tmp_path / "float", hf_model, VANILLA)
    data, summary = tables.calibrate([(served.payload, FLOAT_LAYOUT)])
    assert summary == {"payloads": 1, "tokens": served.stored_tokens, "shape": [LAYERS, 2, KV_HEADS, HEAD_DIM]}
    path = tmp_path / "table.f32"
    path.write_bytes(data)
    monkeypatch.setenv(tables.KV_SCALE_TABLE_ENV, str(path))
    return path


def serve(tmp_path, model, decoder, monkeypatch, *, method=VANILLA, strategy="layerwise", layout=FLOAT_LAYOUT):
    monkeypatch.setattr(harness, "_layout", lambda: layout)
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", strategy)
    served, pages = Served(tmp_path, model, method), harness.new_pages()
    harness.prepare_cold_load(served)
    connector = DocumentKVConnector(provider=harness.provider_for(decoder, tmp_path))
    harness.run_step(connector, pages, harness.schedule(connector, served))
    return served, served.cached(pages)


@pytest.mark.parametrize("strategy", ["serial", "parallel", "layerwise"])
def test_one_byte_payloads_load_as_the_nearest_step_of_the_float_ones(tmp_path, hf_model, served_decoder, monkeypatch, table, strategy):  # noqa: F811
    plain, expected = serve(tmp_path / "a", hf_model, served_decoder, monkeypatch, strategy=strategy)
    small, observed = serve(tmp_path / "b", hf_model, served_decoder, monkeypatch, strategy=strategy, layout=scaled_layout(table))

    assert small.payload.stat().st_size * 4 == plain.payload.stat().st_size and small.tokens == plain.tokens
    scales = torch.frombuffer(bytearray(table.read_bytes()), dtype=torch.float32).reshape(LAYERS, 2, KV_HEADS, HEAD_DIM)
    for layer in range(LAYERS):
        (key, value), (small_key, small_value) = expected.read(layer), observed.read(layer)
        assert bool(((small_value - value).abs() <= scales[layer, 1] * 0.5001).all()) and not torch.equal(small_value, value)
        # RoPE mixes two channels of a key, so its error is bounded by both channels' steps.
        pairs = (scales[layer, 0] + scales[layer, 0].roll(HEAD_DIM // 2, dims=-1)) * 0.5001
        assert bool(((small_key - key).abs() <= pairs).all()) and not torch.equal(small_key, key)


def test_a_method_recomputes_on_top_of_one_byte_kv(tmp_path, hf_model, served_decoder, monkeypatch, table):  # noqa: F811
    _, stored = serve(tmp_path / "vanilla", hf_model, served_decoder, monkeypatch, layout=scaled_layout(table))
    _, recomputed = serve(tmp_path / "infoflow", hf_model, served_decoder, monkeypatch, method=INFOFLOW, layout=scaled_layout(table))
    changed = (stored.read(LAYERS - 1)[1] != recomputed.read(LAYERS - 1)[1]).any(dim=-1).any(dim=-1)
    assert 0 < int(changed.sum()) < len(changed) // 2


def test_one_byte_artifacts_have_their_own_identity_and_name_their_table(tmp_path, hf_model, monkeypatch, table):  # noqa: F811
    plain = Served(tmp_path / "a", hf_model, VANILLA)
    monkeypatch.setattr(harness, "_layout", lambda: scaled_layout(table))
    small = Served(tmp_path / "b", hf_model, VANILLA)
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    assert (small.identity.kv_dtype, small.identity.layout_version) == ("int8_scaled", f"tiny-v1+int8:{digest}")
    assert small.identity.artifact_id != plain.identity.artifact_id and small.handle["layout"]["layout_version"].endswith(digest)


def test_another_table_is_refused_when_writing_and_when_loading(tmp_path, hf_model, served_decoder, monkeypatch, table):  # noqa: F811
    layout, other = scaled_layout(table), tmp_path / "other.f32"
    other.write_bytes(table.read_bytes()[:-4] + b"\x00\x00\x80\x3f")
    monkeypatch.setattr(harness, "_layout", lambda: layout)
    served, pages = Served(tmp_path / "good", hf_model, VANILLA), harness.new_pages()
    harness.prepare_cold_load(served)
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", "layerwise")
    for path, message in ((str(other), "is not the one the payload's layout names"), ("", "need CACHET_KV_SCALE_TABLE")):
        monkeypatch.setenv(tables.KV_SCALE_TABLE_ENV, path)
        with pytest.raises(ValueError, match=message):
            Served(tmp_path / f"bad-{bool(path)}", hf_model, VANILLA)
        connector = DocumentKVConnector(provider=harness.provider_for(served_decoder, tmp_path))
        with pytest.raises((ValueError, RuntimeError)):
            harness.run_step(connector, pages, harness.schedule(connector, served))
        assert not any(page.any() for page in pages.values())


def test_layouts_and_tables_are_checked():
    digest = "a" * 64
    assert scale_table_sha256("bfloat16", "qwen3-v1") is None and scale_table_sha256("int8_scaled", f"qwen3-v1+int8:{digest}") == digest
    for version in ("qwen3-v1", f"qwen3-v1+int8:{digest[:-1]}", f"+int8:{digest}", f"qwen3-v1+int8:{digest}x"):
        with pytest.raises(ValueError, match="layout_version that ends in"):
            replace(FLOAT_LAYOUT, dtype="int8_scaled", layout_version=version, bytes_per_token=FLOAT_LAYOUT.bytes_per_token // 4, kv_stride_bytes=FLOAT_LAYOUT.kv_stride_bytes // 4).validate()


def test_tables_must_hold_one_positive_scale_per_channel(tmp_path):
    shape = (1, 2, 1, 2)

    def read(values):
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.f32"
        path.write_bytes(struct.pack(f"<{len(values)}f", *values))
        return tables.read_scale_table(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), shape=shape)

    assert read([1.0, 2.0, 3.0, 4.0]).scales.shape == shape
    with pytest.raises(ValueError, match="holds 12 bytes, expected 16"):
        read([1.0, 2.0, 3.0])
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive finite"):
            read([1.0, 2.0, 3.0, bad])


def test_numbers_beyond_the_table_are_clipped():
    table = tables.KVScaleTable(torch.tensor([[[[0.5, 1.0]], [[1.0, 1.0]]]]), "x")
    stored = table.encode(0, 0, torch.tensor([[[10.2, -500.0]], [[-0.3, 126.6]]]))
    assert stored.dtype == torch.int8 and stored.tolist() == [[[20, -127]], [[-1, 127]]]
    both = torch.stack((stored, stored), dim=1)
    assert table.decode(0, both, dtype=torch.bfloat16)[:, 0].tolist() == [[[10.0, -127.0]], [[-0.5, 127.0]]]
