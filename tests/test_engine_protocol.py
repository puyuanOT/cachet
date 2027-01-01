import hashlib

import pytest

from document_kv_cache.engine_protocol import (
    KVCacheHandle,
    KVLayout,
    KVPayloadAxisOrder,
    KVSegment,
    PayloadChunkChecksum,
    kv_payload_axis_order_from_value,
    payload_chunk_digests_sha256,
)


def layout(**overrides) -> KVLayout:
    values = {
        "model_id": "toy-model",
        "lora_id": "base",
        "layout_version": "toy-v1",
        "dtype": "int8",
        "num_layers": 1,
        "block_size": 8,
        "bytes_per_token": 1,
    }
    values.update(overrides)
    return KVLayout(**values)


def test_kv_layout_defaults_to_token_major_payload_axis_order():
    assert layout().payload_axis_order is KVPayloadAxisOrder.TOKEN_MAJOR


def test_kv_layout_normalizes_layer_major_payload_axis_order_to_enum():
    assert layout(payload_axis_order="layer_major").payload_axis_order is KVPayloadAxisOrder.LAYER_MAJOR
    # Whitespace and case variants normalize to the same enum member.
    assert layout(payload_axis_order="  LAYER_MAJOR  ").payload_axis_order is KVPayloadAxisOrder.LAYER_MAJOR
    # Enum members pass through unchanged.
    assert (
        layout(payload_axis_order=KVPayloadAxisOrder.LAYER_MAJOR).payload_axis_order
        is KVPayloadAxisOrder.LAYER_MAJOR
    )


def test_kv_layout_rejects_unknown_payload_axis_order():
    with pytest.raises(ValueError, match="Unsupported payload_axis_order"):
        layout(payload_axis_order="head_major")


def test_kv_payload_axis_order_from_value_normalizes_and_rejects_junk():
    assert kv_payload_axis_order_from_value("token_major") is KVPayloadAxisOrder.TOKEN_MAJOR
    assert kv_payload_axis_order_from_value(" Layer_Major ") is KVPayloadAxisOrder.LAYER_MAJOR
    assert kv_payload_axis_order_from_value(KVPayloadAxisOrder.LAYER_MAJOR) is KVPayloadAxisOrder.LAYER_MAJOR

    with pytest.raises(ValueError, match="Unsupported payload_axis_order 'nonsense'"):
        kv_payload_axis_order_from_value("nonsense")
    with pytest.raises(ValueError, match="custom_field"):
        kv_payload_axis_order_from_value("bogus", field_name="custom_field")


CHUNK_GEOMETRY = {
    "total_tokens": 100,
    "num_layers": 2,
    "bytes_per_token": 8,
    "token_chunk_tokens": 64,
    "layer_chunk_tokens": 256,
}
CHUNK_DIGESTS = {
    "token_chunk_sha256": ["a" * 64, "b" * 64],
    "layer_chunk_sha256": [["c" * 64], ["d" * 64]],
}


def test_payload_chunk_digests_sha256_covers_the_geometry_and_every_digest_in_order():
    value = payload_chunk_digests_sha256(**CHUNK_GEOMETRY, **CHUNK_DIGESTS)

    assert len(value) == 64
    assert payload_chunk_digests_sha256(**CHUNK_GEOMETRY, **CHUNK_DIGESTS) == value
    assert payload_chunk_digests_sha256(**{**CHUNK_GEOMETRY, "bytes_per_token": 16}, **CHUNK_DIGESTS) != value
    assert payload_chunk_digests_sha256(**{**CHUNK_GEOMETRY, "total_tokens": 99}, **CHUNK_DIGESTS) != value
    assert (
        payload_chunk_digests_sha256(
            **CHUNK_GEOMETRY,
            token_chunk_sha256=["b" * 64, "a" * 64],
            layer_chunk_sha256=CHUNK_DIGESTS["layer_chunk_sha256"],
        )
        != value
    )
    assert (
        payload_chunk_digests_sha256(
            **CHUNK_GEOMETRY,
            token_chunk_sha256=CHUNK_DIGESTS["token_chunk_sha256"],
            layer_chunk_sha256=[["d" * 64], ["c" * 64]],
        )
        != value
    )


def test_payload_chunk_digests_sha256_rejects_wrong_counts_and_malformed_digests():
    with pytest.raises(ValueError, match="expected 2 token chunk digests, got 1"):
        payload_chunk_digests_sha256(
            **CHUNK_GEOMETRY,
            token_chunk_sha256=["a" * 64],
            layer_chunk_sha256=CHUNK_DIGESTS["layer_chunk_sha256"],
        )
    with pytest.raises(ValueError, match="expected 2 layers of 1 layer chunk digests"):
        payload_chunk_digests_sha256(
            **CHUNK_GEOMETRY,
            token_chunk_sha256=CHUNK_DIGESTS["token_chunk_sha256"],
            layer_chunk_sha256=[["c" * 64]],
        )
    with pytest.raises(ValueError, match="num_layers must be positive"):
        payload_chunk_digests_sha256(**{**CHUNK_GEOMETRY, "num_layers": 0}, **CHUNK_DIGESTS)
    for malformed in ("A" * 64, "a" * 63, "a" * 62 + " a", "g" * 64, 7):
        with pytest.raises(ValueError, match="lowercase hex digests"):
            payload_chunk_digests_sha256(
                **CHUNK_GEOMETRY,
                token_chunk_sha256=["a" * 64, malformed],
                layer_chunk_sha256=CHUNK_DIGESTS["layer_chunk_sha256"],
            )


def test_payload_chunk_checksum_records_round_trip_and_reject_malformed_values():
    checksum = PayloadChunkChecksum(token_chunk_tokens=64, layer_chunk_tokens=256, sha256="0" * 64)
    record = checksum.to_record()

    assert record == {"token_chunk_tokens": 64, "layer_chunk_tokens": 256, "sha256": "0" * 64}
    assert PayloadChunkChecksum.from_record(record) == checksum
    with pytest.raises(TypeError, match="must be a mapping"):
        PayloadChunkChecksum.from_record("0" * 64)
    with pytest.raises(ValueError, match="must have exactly layer_chunk_tokens, sha256, token_chunk_tokens"):
        PayloadChunkChecksum.from_record({**record, "token_chunk_sha256": []})
    with pytest.raises(ValueError, match="multiple of token_chunk_tokens"):
        PayloadChunkChecksum.from_record({**record, "layer_chunk_tokens": 100})
    with pytest.raises(ValueError, match="token_chunk_tokens must be a positive integer"):
        PayloadChunkChecksum.from_record({**record, "token_chunk_tokens": True})
    with pytest.raises(ValueError, match="sha256 must be a lowercase SHA-256"):
        PayloadChunkChecksum.from_record({**record, "sha256": "F" * 64})


def test_payload_chunk_checksums_name_a_chunk_digest_other_than_sha256():
    checksum = PayloadChunkChecksum(token_chunk_tokens=64, layer_chunk_tokens=256, sha256="0" * 64, chunk_digest="blake3")
    record = checksum.to_record()

    assert record == {"token_chunk_tokens": 64, "layer_chunk_tokens": 256, "sha256": "0" * 64, "chunk_digest": "blake3"}
    assert PayloadChunkChecksum.from_record(record) == checksum
    with pytest.raises(ValueError, match="must be one of sha256, blake3"):
        PayloadChunkChecksum.from_record({**record, "chunk_digest": "md5"})
    digests = {
        "total_tokens": 1, "num_layers": 1, "bytes_per_token": 1, "token_chunk_tokens": 1, "layer_chunk_tokens": 1,
        "token_chunk_sha256": ("0" * 64,), "layer_chunk_sha256": (("1" * 64,),),
    }
    assert payload_chunk_digests_sha256(**digests) == payload_chunk_digests_sha256(**digests, chunk_digest="sha256")
    assert payload_chunk_digests_sha256(**digests) != payload_chunk_digests_sha256(**digests, chunk_digest="blake3")


def chunk_checksummed_handle(**overrides) -> KVCacheHandle:
    values = {
        "request_id": "req-1",
        "handle_uri": "document-kv://req-1",
        "layout": layout(num_layers=2, bytes_per_token=8),
        "segments": (KVSegment("doc-a", "document_static", "static", 0, 2, 0, 16),),
        "total_tokens": 2,
        "total_bytes": 16,
        "payload_checksum": hashlib.sha256(bytes(16)).hexdigest(),
        "payload_chunk_checksum": PayloadChunkChecksum(64, 256, "0" * 64),
    }
    values.update(overrides)
    return KVCacheHandle(**values)


def test_handles_carry_a_payload_chunk_checksum_only_for_checksummed_token_major_payloads():
    chunk_checksummed_handle().validate()

    with pytest.raises(TypeError, match="must be a PayloadChunkChecksum or None"):
        chunk_checksummed_handle(payload_chunk_checksum={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="requires a payload_checksum"):
        chunk_checksummed_handle(payload_checksum="").validate()
    with pytest.raises(ValueError, match="requires a token_major payload"):
        chunk_checksummed_handle(
            layout=layout(num_layers=2, bytes_per_token=8, payload_axis_order="layer_major")
        ).validate()
    with pytest.raises(ValueError, match="divide evenly by num_layers"):
        chunk_checksummed_handle(
            layout=layout(num_layers=3, bytes_per_token=8),
        ).validate()
