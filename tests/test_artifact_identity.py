import pytest

from document_kv_cache.artifact_identity import (
    AdapterIdentity,
    ArtifactIdentity,
    RuntimeCompatibilityHandshake,
    RuntimeIdentity,
    TokenContract,
    UNRESOLVED_IDENTITY,
    method_config_digest,
    token_ids_digest,
)


def _artifact(**overrides):
    values = {
        "method_id": "vanilla_prefill",
        "method_version": "1",
        "method_config_digest": method_config_digest({"pre_rope": False}),
        "model_id": "qwen3:4b-instruct",
        "model_revision": "model-sha",
        "tokenizer_id": "Qwen/Qwen3-4B-Instruct-2507",
        "tokenizer_revision": "tokenizer-sha",
        "lora_id": "none",
        "prompt_template_version": "v1",
        "layout_version": "qwen3-v1",
        "kv_dtype": "bfloat16",
        "block_size": 16,
        "payload_axis_order": "token_major",
    }
    values.update(overrides)
    return ArtifactIdentity(**values)


def _runtime(**overrides):
    artifact = _artifact()
    values = {
        "model_id": artifact.model_id,
        "model_revision": artifact.model_revision,
        "tokenizer_id": artifact.tokenizer_id,
        "tokenizer_revision": artifact.tokenizer_revision,
        "lora_id": artifact.lora_id,
        "prompt_template_version": artifact.prompt_template_version,
        "layout_version": artifact.layout_version,
        "kv_dtype": artifact.kv_dtype,
        "block_size": artifact.block_size,
        "payload_axis_order": artifact.payload_axis_order,
        "key_position_encoding": artifact.key_position_encoding,
        "rope_theta": artifact.rope_theta,
        "rope_rotary_dim": artifact.rope_rotary_dim,
    }
    values.update(overrides)
    return RuntimeIdentity(**values)


def test_artifact_identity_is_stable_and_round_trips():
    artifact = _artifact()

    assert len(artifact.artifact_id) == 64
    assert ArtifactIdentity.from_record(artifact.to_record()) == artifact
    assert _artifact().artifact_id == artifact.artifact_id


def test_integral_rope_theta_has_the_float_artifact_identity():
    as_float = _artifact(
        key_position_encoding="pre_rope",
        rope_theta=5_000_000.0,
        rope_rotary_dim=128,
    )
    as_int = _artifact(
        key_position_encoding="pre_rope",
        rope_theta=5_000_000,
        rope_rotary_dim=128,
    )

    assert as_float.artifact_id == (
        "12c658e71345b91c7ea9f585cd0ec50c8f5ffa08000eae74133358935558fc33"
    )
    assert as_int.artifact_id == as_float.artifact_id
    assert type(as_int.rope_theta) is float
    assert as_int.to_record() == as_float.to_record()
    assert (
        ArtifactIdentity.from_record({**as_float.to_record(), "rope_theta": 5_000_000})
        .artifact_id
        == as_float.artifact_id
    )


def test_rope_theta_must_be_exactly_representable_as_a_float():
    with pytest.raises(ValueError, match="exactly representable"):
        _artifact(
            key_position_encoding="pre_rope",
            rope_theta=2**53 + 1,
            rope_rotary_dim=128,
        )


def _adapter(**overrides):
    values = {
        "adapter_sha256": "a" * 64,
        "header_slots": 8,
        "trailer_slots": 8,
        "placeholder_token_id": 151662,
        "source": "github.com/ChuangtaoChen-TUM/KVPacket@abc8d2c:packet_wrapper/qwen_3_4b/musique/8_8.pt",
        "train_config_sha256": "b" * 64,
    }
    values.update(overrides)
    return AdapterIdentity(**values)


def test_adapter_identity_is_part_of_the_artifact_id_only_when_present():
    plain = _artifact()
    wrapped = _artifact(adapter=_adapter())

    assert "adapter" not in plain.to_record()
    assert wrapped.to_record()["adapter"]["record_type"] == "document_kv.adapter_identity.v1"
    assert ArtifactIdentity.from_record(wrapped.to_record()) == wrapped
    assert wrapped.artifact_id != plain.artifact_id
    assert _artifact(adapter=_adapter(adapter_sha256="c" * 64)).artifact_id != wrapped.artifact_id
    assert AdapterIdentity.from_record(_adapter(train_config_sha256=None).to_record()).train_config_sha256 is None


def test_adapter_identity_rejects_malformed_values_and_records():
    with pytest.raises(ValueError, match="at least one header or trailer slot"):
        _adapter(header_slots=0, trailer_slots=0)
    with pytest.raises(ValueError, match="placeholder_token_id"):
        _adapter(placeholder_token_id=-1)
    with pytest.raises(ValueError, match="adapter_sha256"):
        _adapter(adapter_sha256="A" * 64)
    with pytest.raises(TypeError, match="AdapterIdentity"):
        _artifact(adapter={"adapter_sha256": "a" * 64})

    record = _artifact(adapter=_adapter()).to_record()
    record["adapter"] = {**record["adapter"], "rank": 4}
    with pytest.raises(ValueError, match="unsupported keys"):
        ArtifactIdentity.from_record(record)
    record["adapter"] = None
    with pytest.raises(TypeError, match="adapter identity record"):
        ArtifactIdentity.from_record(record)


def _reader(**overrides):
    values = {
        "kind": "reader_lora",
        "adapter_sha256": "a" * 64,
        "source": "attuner-quality-v2-canary:hotpotqa",
        "train_config_sha256": "b" * 64,
        "rank": 8,
        "alpha": 16.0,
        "target_modules": ("q_proj",),
        "layers": tuple(range(36)),
        "base_model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "base_model_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "merged_checkpoint_sha256": "c" * 64,
    }
    values.update(overrides)
    return AdapterIdentity(**values)


def test_prompt_slot_adapter_records_keep_their_pre_kind_keys():
    record = _adapter().to_record()

    assert set(record) == {
        "record_type",
        "adapter_sha256",
        "header_slots",
        "trailer_slots",
        "placeholder_token_id",
        "source",
        "train_config_sha256",
    }
    assert _adapter().kind == "prompt_slots"
    with pytest.raises(ValueError, match="kind must be 'reader_lora'"):
        AdapterIdentity.from_record({**record, "kind": "prompt_slots"})


def test_reader_lora_adapter_round_trips_and_binds_its_merged_checkpoint():
    reader = _reader()
    record = reader.to_record()

    assert record["kind"] == "reader_lora"
    assert "placeholder_token_id" not in record and "header_slots" not in record
    assert record["layers"] == list(range(36)) and record["target_modules"] == ["q_proj"]
    assert AdapterIdentity.from_record(record) == reader
    assert ArtifactIdentity.from_record(_artifact(adapter=reader).to_record()).adapter == reader
    assert _reader(alpha=16).to_record() == record
    assert _artifact(adapter=_reader(merged_checkpoint_sha256="d" * 64)).artifact_id != _artifact(adapter=reader).artifact_id


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"placeholder_token_id": 7}, "no prompt slots"),
        ({"header_slots": 1}, "no prompt slots"),
        ({"train_config_sha256": None}, "train_config_sha256"),
        ({"rank": 0}, "rank"),
        ({"alpha": float("nan")}, "alpha"),
        ({"target_modules": ()}, "target_modules"),
        ({"target_modules": ("q_proj", "q_proj")}, "repeat"),
        ({"layers": (1, 0)}, "strictly increasing"),
        ({"layers": ()}, "layers"),
        ({"base_model_revision": "unresolved"}, "resolved revision"),
        ({"merged_checkpoint_sha256": None}, "merged_checkpoint_sha256"),
        ({"document_positions": "absolute"}, "document_positions must be 'segment_start' or None"),
        ({"kind": "other"}, "adapter kind"),
    ),
)
def test_reader_lora_adapter_rejects_malformed_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        _reader(**overrides)


def test_prompt_slot_adapter_rejects_reader_fields():
    with pytest.raises(ValueError, match="no reader fields"):
        _adapter(rank=8)
    with pytest.raises(ValueError, match="no reader fields.*document_positions"):
        _adapter(document_positions="segment_start")


def test_local_document_positions_are_part_of_a_reader_adapters_identity_only_when_used():
    assert "document_positions" not in _reader().to_record()
    local = _reader(document_positions="segment_start")
    assert local.to_record() == {**_reader().to_record(), "document_positions": "segment_start"}
    assert AdapterIdentity.from_record(local.to_record()) == local
    assert _artifact(adapter=local).artifact_id != _artifact(adapter=_reader()).artifact_id
    with pytest.raises(ValueError, match="true positions omits document_positions"):
        AdapterIdentity.from_record({**_reader().to_record(), "document_positions": None})


def test_method_config_digest_is_key_order_independent():
    assert method_config_digest({"a": 1, "b": False}) == method_config_digest({"b": False, "a": 1})


def test_token_contract_binds_exact_token_sequence():
    contract = TokenContract.from_token_ids(
        [1, 2, 3],
        tokenizer_id="tokenizer",
        tokenizer_revision="revision",
        add_special_tokens=False,
        prompt_template_version="v1",
    )

    assert contract.token_ids_digest == token_ids_digest([1, 2, 3])
    assert TokenContract.from_record(contract.to_record()) == contract
    assert contract.verifies([1, 2, 3])
    assert not contract.verifies([1, 3, 2])
    with pytest.raises(ValueError, match="do not satisfy token contract"):
        contract.require_match([1, 2, 4])


def test_runtime_handshake_accepts_exact_identity():
    handshake = RuntimeCompatibilityHandshake.compare(_artifact(), _runtime())

    assert handshake.compatible
    assert handshake.issues == ()
    handshake.require_compatible()


def test_runtime_handshake_reports_every_mismatch():
    handshake = RuntimeCompatibilityHandshake.compare(
        _artifact(),
        _runtime(model_revision="different", block_size=32),
    )

    assert not handshake.compatible
    assert {issue.field for issue in handshake.issues} == {"model_revision", "block_size"}
    with pytest.raises(ValueError, match="model_revision"):
        handshake.require_compatible()


def test_runtime_handshake_binds_rope_position_identity():
    artifact = _artifact(
        key_position_encoding="pre_rope",
        rope_theta=10_000.0,
        rope_rotary_dim=128,
    )
    runtime = _runtime(
        key_position_encoding="pre_rope",
        rope_theta=500_000.0,
        rope_rotary_dim=128,
    )

    handshake = RuntimeCompatibilityHandshake.compare(
        artifact,
        runtime,
    )

    assert not handshake.compatible
    assert {issue.field for issue in handshake.issues} == {"rope_theta"}


def test_runtime_handshake_rejects_unresolved_identity_by_default():
    artifact = _artifact(model_revision=UNRESOLVED_IDENTITY)
    runtime = _runtime(model_revision=UNRESOLVED_IDENTITY)

    assert not RuntimeCompatibilityHandshake.compare(artifact, runtime).compatible
    assert RuntimeCompatibilityHandshake.compare(
        artifact,
        runtime,
        reject_unresolved=False,
    ).compatible
