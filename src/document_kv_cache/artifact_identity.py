"""Portable identities and compatibility checks for reusable KV artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any


ARTIFACT_IDENTITY_RECORD_TYPE = "document_kv.artifact_identity.v2"
ADAPTER_IDENTITY_RECORD_TYPE = "document_kv.adapter_identity.v1"
ADAPTER_KIND_PROMPT_SLOTS = "prompt_slots"
ADAPTER_KIND_READER_LORA = "reader_lora"
ADAPTER_KINDS = frozenset({ADAPTER_KIND_PROMPT_SLOTS, ADAPTER_KIND_READER_LORA})
# A reader adapter trained on documents that each start at position 0. Without it a reader
# adapter reads documents at their true positions in the prompt.
DOCUMENT_POSITIONS_SEGMENT_START = "segment_start"
TOKEN_CONTRACT_RECORD_TYPE = "document_kv.token_contract.v1"
RUNTIME_IDENTITY_RECORD_TYPE = "document_kv.runtime_identity.v2"
UNRESOLVED_IDENTITY = "unresolved"
SHA256_HEX_LENGTH = 64

__all__ = [
    "ARTIFACT_IDENTITY_RECORD_TYPE",
    "ADAPTER_IDENTITY_RECORD_TYPE",
    "ADAPTER_KIND_PROMPT_SLOTS",
    "ADAPTER_KIND_READER_LORA",
    "DOCUMENT_POSITIONS_SEGMENT_START",
    "ADAPTER_KINDS",
    "TOKEN_CONTRACT_RECORD_TYPE",
    "RUNTIME_IDENTITY_RECORD_TYPE",
    "UNRESOLVED_IDENTITY",
    "AdapterIdentity",
    "ArtifactIdentity",
    "TokenContract",
    "RuntimeIdentity",
    "CompatibilityIssue",
    "RuntimeCompatibilityHandshake",
    "canonical_json_sha256",
    "method_config_digest",
    "token_ids_digest",
]


@dataclass(frozen=True, slots=True)
class TokenContract:
    """Exact tokenizer contract for one stored KV token segment."""

    tokenizer_id: str
    tokenizer_revision: str
    add_special_tokens: bool
    prompt_template_version: str
    token_count: int
    token_ids_digest: str

    def __post_init__(self) -> None:
        for name in ("tokenizer_id", "tokenizer_revision", "prompt_template_version"):
            _validate_nonempty_string(name, getattr(self, name))
        if type(self.add_special_tokens) is not bool:
            raise ValueError("add_special_tokens must be a boolean")
        _validate_positive_integer("token_count", self.token_count)
        _validate_sha256("token_ids_digest", self.token_ids_digest)

    @classmethod
    def from_token_ids(
        cls,
        token_ids: Iterable[int],
        *,
        tokenizer_id: str,
        tokenizer_revision: str,
        add_special_tokens: bool,
        prompt_template_version: str,
    ) -> "TokenContract":
        normalized = _normalized_token_ids(token_ids)
        return cls(
            tokenizer_id=tokenizer_id,
            tokenizer_revision=tokenizer_revision,
            add_special_tokens=add_special_tokens,
            prompt_template_version=prompt_template_version,
            token_count=len(normalized),
            token_ids_digest=token_ids_digest(normalized),
        )

    @property
    def fingerprint(self) -> str:
        return canonical_json_sha256(self.to_record())

    def verifies(self, token_ids: Iterable[int]) -> bool:
        normalized = _normalized_token_ids(token_ids)
        return len(normalized) == self.token_count and token_ids_digest(normalized) == self.token_ids_digest

    def require_match(self, token_ids: Iterable[int], *, label: str = "runtime token ids") -> None:
        if not self.verifies(token_ids):
            raise ValueError(
                f"{label} do not satisfy token contract "
                f"{self.fingerprint} (expected {self.token_count} tokens)"
            )

    def to_record(self) -> dict[str, Any]:
        return {
            "record_type": TOKEN_CONTRACT_RECORD_TYPE,
            **asdict(self),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "TokenContract":
        values = _closed_record(
            record,
            record_type=TOKEN_CONTRACT_RECORD_TYPE,
            fields={
                "tokenizer_id",
                "tokenizer_revision",
                "add_special_tokens",
                "prompt_template_version",
                "token_count",
                "token_ids_digest",
            },
        )
        return cls(**values)


_PROMPT_SLOT_ADAPTER_FIELDS = (
    "adapter_sha256",
    "header_slots",
    "trailer_slots",
    "placeholder_token_id",
    "source",
    "train_config_sha256",
)
_READER_LORA_ADAPTER_FIELDS = (
    "kind",
    "adapter_sha256",
    "source",
    "train_config_sha256",
    "rank",
    "alpha",
    "target_modules",
    "layers",
    "base_model_id",
    "base_model_revision",
    "merged_checkpoint_sha256",
)


@dataclass(frozen=True, slots=True)
class AdapterIdentity:
    """A trained adapter a method's artifacts depend on.

    Two kinds exist:

    - ``prompt_slots`` (KV Packet): trained vectors written into reserved prompt
      slots. Each document is wrapped in ``header_slots`` and ``trailer_slots``
      adapter vectors; each slot occupies one prompt position holding
      ``placeholder_token_id``, and the stored KV for those positions comes from
      the adapter rather than from the placeholder's embedding.
    - ``reader_lora`` (Attuner): a LoRA on the served model's ``target_modules``
      in ``layers`` that lets it read KV computed by the unmodified base model.
      The artifacts hold the base model's KV, and the engine must serve the
      checkpoint with the adapter merged in, whose file digest is
      ``merged_checkpoint_sha256``. It uses no prompt slots.
      ``document_positions="segment_start"`` marks an adapter trained to read each
      segment's keys at positions counted from the segment's own start, which is how
      they are then injected. The rest of the prompt keeps its true positions.

    A ``prompt_slots`` record omits ``kind``, and a record at true positions omits
    ``document_positions``, so identities written before either existed keep their
    artifact ids.
    """

    adapter_sha256: str
    header_slots: int = 0
    trailer_slots: int = 0
    placeholder_token_id: int | None = None
    source: str = ""
    train_config_sha256: str | None = None
    kind: str = ADAPTER_KIND_PROMPT_SLOTS
    rank: int | None = None
    alpha: float | None = None
    target_modules: tuple[str, ...] | None = None
    layers: tuple[int, ...] | None = None
    base_model_id: str | None = None
    base_model_revision: str | None = None
    merged_checkpoint_sha256: str | None = None
    document_positions: str | None = None

    def __post_init__(self) -> None:
        _validate_sha256("adapter_sha256", self.adapter_sha256)
        _validate_nonempty_string("source", self.source)
        if self.train_config_sha256 is not None:
            _validate_sha256("train_config_sha256", self.train_config_sha256)
        if self.kind == ADAPTER_KIND_PROMPT_SLOTS:
            self._validate_prompt_slots()
        elif self.kind == ADAPTER_KIND_READER_LORA:
            self._validate_reader_lora()
        else:
            raise ValueError(f"adapter kind must be one of {sorted(ADAPTER_KINDS)}")

    def _validate_prompt_slots(self) -> None:
        for name in ("header_slots", "trailer_slots", "placeholder_token_id"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.header_slots + self.trailer_slots == 0:
            raise ValueError("an adapter must have at least one header or trailer slot")
        reader_fields = [name for name in _READER_LORA_ADAPTER_FIELDS[4:] if getattr(self, name) is not None]
        if self.document_positions is not None:
            reader_fields.append("document_positions")
        if reader_fields:
            raise ValueError(f"a prompt_slots adapter takes no reader fields: {reader_fields}")

    def _validate_reader_lora(self) -> None:
        if self.header_slots or self.trailer_slots or self.placeholder_token_id is not None:
            raise ValueError("a reader_lora adapter uses no prompt slots or placeholder")
        if self.train_config_sha256 is None:
            raise ValueError("a reader_lora adapter requires train_config_sha256")
        _validate_positive_integer("rank", self.rank)
        alpha = self.alpha
        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not math.isfinite(float(alpha))
            or alpha <= 0
        ):
            raise ValueError("alpha must be a positive finite number")
        if isinstance(alpha, int):
            # As for rope_theta: 16 and 16.0 must not give one adapter two ids.
            object.__setattr__(self, "alpha", float(alpha))
        target_modules = _string_tuple("target_modules", self.target_modules)
        if len(set(target_modules)) != len(target_modules):
            raise ValueError("target_modules must not repeat a module")
        object.__setattr__(self, "target_modules", target_modules)
        layers = self.layers
        if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence) or not layers:
            raise ValueError("layers must be a non-empty sequence of layer indices")
        if any(type(layer) is not int or layer < 0 for layer in layers) or list(layers) != sorted(set(layers)):
            raise ValueError("layers must be strictly increasing non-negative integers")
        object.__setattr__(self, "layers", tuple(layers))
        for name in ("base_model_id", "base_model_revision"):
            _validate_nonempty_string(name, getattr(self, name))
        if self.base_model_revision == UNRESOLVED_IDENTITY:
            raise ValueError("base_model_revision must be a resolved revision")
        _validate_sha256("merged_checkpoint_sha256", self.merged_checkpoint_sha256)
        if self.document_positions not in (None, DOCUMENT_POSITIONS_SEGMENT_START):
            raise ValueError(f"document_positions must be {DOCUMENT_POSITIONS_SEGMENT_START!r} or None")

    def to_record(self) -> dict[str, Any]:
        names = _PROMPT_SLOT_ADAPTER_FIELDS if self.kind == ADAPTER_KIND_PROMPT_SLOTS else _READER_LORA_ADAPTER_FIELDS
        record: dict[str, Any] = {"record_type": ADAPTER_IDENTITY_RECORD_TYPE}
        for name in names:
            value = getattr(self, name)
            record[name] = list(value) if isinstance(value, tuple) else value
        if self.document_positions is not None:
            record["document_positions"] = self.document_positions
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "AdapterIdentity":
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping")
        if "kind" not in record:
            return cls(**_closed_record(record, record_type=ADAPTER_IDENTITY_RECORD_TYPE, fields=set(_PROMPT_SLOT_ADAPTER_FIELDS)))
        if record["kind"] != ADAPTER_KIND_READER_LORA:
            # A prompt_slots record never names its kind, so each identity has one record.
            raise ValueError(f"adapter record kind must be {ADAPTER_KIND_READER_LORA!r} when present")
        values = _closed_record(
            record, record_type=ADAPTER_IDENTITY_RECORD_TYPE, fields=set(_READER_LORA_ADAPTER_FIELDS), optional_fields={"document_positions"}
        )
        if values.get("document_positions", "") is None:
            raise ValueError("an adapter record at true positions omits document_positions")
        for name in ("target_modules", "layers"):
            if isinstance(values[name], list):
                values[name] = tuple(values[name])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    """Immutable identity for method semantics and generated KV bytes."""

    method_id: str
    method_version: str
    method_config_digest: str
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    lora_id: str
    prompt_template_version: str
    layout_version: str
    kv_dtype: str
    block_size: int
    payload_axis_order: str
    key_position_encoding: str = "stored_post_rope"
    rope_theta: float | None = None
    rope_rotary_dim: int | None = None
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    generator_family: str = "transformers"
    generator_version: str = UNRESOLVED_IDENTITY
    artifact_format_id: str = "raw_kv"
    artifact_format_version: str = "1"
    runtime_kv_dtype: str | None = None
    adapter: AdapterIdentity | None = None

    def __post_init__(self) -> None:
        if self.adapter is not None and not isinstance(self.adapter, AdapterIdentity):
            raise TypeError("adapter must be an AdapterIdentity or None")
        for name in (
            "method_id",
            "method_version",
            "model_id",
            "model_revision",
            "tokenizer_id",
            "tokenizer_revision",
            "lora_id",
            "prompt_template_version",
            "layout_version",
            "kv_dtype",
            "payload_axis_order",
            "key_position_encoding",
            "generator_family",
            "generator_version",
            "artifact_format_id",
            "artifact_format_version",
        ):
            _validate_nonempty_string(name, getattr(self, name))
        runtime_kv_dtype = self.kv_dtype if self.runtime_kv_dtype is None else self.runtime_kv_dtype
        _validate_nonempty_string("runtime_kv_dtype", runtime_kv_dtype)
        object.__setattr__(self, "runtime_kv_dtype", runtime_kv_dtype)
        _validate_sha256("method_config_digest", self.method_config_digest)
        for name in ("block_size", "tensor_parallel_size", "pipeline_parallel_size"):
            _validate_positive_integer(name, getattr(self, name))
        _validate_rope_identity(
            key_position_encoding=self.key_position_encoding,
            rope_theta=self.rope_theta,
            rope_rotary_dim=self.rope_rotary_dim,
        )
        if isinstance(self.rope_theta, int):
            # JSON encodes 5000000 and 5000000.0 differently, which would give
            # one geometry two artifact ids.
            rope_theta = float(self.rope_theta)
            if rope_theta != self.rope_theta:
                raise ValueError("rope_theta must be exactly representable as a float")
            object.__setattr__(self, "rope_theta", rope_theta)

    @property
    def artifact_id(self) -> str:
        return canonical_json_sha256(self.to_record())

    @property
    def has_unresolved_fields(self) -> bool:
        return any(
            value == UNRESOLVED_IDENTITY
            for value in (
                self.model_revision,
                self.tokenizer_revision,
                self.generator_version,
                self.artifact_format_id,
                self.artifact_format_version,
                self.runtime_kv_dtype,
            )
        )

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"record_type": ARTIFACT_IDENTITY_RECORD_TYPE}
        for item in fields(self):
            if item.name != "adapter":
                record[item.name] = getattr(self, item.name)
        # Omitted when unset so identities without an adapter keep their ids.
        if self.adapter is not None:
            record["adapter"] = self.adapter.to_record()
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "ArtifactIdentity":
        values = _closed_record(
            record,
            record_type=ARTIFACT_IDENTITY_RECORD_TYPE,
            optional_fields={"adapter"},
            fields={
                "method_id",
                "method_version",
                "method_config_digest",
                "model_id",
                "model_revision",
                "tokenizer_id",
                "tokenizer_revision",
                "lora_id",
                "prompt_template_version",
                "layout_version",
                "kv_dtype",
                "block_size",
                "payload_axis_order",
                "key_position_encoding",
                "rope_theta",
                "rope_rotary_dim",
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "generator_family",
                "generator_version",
                "artifact_format_id",
                "artifact_format_version",
                "runtime_kv_dtype",
            },
        )
        if "adapter" in values:
            adapter_record = values["adapter"]
            if not isinstance(adapter_record, Mapping):
                raise TypeError("adapter must be an adapter identity record")
            values["adapter"] = AdapterIdentity.from_record(adapter_record)
        return cls(**values)


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    """Identity reported by a serving runtime before KV injection."""

    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    lora_id: str
    prompt_template_version: str
    layout_version: str
    kv_dtype: str
    block_size: int
    payload_axis_order: str
    key_position_encoding: str = "stored_post_rope"
    rope_theta: float | None = None
    rope_rotary_dim: int | None = None
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1

    def __post_init__(self) -> None:
        for name in (
            "model_id",
            "model_revision",
            "tokenizer_id",
            "tokenizer_revision",
            "lora_id",
            "prompt_template_version",
            "layout_version",
            "kv_dtype",
            "payload_axis_order",
            "key_position_encoding",
        ):
            _validate_nonempty_string(name, getattr(self, name))
        for name in ("block_size", "tensor_parallel_size", "pipeline_parallel_size"):
            _validate_positive_integer(name, getattr(self, name))
        _validate_rope_identity(
            key_position_encoding=self.key_position_encoding,
            rope_theta=self.rope_theta,
            rope_rotary_dim=self.rope_rotary_dim,
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "record_type": RUNTIME_IDENTITY_RECORD_TYPE,
            **asdict(self),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "RuntimeIdentity":
        values = _closed_record(
            record,
            record_type=RUNTIME_IDENTITY_RECORD_TYPE,
            fields={
                "model_id",
                "model_revision",
                "tokenizer_id",
                "tokenizer_revision",
                "lora_id",
                "prompt_template_version",
                "layout_version",
                "kv_dtype",
                "block_size",
                "payload_axis_order",
                "key_position_encoding",
                "rope_theta",
                "rope_rotary_dim",
                "tensor_parallel_size",
                "pipeline_parallel_size",
            },
        )
        return cls(**values)


@dataclass(frozen=True, slots=True)
class CompatibilityIssue:
    field: str
    artifact_value: str | int | float | None
    runtime_value: str | int | float | None
    reason: str


@dataclass(frozen=True, slots=True)
class RuntimeCompatibilityHandshake:
    """Result of comparing a KV artifact with the serving runtime."""

    artifact_id: str
    compatible: bool
    issues: tuple[CompatibilityIssue, ...]

    @classmethod
    def compare(
        cls,
        artifact: ArtifactIdentity,
        runtime: RuntimeIdentity,
        *,
        reject_unresolved: bool = True,
    ) -> "RuntimeCompatibilityHandshake":
        if not isinstance(artifact, ArtifactIdentity):
            raise TypeError("artifact must be an ArtifactIdentity")
        if not isinstance(runtime, RuntimeIdentity):
            raise TypeError("runtime must be a RuntimeIdentity")
        issues: list[CompatibilityIssue] = []
        fields = (
            ("model_id", "model_id"),
            ("model_revision", "model_revision"),
            ("tokenizer_id", "tokenizer_id"),
            ("tokenizer_revision", "tokenizer_revision"),
            ("lora_id", "lora_id"),
            ("prompt_template_version", "prompt_template_version"),
            ("layout_version", "layout_version"),
            ("runtime_kv_dtype", "kv_dtype"),
            ("block_size", "block_size"),
            ("payload_axis_order", "payload_axis_order"),
            ("key_position_encoding", "key_position_encoding"),
            ("rope_theta", "rope_theta"),
            ("rope_rotary_dim", "rope_rotary_dim"),
            ("tensor_parallel_size", "tensor_parallel_size"),
            ("pipeline_parallel_size", "pipeline_parallel_size"),
        )
        for artifact_field, runtime_field in fields:
            artifact_value = getattr(artifact, artifact_field)
            runtime_value = getattr(runtime, runtime_field)
            if reject_unresolved and (
                artifact_value == UNRESOLVED_IDENTITY or runtime_value == UNRESOLVED_IDENTITY
            ):
                issues.append(
                    CompatibilityIssue(
                        field=runtime_field,
                        artifact_value=artifact_value,
                        runtime_value=runtime_value,
                        reason="identity is unresolved",
                    )
                )
            elif artifact_value != runtime_value:
                issues.append(
                    CompatibilityIssue(
                        field=runtime_field,
                        artifact_value=artifact_value,
                        runtime_value=runtime_value,
                        reason="values differ",
                    )
                )
        return cls(
            artifact_id=artifact.artifact_id,
            compatible=not issues,
            issues=tuple(issues),
        )

    def require_compatible(self) -> None:
        if self.compatible:
            return
        details = "; ".join(
            f"{issue.field}: artifact={issue.artifact_value!r}, "
            f"runtime={issue.runtime_value!r} ({issue.reason})"
            for issue in self.issues
        )
        raise ValueError(f"KV artifact {self.artifact_id} is incompatible with runtime: {details}")


def canonical_json_sha256(value: Mapping[str, Any] | Sequence[Any]) -> str:
    """Hash a JSON-compatible value using one canonical representation."""

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def method_config_digest(config: Mapping[str, Any]) -> str:
    if not isinstance(config, Mapping):
        raise TypeError("method config must be a mapping")
    return canonical_json_sha256(dict(config))


def token_ids_digest(token_ids: Iterable[int]) -> str:
    """Hash token ids without depending on host integer width or endianness."""

    normalized = _normalized_token_ids(token_ids)
    return canonical_json_sha256({"token_ids": list(normalized)})


def _normalized_token_ids(token_ids: Iterable[int]) -> tuple[int, ...]:
    if isinstance(token_ids, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError("token_ids must be an iterable of integers")
    try:
        normalized = tuple(token_ids)
    except TypeError as exc:
        raise TypeError("token_ids must be an iterable of integers") from exc
    if not normalized:
        raise ValueError("token_ids must contain at least one token")
    for token_id in normalized:
        if type(token_id) is not int:
            raise TypeError("token_ids entries must be integers")
        if token_id < 0:
            raise ValueError("token_ids entries must be non-negative")
    return normalized


def _closed_record(
    record: Mapping[str, Any],
    *,
    record_type: str,
    fields: set[str],
    optional_fields: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    optional = optional_fields or set()
    allowed = fields | optional | {"record_type"}
    unsupported = sorted(str(key) for key in record if key not in allowed)
    if unsupported:
        raise ValueError(f"record has unsupported keys: {unsupported}")
    if record.get("record_type") != record_type:
        raise ValueError(f"record_type must be {record_type!r}")
    missing = sorted(field for field in fields if field not in record)
    if missing:
        raise ValueError(f"record is missing required keys: {missing}")
    return {field: record[field] for field in fields | (optional & set(record))}


def _validate_nonempty_string(name: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _validate_rope_identity(
    *,
    key_position_encoding: str,
    rope_theta: float | None,
    rope_rotary_dim: int | None,
) -> None:
    if key_position_encoding not in {
        "stored_post_rope",
        "pre_rope",
    }:
        raise ValueError(
            "key_position_encoding must be stored_post_rope or pre_rope"
        )
    if (rope_theta is None) != (rope_rotary_dim is None):
        raise ValueError(
            "rope_theta and rope_rotary_dim must be provided together"
        )
    if key_position_encoding == "pre_rope" and (
        rope_theta is None or rope_rotary_dim is None
    ):
        raise ValueError(
            f"{key_position_encoding} identity requires RoPE parameters"
        )
    if rope_theta is not None and (
        not isinstance(rope_theta, (int, float))
        or isinstance(rope_theta, bool)
        or not math.isfinite(float(rope_theta))
        or rope_theta <= 0
    ):
        raise ValueError("rope_theta must be a positive finite number or None")
    if rope_rotary_dim is not None and (
        type(rope_rotary_dim) is not int
        or rope_rotary_dim <= 0
        or rope_rotary_dim % 2
    ):
        raise ValueError(
            "rope_rotary_dim must be a positive even integer or None"
        )


def _validate_positive_integer(name: str, value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _string_tuple(name: str, value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{name} must be a non-empty sequence of strings")
    for item in value:
        _validate_nonempty_string(name, item)
    return tuple(value)


def _validate_sha256(name: str, value: object) -> None:
    if (
        not isinstance(value, str)
        or len(value) != SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
