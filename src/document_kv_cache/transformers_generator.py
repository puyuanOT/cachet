"""Transformers-backed KV chunk generation for Cachet handoff bundles."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from inspect import signature
from typing import Any

from document_kv_cache.artifact_identity import UNRESOLVED_IDENTITY, TokenContract
from document_kv_cache.engine_protocol import (
    SCALED_INT8_DTYPE,
    KVLayout,
    KVPayloadAxisOrder,
    KVStorageLayout,
    dtype_byte_width,
    kv_payload_axis_order_from_value,
)
from document_kv_cache.kv_scale_table import scale_table_for_layout
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.model_profiles import QWEN3_4B_INSTRUCT_HF_MODEL_ID, layout_for_model
from document_kv_cache.models import KVCacheKey
from document_kv_cache.reuse_contract import PositionHandling
from document_kv_cache.workflow import (
    CacheBuildConfig,
    SourceChunk,
    SourceDocument,
    TrainingArtifacts,
)

CACHET_TRANSFORMERS_MODEL_ID_ENV = "CACHET_TRANSFORMERS_MODEL_ID"
CACHET_TRANSFORMERS_MODEL_REVISION_ENV = "CACHET_TRANSFORMERS_MODEL_REVISION"
CACHET_TRANSFORMERS_TOKENIZER_ID_ENV = "CACHET_TRANSFORMERS_TOKENIZER_ID"
CACHET_TRANSFORMERS_TOKENIZER_REVISION_ENV = "CACHET_TRANSFORMERS_TOKENIZER_REVISION"
CACHET_TRANSFORMERS_DEVICE_ENV = "CACHET_TRANSFORMERS_DEVICE"
CACHET_TRANSFORMERS_TORCH_DTYPE_ENV = "CACHET_TRANSFORMERS_TORCH_DTYPE"
CACHET_TRANSFORMERS_TRUST_REMOTE_CODE_ENV = "CACHET_TRANSFORMERS_TRUST_REMOTE_CODE"
CACHET_TRANSFORMERS_ADD_SPECIAL_TOKENS_ENV = "CACHET_TRANSFORMERS_ADD_SPECIAL_TOKENS"
CACHET_TRANSFORMERS_CACHE_AXIS_ORDER_ENV = "CACHET_TRANSFORMERS_CACHE_AXIS_ORDER"
CACHET_TRANSFORMERS_MODEL_KWARGS_JSON_ENV = "CACHET_TRANSFORMERS_MODEL_KWARGS_JSON"
CACHET_TRANSFORMERS_TOKENIZER_KWARGS_JSON_ENV = "CACHET_TRANSFORMERS_TOKENIZER_KWARGS_JSON"
CACHET_TRANSFORMERS_USE_FAST_TOKENIZER_ENV = "CACHET_TRANSFORMERS_USE_FAST_TOKENIZER"
CACHET_TRANSFORMERS_QUANTIZATION_ENV = "CACHET_TRANSFORMERS_QUANTIZATION"
CACHET_TRANSFORMERS_QUANTIZATION_CONFIG_JSON_ENV = "CACHET_TRANSFORMERS_QUANTIZATION_CONFIG_JSON"
CACHET_TRANSFORMERS_DEVICE_MAP_ENV = "CACHET_TRANSFORMERS_DEVICE_MAP"
# When truthy, capture keys BEFORE rotary position embedding (post QK-norm for
# Qwen3) so a cached chunk is position-independent and re-roped at its true offset
# during injection. Fixes multi-document positional inconsistency.
CACHET_TRANSFORMERS_PRE_ROPE_ENV = "CACHET_TRANSFORMERS_PRE_ROPE"
_CACHE_AXIS_ORDER_HEAD_MAJOR = "head_major"
_CACHE_AXIS_ORDER_TOKEN_MAJOR = "token_major"
_CACHE_AXIS_ORDERS = frozenset(
    {
        _CACHE_AXIS_ORDER_HEAD_MAJOR,
        _CACHE_AXIS_ORDER_TOKEN_MAJOR,
    }
)
_FLOAT_KV_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_FLOAT8_KV_DTYPES = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})
# Stored as one byte, computed as bf16.
_SCALED_KV_DTYPES = frozenset({SCALED_INT8_DTYPE})
_SUPPORTED_STORAGE_LAYOUTS = frozenset(
    {
        KVStorageLayout.SEPARATE_KEY_VALUE,
        KVStorageLayout.SHARED_KEY_VALUE,
    }
)

__all__ = [
    "CACHET_TRANSFORMERS_ADD_SPECIAL_TOKENS_ENV",
    "CACHET_TRANSFORMERS_CACHE_AXIS_ORDER_ENV",
    "CACHET_TRANSFORMERS_DEVICE_ENV",
    "CACHET_TRANSFORMERS_MODEL_ID_ENV",
    "CACHET_TRANSFORMERS_MODEL_REVISION_ENV",
    "CACHET_TRANSFORMERS_MODEL_KWARGS_JSON_ENV",
    "CACHET_TRANSFORMERS_QUANTIZATION_CONFIG_JSON_ENV",
    "CACHET_TRANSFORMERS_QUANTIZATION_ENV",
    "CACHET_TRANSFORMERS_TOKENIZER_ID_ENV",
    "CACHET_TRANSFORMERS_TOKENIZER_REVISION_ENV",
    "CACHET_TRANSFORMERS_TOKENIZER_KWARGS_JSON_ENV",
    "CACHET_TRANSFORMERS_TORCH_DTYPE_ENV",
    "CACHET_TRANSFORMERS_TRUST_REMOTE_CODE_ENV",
    "CACHET_TRANSFORMERS_USE_FAST_TOKENIZER_ENV",
    "CACHET_TRANSFORMERS_DEVICE_MAP_ENV",
    "CACHET_TRANSFORMERS_PRE_ROPE_ENV",
    "TransformersKVGeneratorConfig",
    "TransformersKVChunkGenerator",
    "build_post_rope_transformers_kv_chunk_generator",
    "build_pre_rope_transformers_kv_chunk_generator",
    "build_transformers_kv_chunk_generator",
]


@dataclass(frozen=True, slots=True)
class TransformersKVGeneratorConfig:
    """Configuration for loading a Hugging Face causal LM as a Cachet generator."""

    model_id: str = QWEN3_4B_INSTRUCT_HF_MODEL_ID
    model_revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    device: str | None = None
    torch_dtype: str | None = "auto"
    trust_remote_code: bool = False
    add_special_tokens: bool = False
    cache_axis_order: str = _CACHE_AXIS_ORDER_HEAD_MAJOR
    quantization: str | None = None
    quantization_config: Mapping[str, Any] = field(default_factory=dict)
    device_map: str | None = None
    model_kwargs: Mapping[str, Any] = field(default_factory=dict)
    tokenizer_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", _non_empty_string(self.model_id, "model_id"))
        if self.model_revision is not None:
            object.__setattr__(
                self,
                "model_revision",
                _non_empty_string(self.model_revision, "model_revision"),
            )
        if self.tokenizer_id is not None:
            object.__setattr__(
                self,
                "tokenizer_id",
                _non_empty_string(self.tokenizer_id, "tokenizer_id"),
            )
        if self.tokenizer_revision is not None:
            object.__setattr__(
                self,
                "tokenizer_revision",
                _non_empty_string(self.tokenizer_revision, "tokenizer_revision"),
            )
        if self.device is not None:
            object.__setattr__(self, "device", _non_empty_string(self.device, "device"))
        if self.torch_dtype is not None:
            object.__setattr__(
                self,
                "torch_dtype",
                _non_empty_string(self.torch_dtype, "torch_dtype"),
            )
        if type(self.trust_remote_code) is not bool:
            raise ValueError("trust_remote_code must be a boolean")
        if type(self.add_special_tokens) is not bool:
            raise ValueError("add_special_tokens must be a boolean")
        if self.quantization is not None:
            object.__setattr__(
                self,
                "quantization",
                _non_empty_string(self.quantization, "quantization"),
            )
        if self.device_map is not None:
            object.__setattr__(
                self,
                "device_map",
                _non_empty_string(self.device_map, "device_map"),
            )
        object.__setattr__(
            self,
            "cache_axis_order",
            _cache_axis_order_from_value(self.cache_axis_order),
        )
        object.__setattr__(
            self,
            "quantization_config",
            _json_object_mapping(self.quantization_config, "quantization_config"),
        )
        object.__setattr__(
            self,
            "model_kwargs",
            _json_object_mapping(self.model_kwargs, "model_kwargs"),
        )
        object.__setattr__(
            self,
            "tokenizer_kwargs",
            _json_object_mapping(self.tokenizer_kwargs, "tokenizer_kwargs"),
        )

    @property
    def resolved_tokenizer_id(self) -> str:
        return self.model_id if self.tokenizer_id is None else self.tokenizer_id


class TransformersKVChunkGenerator:
    """Generate Cachet ``PackChunk`` payloads from Transformers ``past_key_values``.

    The emitted payload is token-major, then layer-major, then K/V-major. That
    matches Cachet's vLLM native provider, which slices a token span, selects a
    layer, and reshapes the layer values into vLLM-owned paged KV blocks.
    """

    def __init__(
        self,
        *,
        model: object,
        tokenizer: object,
        layout: KVLayout | None = None,
        model_id: str = UNRESOLVED_IDENTITY,
        model_revision: str = UNRESOLVED_IDENTITY,
        tokenizer_id: str = UNRESOLVED_IDENTITY,
        tokenizer_revision: str = UNRESOLVED_IDENTITY,
        generator_version: str = UNRESOLVED_IDENTITY,
        add_special_tokens: bool = False,
        cache_axis_order: str = _CACHE_AXIS_ORDER_HEAD_MAJOR,
        pre_rope: bool = False,
    ) -> None:
        if model is None:
            raise TypeError("model must be provided")
        if tokenizer is None:
            raise TypeError("tokenizer must be provided")
        if type(add_special_tokens) is not bool:
            raise ValueError("add_special_tokens must be a boolean")
        if layout is not None:
            layout.validate()
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = _non_empty_string(model_id, "model_id")
        self.model_revision = _non_empty_string(model_revision, "model_revision")
        self.tokenizer_id = _non_empty_string(tokenizer_id, "tokenizer_id")
        self.tokenizer_revision = _non_empty_string(
            tokenizer_revision,
            "tokenizer_revision",
        )
        self.generator_family = "transformers"
        self.generator_version = _non_empty_string(
            generator_version,
            "generator_version",
        )
        self.layout = layout
        self.add_special_tokens = add_special_tokens
        self.cache_axis_order = _cache_axis_order_from_value(cache_axis_order)
        self.pre_rope = bool(pre_rope)
        self.position_handling = (
            PositionHandling.REROPE_AT_INJECTION
            if self.pre_rope
            else PositionHandling.STORED_POST_ROPE
        )
        self.rope_theta: float | None = None
        self.rope_rotary_dim: int | None = None
        if self.pre_rope:
            self.rope_theta, self.rope_rotary_dim = _model_rope_params(model)

    def bind_layout(self, layout: KVLayout) -> None:
        """Bind the exact caller-resolved layout without masking conflicts."""

        if not isinstance(layout, KVLayout):
            raise TypeError("layout must be a KVLayout")
        layout.validate()
        if layout.pre_rope != self.pre_rope:
            raise ValueError(
                "generator pre_rope capability conflicts with the resolved handoff layout"
            )
        if self.pre_rope and (
            layout.rope_theta != self.rope_theta
            or layout.rope_rotary_dim != self.rope_rotary_dim
        ):
            raise ValueError(
                "generator RoPE geometry conflicts with the resolved handoff layout"
            )
        if self.layout is not None and self.layout != layout:
            raise ValueError("generator layout conflicts with the resolved handoff layout")
        self.layout = layout

    @classmethod
    def from_pretrained(
        cls,
        config: TransformersKVGeneratorConfig | None = None,
        *,
        layout: KVLayout | None = None,
        pre_rope: bool = False,
    ) -> "TransformersKVChunkGenerator":
        """Load a causal LM/tokenizer pair with optional runtime dependencies."""

        resolved = config or TransformersKVGeneratorConfig()
        torch = _torch()
        transformers = _transformers()
        model_kwargs = dict(resolved.model_kwargs)
        _set_pinned_revision(
            model_kwargs,
            resolved.model_revision,
            field_name="model_kwargs.revision",
        )
        _apply_transformers_quantization_config(
            transformers,
            torch,
            model_kwargs,
            quantization=resolved.quantization,
            quantization_config=resolved.quantization_config,
        )
        if resolved.torch_dtype not in (None, "auto"):
            model_kwargs.setdefault(
                "torch_dtype",
                _torch_dtype_from_name(torch, resolved.torch_dtype),
            )
        elif resolved.torch_dtype == "auto":
            model_kwargs.setdefault("torch_dtype", "auto")
        if resolved.device_map is not None:
            model_kwargs.setdefault("device_map", resolved.device_map)
        elif resolved.device is not None and "quantization_config" in model_kwargs:
            model_kwargs.setdefault("device_map", resolved.device)
        model_kwargs.setdefault("trust_remote_code", resolved.trust_remote_code)
        tokenizer_kwargs = dict(resolved.tokenizer_kwargs)
        _set_pinned_revision(
            tokenizer_kwargs,
            resolved.tokenizer_revision,
            field_name="tokenizer_kwargs.revision",
        )
        tokenizer_kwargs.setdefault("trust_remote_code", resolved.trust_remote_code)

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            resolved.resolved_tokenizer_id,
            **tokenizer_kwargs,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            resolved.model_id,
            **model_kwargs,
        )
        if resolved.device is not None and "device_map" not in model_kwargs:
            model = model.to(resolved.device)
        evaluator = getattr(model, "eval", None)
        if callable(evaluator):
            evaluator()
        generator = cls(
            model=model,
            tokenizer=tokenizer,
            layout=layout,
            model_id=resolved.model_id,
            model_revision=resolved.model_revision or UNRESOLVED_IDENTITY,
            tokenizer_id=resolved.resolved_tokenizer_id,
            tokenizer_revision=(
                resolved.tokenizer_revision or UNRESOLVED_IDENTITY
            ),
            generator_version=_transformers_version(transformers),
            add_special_tokens=resolved.add_special_tokens,
            cache_axis_order=resolved.cache_axis_order,
            pre_rope=pre_rope,
        )
        generator.config = resolved
        return generator

    def generate(
        self,
        *,
        document: SourceDocument,
        chunk: SourceChunk,
        config: CacheBuildConfig,
        training_artifacts: TrainingArtifacts | None = None,
    ) -> PackChunk:
        if training_artifacts is not None and training_artifacts.adapter_ids:
            raise ValueError(
                "TransformersKVChunkGenerator does not apply training adapter artifacts"
            )
        layout = _layout_for_config(
            config,
            self.layout,
            pre_rope=self.pre_rope,
            rope_theta=self.rope_theta,
            rope_rotary_dim=self.rope_rotary_dim,
        )
        torch = _torch()
        inputs = self._tokenize(chunk.text)
        input_ids = _input_ids(inputs)
        token_count = int(input_ids.shape[-1])
        if token_count <= 0:
            raise ValueError("tokenized chunk must contain at least one token")
        inputs = _inputs_to_device(inputs, _model_device(self.model))
        forward_kwargs = _kv_generation_forward_kwargs(self.model)
        if self.pre_rope:
            with torch.no_grad(), _capture_pre_rope_keys(self.model) as captured_keys:
                outputs = self.model(**inputs, use_cache=True, **forward_kwargs)
            post_cache = _past_key_value_layers(_past_key_values(outputs))
            source_cache = _pre_rope_cache(
                captured_keys,
                post_cache,
                rope_theta=self.rope_theta,
                rotary_dim=self.rope_rotary_dim,
            )
        else:
            with torch.no_grad():
                outputs = self.model(**inputs, use_cache=True, **forward_kwargs)
            source_cache = _past_key_values(outputs)
        payload = _payload_from_past_key_values(
            source_cache,
            token_count=token_count,
            layout=layout,
            cache_axis_order=self.cache_axis_order,
        )
        expected_bytes = token_count * layout.bytes_per_token
        if len(payload) != expected_bytes:
            raise ValueError(
                f"generated payload length {len(payload)} != expected {expected_bytes}"
            )
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
                content_hash=hashlib.sha256(payload).hexdigest(),
                artifact_identity=config.artifact_identity_for(layout),
                token_contract=TokenContract.from_token_ids(
                    _token_id_tuple(input_ids),
                    tokenizer_id=config.tokenizer_id,
                    tokenizer_revision=config.tokenizer_revision,
                    add_special_tokens=self.add_special_tokens,
                    prompt_template_version=config.prompt_template_version,
                ),
            ),
            payload=payload,
            token_count=token_count,
            dtype=layout.dtype,
            layout_version=layout.layout_version,
            storage_layout=layout.storage_layout,
        )

    def _tokenize(self, text: str) -> Mapping[str, object]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=self.add_special_tokens,
        )
        if not isinstance(encoded, Mapping):
            raise TypeError("tokenizer must return a mapping")
        return encoded

    def logical_token_count(self, text: str) -> int:
        """Count a logical prompt with the exact tokenizer/load configuration."""

        return int(_input_ids(self._tokenize(text)).shape[-1])


def build_transformers_kv_chunk_generator() -> TransformersKVChunkGenerator:
    """Build a Transformers generator from Cachet environment variables."""

    return _build_transformers_kv_chunk_generator(
        pre_rope=_env_bool(CACHET_TRANSFORMERS_PRE_ROPE_ENV, default=False),
    )


def build_post_rope_transformers_kv_chunk_generator() -> TransformersKVChunkGenerator:
    """Build the canonical full-prefix generator with stored post-RoPE keys."""

    return _build_transformers_kv_chunk_generator(pre_rope=False)


def build_pre_rope_transformers_kv_chunk_generator() -> TransformersKVChunkGenerator:
    """Build the canonical Vanilla generator with position-independent keys."""

    return _build_transformers_kv_chunk_generator(pre_rope=True)


def _build_transformers_kv_chunk_generator(
    *,
    pre_rope: bool,
) -> TransformersKVChunkGenerator:
    config = TransformersKVGeneratorConfig(
        model_id=_env_string(CACHET_TRANSFORMERS_MODEL_ID_ENV, default=QWEN3_4B_INSTRUCT_HF_MODEL_ID),
        model_revision=_env_string(CACHET_TRANSFORMERS_MODEL_REVISION_ENV),
        tokenizer_id=_env_string(CACHET_TRANSFORMERS_TOKENIZER_ID_ENV),
        tokenizer_revision=_env_string(CACHET_TRANSFORMERS_TOKENIZER_REVISION_ENV),
        device=_env_string(CACHET_TRANSFORMERS_DEVICE_ENV),
        torch_dtype=_env_string(CACHET_TRANSFORMERS_TORCH_DTYPE_ENV, default="auto"),
        trust_remote_code=_env_bool(CACHET_TRANSFORMERS_TRUST_REMOTE_CODE_ENV, default=False),
        add_special_tokens=_env_bool(CACHET_TRANSFORMERS_ADD_SPECIAL_TOKENS_ENV, default=False),
        cache_axis_order=_env_string(
            CACHET_TRANSFORMERS_CACHE_AXIS_ORDER_ENV,
            default=_CACHE_AXIS_ORDER_HEAD_MAJOR,
        ),
        quantization=_env_string(CACHET_TRANSFORMERS_QUANTIZATION_ENV),
        quantization_config=_env_json_object(CACHET_TRANSFORMERS_QUANTIZATION_CONFIG_JSON_ENV),
        device_map=_env_string(CACHET_TRANSFORMERS_DEVICE_MAP_ENV),
        model_kwargs=_env_json_object(CACHET_TRANSFORMERS_MODEL_KWARGS_JSON_ENV),
        tokenizer_kwargs=_tokenizer_kwargs_from_env(),
    )
    return TransformersKVChunkGenerator.from_pretrained(
        config,
        pre_rope=pre_rope,
    )


def _tokenizer_kwargs_from_env() -> dict[str, Any]:
    kwargs = _env_json_object(CACHET_TRANSFORMERS_TOKENIZER_KWARGS_JSON_ENV)
    use_fast = _env_optional_bool(CACHET_TRANSFORMERS_USE_FAST_TOKENIZER_ENV)
    if use_fast is not None:
        kwargs["use_fast"] = use_fast
    return kwargs


def _layout_for_config(
    config: CacheBuildConfig,
    explicit_layout: KVLayout | None,
    *,
    pre_rope: bool,
    rope_theta: float | None,
    rope_rotary_dim: int | None,
) -> KVLayout:
    if explicit_layout is None:
        layout = layout_for_model(
            config.model_id,
            dtype=config.dtype,
            lora_id=config.lora_id,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
            payload_axis_order=config.payload_axis_order,
            pre_rope=pre_rope,
            rope_theta=rope_theta if pre_rope else None,
            rope_rotary_dim=rope_rotary_dim if pre_rope else None,
            shares_kv_storage=False if pre_rope else None,
        )
    else:
        layout = explicit_layout
    layout.validate()
    expected = {
        "model_id": config.model_id,
        "lora_id": config.lora_id,
        "dtype": config.dtype,
        "layout_version": config.layout_version,
        "storage_layout": config.storage_layout,
        "payload_axis_order": kv_payload_axis_order_from_value(config.payload_axis_order),
        "pre_rope": pre_rope,
        "rope_theta": rope_theta if pre_rope else None,
        "rope_rotary_dim": rope_rotary_dim if pre_rope else None,
    }
    actual = {
        "model_id": layout.model_id,
        "lora_id": layout.lora_id,
        "dtype": layout.dtype,
        "layout_version": layout.layout_version,
        "storage_layout": layout.storage_layout,
        "payload_axis_order": layout.payload_axis_order,
        "pre_rope": layout.pre_rope,
        "rope_theta": layout.rope_theta,
        "rope_rotary_dim": layout.rope_rotary_dim,
    }
    mismatches = tuple(name for name, value in expected.items() if actual[name] != value)
    if mismatches:
        details = ", ".join(
            f"{name}: expected {expected[name]!r}, got {actual[name]!r}"
            for name in mismatches
        )
        raise ValueError(f"layout does not match CacheBuildConfig ({details})")
    if layout.num_kv_heads is None or layout.head_size is None or layout.kv_stride_bytes is None:
        raise ValueError(
            "Transformers KV generation requires num_kv_heads, head_size, and kv_stride_bytes"
        )
    if _dtype_kind(layout.dtype) != "float":
        raise ValueError(
            "Transformers KV generation requires a floating KV dtype or FP8 dtype "
            "such as bfloat16, float16, fp8, fp8_e4m3, or fp8_e5m2, or int8_scaled"
        )
    if layout.storage_layout not in _SUPPORTED_STORAGE_LAYOUTS:
        supported = ", ".join(layout.value for layout in sorted(_SUPPORTED_STORAGE_LAYOUTS))
        raise ValueError(
            f"Transformers KV generation does not support {layout.storage_layout!r}; "
            f"use {supported}"
        )
    return layout


def _payload_from_past_key_values(
    past_key_values: object,
    *,
    token_count: int,
    layout: KVLayout,
    cache_axis_order: str,
) -> bytes:
    torch = _torch()
    cache_layers = _past_key_value_layers(past_key_values)
    if len(cache_layers) != layout.num_layers:
        raise ValueError(
            f"past_key_values layer count {len(cache_layers)} != layout.num_layers "
            f"{layout.num_layers}"
        )
    dtype = _torch_dtype_from_name(torch, layout.dtype)
    scale_table = scale_table_for_layout(layout)
    payload_tensor = None
    for layer_index, layer in enumerate(cache_layers):
        key, value = _key_value_pair(layer, layer_index=layer_index)
        key_values = _normalize_cache_tensor(
            key,
            token_count=token_count,
            layout=layout,
            label="key",
            cache_axis_order=cache_axis_order,
        )
        value_values = _normalize_cache_tensor(
            value,
            token_count=token_count,
            layout=layout,
            label="value",
            cache_axis_order=cache_axis_order,
        )
        if scale_table is not None:
            key_values = scale_table.encode(layer_index, 0, key_values)
            value_values = scale_table.encode(layer_index, 1, value_values)
        layer_values = _layer_values(key_values, value_values, dtype=dtype, layout=layout)
        layer_major = layout.payload_axis_order == KVPayloadAxisOrder.LAYER_MAJOR
        if payload_tensor is None:
            # Keep the full token/layer payload in CPU memory; long L4 runs cannot
            # afford an extra all-layer stack on top of model-owned GPU KV tensors.
            # token-major: [token, layer, K/V, kv_head, head_dim]; layer-major:
            # [layer, token, K/V, kv_head, head_dim] so one layer's token span is
            # contiguous (enables per-layer streaming in the vLLM provider).
            outer_shape = (
                (len(cache_layers), token_count)
                if layer_major
                else (token_count, len(cache_layers))
            )
            payload_tensor = torch.empty(
                (*outer_shape, *tuple(layer_values.shape[1:])),
                dtype=layer_values.dtype,
                device="cpu",
            )
        if layer_major:
            payload_tensor[layer_index].copy_(layer_values)
        else:
            payload_tensor[:, layer_index, ...].copy_(layer_values)
        del key_values, value_values, layer_values
        _empty_cuda_cache(torch)
    if payload_tensor is None:  # pragma: no cover - layout validation should reject this first.
        raise ValueError("past_key_values must contain at least one layer")
    return _tensor_bytes(payload_tensor)


def _past_key_value_layers(past_key_values: object) -> tuple[object, ...]:
    layer_cache = _layer_past_key_values(past_key_values)
    if layer_cache is not None:
        return layer_cache
    if isinstance(past_key_values, (tuple, list)):
        return tuple(past_key_values)
    if isinstance(past_key_values, Iterable) and not isinstance(
        past_key_values, (str, bytes, bytearray, Mapping)
    ):
        return tuple(past_key_values)
    raise TypeError("model outputs must include tuple-like past_key_values")


def _layer_past_key_values(past_key_values: object) -> tuple[object, ...] | None:
    layers = getattr(past_key_values, "layers", None)
    if layers is None:
        return None
    try:
        layer_tuple = tuple(layers)
    except TypeError:
        return None
    key_value_layers = []
    for layer_index, layer in enumerate(layer_tuple):
        key = getattr(layer, "keys", None)
        value = getattr(layer, "values", None)
        if key is None or value is None:
            raise TypeError(
                f"past_key_values.layers[{layer_index}] must expose keys and values tensors"
            )
        key_value_layers.append((key, value))
    return tuple(key_value_layers)


def _key_value_pair(layer: object, *, layer_index: int) -> tuple[object, object]:
    if not isinstance(layer, (tuple, list)) or len(layer) < 2:
        raise TypeError(f"past_key_values[{layer_index}] must contain key and value tensors")
    return layer[0], layer[1]


def _normalize_cache_tensor(
    tensor: object,
    *,
    token_count: int,
    layout: KVLayout,
    label: str,
    cache_axis_order: str,
) -> object:
    torch = _torch()
    if not torch.is_tensor(tensor):
        raise TypeError(f"{label} cache must be a torch.Tensor")
    if tensor.ndim != 4:
        raise ValueError(f"{label} cache must have rank 4")
    if tensor.shape[0] != 1:
        raise ValueError(f"{label} cache batch dimension must be 1")
    assert layout.num_kv_heads is not None
    assert layout.head_size is not None
    cache_axis_order = _cache_axis_order_from_value(cache_axis_order)
    if cache_axis_order == _CACHE_AXIS_ORDER_HEAD_MAJOR:
        if tensor.shape[1] != layout.num_kv_heads or tensor.shape[2] != token_count:
            raise ValueError(f"{label} cache shape must be [1, num_kv_heads, tokens, head_size]")
        normalized = tensor[0].permute(1, 0, 2)
    elif cache_axis_order == _CACHE_AXIS_ORDER_TOKEN_MAJOR:
        if tensor.shape[1] != token_count or tensor.shape[2] != layout.num_kv_heads:
            raise ValueError(f"{label} cache shape must be [1, tokens, num_kv_heads, head_size]")
        normalized = tensor[0]
    else:
        raise AssertionError("unsupported cache axis order")
    if normalized.shape[2] != layout.head_size:
        raise ValueError(f"{label} cache head dimension does not match layout.head_size")
    return normalized.contiguous()


def _layer_values(key: object, value: object, *, dtype: object, layout: KVLayout) -> object:
    torch = _torch()
    if _dtype_is_float8(layout.dtype):
        key = key.to(device="cpu", dtype=dtype).contiguous().view(torch.uint8)
        value = value.to(device="cpu", dtype=dtype).contiguous().view(torch.uint8)
    else:
        key = key.to(device="cpu", dtype=dtype).contiguous()
        value = value.to(device="cpu", dtype=dtype).contiguous()
    key = _pad_kv_stride(key, layout=layout)
    value = _pad_kv_stride(value, layout=layout)
    return torch.stack((key, value), dim=1).contiguous()


def _empty_cuda_cache(torch: object) -> None:
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return
    is_available = getattr(cuda, "is_available", None)
    empty_cache = getattr(cuda, "empty_cache", None)
    if callable(is_available) and callable(empty_cache) and is_available():
        empty_cache()


def _pad_kv_stride(tensor: object, *, layout: KVLayout) -> object:
    torch = _torch()
    assert layout.kv_stride_bytes is not None
    dtype_width = dtype_byte_width(layout.dtype)
    stride_scalars = layout.kv_stride_bytes // dtype_width
    if tensor.shape[-1] == stride_scalars:
        return tensor
    if tensor.shape[-1] > stride_scalars:
        raise ValueError("cache head dimension exceeds layout.kv_stride_bytes")
    padded_shape = (*tuple(tensor.shape[:-1]), stride_scalars)
    padded = torch.zeros(padded_shape, dtype=tensor.dtype, device=tensor.device)
    padded[..., : tensor.shape[-1]] = tensor
    return padded


def _tensor_bytes(tensor: object) -> bytes:
    torch = _torch()
    byte_tensor = tensor.detach().cpu().contiguous().view(torch.uint8)
    byte_count = int(byte_tensor.numel())
    if byte_count == 0:
        return b""
    if byte_count < 0:
        raise ValueError("tensor byte count must not be negative")
    data_ptr = int(byte_tensor.data_ptr())
    if data_ptr <= 0:
        raise ValueError("non-empty tensor must expose a non-null data pointer")
    if byte_count > sys.maxsize:
        raise OverflowError("tensor byte count exceeds CPython Py_ssize_t capacity")
    if sys.implementation.name != "cpython":
        raise RuntimeError("tensor byte serialization requires the CPython C API")
    try:
        bytes_from_pointer = ctypes.pythonapi.PyBytes_FromStringAndSize
    except AttributeError as exc:
        raise RuntimeError("CPython PyBytes_FromStringAndSize is unavailable") from exc
    bytes_from_pointer.argtypes = (ctypes.c_void_p, ctypes.c_ssize_t)
    bytes_from_pointer.restype = ctypes.py_object
    # Keep ``byte_tensor`` alive while CPython copies directly into the final bytes object.
    payload = bytes_from_pointer(
        ctypes.c_void_p(data_ptr),
        ctypes.c_ssize_t(byte_count),
    )
    if not isinstance(payload, bytes):
        raise RuntimeError("CPython PyBytes_FromStringAndSize returned a non-bytes value")
    return payload


def _input_ids(inputs: Mapping[str, object]) -> object:
    input_ids = inputs.get("input_ids")
    torch = _torch()
    if not torch.is_tensor(input_ids):
        raise ValueError("tokenizer output must include tensor input_ids")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("tokenizer input_ids must have shape [1, tokens]")
    return input_ids


def _token_id_tuple(input_ids: object) -> tuple[int, ...]:
    values = input_ids.detach().to(device="cpu").reshape(-1).tolist()
    return tuple(int(value) for value in values)


def _inputs_to_device(inputs: Mapping[str, object], device: object | None) -> dict[str, object]:
    if device is None:
        return dict(inputs)
    moved = {}
    for key, value in inputs.items():
        mover = getattr(value, "to", None)
        moved[key] = mover(device) if callable(mover) else value
    return moved


def _model_device(model: object) -> object | None:
    device = getattr(model, "device", None)
    if device is not None:
        return device
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            return next(parameters()).device
        except (StopIteration, TypeError):
            return None
    return None


def _model_rope_params(model: object) -> tuple[float, int]:
    """Read ``(rope_theta, rotary_dim)`` from a loaded HF model.

    Robust across transformers versions: newer configs moved the rope base into a
    ``rope_parameters``/``rope_scaling`` dict instead of a top-level ``rope_theta``,
    and multimodal configs nest it under ``text_config``/``get_text_config()``. As a
    version-agnostic fallback the base is derived from the rotary embedding's
    ``inv_freq`` buffer. Correctness is ultimately gated by the generation self-check.
    """
    config = getattr(model, "config", None)
    configs: list[Any] = []
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            resolved = getter()
        except Exception:
            resolved = None
        if resolved is not None:
            configs.append(resolved)
    for candidate in (getattr(config, "text_config", None), config):
        if candidate is not None and all(candidate is not existing for existing in configs):
            configs.append(candidate)

    def _find(attr: str) -> Any:
        for cfg in configs:
            value = getattr(cfg, attr, None)
            if value is not None:
                return value
        return None

    rope_theta = _find("rope_theta")
    if rope_theta is None:
        for key in ("rope_parameters", "rope_scaling"):
            params = _find(key)
            if isinstance(params, Mapping):
                for name in ("rope_theta", "theta", "base"):
                    if params.get(name) is not None:
                        rope_theta = params.get(name)
                        break
            if rope_theta is not None:
                break

    head_dim = _find("head_dim")
    if not head_dim:
        hidden = _find("hidden_size")
        heads = _find("num_attention_heads")
        if hidden and heads:
            head_dim = int(hidden) // int(heads)
    partial = _find("partial_rotary_factor") or 1.0

    if rope_theta is None or not head_dim:
        theta_iv, rotary_dim_iv = _rope_params_from_inv_freq(model)
        if rope_theta is None:
            rope_theta = theta_iv
        if not head_dim and rotary_dim_iv:
            head_dim = rotary_dim_iv
            partial = 1.0

    if rope_theta is None:
        sample = sorted({k for cfg in configs for k in vars(cfg)}) if configs else []
        raise ValueError(
            "model config does not expose rope_theta (checked rope_theta, rope_parameters, "
            f"rope_scaling, and rotary inv_freq); available config attrs: {sample[:50]}"
        )
    if not head_dim:
        raise ValueError("model config does not expose head_dim; cannot store pre-RoPE keys")
    rotary_dim = int(round(int(head_dim) * float(partial)))
    if rotary_dim % 2 != 0:
        rotary_dim -= 1
    return float(rope_theta), int(rotary_dim)


def _rope_params_from_inv_freq(model: object) -> tuple[float | None, int | None]:
    """Derive ``(rope_theta, rotary_dim)`` from a rotary embedding's ``inv_freq`` buffer.

    For standard RoPE ``inv_freq[i] = theta**(-2i/rotary_dim)``, so a log-linear fit
    of ``inv_freq`` recovers ``theta`` and ``2*len(inv_freq)`` is the rotary dim. This
    is independent of config attribute names; a non-power-law schedule (e.g. YaRN) is
    caught by the generation self-check.
    """
    torch = _torch()
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return None, None
    for module in modules():
        inv = getattr(module, "inv_freq", None)
        if inv is None or not hasattr(inv, "numel") or inv.numel() < 2:
            continue
        inv = inv.detach().to("cpu", torch.float64)
        rotary_dim = int(inv.numel() * 2)
        idx = torch.arange(inv.numel(), dtype=torch.float64)
        log_inv = torch.log(inv)
        denom = float(((idx - idx.mean()) ** 2).sum())
        if denom <= 0:
            continue
        slope = float(((idx - idx.mean()) * (log_inv - log_inv.mean())).sum() / denom)
        theta = math.exp(-slope * rotary_dim / 2.0)
        if theta > 1.0:
            return float(theta), rotary_dim
    return None, None


@contextmanager
def _capture_pre_rope_keys(model: object):
    """Patch the model module's ``apply_rotary_pos_emb`` to record pre-RoPE keys.

    Yields a list that, after the forward pass, holds one key tensor per attention
    layer (in execution order), each captured BEFORE rotary is applied (for Qwen3
    this is post-QK-norm). The original function is always restored.
    """
    import importlib

    module_name = type(model).__module__
    module = importlib.import_module(module_name)
    original = getattr(module, "apply_rotary_pos_emb", None)
    if not callable(original):
        raise RuntimeError(
            f"cannot capture pre-RoPE keys: module {module_name!r} has no callable "
            "apply_rotary_pos_emb (model architecture unsupported for pre-RoPE storage)"
        )
    captured: list[Any] = []

    def _patched(q: Any, k: Any, *args: Any, **kwargs: Any) -> Any:
        captured.append(k.detach())
        return original(q, k, *args, **kwargs)

    setattr(module, "apply_rotary_pos_emb", _patched)
    try:
        yield captured
    finally:
        setattr(module, "apply_rotary_pos_emb", original)


def _pre_rope_cache(
    captured_keys: list[Any],
    post_cache: tuple[Any, ...],
    *,
    rope_theta: float | None,
    rotary_dim: int | None,
) -> tuple[tuple[Any, Any], ...]:
    """Build a per-layer ``[(pre_rope_K, V), ...]`` cache and self-check the rotation.

    Values come from the model's post-RoPE cache (V is not rotated); keys are the
    captured pre-RoPE tensors. As a correctness gate, re-roping the first layer's
    pre-RoPE keys at their local positions must reconstruct the model's own
    post-RoPE keys — otherwise the capture point or rope params are wrong.
    """
    if len(captured_keys) != len(post_cache):
        raise ValueError(
            f"captured pre-RoPE key count {len(captured_keys)} != layer count {len(post_cache)}; "
            "apply_rotary_pos_emb was not called once per layer"
        )
    post_key0, _ = _key_value_pair(post_cache[0], layer_index=0)
    _verify_rope_reconstruction(captured_keys[0], post_key0, rope_theta=rope_theta, rotary_dim=rotary_dim)
    layers: list[tuple[Any, Any]] = []
    for index in range(len(post_cache)):
        _, value = _key_value_pair(post_cache[index], layer_index=index)
        layers.append((captured_keys[index], value))
    return tuple(layers)


def _verify_rope_reconstruction(
    pre_key: Any,
    post_key: Any,
    *,
    rope_theta: float | None,
    rotary_dim: int | None,
) -> None:
    torch = _torch()
    from document_kv_cache.rope import apply_rope_to_keys

    if getattr(pre_key, "dim", None) is None or pre_key.dim() != 4:
        raise ValueError("captured pre-RoPE key must have shape [batch, kv_heads, seq, head_dim]")
    if tuple(post_key.shape) != tuple(pre_key.shape):
        raise ValueError(
            f"pre/post-RoPE key shapes differ: {tuple(pre_key.shape)} vs {tuple(post_key.shape)}"
        )
    _, _, seq, head_dim = pre_key.shape
    pre = pre_key[0].transpose(0, 1).to(torch.float32)  # [seq, kv_heads, head_dim]
    post = post_key[0].transpose(0, 1).to(torch.float32)
    positions = torch.arange(seq, device=pre.device)
    reconstructed = apply_rope_to_keys(pre, positions, rope_theta=rope_theta, rotary_dim=rotary_dim)
    max_err = (reconstructed - post).abs().max().item()
    scale = max(post.abs().max().item(), 1.0)
    if max_err > 0.02 * scale + 1e-3:
        raise ValueError(
            "pre-RoPE self-check failed: re-roping captured keys at local positions deviates from "
            f"the model's post-RoPE keys by {max_err:.4g} (scale {scale:.4g}). "
            f"rope_theta={rope_theta}, rotary_dim={rotary_dim}, head_dim={head_dim}. "
            "The capture point or rope parameters are incorrect."
        )


def _past_key_values(outputs: object) -> object:
    if isinstance(outputs, Mapping):
        value = outputs.get("past_key_values")
    else:
        value = getattr(outputs, "past_key_values", None)
    if value is None:
        raise ValueError("model output must include past_key_values")
    return value


def _kv_generation_forward_kwargs(model: object) -> dict[str, object]:
    if _callable_accepts_keyword(model, "logits_to_keep"):
        return {"logits_to_keep": 1}
    if _callable_accepts_keyword(model, "num_logits_to_keep"):
        return {"num_logits_to_keep": 1}
    return {}


def _callable_accepts_keyword(callable_object: object, keyword: str) -> bool:
    forward = getattr(callable_object, "forward", None)
    inspected = forward if callable(forward) else callable_object
    try:
        parameters = signature(inspected).parameters
    except (TypeError, ValueError):
        return False
    return keyword in parameters


def _apply_transformers_quantization_config(
    transformers: object,
    torch: object,
    model_kwargs: dict[str, Any],
    *,
    quantization: str | None,
    quantization_config: Mapping[str, Any],
) -> None:
    existing = model_kwargs.get("quantization_config")
    if existing is not None:
        if isinstance(existing, Mapping):
            model_kwargs["quantization_config"] = _bitsandbytes_config(
                transformers,
                torch,
                existing,
            )
        return
    if quantization is None:
        return
    normalized = quantization.strip().lower().replace("_", "-")
    if normalized in {"bitsandbytes", "bitsandbytes-4bit", "bnb", "bnb-4bit", "4bit"}:
        model_kwargs["quantization_config"] = _bitsandbytes_config(
            transformers,
            torch,
            {"load_in_4bit": True, **dict(quantization_config)},
        )
        return
    if normalized in {"bitsandbytes-8bit", "bnb-8bit", "8bit"}:
        model_kwargs["quantization_config"] = _bitsandbytes_config(
            transformers,
            torch,
            {"load_in_8bit": True, **dict(quantization_config)},
        )
        return
    raise ValueError(
        "Unsupported Transformers quantization "
        f"{quantization!r}; expected bitsandbytes-4bit or bitsandbytes-8bit"
    )


def _bitsandbytes_config(
    transformers: object,
    torch: object,
    values: Mapping[str, Any],
) -> object:
    config_type = getattr(transformers, "BitsAndBytesConfig", None)
    if config_type is None:
        raise ValueError("Transformers runtime does not expose BitsAndBytesConfig")
    kwargs = {
        str(key): _transformers_quantization_value(torch, str(key), value)
        for key, value in values.items()
    }
    return config_type(**kwargs)


def _transformers_quantization_value(torch: object, key: str, value: Any) -> Any:
    if isinstance(value, str) and (
        key.endswith("_dtype") or key.endswith("_quant_storage")
    ):
        return _torch_dtype_from_name(torch, value)
    return value


def _torch_dtype_from_name(torch: object, dtype: str) -> object:
    normalized = dtype.lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "uint8": torch.uint8,
        SCALED_INT8_DTYPE: torch.int8,
    }
    if normalized in {"fp8", "fp8_e4m3"}:
        try:
            return torch.float8_e4m3fn
        except AttributeError as exc:  # pragma: no cover - depends on torch build.
            raise ValueError("Torch runtime does not support float8_e4m3fn") from exc
    if normalized == "fp8_e5m2":
        try:
            return torch.float8_e5m2
        except AttributeError as exc:  # pragma: no cover - depends on torch build.
            raise ValueError("Torch runtime does not support float8_e5m2") from exc
    try:
        return mapping[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported Transformers KV dtype {dtype!r}") from exc


def _dtype_kind(dtype: str) -> str:
    return "float" if dtype.lower() in (_FLOAT_KV_DTYPES | _FLOAT8_KV_DTYPES | _SCALED_KV_DTYPES) else "other"


def _dtype_is_float8(dtype: str) -> bool:
    return dtype.lower() in _FLOAT8_KV_DTYPES


def _cache_axis_order_from_value(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("cache_axis_order must be a non-empty string")
    normalized = value.strip().lower().replace("-", "_")
    if normalized not in _CACHE_AXIS_ORDERS:
        supported = ", ".join(sorted(_CACHE_AXIS_ORDERS))
        raise ValueError(f"Unsupported cache_axis_order {value!r}; supported values: {supported}")
    return normalized


def _set_pinned_revision(
    kwargs: dict[str, Any],
    revision: str | None,
    *,
    field_name: str,
) -> None:
    if revision is None:
        return
    existing = kwargs.get("revision")
    if existing is not None and existing != revision:
        raise ValueError(
            f"{field_name} conflicts with the pinned revision {revision!r}"
        )
    kwargs["revision"] = revision


def _transformers_version(transformers: object) -> str:
    version = getattr(transformers, "__version__", None)
    if not isinstance(version, str) or not version:
        return UNRESOLVED_IDENTITY
    return version


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional runtime dependency.
        raise RuntimeError(
            "Transformers KV generation requires torch in the runtime environment"
        ) from exc
    return torch


def _transformers() -> Any:
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - optional runtime dependency.
        raise RuntimeError(
            "Transformers KV generation requires transformers in the runtime environment"
        ) from exc
    return transformers


def _env_string(name: str, *, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value


def _env_bool(name: str, *, default: bool) -> bool:
    value = _env_string(name)
    if value is None:
        return default
    return _bool_from_env_string(name, value)


def _env_optional_bool(name: str) -> bool | None:
    value = _env_string(name)
    if value is None:
        return None
    return _bool_from_env_string(name, value)


def _bool_from_env_string(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean-like value")


def _env_json_object(name: str) -> dict[str, Any]:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return {}
    try:
        parsed = _loads_env_json_object(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must contain a JSON object") from exc
    return _json_object_mapping(parsed, name)


def _loads_env_json_object(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        if r"\"" not in value:
            raise
        return json.loads(value.replace(r"\"", '"'))


def _json_object_mapping(value: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    normalized: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name} keys must be non-empty strings")
        normalized[key] = _json_compatible_value(item, f"{field_name}.{key}")
    return normalized


def _json_compatible_value(value: Any, field_name: str) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be JSON-compatible")
        return value
    if isinstance(value, Mapping):
        return _json_object_mapping(value, field_name)
    if isinstance(value, (tuple, list)):
        return [
            _json_compatible_value(item, f"{field_name}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ValueError(f"{field_name} must be JSON-compatible")


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value
