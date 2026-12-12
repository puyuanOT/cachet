"""KV Packet document KV: trained header and trailer vectors around each document.

KV Packet (arXiv 2604.13226) computes each document's KV on its own from
``[header vectors][document token embeddings][trailer vectors]``, starting at
position 0, so independently cached documents can be concatenated without
recomputation. The header and trailer slots take positions like ordinary tokens.

This module loads upstream's adapter files, computes that wrapped KV with the
same pre-RoPE key capture as the Vanilla generator, and packs it into Cachet
artifacts. In the prompt a serving engine sees, each adapter slot is one
placeholder token; see ``docs/kv-packet.md`` for the serving contract.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_kv_cache.artifact_identity import AdapterIdentity, TokenContract
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.models import CacheGenerationMethod, KVCacheKey
from document_kv_cache.reuse_contract import PositionHandling
from document_kv_cache.rope import apply_rope_to_keys
from document_kv_cache.transformers_generator import (
    _CACHE_AXIS_ORDER_HEAD_MAJOR,
    TransformersKVChunkGenerator,
    _build_transformers_kv_chunk_generator,
    _capture_pre_rope_keys,
    _input_ids,
    _kv_generation_forward_kwargs,
    _layout_for_config,
    _model_device,
    _model_rope_params,
    _past_key_value_layers,
    _past_key_values,
    _payload_from_past_key_values,
    _pre_rope_cache,
    _tensor_bytes,
    _token_id_tuple,
    _torch,
)
from document_kv_cache.workflow import CacheBuildConfig, SourceChunk, SourceDocument, TrainingArtifacts

__all__ = [
    "CACHET_KV_PACKET_ADAPTER_PATH_ENV",
    "CACHET_KV_PACKET_ADAPTER_SHA256_ENV",
    "CACHET_KV_PACKET_ADAPTER_SOURCE_ENV",
    "CACHET_KV_PACKET_PLACEHOLDER_ENV",
    "KV_PACKET_ADAPTER_DIGEST_VERSION",
    "KV_PACKET_DEFAULT_PLACEHOLDER",
    "DocumentKV",
    "KVPacketAdapter",
    "KVPacketChunkGenerator",
    "build_kv_packet_chunk_generator",
    "compute_document_kv",
    "kv_packet_adapter_digest",
    "kv_packet_method_config",
    "load_kv_packet_adapter",
]

KV_PACKET_ADAPTER_DIGEST_VERSION = "cachet.kv_packet_adapter.v1"
# Qwen3's tokenizer maps this string to one id wherever it appears, and its
# chat template never emits it.
KV_PACKET_DEFAULT_PLACEHOLDER = "<|fim_pad|>"
CACHET_KV_PACKET_ADAPTER_PATH_ENV = "CACHET_KV_PACKET_ADAPTER_PATH"
CACHET_KV_PACKET_ADAPTER_SHA256_ENV = "CACHET_KV_PACKET_ADAPTER_SHA256"
CACHET_KV_PACKET_ADAPTER_SOURCE_ENV = "CACHET_KV_PACKET_ADAPTER_SOURCE"
CACHET_KV_PACKET_PLACEHOLDER_ENV = "CACHET_KV_PACKET_PLACEHOLDER"


def kv_packet_adapter_digest(header: Any, trailer: Any) -> str:
    """SHA-256 over the header and trailer tensors' dtype, shape, and raw bytes."""

    digest = hashlib.sha256(KV_PACKET_ADAPTER_DIGEST_VERSION.encode("utf-8"))
    for name, tensor in (("header", header), ("trailer", trailer)):
        local = tensor.detach().cpu().contiguous()
        meta = {"name": name, "dtype": str(local.dtype).removeprefix("torch."), "shape": list(local.shape)}
        digest.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
        digest.update(_tensor_bytes(local))
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class KVPacketAdapter:
    """Trained header and trailer vectors, each shaped ``[length, hidden_size]``.

    ``sha256`` identifies the vectors as loaded (see :func:`kv_packet_adapter_digest`);
    ``train_config_sha256`` identifies the training configuration stored with them.
    """

    header: Any
    trailer: Any
    sha256: str
    train_config_sha256: str | None = None

    def __post_init__(self) -> None:
        for name, tensor in (("header", self.header), ("trailer", self.trailer)):
            if getattr(tensor, "dim", None) is None or tensor.dim() != 2:
                raise ValueError(f"KV Packet {name} must be shaped [length, hidden_size]")
        if self.header.shape[1] != self.trailer.shape[1]:
            raise ValueError("KV Packet header and trailer must share a hidden size")
        if self.header.shape[0] + self.trailer.shape[0] == 0:
            raise ValueError("KV Packet adapter must have at least one header or trailer vector")

    @property
    def header_len(self) -> int:
        return int(self.header.shape[0])

    @property
    def trailer_len(self) -> int:
        return int(self.trailer.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.header.shape[1])


def load_kv_packet_adapter(path: str | Path, *, expected_sha256: str | None = None) -> KVPacketAdapter:
    """Load an upstream KV Packet wrapper file (``header``, ``trailer``, ``train_config``).

    Upstream stores the vectors as ``[1, length, hidden_size]``; the leading
    dimension is dropped. Raises ``ValueError`` when ``expected_sha256`` is given
    and the vectors do not match it.
    """

    torch = _torch()
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or "header" not in state or "trailer" not in state:
        raise ValueError("KV Packet adapter file must hold 'header' and 'trailer' tensors")
    header = _adapter_matrix(state["header"], "header")
    trailer = _adapter_matrix(state["trailer"], "trailer")
    sha256 = kv_packet_adapter_digest(header, trailer)
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f"KV Packet adapter digest {sha256} != expected {expected_sha256}")
    train_config = state.get("train_config")
    train_config_sha256 = None
    if isinstance(train_config, Mapping):
        canonical = json.dumps(train_config, sort_keys=True, separators=(",", ":"), default=str)
        train_config_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return KVPacketAdapter(header=header, trailer=trailer, sha256=sha256, train_config_sha256=train_config_sha256)


def _adapter_matrix(tensor: Any, name: str) -> Any:
    torch = _torch()
    if not torch.is_tensor(tensor):
        raise ValueError(f"KV Packet {name} must be a tensor")
    if tensor.dim() == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.dim() != 2:
        raise ValueError(f"KV Packet {name} must be shaped [length, hidden_size] or [1, length, hidden_size]")
    return tensor.detach()


@dataclass(frozen=True, eq=False)
class DocumentKV:
    """One document's KV computed alone, with keys stored before RoPE.

    ``keys[layer]`` and ``values[layer]`` are ``[kv_heads, slots, head_dim]``. The
    slots are the header vectors, then the document tokens, then the trailer
    vectors; without an adapter they are just the document tokens.
    """

    keys: tuple[Any, ...]
    values: tuple[Any, ...]
    token_count: int
    rope_theta: float
    rotary_dim: int
    header_len: int = 0
    trailer_len: int = 0

    @property
    def slot_count(self) -> int:
        return self.header_len + self.token_count + self.trailer_len

    def keys_at(self, start: int) -> tuple[Any, ...]:
        """Keys rotated to absolute positions ``start .. start + slot_count - 1``."""

        torch = _torch()
        if start < 0:
            raise ValueError("start position must be non-negative")
        rotated = []
        for key in self.keys:
            positions = torch.arange(start, start + self.slot_count, device=key.device)
            token_major = key.transpose(0, 1)
            rotated.append(
                apply_rope_to_keys(
                    token_major,
                    positions,
                    rope_theta=self.rope_theta,
                    rotary_dim=self.rotary_dim,
                ).transpose(0, 1)
            )
        return tuple(rotated)


def compute_document_kv(model: Any, input_ids: Any, *, adapter: KVPacketAdapter | None = None) -> DocumentKV:
    """Run one document alone at positions ``0 .. slots - 1`` and return its KV.

    ``input_ids`` holds the document's token IDs, shaped ``[tokens]`` or
    ``[1, tokens]``. With an ``adapter`` the forward pass sees
    ``header + embed(input_ids) + trailer``; without one it is the Vanilla
    per-document computation. Keys are captured before RoPE and self-checked
    against the model's own rotated keys.
    """

    torch = _torch()
    ids = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
    if ids.dim() != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
        raise ValueError("input_ids must hold one document of at least one token")
    device = _model_device(model)
    if device is not None:
        ids = ids.to(device)
    rope_theta, rotary_dim = _model_rope_params(model)
    header_len = trailer_len = 0
    with torch.no_grad():
        embeds = model.get_input_embeddings()(ids)
        if adapter is not None:
            if adapter.hidden_size != embeds.shape[-1]:
                raise ValueError(
                    f"KV Packet adapter hidden size {adapter.hidden_size} != model hidden size {embeds.shape[-1]}"
                )
            header = adapter.header.to(device=embeds.device, dtype=embeds.dtype).unsqueeze(0)
            trailer = adapter.trailer.to(device=embeds.device, dtype=embeds.dtype).unsqueeze(0)
            embeds = torch.cat((header, embeds, trailer), dim=1)
            header_len, trailer_len = adapter.header_len, adapter.trailer_len
        slots = int(embeds.shape[1])
        position_ids = torch.arange(slots, device=embeds.device).unsqueeze(0)
        attention_mask = torch.ones((1, slots), dtype=torch.long, device=embeds.device)
        with _capture_pre_rope_keys(model) as captured:
            outputs = model(
                inputs_embeds=embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=True,
                **_kv_generation_forward_kwargs(model),
            )
    layers = _pre_rope_cache(
        captured,
        _past_key_value_layers(_past_key_values(outputs)),
        rope_theta=rope_theta,
        rotary_dim=rotary_dim,
    )
    return DocumentKV(
        keys=tuple(key[0] for key, _ in layers),
        values=tuple(value[0] for _, value in layers),
        token_count=int(ids.shape[1]),
        rope_theta=rope_theta,
        rotary_dim=rotary_dim,
        header_len=header_len,
        trailer_len=trailer_len,
    )


def kv_packet_method_config(adapter: AdapterIdentity) -> dict[str, Any]:
    """Method configuration whose digest binds KV Packet artifacts to one adapter."""

    return {"method": CacheGenerationMethod.KV_PACKET.value, "adapter": adapter.to_record()}


class KVPacketChunkGenerator:
    """Generate KV Packet segments from a pre-RoPE Transformers generator.

    Each chunk is tokenized exactly as it will be served. A chunk that starts
    with the adapter's header run of placeholder tokens and ends with its
    trailer run is a wrapped document: its KV is computed from the header
    vectors, the document tokens between the runs, and the trailer vectors. A
    chunk without the placeholder, such as the preamble, is computed like a
    Vanilla segment. Any other placement of the placeholder is rejected.
    """

    pre_rope = True
    position_handling = PositionHandling.REROPE_AT_INJECTION

    def __init__(
        self,
        base: TransformersKVChunkGenerator,
        adapter: KVPacketAdapter,
        *,
        adapter_source: str,
        placeholder: str = KV_PACKET_DEFAULT_PLACEHOLDER,
    ) -> None:
        if not isinstance(base, TransformersKVChunkGenerator):
            raise TypeError("base must be a TransformersKVChunkGenerator")
        if not base.pre_rope:
            raise ValueError("KV Packet requires a pre-RoPE Transformers generator")
        if not isinstance(adapter, KVPacketAdapter):
            raise TypeError("adapter must be a KVPacketAdapter")
        if not isinstance(placeholder, str) or not placeholder:
            raise ValueError("placeholder must be a non-empty string")
        self._base = base
        self.adapter = adapter
        self.placeholder = placeholder
        self.placeholder_token_id = _single_token_id(base, placeholder)
        self.adapter_identity = AdapterIdentity(
            adapter_sha256=adapter.sha256,
            header_slots=adapter.header_len,
            trailer_slots=adapter.trailer_len,
            placeholder_token_id=self.placeholder_token_id,
            source=adapter_source,
            train_config_sha256=adapter.train_config_sha256,
        )
        self.method_config = kv_packet_method_config(self.adapter_identity)

    def __getattr__(self, name: str) -> Any:
        # Identity and tokenizer attributes (model_id, tokenizer, rope_theta,
        # layout, ...) are the base generator's.
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)

    def bind_layout(self, layout: Any) -> None:
        self._base.bind_layout(layout)

    def wrap_text(self, text: str) -> str:
        """Return a document's served text with its header and trailer placeholders."""

        return (
            self.placeholder * self.adapter.header_len
            + text
            + self.placeholder * self.adapter.trailer_len
        )

    def document_token_ids(self, token_ids: Sequence[int]) -> tuple[tuple[int, ...], bool]:
        """Split served token ids into the document's own ids and whether they are wrapped."""

        ids = tuple(token_ids)
        placeholder = self.placeholder_token_id
        if placeholder not in ids:
            return ids, False
        header, trailer = self.adapter.header_len, self.adapter.trailer_len
        inner = ids[header : len(ids) - trailer]
        if (
            not inner
            or ids[:header] != (placeholder,) * header
            or ids[len(ids) - trailer :] != (placeholder,) * trailer
            or placeholder in inner
        ):
            raise ValueError(
                "KV Packet segment tokens may hold the placeholder only as the adapter's "
                f"{header}-slot header run and {trailer}-slot trailer run around a document"
            )
        return inner, True

    def generate(
        self,
        *,
        document: SourceDocument,
        chunk: SourceChunk,
        config: CacheBuildConfig,
        training_artifacts: TrainingArtifacts | None = None,
    ) -> PackChunk:
        if training_artifacts is not None and training_artifacts.adapter_ids:
            raise ValueError("KVPacketChunkGenerator does not apply training adapter artifacts")
        if config.cache_method != CacheGenerationMethod.KV_PACKET:
            raise ValueError("KVPacketChunkGenerator builds kv_packet artifacts only")
        if config.adapter_identity != self.adapter_identity:
            raise ValueError("CacheBuildConfig.adapter_identity must be the generator's adapter")
        base = self._base
        layout = _layout_for_config(
            config,
            base.layout,
            pre_rope=True,
            rope_theta=base.rope_theta,
            rope_rotary_dim=base.rope_rotary_dim,
        )
        token_ids = _token_id_tuple(_input_ids(base._tokenize(chunk.text)))
        if not token_ids:
            raise ValueError("tokenized chunk must contain at least one token")
        document_ids, wrapped = self.document_token_ids(token_ids)
        torch = _torch()
        kv = compute_document_kv(
            base.model,
            torch.tensor(document_ids, dtype=torch.long),
            adapter=self.adapter if wrapped else None,
        )
        if kv.slot_count != len(token_ids):
            raise ValueError(f"KV Packet slots {kv.slot_count} != served tokens {len(token_ids)}")
        payload = _payload_from_past_key_values(
            tuple((key.unsqueeze(0), value.unsqueeze(0)) for key, value in zip(kv.keys, kv.values, strict=True)),
            token_count=kv.slot_count,
            layout=layout,
            cache_axis_order=_CACHE_AXIS_ORDER_HEAD_MAJOR,
        )
        if len(payload) != kv.slot_count * layout.bytes_per_token:
            raise ValueError("generated KV Packet payload does not match the layout")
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
                    token_ids,
                    tokenizer_id=config.tokenizer_id,
                    tokenizer_revision=config.tokenizer_revision,
                    add_special_tokens=base.add_special_tokens,
                    prompt_template_version=config.prompt_template_version,
                ),
            ),
            payload=payload,
            token_count=kv.slot_count,
            dtype=layout.dtype,
            layout_version=layout.layout_version,
            storage_layout=layout.storage_layout,
        )


def build_kv_packet_chunk_generator() -> KVPacketChunkGenerator:
    """Build the registered KV Packet generator from Cachet environment variables.

    The model comes from the ``CACHET_TRANSFORMERS_*`` variables, as for the
    Vanilla generator. The adapter file, its expected digest, and its source are
    required, so an artifact always names the exact vectors it was built with.
    """

    path = _required_env(CACHET_KV_PACKET_ADAPTER_PATH_ENV)
    adapter = load_kv_packet_adapter(path, expected_sha256=_required_env(CACHET_KV_PACKET_ADAPTER_SHA256_ENV))
    return KVPacketChunkGenerator(
        _build_transformers_kv_chunk_generator(pre_rope=True),
        adapter,
        adapter_source=_required_env(CACHET_KV_PACKET_ADAPTER_SOURCE_ENV),
        placeholder=os.environ.get(CACHET_KV_PACKET_PLACEHOLDER_ENV) or KV_PACKET_DEFAULT_PLACEHOLDER,
    )


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} must be set to build the KV Packet generator")
    return value


def _single_token_id(base: TransformersKVChunkGenerator, placeholder: str) -> int:
    ids = _token_id_tuple(_input_ids(base._tokenize(placeholder * 2)))
    if len(ids) != 2 or ids[0] != ids[1]:
        raise ValueError(f"placeholder {placeholder!r} must tokenize to one token id wherever it appears")
    return ids[0]
