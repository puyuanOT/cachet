"""KV Packet document KV: trained header and trailer vectors around each document.

KV Packet (arXiv 2604.13226) computes each document's KV on its own from
``[header vectors][document token embeddings][trailer vectors]``, starting at
position 0, so independently cached documents can be concatenated without
recomputation. The header and trailer slots take positions like ordinary tokens.

This module loads upstream's adapter files and computes that wrapped KV with the
same pre-RoPE key capture as the Vanilla generator, so keys are rotated to their
true offsets when they are placed. It defines no KV Packet artifact or serving
contract; the registered ``kv_packet`` method stays planned until those exist.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_kv_cache.rope import apply_rope_to_keys
from document_kv_cache.transformers_generator import (
    _capture_pre_rope_keys,
    _kv_generation_forward_kwargs,
    _model_device,
    _model_rope_params,
    _past_key_value_layers,
    _past_key_values,
    _pre_rope_cache,
    _tensor_bytes,
    _torch,
)

__all__ = [
    "KV_PACKET_ADAPTER_DIGEST_VERSION",
    "DocumentKV",
    "KVPacketAdapter",
    "compute_document_kv",
    "kv_packet_adapter_digest",
    "load_kv_packet_adapter",
]

KV_PACKET_ADAPTER_DIGEST_VERSION = "cachet.kv_packet_adapter.v1"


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
