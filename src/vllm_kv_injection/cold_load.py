"""Experimental cold-load strategies for the vLLM native provider.

The default provider path memory-maps a payload, hashes it on one thread (the
hash also faults every page in from disk), and then copies it to the GPU from
pageable memory. The strategies here exist to measure alternatives on real
hardware. ``DOCUMENT_KV_COLD_LOAD_STRATEGY`` selects one:

``serial``
    The default provider path.
``split``
    Read the whole payload with ``read()``, then hash it. The device path is the
    same as ``serial``; the telemetry separates read time from hash time.
``pipelined``
    One reader thread fills pinned chunks while the loading thread hashes them in
    order and copies each one to the GPU asynchronously.
``parallel``
    Several reader threads fetch chunks and verify each against its digest from a
    cold-load sidecar while the loading thread copies verified chunks to the GPU.
``layerwise``
    Reader threads fetch each layer from a layer-major shadow file and verify it
    per chunk. A loader thread injects each layer on a side CUDA stream, and the
    forward pass waits for a layer only when it reaches that layer's attention.

``DOCUMENT_KV_PARTIAL_LOAD_FRACTION`` (default 1) loads only that fraction of the
matched prefix, block aligned, and leaves the rest of the prompt for vLLM to
recompute.

Sidecars hold per-chunk digests and name the layer-major shadow. They are written
next to each payload by ``python -m vllm_kv_injection.cold_load``. The handoff's
``payload_chunk_checksum`` names the digests' hash, SHA-256 or BLAKE3, and is a SHA-256
over them, written when the handoff is generated. A sidecar is accepted only when its
digests hash to it. BLAKE3 needs the ``blake3`` package, which vLLM installs. The loader never recomputes the whole-payload hash, so every chunk it injects
is verified against a digest that the handoff record vouches for.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from document_kv_cache.engine_protocol import (
    PayloadChunkChecksum,
    payload_chunk_digests_sha256,
    validate_payload_chunk_digest,
)

__all__ = [
    "COLD_LOAD_READERS_ENV",
    "COLD_LOAD_SIDECAR_SCHEMA",
    "COLD_LOAD_SIDECAR_SUFFIX",
    "COLD_LOAD_STRATEGIES",
    "COLD_LOAD_STRATEGY_ENV",
    "LAYER_MAJOR_SUFFIX",
    "PARTIAL_LOAD_FRACTION_ENV",
    "STREAMED_COLD_LOAD_STRATEGIES",
    "ColdLoadIO",
    "ColdLoadSidecar",
    "LayerwiseItem",
    "LayerwiseJob",
    "build_cold_load_sidecar",
    "chunk_hasher",
    "cold_load_readers_from_env",
    "cold_load_sidecar_path",
    "cold_load_strategy_from_env",
    "layer_major_path",
    "main",
    "parallel_to_device",
    "partial_load_fraction_from_env",
    "partial_load_tokens",
    "payload_chunk_checksum",
    "pipelined_to_device",
    "read_cold_load_sidecar",
    "read_whole_file",
]

COLD_LOAD_STRATEGY_ENV = "DOCUMENT_KV_COLD_LOAD_STRATEGY"
COLD_LOAD_READERS_ENV = "DOCUMENT_KV_COLD_LOAD_READERS"
PARTIAL_LOAD_FRACTION_ENV = "DOCUMENT_KV_PARTIAL_LOAD_FRACTION"
COLD_LOAD_STRATEGIES = ("serial", "split", "pipelined", "parallel", "layerwise")
STREAMED_COLD_LOAD_STRATEGIES = frozenset({"pipelined", "parallel"})
COLD_LOAD_SIDECAR_SCHEMA = "cachet.cold_load_sidecar.v2"
# Adds chunk_digest; written only when the digests are not SHA-256.
COLD_LOAD_SIDECAR_SCHEMA_V3 = "cachet.cold_load_sidecar.v3"
COLD_LOAD_SIDECAR_SUFFIX = ".coldload.json"
LAYER_MAJOR_SUFFIX = ".layer-major"
DEFAULT_TOKEN_CHUNK_TOKENS = 64
DEFAULT_LAYER_CHUNK_TOKENS = 256
DEFAULT_SLOT_BYTES = 16 << 20
DEFAULT_READERS = 4


def cold_load_strategy_from_env() -> str:
    strategy = os.environ.get(COLD_LOAD_STRATEGY_ENV, "").strip().lower() or "serial"
    if strategy not in COLD_LOAD_STRATEGIES:
        raise ValueError(
            f"{COLD_LOAD_STRATEGY_ENV} must be one of {', '.join(COLD_LOAD_STRATEGIES)}"
        )
    return strategy


def cold_load_readers_from_env() -> int:
    raw = os.environ.get(COLD_LOAD_READERS_ENV, "").strip()
    if not raw:
        return DEFAULT_READERS
    readers = int(raw)
    if readers <= 0:
        raise ValueError(f"{COLD_LOAD_READERS_ENV} must be a positive integer")
    return readers


def partial_load_fraction_from_env() -> float:
    raw = os.environ.get(PARTIAL_LOAD_FRACTION_ENV, "").strip()
    if not raw:
        return 1.0
    fraction = float(raw)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"{PARTIAL_LOAD_FRACTION_ENV} must be in (0, 1]")
    return fraction


def partial_load_tokens(available_tokens: int, *, fraction: float, block_size: int) -> int:
    """Return the block-aligned prefix of ``available_tokens`` to load."""

    if fraction >= 1.0:
        return available_tokens
    return (int(available_tokens * fraction) // block_size) * block_size


def chunk_hasher(chunk_digest: str) -> Callable[..., Any]:
    """The ``hashlib``-style constructor of a chunk digest."""

    validate_payload_chunk_digest(chunk_digest)
    if chunk_digest == "sha256":
        return hashlib.sha256
    try:
        blake3: Callable[..., Any] = importlib.import_module("blake3").blake3
    except ImportError as exc:
        raise RuntimeError("blake3 chunk digests need the blake3 package, which vLLM installs; install it, or make handoffs with sha256 digests") from exc
    return blake3


@dataclass(frozen=True, slots=True)
class ColdLoadSidecar:
    """Per-chunk digests for one payload and, optionally, its layer-major shadow.

    The digests are ``chunk_digest``'s, whatever the older field names say.
    """

    payload_bytes: int
    payload_sha256: str
    total_tokens: int
    num_layers: int
    bytes_per_token: int
    token_chunk_tokens: int
    token_chunk_sha256: tuple[str, ...]
    layer_chunk_tokens: int
    layer_chunk_sha256: tuple[tuple[str, ...], ...]
    layer_major_file: str | None = None
    chunk_digest: str = "sha256"

    def __post_init__(self) -> None:
        validate_payload_chunk_digest(self.chunk_digest)
        for name in (
            "payload_bytes",
            "total_tokens",
            "num_layers",
            "bytes_per_token",
            "token_chunk_tokens",
            "layer_chunk_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"cold-load sidecar {name} must be a positive integer")
        if self.bytes_per_token % self.num_layers:
            raise ValueError("cold-load sidecar bytes_per_token must divide evenly by num_layers")
        if self.payload_bytes != self.total_tokens * self.bytes_per_token:
            raise ValueError("cold-load sidecar payload_bytes must equal total_tokens * bytes_per_token")
        if len(self.token_chunk_sha256) != _chunk_count(self.total_tokens, self.token_chunk_tokens):
            raise ValueError("cold-load sidecar token chunk digest count does not match total_tokens")
        expected = _chunk_count(self.total_tokens, self.layer_chunk_tokens)
        if len(self.layer_chunk_sha256) != self.num_layers or any(
            len(digests) != expected for digests in self.layer_chunk_sha256
        ):
            raise ValueError("cold-load sidecar layer chunk digests do not match the layout")
        if self.layer_major_file is not None and Path(self.layer_major_file).name != self.layer_major_file:
            raise ValueError("cold-load sidecar layer_major_file must be a bare file name")

    @property
    def bytes_per_layer_token(self) -> int:
        return self.bytes_per_token // self.num_layers

    def chunk_checksum(self) -> PayloadChunkChecksum:
        """Return the ``payload_chunk_checksum`` these digests hash to."""

        return PayloadChunkChecksum(
            token_chunk_tokens=self.token_chunk_tokens,
            layer_chunk_tokens=self.layer_chunk_tokens,
            sha256=payload_chunk_digests_sha256(
                total_tokens=self.total_tokens,
                num_layers=self.num_layers,
                bytes_per_token=self.bytes_per_token,
                token_chunk_tokens=self.token_chunk_tokens,
                layer_chunk_tokens=self.layer_chunk_tokens,
                token_chunk_sha256=self.token_chunk_sha256,
                layer_chunk_sha256=self.layer_chunk_sha256,
                chunk_digest=self.chunk_digest,
            ),
            chunk_digest=self.chunk_digest,
        )

    def to_record(self) -> dict[str, Any]:
        return {
            **(
                {"schema": COLD_LOAD_SIDECAR_SCHEMA}
                if self.chunk_digest == "sha256"
                else {"schema": COLD_LOAD_SIDECAR_SCHEMA_V3, "chunk_digest": self.chunk_digest}
            ),
            "payload_bytes": self.payload_bytes,
            "payload_sha256": self.payload_sha256,
            "total_tokens": self.total_tokens,
            "num_layers": self.num_layers,
            "bytes_per_token": self.bytes_per_token,
            "token_chunk_tokens": self.token_chunk_tokens,
            "token_chunk_sha256": list(self.token_chunk_sha256),
            "layer_major_file": self.layer_major_file,
            "layer_chunk_tokens": self.layer_chunk_tokens,
            "layer_chunk_sha256": [list(digests) for digests in self.layer_chunk_sha256],
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> ColdLoadSidecar:
        if record.get("schema") not in (COLD_LOAD_SIDECAR_SCHEMA, COLD_LOAD_SIDECAR_SCHEMA_V3):
            raise ValueError(f"cold-load sidecar schema must be {COLD_LOAD_SIDECAR_SCHEMA} or {COLD_LOAD_SIDECAR_SCHEMA_V3}")
        return cls(
            payload_bytes=record["payload_bytes"],
            payload_sha256=record["payload_sha256"],
            total_tokens=record["total_tokens"],
            num_layers=record["num_layers"],
            bytes_per_token=record["bytes_per_token"],
            token_chunk_tokens=record["token_chunk_tokens"],
            token_chunk_sha256=tuple(record["token_chunk_sha256"]),
            layer_chunk_tokens=record["layer_chunk_tokens"],
            layer_chunk_sha256=tuple(tuple(digests) for digests in record["layer_chunk_sha256"]),
            layer_major_file=record.get("layer_major_file"),
            chunk_digest=record["chunk_digest"] if record["schema"] == COLD_LOAD_SIDECAR_SCHEMA_V3 else "sha256",
        )


def cold_load_sidecar_path(payload_path: str | os.PathLike[str]) -> Path:
    return Path(f"{os.fspath(payload_path)}{COLD_LOAD_SIDECAR_SUFFIX}")


def layer_major_path(payload_path: str | os.PathLike[str], sidecar: ColdLoadSidecar) -> Path:
    if sidecar.layer_major_file is None:
        raise ValueError("cold-load sidecar has no layer-major shadow")
    return Path(payload_path).with_name(sidecar.layer_major_file)


def read_cold_load_sidecar(
    payload_path: str | os.PathLike[str],
    *,
    payload_sha256: str,
    payload_chunk_checksum: PayloadChunkChecksum | None,
    total_tokens: int,
    num_layers: int,
    bytes_per_token: int,
) -> ColdLoadSidecar:
    """Read the sidecar for ``payload_path`` and verify its digests against the handoff."""

    if not payload_sha256:
        raise ValueError("cold-load sidecars require a handoff payload_checksum to bind to")
    if payload_chunk_checksum is None:
        raise ValueError("cold-load sidecars require a handoff payload_chunk_checksum to verify against")
    path = cold_load_sidecar_path(payload_path)
    sidecar = ColdLoadSidecar.from_record(json.loads(path.read_text(encoding="utf-8")))
    if sidecar.payload_sha256 != payload_sha256:
        raise ValueError("cold-load sidecar does not match the handoff payload_checksum")
    if (sidecar.total_tokens, sidecar.num_layers, sidecar.bytes_per_token) != (
        total_tokens,
        num_layers,
        bytes_per_token,
    ):
        raise ValueError("cold-load sidecar layout does not match the handoff layout")
    if sidecar.chunk_checksum() != payload_chunk_checksum:
        raise ValueError("cold-load sidecar digests do not match the handoff payload_chunk_checksum")
    return sidecar


class _ChunkDigester:
    """Hash a token-major payload, fed in order, into per-chunk digests.

    ``on_layer_bytes(layer, token_start, data)`` receives each token chunk's bytes
    for one layer, which is how the sidecar builder writes the layer-major shadow.
    """

    def __init__(
        self,
        *,
        total_tokens: int,
        num_layers: int,
        bytes_per_token: int,
        token_chunk_tokens: int,
        layer_chunk_tokens: int,
        chunk_digest: str = "sha256",
        on_layer_bytes: Callable[[int, int, bytes], None] | None = None,
    ) -> None:
        if bytes_per_token % num_layers:
            raise ValueError("bytes_per_token must divide evenly by num_layers")
        if layer_chunk_tokens % token_chunk_tokens:
            raise ValueError("layer_chunk_tokens must be a multiple of token_chunk_tokens")
        self.total_tokens = total_tokens
        self.num_layers = num_layers
        self.bytes_per_token = bytes_per_token
        self.token_chunk_tokens = token_chunk_tokens
        self.layer_chunk_tokens = layer_chunk_tokens
        self.on_layer_bytes = on_layer_bytes
        self._new_hasher = chunk_hasher(chunk_digest)
        self.token_digests: list[str] = []
        self.layer_hashers = [self._new_hasher() for _ in range(num_layers)]
        self.layer_digests: list[list[str]] = [[] for _ in range(num_layers)]
        self.token = 0
        self.pending = bytearray()

    def update(self, data: bytes | bytearray | memoryview) -> None:
        view = memoryview(data).cast("B")
        chunk_bytes = self.token_chunk_tokens * self.bytes_per_token
        if self.pending:
            take = min(chunk_bytes - len(self.pending), len(view))
            self.pending += view[:take]
            view = view[take:]
            if len(self.pending) < chunk_bytes:
                return
            self._chunk(memoryview(self.pending))
            self.pending = bytearray()
        while len(view) >= chunk_bytes:
            self._chunk(view[:chunk_bytes])
            view = view[chunk_bytes:]
        self.pending += view

    def finish(self) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
        """Return the token chunk digests and, per layer, the layer chunk digests."""

        if self.pending:
            self._chunk(memoryview(self.pending))
            self.pending = bytearray()
        if self.token != self.total_tokens:
            raise ValueError(f"payload holds {self.token} tokens, expected {self.total_tokens}")
        return tuple(self.token_digests), tuple(tuple(digests) for digests in self.layer_digests)

    def _chunk(self, chunk: memoryview) -> None:
        chunk_tokens, remainder = divmod(len(chunk), self.bytes_per_token)
        if remainder or self.token + chunk_tokens > self.total_tokens:
            raise ValueError(f"payload does not hold exactly {self.total_tokens} tokens")
        self.token_digests.append(self._new_hasher(chunk).hexdigest())
        per_layer = self.bytes_per_token // self.num_layers
        for layer in range(self.num_layers):
            layer_bytes = b"".join(
                chunk[offset : offset + per_layer]
                for offset in range(layer * per_layer, len(chunk), self.bytes_per_token)
            )
            self.layer_hashers[layer].update(layer_bytes)
            if self.on_layer_bytes is not None:
                self.on_layer_bytes(layer, self.token, layer_bytes)
        self.token += chunk_tokens
        if self.token % self.layer_chunk_tokens == 0 or self.token == self.total_tokens:
            for layer in range(self.num_layers):
                self.layer_digests[layer].append(self.layer_hashers[layer].hexdigest())
                self.layer_hashers[layer] = self._new_hasher()


def payload_chunk_checksum(
    payload: bytes | bytearray | memoryview | Iterable[bytes | bytearray | memoryview],
    *,
    total_tokens: int,
    num_layers: int,
    bytes_per_token: int,
    token_chunk_tokens: int = DEFAULT_TOKEN_CHUNK_TOKENS,
    layer_chunk_tokens: int = DEFAULT_LAYER_CHUNK_TOKENS,
    chunk_digest: str = "sha256",
) -> PayloadChunkChecksum:
    """Return the handoff ``payload_chunk_checksum`` of a token-major payload in memory.

    ``payload`` is the payload bytes or its segments in order.
    """

    digester = _ChunkDigester(
        total_tokens=total_tokens,
        num_layers=num_layers,
        bytes_per_token=bytes_per_token,
        token_chunk_tokens=token_chunk_tokens,
        layer_chunk_tokens=layer_chunk_tokens,
        chunk_digest=chunk_digest,
    )
    for piece in (payload,) if isinstance(payload, bytes | bytearray | memoryview) else payload:
        digester.update(piece)
    token_digests, layer_digests = digester.finish()
    return PayloadChunkChecksum(
        token_chunk_tokens=token_chunk_tokens,
        layer_chunk_tokens=layer_chunk_tokens,
        sha256=payload_chunk_digests_sha256(
            total_tokens=total_tokens,
            num_layers=num_layers,
            bytes_per_token=bytes_per_token,
            token_chunk_tokens=token_chunk_tokens,
            layer_chunk_tokens=layer_chunk_tokens,
            token_chunk_sha256=token_digests,
            layer_chunk_sha256=layer_digests,
            chunk_digest=chunk_digest,
        ),
        chunk_digest=chunk_digest,
    )


def build_cold_load_sidecar(
    payload_path: str | os.PathLike[str],
    *,
    total_tokens: int,
    num_layers: int,
    bytes_per_token: int,
    expected_sha256: str = "",
    expected_chunk_checksum: PayloadChunkChecksum | None = None,
    token_chunk_tokens: int = DEFAULT_TOKEN_CHUNK_TOKENS,
    layer_chunk_tokens: int = DEFAULT_LAYER_CHUNK_TOKENS,
    write_layer_major: bool = True,
    chunk_digest: str = "sha256",
) -> ColdLoadSidecar:
    """Hash a token-major payload in chunks and optionally write its layer-major shadow.

    The shadow stores ``[layer, token, K/V, kv_head, head_dim]``, so one layer of a
    contiguous token range is one contiguous byte range. With
    ``expected_chunk_checksum`` the chunk sizes and digest come from it, and the
    digests must hash to it.
    """

    path = Path(payload_path)
    payload_bytes = total_tokens * bytes_per_token
    if path.stat().st_size != payload_bytes:
        raise ValueError(f"{path} holds {path.stat().st_size} bytes, expected {payload_bytes}")
    if expected_chunk_checksum is not None:
        token_chunk_tokens = expected_chunk_checksum.token_chunk_tokens
        layer_chunk_tokens = expected_chunk_checksum.layer_chunk_tokens
        chunk_digest = expected_chunk_checksum.chunk_digest
    per_layer = bytes_per_token // num_layers
    shadow_name = f"{path.name}{LAYER_MAJOR_SUFFIX}" if write_layer_major else None
    shadow_tmp = path.with_name(f"{shadow_name}.tmp") if shadow_name else None
    shadow_fd: int | None = None

    def write_shadow(layer: int, token_start: int, data: bytes) -> None:
        assert shadow_fd is not None
        _pwrite_exact(shadow_fd, data, (layer * total_tokens + token_start) * per_layer)

    buffer = bytearray(token_chunk_tokens * bytes_per_token)
    view = memoryview(buffer)
    try:
        if shadow_tmp is not None:
            shadow_fd = os.open(shadow_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.ftruncate(shadow_fd, payload_bytes)
        digester = _ChunkDigester(
            total_tokens=total_tokens,
            num_layers=num_layers,
            bytes_per_token=bytes_per_token,
            token_chunk_tokens=token_chunk_tokens,
            layer_chunk_tokens=layer_chunk_tokens,
            chunk_digest=chunk_digest,
            on_layer_bytes=write_shadow if shadow_fd is not None else None,
        )
        whole = hashlib.sha256()
        with open(path, "rb", buffering=0) as source:
            remaining = payload_bytes
            while remaining:
                chunk = view[: min(len(view), remaining)]
                _readinto_exact(source, chunk)
                whole.update(chunk)
                digester.update(chunk)
                remaining -= len(chunk)
        token_digests, layer_digests = digester.finish()
        payload_sha256 = whole.hexdigest()
        if shadow_fd is not None:
            os.fsync(shadow_fd)
    finally:
        if shadow_fd is not None:
            os.close(shadow_fd)
    sidecar = ColdLoadSidecar(
        payload_bytes=payload_bytes,
        payload_sha256=payload_sha256,
        total_tokens=total_tokens,
        num_layers=num_layers,
        bytes_per_token=bytes_per_token,
        token_chunk_tokens=token_chunk_tokens,
        token_chunk_sha256=token_digests,
        layer_chunk_tokens=layer_chunk_tokens,
        layer_chunk_sha256=layer_digests,
        layer_major_file=shadow_name,
        chunk_digest=chunk_digest,
    )
    mismatch = None
    if expected_sha256 and payload_sha256 != expected_sha256:
        mismatch = "payload_checksum"
    elif expected_chunk_checksum is not None and sidecar.chunk_checksum() != expected_chunk_checksum:
        mismatch = "payload_chunk_checksum"
    if mismatch is not None:
        if shadow_tmp is not None:
            shadow_tmp.unlink(missing_ok=True)
        raise ValueError(f"{path} does not match the handoff {mismatch}")
    if shadow_tmp is not None and shadow_name is not None:
        os.replace(shadow_tmp, path.with_name(shadow_name))
    sidecar_path = cold_load_sidecar_path(path)
    sidecar_tmp = sidecar_path.with_name(f"{sidecar_path.name}.tmp")
    sidecar_tmp.write_text(json.dumps(sidecar.to_record(), sort_keys=True), encoding="utf-8")
    os.replace(sidecar_tmp, sidecar_path)
    return sidecar


def read_whole_file(path: str | os.PathLike[str], buffer: bytearray, nbytes: int) -> memoryview:
    """Read exactly ``nbytes`` from ``path`` into ``buffer`` with plain ``read()`` calls."""

    if len(buffer) < nbytes:
        raise ValueError("read buffer is smaller than the payload")
    view = memoryview(buffer)[:nbytes]
    with open(path, "rb", buffering=0) as handle:
        _readinto_exact(handle, view)
        if handle.read(1):
            raise ValueError(f"{path} is longer than the expected {nbytes} bytes")
    return view


class _SlotPool:
    """Fixed-size host buffers, pinned when copying to CUDA, reused across loads.

    A slot is handed back with the CUDA event of the copy that reads it; the next
    acquire waits on that event before the slot is overwritten.
    """

    def __init__(self, *, count: int, slot_bytes: int, pin: bool) -> None:
        torch = _torch()
        self.slot_bytes = slot_bytes
        self._tensors = [torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=pin) for _ in range(count)]
        self._views = [
            memoryview((ctypes.c_ubyte * slot_bytes).from_address(tensor.data_ptr())).cast("B")
            for tensor in self._tensors
        ]
        self._events: list[Any] = [None] * count
        self._free: queue.SimpleQueue[int] = queue.SimpleQueue()
        for index in range(count):
            self._free.put(index)

    def acquire(self) -> int:
        index = self._free.get()
        event = self._events[index]
        if event is not None:
            event.synchronize()
            self._events[index] = None
        return index

    def release(self, index: int, event: Any = None) -> None:
        self._events[index] = event
        self._free.put(index)

    def view(self, index: int, nbytes: int) -> memoryview:
        return self._views[index][:nbytes]

    def tensor(self, index: int, nbytes: int) -> Any:
        return self._tensors[index][:nbytes]


class ColdLoadIO:
    """Process-wide resources shared by the streamed and layer-wise strategies."""

    def __init__(self, *, device: Any, readers: int, slot_bytes: int = DEFAULT_SLOT_BYTES) -> None:
        torch = _torch()
        self.device = device
        self.readers = readers
        self.cuda = getattr(device, "type", None) == "cuda"
        self.pool = _SlotPool(count=2 * readers + 2, slot_bytes=slot_bytes, pin=self.cuda)
        self.stream = torch.cuda.Stream(device=device) if self.cuda else None
        self.executor = ThreadPoolExecutor(max_workers=readers, thread_name_prefix="dockv-coldload")

    def copy(self, destination: Any, source: Any) -> None:
        if self.stream is None:
            destination.copy_(source)
            return
        torch = _torch()
        with torch.cuda.stream(self.stream):
            destination.copy_(source, non_blocking=True)

    def record_event(self) -> Any:
        if self.stream is None:
            return None
        event = _torch().cuda.Event()
        event.record(self.stream)
        return event

    def follow_current_stream(self) -> None:
        """Order side-stream work after everything already queued on the current stream."""

        if self.stream is not None:
            self.stream.wait_stream(_torch().cuda.current_stream(self.device))

    def join_current_stream(self) -> None:
        """Order current-stream work after everything queued on the side stream."""

        if self.stream is not None:
            _torch().cuda.current_stream(self.device).wait_stream(self.stream)


def pipelined_to_device(
    path: str | os.PathLike[str],
    *,
    payload_bytes: int,
    keep_start: int,
    keep_end: int,
    expected_sha256: str,
    io: ColdLoadIO,
    destination: Any,
) -> dict[str, int]:
    """Read and hash the whole payload in order; copy ``[keep_start, keep_end)`` to ``destination``.

    The checksum covers the whole file, so it can only be checked after the last
    chunk. Callers must not let the injected KV be used before this returns.
    """

    stats = {"read_ns": 0, "hash_ns": 0, "chunks": 0, "bytes_read": 0}
    results: queue.SimpleQueue[tuple[int, int, int] | None] = queue.SimpleQueue()
    stop = threading.Event()
    io.follow_current_stream()
    fd = os.open(path, os.O_RDONLY)

    def reader() -> None:
        offset = 0
        try:
            while offset < payload_bytes and not stop.is_set():
                nbytes = min(io.pool.slot_bytes, payload_bytes - offset)
                slot = io.pool.acquire()
                started_ns = time.perf_counter_ns()
                try:
                    _pread_exact(fd, io.pool.view(slot, nbytes), offset)
                except BaseException:
                    io.pool.release(slot)
                    raise
                stats["read_ns"] += time.perf_counter_ns() - started_ns
                results.put((slot, offset, nbytes))
                offset += nbytes
        finally:
            results.put(None)

    future = io.executor.submit(reader)
    digest = hashlib.sha256()
    try:
        while (item := results.get()) is not None:
            slot, offset, nbytes = item
            started_ns = time.perf_counter_ns()
            digest.update(io.pool.view(slot, nbytes))
            stats["hash_ns"] += time.perf_counter_ns() - started_ns
            _copy_overlap(io, destination, slot, offset, nbytes, keep_start, keep_end)
            io.pool.release(slot, io.record_event())
            stats["chunks"] += 1
            stats["bytes_read"] += nbytes
    except BaseException:
        stop.set()
        _drain_reader_queue(results, io.pool)
        raise
    finally:
        reader_error = future.exception()
        os.close(fd)
    if reader_error is not None:
        raise reader_error
    if expected_sha256 and digest.hexdigest() != expected_sha256:
        raise ValueError("document KV payload checksum does not match handoff")
    return stats


def parallel_to_device(
    path: str | os.PathLike[str],
    *,
    sidecar: ColdLoadSidecar,
    token_start: int,
    token_count: int,
    io: ColdLoadIO,
    destination: Any,
    whole_payload: bool = False,
) -> dict[str, int]:
    """Read the chunks covering a token range concurrently, verify each, copy the range.

    ``whole_payload`` reads and verifies every chunk, as the serial path reads the
    whole file, so a cold-read attestation covers the payload and not just the range.
    """

    bytes_per_token = sidecar.bytes_per_token
    chunk_tokens = sidecar.token_chunk_tokens
    chunk_bytes = chunk_tokens * bytes_per_token
    if chunk_bytes > io.pool.slot_bytes:
        raise ValueError("cold-load token chunks do not fit in one host slot")
    token_end = token_start + token_count
    if token_start < 0 or token_end > sidecar.total_tokens:
        raise ValueError("cold-load token range exceeds the payload")
    keep_start = token_start * bytes_per_token
    keep_end = token_end * bytes_per_token
    if whole_payload:
        first_chunk, last_chunk = 0, _chunk_count(sidecar.total_tokens, chunk_tokens)
    else:
        first_chunk, last_chunk = token_start // chunk_tokens, _chunk_count(token_end, chunk_tokens)
    stats = {"read_ns": 0, "hash_ns": 0, "chunks": 0, "bytes_read": 0}
    new_hasher = chunk_hasher(sidecar.chunk_digest)
    io.follow_current_stream()
    fd = os.open(path, os.O_RDONLY)

    def read_chunk(index: int) -> tuple[int, int, int, int, int]:
        offset = index * chunk_bytes
        nbytes = min(chunk_bytes, sidecar.payload_bytes - offset)
        slot = io.pool.acquire()
        try:
            started_ns = time.perf_counter_ns()
            _pread_exact(fd, io.pool.view(slot, nbytes), offset)
            read_ns = time.perf_counter_ns() - started_ns
            started_ns = time.perf_counter_ns()
            digest = new_hasher(io.pool.view(slot, nbytes)).hexdigest()
            hash_ns = time.perf_counter_ns() - started_ns
            if digest != sidecar.token_chunk_sha256[index]:
                raise ValueError(f"document KV payload chunk {index} does not match its cold-load digest")
        except BaseException:
            io.pool.release(slot)
            raise
        return slot, offset, nbytes, read_ns, hash_ns

    futures = [io.executor.submit(read_chunk, index) for index in range(first_chunk, last_chunk)]
    consumed: set[Future[tuple[int, int, int, int, int]]] = set()
    try:
        for future in as_completed(futures):
            slot, offset, nbytes, read_ns, hash_ns = future.result()
            consumed.add(future)
            _copy_overlap(io, destination, slot, offset, nbytes, keep_start, keep_end)
            io.pool.release(slot, io.record_event())
            stats["read_ns"] += read_ns
            stats["hash_ns"] += hash_ns
            stats["chunks"] += 1
            stats["bytes_read"] += nbytes
    except BaseException:
        _abandon_reads(futures, consumed, io.pool)
        raise
    finally:
        os.close(fd)
    return stats


@dataclass(slots=True)
class LayerwiseItem:
    """One load served from a layer-major shadow.

    ``inject`` receives a layer index and that layer's bytes for the load's token
    range on the device, and runs on the side stream. ``whole_payload`` reads and
    verifies every chunk of each layer, as in :func:`parallel_to_device`.
    """

    request_id: str
    shadow_path: Path
    sidecar: ColdLoadSidecar
    token_start: int
    token_count: int
    inject: Callable[[int, Any], None]
    whole_payload: bool = False
    stats: dict[str, int] = field(
        default_factory=lambda: {"read_ns": 0, "hash_ns": 0, "chunks": 0, "bytes_read": 0, "pieces": 0}
    )


@dataclass(frozen=True, slots=True)
class _LayerPiece:
    item_index: int
    layer: int
    offset: int
    token_start: int
    token_end: int
    chunk_start: int
    chunk_end: int


class LayerwiseJob:
    """Load layers on a background thread so attention can start before the last layer lands."""

    def __init__(self, items: Sequence[LayerwiseItem], *, num_layers: int, io: ColdLoadIO) -> None:
        if not items:
            raise ValueError("layer-wise loading needs at least one item")
        self.items = tuple(items)
        self.num_layers = num_layers
        self.io = io
        self.error: Exception | None = None
        self.started_ns = time.perf_counter_ns()
        self.first_layer_ready_ns: int | None = None
        self.finished_ns: int | None = None
        self.stall_ns = 0
        self.max_stall_ns = 0
        self._ready = [threading.Event() for _ in range(num_layers)]
        self._events: list[Any] = [None] * num_layers
        io.follow_current_stream()
        self._thread = threading.Thread(target=self._run, name="dockv-layerwise", daemon=True)
        self._thread.start()

    def wait_layer(self, layer: int) -> None:
        if layer >= self.num_layers:
            return
        started_ns = time.perf_counter_ns()
        self._ready[layer].wait()
        stalled_ns = time.perf_counter_ns() - started_ns
        self.stall_ns += stalled_ns
        self.max_stall_ns = max(self.max_stall_ns, stalled_ns)
        if self.error is not None:
            raise RuntimeError("layer-wise document KV load failed") from self.error
        event = self._events[layer]
        if event is not None:
            _torch().cuda.current_stream(self.io.device).wait_event(event)

    def wait(self) -> Exception | None:
        """Wait for the loader thread and return its error, if any."""

        self._thread.join()
        return self.error

    def _pieces(self) -> Iterator[_LayerPiece]:
        slot_bytes = self.io.pool.slot_bytes
        for layer in range(self.num_layers):
            for item_index, item in enumerate(self.items):
                sidecar = item.sidecar
                chunk_tokens = sidecar.layer_chunk_tokens
                per_layer = sidecar.bytes_per_layer_token
                chunks_per_piece = max(1, slot_bytes // (chunk_tokens * per_layer))
                if chunk_tokens * per_layer > slot_bytes:
                    raise ValueError("cold-load layer chunks do not fit in one host slot")
                if item.whole_payload:
                    first_chunk, last_chunk = 0, _chunk_count(sidecar.total_tokens, chunk_tokens)
                else:
                    first_chunk = item.token_start // chunk_tokens
                    last_chunk = _chunk_count(item.token_start + item.token_count, chunk_tokens)
                for chunk_start in range(first_chunk, last_chunk, chunks_per_piece):
                    chunk_end = min(chunk_start + chunks_per_piece, last_chunk)
                    token_start = chunk_start * chunk_tokens
                    token_end = min(chunk_end * chunk_tokens, sidecar.total_tokens)
                    yield _LayerPiece(
                        item_index=item_index,
                        layer=layer,
                        offset=(layer * sidecar.total_tokens + token_start) * per_layer,
                        token_start=token_start,
                        token_end=token_end,
                        chunk_start=chunk_start,
                        chunk_end=chunk_end,
                    )

    def _read_piece(self, fd: int, piece: _LayerPiece) -> tuple[int, int, int]:
        item = self.items[piece.item_index]
        sidecar = item.sidecar
        per_layer = sidecar.bytes_per_layer_token
        nbytes = (piece.token_end - piece.token_start) * per_layer
        slot = self.io.pool.acquire()
        try:
            started_ns = time.perf_counter_ns()
            _pread_exact(fd, self.io.pool.view(slot, nbytes), piece.offset)
            read_ns = time.perf_counter_ns() - started_ns
            started_ns = time.perf_counter_ns()
            view = self.io.pool.view(slot, nbytes)
            new_hasher = chunk_hasher(sidecar.chunk_digest)
            for chunk in range(piece.chunk_start, piece.chunk_end):
                chunk_first = chunk * sidecar.layer_chunk_tokens
                chunk_last = min(chunk_first + sidecar.layer_chunk_tokens, sidecar.total_tokens)
                chunk_view = view[(chunk_first - piece.token_start) * per_layer : (chunk_last - piece.token_start) * per_layer]
                if new_hasher(chunk_view).hexdigest() != sidecar.layer_chunk_sha256[piece.layer][chunk]:
                    raise ValueError(
                        f"document KV layer {piece.layer} chunk {chunk} does not match its cold-load digest"
                    )
            hash_ns = time.perf_counter_ns() - started_ns
        except BaseException:
            self.io.pool.release(slot)
            raise
        return slot, read_ns, hash_ns

    def _run(self) -> None:
        torch = _torch()
        io = self.io
        fds: list[int] = []
        futures: dict[Future[tuple[int, int, int]], _LayerPiece] = {}
        consumed: set[Future[tuple[int, int, int]]] = set()
        try:
            if io.cuda:
                torch.cuda.set_device(io.device)
            fds = [os.open(item.shadow_path, os.O_RDONLY) for item in self.items]
            pieces = list(self._pieces())
            remaining: dict[tuple[int, int], int] = {}
            for piece in pieces:
                key = (piece.layer, piece.item_index)
                remaining[key] = remaining.get(key, 0) + 1
            items_left = [len(self.items)] * self.num_layers
            buffers: dict[tuple[int, int], Any] = {}
            for piece in pieces:
                futures[io.executor.submit(self._read_piece, fds[piece.item_index], piece)] = piece
            stream_context = torch.cuda.stream(io.stream) if io.stream is not None else _null_context()
            with stream_context:
                for future in as_completed(futures):
                    slot, read_ns, hash_ns = future.result()
                    consumed.add(future)
                    piece = futures[future]
                    item = self.items[piece.item_index]
                    per_layer = item.sidecar.bytes_per_layer_token
                    key = (piece.layer, piece.item_index)
                    layer_buffer = buffers.get(key)
                    if layer_buffer is None:
                        layer_buffer = torch.empty(item.token_count * per_layer, dtype=torch.uint8, device=io.device)
                        buffers[key] = layer_buffer
                    piece_bytes = (piece.token_end - piece.token_start) * per_layer
                    _copy_overlap(
                        io,
                        layer_buffer,
                        slot,
                        piece.token_start * per_layer,
                        piece_bytes,
                        item.token_start * per_layer,
                        (item.token_start + item.token_count) * per_layer,
                    )
                    io.pool.release(slot, io.record_event())
                    item.stats["read_ns"] += read_ns
                    item.stats["hash_ns"] += hash_ns
                    item.stats["pieces"] += 1
                    item.stats["chunks"] += piece.chunk_end - piece.chunk_start
                    item.stats["bytes_read"] += piece_bytes
                    remaining[key] -= 1
                    if remaining[key]:
                        continue
                    item.inject(piece.layer, buffers.pop(key))
                    items_left[piece.layer] -= 1
                    if items_left[piece.layer] == 0:
                        self._events[piece.layer] = io.record_event()
                        if piece.layer == 0:
                            self.first_layer_ready_ns = time.perf_counter_ns()
                        self._ready[piece.layer].set()
        except Exception as exc:  # handed to wait_layer and wait on the forward thread
            self.error = exc
            _abandon_reads(list(futures), consumed, io.pool)
        finally:
            for fd in fds:
                os.close(fd)
            self.finished_ns = time.perf_counter_ns()
            for ready in self._ready:
                ready.set()

    def telemetry(self) -> dict[str, Any]:
        finished_ns = self.finished_ns or time.perf_counter_ns()
        return {
            "job_ns": finished_ns - self.started_ns,
            "first_layer_ready_ns": (
                None if self.first_layer_ready_ns is None else self.first_layer_ready_ns - self.started_ns
            ),
            "stall_ns": self.stall_ns,
            "max_layer_stall_ns": self.max_stall_ns,
            "items": len(self.items),
        }


def _copy_overlap(
    io: ColdLoadIO,
    destination: Any,
    slot: int,
    offset: int,
    nbytes: int,
    keep_start: int,
    keep_end: int,
) -> None:
    start = max(offset, keep_start)
    end = min(offset + nbytes, keep_end)
    if start >= end:
        return
    io.copy(
        destination[start - keep_start : end - keep_start],
        io.pool.tensor(slot, nbytes)[start - offset : end - offset],
    )


def _drain_reader_queue(results: queue.SimpleQueue[tuple[int, int, int] | None], pool: _SlotPool) -> None:
    while (item := results.get()) is not None:
        pool.release(item[0])


def _abandon_reads(
    futures: Sequence[Future[Any]],
    consumed: set[Future[Any]],
    pool: _SlotPool,
) -> None:
    """Let in-flight reads finish and return the slots of the ones nobody consumed."""

    for future in futures:
        future.cancel()
    for future in futures:
        if future in consumed or future.cancelled():
            continue
        if future.exception() is None:
            pool.release(future.result()[0])


def _readinto_exact(handle: Any, view: memoryview) -> None:
    filled = 0
    while filled < len(view):
        count = handle.readinto(view[filled:])
        if not count:
            raise ValueError("payload file ended before the expected byte count")
        filled += count


def _pread_exact(fd: int, view: memoryview, offset: int) -> None:
    filled = 0
    while filled < len(view):
        count = os.preadv(fd, [view[filled:]], offset + filled)
        if count <= 0:
            raise ValueError("payload file ended before the expected byte count")
        filled += count


def _pwrite_exact(fd: int, data: bytes, offset: int) -> None:
    written = 0
    view = memoryview(data)
    while written < len(view):
        written += os.pwrite(fd, view[written:], offset + written)


def _chunk_count(total_tokens: int, chunk_tokens: int) -> int:
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        raise ValueError("cold-load chunk sizes must be positive integers")
    return -(-total_tokens // chunk_tokens)


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional runtime dependency.
        raise RuntimeError("cold-load strategies require torch at runtime") from exc
    return torch


def main(argv: Sequence[str] | None = None) -> int:
    """Write cold-load sidecars for every payload named by benchmark handoff manifests."""

    parser = argparse.ArgumentParser(
        prog="python -m vllm_kv_injection.cold_load",
        description=(
            "Write per-chunk digests and, unless --no-layer-major, a layer-major shadow "
            "next to every payload named by the given benchmark handoff manifests."
        ),
    )
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--no-layer-major", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-json")
    args = parser.parse_args(argv)

    from document_kv_cache.benchmark_handoffs import (
        read_benchmark_handoff_manifest_json,
    )
    from document_kv_cache.storage import local_path
    from vllm_kv_injection.vllm_native_provider import KVTransferParamsDocumentKVSource

    source = KVTransferParamsDocumentKVSource()
    payloads: dict[str, dict[str, Any]] = {}
    for manifest_path in args.manifest:
        for entry in read_benchmark_handoff_manifest_json(manifest_path).entries:
            load = source.get_load(
                SimpleNamespace(request_id=entry.request_id, kv_transfer_params=entry.kv_transfer_params())
            )
            if load is None or load.payload_uri is None:
                raise ValueError(f"handoff {entry.request_id} has no external payload")
            if load.payload_chunk_checksum is None:
                raise ValueError(
                    f"handoff {entry.request_id} has no payload_chunk_checksum; "
                    "generate handoffs with --payload-chunk-checksums"
                )
            reservation = load.actions.reservation
            payloads[str(local_path(load.payload_uri))] = {
                "total_tokens": reservation.total_tokens,
                "num_layers": reservation.layout.num_layers,
                "bytes_per_token": reservation.layout.bytes_per_token,
                "expected_sha256": reservation.payload_checksum,
                "expected_chunk_checksum": load.payload_chunk_checksum,
            }

    started = time.perf_counter()

    def build(item: tuple[str, dict[str, Any]]) -> ColdLoadSidecar:
        path, layout = item
        return build_cold_load_sidecar(path, write_layer_major=not args.no_layer_major, **layout)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        sidecars = list(pool.map(build, sorted(payloads.items())))
    summary = {
        "payloads": len(sidecars),
        "payload_bytes": sum(sidecar.payload_bytes for sidecar in sidecars),
        "layer_major": not args.no_layer_major,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
