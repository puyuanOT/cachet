"""One-byte KV payloads with a fixed scale per layer, key or value, head, and channel.

An ``int8_scaled`` payload stores each KV number as ``round(number / scale)`` in one byte.
All payloads of a model share one table of scales, so a document's bytes do not depend on
which other documents a prompt holds, and any slice of a payload can be decoded alone. The
vLLM provider decodes each layer on the GPU before it applies RoPE and injects it, so vLLM's
own cache stays bf16.

A table is a file of little-endian float32, ``[layer, key/value, kv_head, channel]``. Its
SHA-256 is part of the layout version, ``qwen3-v1+int8:<sha256>``, so every check that two
artifacts share a layout also checks that they share the table. The generator and the
provider both read the file named by ``CACHET_KV_SCALE_TABLE`` and refuse any other digest.

    CACHET_KV_SCALE_TABLE=table.f32 cachet-benchmark-handoff-bundles --dtype int8_scaled ...
    python -m cachet.kv_scale_table --manifest bf16-manifest.json --output table.f32

The second command calibrates a table: each scale is the largest magnitude that the bf16
payloads of the given handoff manifests hold there, over 127. Larger numbers are clipped.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import mmap
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_kv_cache.engine_protocol import SCALED_INT8_DTYPE, KVLayout, scale_table_sha256

__all__ = [
    "KV_SCALE_TABLE_ENV",
    "KVScaleTable",
    "calibrate",
    "read_scale_table",
    "scale_table_for_layout",
    "scaled_layout_version",
]

KV_SCALE_TABLE_ENV = "CACHET_KV_SCALE_TABLE"
_LEVELS = 127


@dataclass(frozen=True, slots=True, eq=False)
class KVScaleTable:
    """Scales as a float32 tensor ``[layer, 2, kv_head, head_dim]``, and the file's digest."""

    scales: Any
    sha256: str

    def encode(self, layer: int, kind: int, values: Any) -> Any:
        """The bytes of one layer's keys (``kind`` 0) or values (1), ``[tokens, kv_head, head_dim]``."""

        torch = _torch()
        scale = self.scales[layer, kind].to(values.device)
        return (values.float() / scale).round_().clamp_(-_LEVELS, _LEVELS).to(torch.int8)

    def decode(self, layer: int, stored: Any, *, dtype: Any) -> Any:
        """One layer's keys and values, ``[tokens, 2, kv_head, head_dim]``, from their stored bytes."""

        return (stored.float() * self.on(str(stored.device))[layer]).to(dtype)

    def on(self, device: str) -> Any:
        return _scales_on(self.sha256, self, device)


@functools.lru_cache(maxsize=4)
def _scales_on(_sha256: str, table: KVScaleTable, device: str) -> Any:
    return table.scales.to(device)


def scaled_layout_version(layout_version: str, table_path: str | os.PathLike[str]) -> str:
    """The layout version of ``int8_scaled`` payloads made with this table."""

    return f"{layout_version}+int8:{hashlib.sha256(Path(table_path).read_bytes()).hexdigest()}"


def read_scale_table(path: str | os.PathLike[str], *, sha256: str, shape: tuple[int, int, int, int]) -> KVScaleTable:
    return _read_scale_table(os.fspath(path), sha256, shape)


@functools.lru_cache(maxsize=4)
def _read_scale_table(path: str, sha256: str, shape: tuple[int, int, int, int]) -> KVScaleTable:
    torch = _torch()
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"KV scale table {path} is not the one the payload's layout names ({sha256})")
    numbers = shape[0] * shape[1] * shape[2] * shape[3]
    if len(data) != 4 * numbers:
        raise ValueError(f"KV scale table {path} holds {len(data)} bytes, expected {4 * numbers} for {shape}")
    scales = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape)
    if not bool((torch.isfinite(scales) & (scales > 0)).all()):
        raise ValueError(f"KV scale table {path} must hold positive finite scales")
    return KVScaleTable(scales, sha256)


def scale_table_for_layout(layout: KVLayout) -> KVScaleTable | None:
    """The table an ``int8_scaled`` layout names, from ``CACHET_KV_SCALE_TABLE``; None for other dtypes."""

    sha256 = scale_table_sha256(layout.dtype, layout.layout_version)
    if sha256 is None:
        return None
    path = os.environ.get(KV_SCALE_TABLE_ENV, "").strip()
    if not path:
        raise ValueError(f"{SCALED_INT8_DTYPE} payloads need {KV_SCALE_TABLE_ENV} to name the scale table {sha256}")
    return read_scale_table(path, sha256=sha256, shape=_table_shape(layout))


def _table_shape(layout: KVLayout) -> tuple[int, int, int, int]:
    if layout.num_kv_heads is None or layout.head_size is None:
        raise ValueError(f"{SCALED_INT8_DTYPE} payloads need num_kv_heads and head_size")
    return layout.num_layers, 2, layout.num_kv_heads, layout.head_size


def calibrate(payloads: Iterable[tuple[Path, KVLayout]]) -> tuple[bytes, dict[str, Any]]:
    """A table that covers every number in these token-major payload files."""

    torch = _torch()
    largest: Any = None
    count = tokens = 0
    for path, layout in payloads:
        shape = _table_shape(layout)
        dtype = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp32": torch.float32, "float32": torch.float32}.get(layout.dtype.lower())
        if dtype is None or layout.bytes_per_token != dtype.itemsize * shape[0] * shape[1] * shape[2] * shape[3]:
            raise ValueError(f"{path} must hold packed bf16 or float32 KV")
        with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY) as view:
            numbers = torch.frombuffer(view, dtype=dtype).reshape(-1, *shape)
            peak = torch.stack([part.float().abs().amax(dim=0) for part in numbers.split(1024)]).amax(dim=0)
            tokens += int(numbers.shape[0])
            del numbers
        if largest is not None and largest.shape != peak.shape:
            raise ValueError("calibration payloads must share one KV geometry")
        largest = peak if largest is None else torch.maximum(largest, peak)
        count += 1
    if largest is None:
        raise ValueError("calibration needs at least one payload")
    # A channel that was always zero still needs a scale to divide by.
    scales = (largest / _LEVELS).clamp_min(torch.finfo(torch.float32).tiny * 2**24)
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("calibration payloads must hold finite KV")
    return bytes(scales.contiguous().view(-1).view(torch.uint8).tolist()), {"payloads": count, "tokens": tokens, "shape": list(scales.shape)}


def _manifest_payloads(manifests: Sequence[str]) -> Iterable[tuple[Path, KVLayout]]:
    from types import SimpleNamespace

    from document_kv_cache.benchmark_handoffs import read_benchmark_handoff_manifest_json
    from document_kv_cache.storage import local_path
    from vllm_kv_injection.vllm_native_provider import KVTransferParamsDocumentKVSource

    source = KVTransferParamsDocumentKVSource()
    for manifest in manifests:
        for entry in read_benchmark_handoff_manifest_json(manifest).entries:
            load = source.get_load(SimpleNamespace(request_id=entry.request_id, kv_transfer_params=entry.kv_transfer_params()))
            if load is None or load.payload_uri is None:
                raise ValueError(f"handoff {entry.request_id} has no external payload")
            yield local_path(load.payload_uri), load.actions.reservation.layout


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cachet.kv_scale_table", description="Calibrate an int8 KV scale table from bf16 handoffs.")
    parser.add_argument("--manifest", action="append", required=True, help="benchmark handoff manifest of bf16 payloads; repeat to cover several methods or datasets")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    data, summary = calibrate(_manifest_payloads(args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(json.dumps({**summary, "sha256": hashlib.sha256(data).hexdigest()}, sort_keys=True))
    return 0


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional runtime dependency.
        raise RuntimeError("scaled int8 KV requires torch at runtime") from exc
    return torch


if __name__ == "__main__":
    raise SystemExit(main())
