"""Time Cachet's layer-wise cold loader on one node, with one load per job and with three.

Usage, as a Databricks ``spark_python_task``:

    cold_load_probe.py --package-wheel-uri WHEEL --probe-path SCRIPT --output-dir DIR [--local-root /local_disk0]

Without ``--measure`` the script creates a virtualenv under the local root holding
the serving stack's torch build and the wheel, leaving the cluster's own Python
untouched, and reruns ``SCRIPT`` (this file) there with ``--measure``. Measurement writes synthetic BF16
Qwen3-4B payloads of 16,320 tokens with Cachet's own sidecar builder, then times:

- the disk alone: 8 or 24 threads reading 16 MiB pieces from one file, or from
  three files interleaved, in the order the layer-wise loader reads them;
- the loader: ``vllm_kv_injection.cold_load.LayerwiseJob`` with one item or three,
  at 8, 16, or 32 readers, from evicted (cold) or fully resident (warm) files.
  Each layer is injected into a Triton-packed paged KV cache with RoPE applied to
  its keys, as the vLLM provider does, while this thread waits on the layers in
  order, as vLLM's forward pass does.

Cold files are dropped from the page cache with ``posix_fadvise`` and must have no
resident page under ``mincore``; warm files are read in full and must have every
page resident. ``cold-load-probe.json`` in the output directory holds the node's
GPU and disk layout and every timed read and job. Like Cachet's runners, the
script raises ``SystemExit`` only on failure.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import mmap
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RECORD_TYPE = "cachet.l40s_cold_load_probe.v1"
RECORD_NAME = "cold-load-probe.json"
# document_kv_cache.serving_env pins the same builds; the bootstrap runs before Cachet is importable.
TORCH_CONSTRAINT = "torch==2.13.0+cu129"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu129"
VIRTUALENV_URL = "https://github.com/pypa/virtualenv/releases/download/20.39.1/virtualenv.pyz"
VIRTUALENV_SHA256 = "8a22f3495357316e30db13f4bdee8487fe27137fa94d383ba1e6fe3e242b6165"
ROPE_THETA = 5_000_000.0
PIECE_BYTES = 16 << 20
PAYLOADS = 6
READERS = (8, 16, 32)
RAW_THREADS = (8, 24)
LOADER_REPEATS = 8
RAW_REPEATS = 5
CONDITIONS = ((1, "cold"), (3, "cold"), (1, "warm"), (3, "warm"))
REPRODUCED = 1.5
LINEAR = 1.2


@dataclass(frozen=True)
class Layout:
    """A BF16 payload's shape; the defaults are a 16K Vanilla KV load of Qwen3-4B."""

    total_tokens: int = 16_320
    num_layers: int = 36
    kv_heads: int = 8
    head_dim: int = 128
    block_size: int = 16

    @property
    def bytes_per_layer_token(self) -> int:
        return 2 * self.kv_heads * self.head_dim * 2

    @property
    def bytes_per_token(self) -> int:
        return self.num_layers * self.bytes_per_layer_token

    @property
    def payload_bytes(self) -> int:
        return self.total_tokens * self.bytes_per_token

    @property
    def blocks(self) -> int:
        return -(-self.total_tokens // self.block_size)


@dataclass(frozen=True)
class Payload:
    shadow: Path
    sidecar: Any


def cluster_file_path(path: str) -> str:
    if path.startswith("dbfs:/"):
        return "/dbfs/" + path.removeprefix("dbfs:/").lstrip("/")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(PIECE_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _command(argv: Sequence[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(list(argv), capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"argv": list(argv), "error": f"{type(error).__name__}: {error}"}
    return {"argv": list(argv), "returncode": completed.returncode, "stdout": completed.stdout[-20000:]}


def environment(local_root: Path, torch: Any) -> dict[str, Any]:
    meminfo = Path("/proc/meminfo")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cpus": os.cpu_count(),
        "memory_kib": next(
            (int(line.split()[1]) for line in meminfo.read_text().splitlines() if line.startswith("MemTotal:")),
            None,
        )
        if meminfo.exists()
        else None,
        "gpus": _command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "block_devices": _command(["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,MOUNTPOINT,MODEL"]),
        "local_root_mount": _command(["findmnt", "-J", "-T", str(local_root)]),
        "mdstat": Path("/proc/mdstat").read_text() if Path("/proc/mdstat").exists() else None,
        "lvm": _command(["lvs", "--reportformat", "json", "-o", "lv_name,vg_name,lv_size,segtype,stripes,devices"]),
    }


def _libc_calls() -> tuple[Any, Any, Any]:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)
    libc.munmap.restype = ctypes.c_int
    libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    libc.mincore.restype = ctypes.c_int
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    return libc.mmap, libc.munmap, libc.mincore


def residency(path: Path) -> tuple[int, int]:
    """Return how many of a file's pages are in the page cache, and its page count."""

    libc_mmap, libc_munmap, libc_mincore = _libc_calls()
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        total = -(-size // mmap.PAGESIZE)
        address = libc_mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if address is None or address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), f"mmap of {path} failed")
        try:
            vector = (ctypes.c_ubyte * total)()
            if libc_mincore(address, size, vector) != 0:
                raise OSError(ctypes.get_errno(), f"mincore of {path} failed")
            return sum(page & 1 for page in vector), total
        finally:
            libc_munmap(address, size)
    finally:
        os.close(fd)


def make_cold(paths: Sequence[Path]) -> None:
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        resident, _ = residency(path)
        if resident:
            raise RuntimeError(f"{path} kept {resident} pages in the page cache after eviction")


def make_warm(paths: Sequence[Path]) -> None:
    buffer = bytearray(PIECE_BYTES)
    for path in paths:
        with path.open("rb", buffering=0) as handle:
            while handle.readinto(buffer):
                pass
        resident, total = residency(path)
        if resident != total:
            raise RuntimeError(f"{path} has {resident} of {total} pages in the page cache after a full read")


def write_payloads(directory: Path, layout: Layout, count: int) -> list[Payload]:
    """Write random token-major payloads with their cold-load sidecars and layer-major shadows."""

    from vllm_kv_injection.cold_load import build_cold_load_sidecar, layer_major_path

    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"payload-{index}.kv" for index in range(count)]
    for path in paths:
        with path.open("wb") as handle:
            remaining = layout.payload_bytes
            while remaining:
                block = os.urandom(min(PIECE_BYTES, remaining))
                handle.write(block)
                remaining -= len(block)

    def build(path: Path) -> Payload:
        sidecar = build_cold_load_sidecar(
            path,
            total_tokens=layout.total_tokens,
            num_layers=layout.num_layers,
            bytes_per_token=layout.bytes_per_token,
        )
        return Payload(shadow=layer_major_path(path, sidecar), sidecar=sidecar)

    with ThreadPoolExecutor(max_workers=count) as pool:
        payloads = list(pool.map(build, paths))
    os.sync()
    return payloads


def piece_plan(layout: Layout, items: int, chunk_tokens: int, slot_bytes: int = PIECE_BYTES) -> list[tuple[int, int, int]]:
    """Each ``(item, offset, nbytes)`` the layer-wise loader reads, in its submission order."""

    per_layer = layout.bytes_per_layer_token
    chunks = -(-layout.total_tokens // chunk_tokens)
    step = max(1, slot_bytes // (chunk_tokens * per_layer))
    plan = []
    for layer in range(layout.num_layers):
        for item in range(items):
            for chunk_start in range(0, chunks, step):
                token_start = chunk_start * chunk_tokens
                token_end = min((chunk_start + step) * chunk_tokens, layout.total_tokens)
                offset = (layer * layout.total_tokens + token_start) * per_layer
                plan.append((item, offset, (token_end - token_start) * per_layer))
    return plan


def raw_read(paths: Sequence[Path], layout: Layout, *, threads: int, chunk_tokens: int) -> dict[str, Any]:
    """Read every piece the loader would read from ``paths`` with plain threads, cold."""

    plan = piece_plan(layout, len(paths), chunk_tokens)
    fds = [os.open(path, os.O_RDONLY) for path in paths]
    local = threading.local()

    def read(piece: tuple[int, int, int]) -> int:
        item, offset, nbytes = piece
        if not hasattr(local, "buffer"):
            local.buffer = bytearray(PIECE_BYTES)
        view = memoryview(local.buffer)[:nbytes]
        started_ns = time.perf_counter_ns()
        filled = 0
        while filled < nbytes:
            count = os.preadv(fds[item], [view[filled:]], offset + filled)
            if count <= 0:
                raise ValueError("payload shadow ended early")
            filled += count
        return time.perf_counter_ns() - started_ns

    try:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            durations = list(pool.map(read, plan))
        wall_s = time.perf_counter() - started
    finally:
        for fd in fds:
            os.close(fd)
    total_bytes = sum(nbytes for _, _, nbytes in plan)
    return {
        "threads": threads,
        "files": len(paths),
        "pieces": len(plan),
        "bytes": total_bytes,
        "wall_s": wall_s,
        "read_s": sum(durations) / 1e9,
    }


def make_inject(torch: Any, cache_layers: Sequence[Any], slots: Any, cos: Any, sin: Any, layout: Layout) -> Any:
    """The vLLM provider's layer injection: RoPE on the keys, then a scatter into the paged cache."""

    from document_kv_cache.rope import apply_rope_to_keys
    from vllm_kv_injection.paged_kv_copy import inject_kv_cache_layer

    def inject(layer: int, layer_bytes: Any) -> None:
        values = layer_bytes.view(torch.bfloat16).reshape(layout.total_tokens, 2, layout.kv_heads, layout.head_dim)
        keys = apply_rope_to_keys(values[:, 0], rope_theta=ROPE_THETA, rotary_dim=layout.head_dim, cos=cos, sin=sin)
        inject_kv_cache_layer(
            cache_layers[layer],
            torch.stack((keys, values[:, 1]), dim=1),
            slots,
            block_size=layout.block_size,
            validate=layer == 0,
        )

    return inject


class Loader:
    """A paged KV cache with room for three loads, and the RoPE factors they share."""

    def __init__(self, torch: Any, device: Any, layout: Layout) -> None:
        from document_kv_cache.rope import rope_cos_sin

        self.torch = torch
        self.device = device
        self.layout = layout
        self.cache_layers = [
            torch.zeros(
                (3 * layout.blocks, layout.kv_heads, layout.block_size, 2 * layout.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(layout.num_layers)
        ]
        stride = layout.blocks * layout.block_size
        self.slots = [
            torch.arange(position * stride, position * stride + layout.total_tokens, dtype=torch.long, device=device)
            for position in range(3)
        ]
        self.cos, self.sin = rope_cos_sin(
            torch.arange(layout.total_tokens, device=device),
            head_dim=layout.head_dim,
            rope_theta=ROPE_THETA,
            rotary_dim=layout.head_dim,
        )

    def job(self, io: Any, payloads: Sequence[Payload]) -> dict[str, Any]:
        """Load ``payloads`` as one layer-wise job, waiting on each layer in order."""

        from vllm_kv_injection.cold_load import LayerwiseItem, LayerwiseJob

        torch = self.torch
        items = [
            LayerwiseItem(
                request_id=f"probe-{position}",
                shadow_path=payload.shadow,
                sidecar=payload.sidecar,
                token_start=0,
                token_count=self.layout.total_tokens,
                inject=make_inject(torch, self.cache_layers, self.slots[position], self.cos, self.sin, self.layout),
                whole_payload=True,
            )
            for position, payload in enumerate(payloads)
        ]
        started = time.perf_counter()
        job = LayerwiseJob(items, num_layers=self.layout.num_layers, io=io)
        for layer in range(self.layout.num_layers):
            job.wait_layer(layer)
        error = job.wait()
        if getattr(self.device, "type", None) == "cuda":
            torch.cuda.synchronize(self.device)
        wall_s = time.perf_counter() - started
        if error is not None:
            raise RuntimeError("layer-wise probe job failed") from error
        telemetry = job.telemetry()
        return {
            "wall_s": wall_s,
            "job_s": telemetry["job_ns"] / 1e9,
            "first_layer_s": telemetry["first_layer_ready_ns"] / 1e9,
            "stall_s": telemetry["stall_ns"] / 1e9,
            "items": [
                {
                    "read_s": item.stats["read_ns"] / 1e9,
                    "hash_s": item.stats["hash_ns"] / 1e9,
                    "chunks": item.stats["chunks"],
                    "pieces": item.stats["pieces"],
                    "bytes": item.stats["bytes_read"],
                }
                for item in items
            ],
        }


def job_files(items: int, repeat: int, count: int = PAYLOADS) -> list[int]:
    """Distinct payload indices for one job, rotating through the payloads."""

    return [(items * repeat + offset) % count for offset in range(items)]


def run_raw(payloads: Sequence[Payload], layout: Layout, chunk_tokens: int) -> list[dict[str, Any]]:
    runs = []
    for threads in RAW_THREADS:
        for repeat in range(RAW_REPEATS):
            for files in (1, 3):
                paths = [payloads[index].shadow for index in job_files(files, repeat)]
                make_cold(paths)
                runs.append({"repeat": repeat, **raw_read(paths, layout, threads=threads, chunk_tokens=chunk_tokens)})
    return runs


def run_loader(
    torch: Any,
    device: Any,
    payloads: Sequence[Payload],
    layout: Layout,
    *,
    readers: Sequence[int] = READERS,
    repeats: int = LOADER_REPEATS,
    slot_bytes: int = PIECE_BYTES,
) -> list[dict[str, Any]]:
    from vllm_kv_injection.cold_load import ColdLoadIO

    loader = Loader(torch, device, layout)
    jobs = []
    for reader_count in readers:
        io = ColdLoadIO(device=device, readers=reader_count, slot_bytes=slot_bytes)
        try:
            for repeat in range(repeats):
                for items, cache in CONDITIONS:
                    files = job_files(items, repeat, len(payloads))
                    chosen = [payloads[index] for index in files]
                    (make_cold if cache == "cold" else make_warm)([payload.shadow for payload in chosen])
                    result = loader.job(io, chosen)
                    jobs.append({"readers": reader_count, "cache": cache, "repeat": repeat, "files": files, **result})
        finally:
            io.executor.shutdown(wait=True)
            del io
            gc.collect()
    return jobs


def summarize(raw: Sequence[dict[str, Any]], jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Medians per condition, the scaling ratios, and the pre-registered reading of them."""

    loader: dict[str, Any] = {}
    for readers in sorted({job["readers"] for job in jobs}):
        loader[str(readers)] = {}
        for cache in ("cold", "warm"):
            selected = {
                items: [job for job in jobs if job["readers"] == readers and job["cache"] == cache and len(job["files"]) == items]
                for items in (1, 3)
            }
            one = statistics.median(job["job_s"] for job in selected[1])
            three = statistics.median(job["job_s"] for job in selected[3])
            loader[str(readers)][cache] = {
                "one_item_job_s": round(one, 6),
                "three_item_job_s": round(three, 6),
                "scaling": round(three / (3 * one), 6),
                **{
                    f"read_ms_per_chunk_{name}": round(
                        statistics.median(
                            1000 * item["read_s"] / item["chunks"] for job in selected[items] for item in job["items"]
                        ),
                        6,
                    )
                    for name, items in (("one", 1), ("three", 3))
                },
            }
    disk: dict[str, Any] = {}
    for threads in sorted({run["threads"] for run in raw}):
        one = statistics.median(run["wall_s"] for run in raw if run["threads"] == threads and run["files"] == 1)
        three = statistics.median(run["wall_s"] for run in raw if run["threads"] == threads and run["files"] == 3)
        disk[str(threads)] = {"one_file_s": round(one, 6), "three_files_s": round(three, 6), "ratio": round(three / (3 * one), 6)}
    return {"loader": loader, "disk": disk, "interpretation": interpretation(loader, disk)}


def interpretation(loader: dict[str, Any], disk: dict[str, Any]) -> dict[str, Any]:
    """The pre-registered reading: is the serving slowdown reproduced, and what removes it."""

    scaling = loader["8"]["cold"]["scaling"]
    if scaling >= REPRODUCED:
        anomaly = "reproduced"
    elif scaling < LINEAR:
        anomaly = "not_reproduced"
    else:
        anomaly = "partly_reproduced"
    return {
        "anomaly": anomaly,
        "warm_reads_scale_linearly": loader["8"]["warm"]["scaling"] < LINEAR,
        "more_readers_scale_linearly": min(loader[str(readers)]["cold"]["scaling"] for readers in (16, 32)) < LINEAR,
        "disk_alone_superlinear": disk["8"]["ratio"] >= REPRODUCED,
    }


def measure(args: argparse.Namespace) -> int:
    import torch

    from vllm_kv_injection.cold_load import DEFAULT_LAYER_CHUNK_TOKENS

    if not torch.cuda.is_available():
        raise RuntimeError("the cold-load probe needs a CUDA GPU")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    layout = Layout()
    local_root = Path(args.local_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "record_type": RECORD_TYPE,
        "probe_sha256": sha256_file(Path(cluster_file_path(args.probe_path))) if args.probe_path else None,
        "wheel_sha256": sha256_file(Path(cluster_file_path(args.package_wheel_uri))) if args.package_wheel_uri else None,
        "layout": {
            "total_tokens": layout.total_tokens,
            "num_layers": layout.num_layers,
            "bytes_per_token": layout.bytes_per_token,
            "layer_chunk_tokens": DEFAULT_LAYER_CHUNK_TOKENS,
            "piece_bytes": PIECE_BYTES,
        },
        "environment": environment(local_root, torch),
    }
    try:
        started = time.perf_counter()
        payloads = write_payloads(local_root / "cachet-cold-load-probe" / "payloads", layout, PAYLOADS)
        record["payload_write_s"] = round(time.perf_counter() - started, 3)
        print(f"cold_load_probe: wrote {len(payloads)} payloads in {record['payload_write_s']} s", flush=True)
        record["disk"] = run_raw(payloads, layout, DEFAULT_LAYER_CHUNK_TOKENS)
        print("cold_load_probe: disk reads done", flush=True)
        record["loader"] = run_loader(torch, device, payloads, layout)
        record["summary"] = summarize(record["disk"], record["loader"])
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output_dir / RECORD_NAME).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1, sort_keys=True), flush=True)
    return 0


def create_virtualenv(venv: Path) -> None:
    """Create ``venv`` with the pinned virtualenv zipapp, which needs no ``ensurepip``."""

    zipapp = venv.parent / f"virtualenv-{VIRTUALENV_SHA256[:16]}.pyz"
    if not zipapp.exists():
        venv.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(VIRTUALENV_URL, headers={"User-Agent": "cachet-cold-load-probe"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != VIRTUALENV_SHA256:
            raise RuntimeError("virtualenv bootstrap SHA-256 mismatch")
        zipapp.write_bytes(data)
    subprocess.run([sys.executable, str(zipapp), "--clear", str(venv)], check=True)


def bootstrap(args: argparse.Namespace, argv: Sequence[str]) -> int:
    if not args.package_wheel_uri or not args.probe_path:
        raise ValueError("--package-wheel-uri and --probe-path are required outside --measure")
    wheel = cluster_file_path(args.package_wheel_uri)
    venv = Path(args.local_root) / "cachet-cold-load-probe" / "venv"
    python = str(venv / "bin" / "python")
    if not (venv / "bin" / "pip").exists():
        create_virtualenv(venv)
    subprocess.run([python, "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run(
        [python, "-m", "pip", "install", "--extra-index-url", TORCH_INDEX_URL, TORCH_CONSTRAINT, wheel],
        check=True,
    )
    return subprocess.run([python, cluster_file_path(args.probe_path), *argv, "--measure"], check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--local-root", default="/local_disk0")
    parser.add_argument("--package-wheel-uri")
    parser.add_argument("--probe-path")
    parser.add_argument("--measure", action="store_true")
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)
    if args.measure:
        return measure(args)
    return bootstrap(args, arguments)


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
