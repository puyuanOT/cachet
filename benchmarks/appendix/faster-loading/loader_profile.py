"""Profile Cachet's layer-wise loader and payload generator on one GPU node, before changing either.

    loader_profile.py --run-label LABEL --output-dir DIR --wheel WHEEL=SHA256 --script THIS=SHA256 \
        --probe cold_load_probe.py=SHA256 --generator-input hotpotqa.jsonl=SHA256

The job installs Cachet's pinned vLLM environment and reruns this file there with ``--measure``.
It uses the sealed cold-load probe's payloads, loader, and injection, 16,320 tokens of random
bf16 KV, and times:

- ``loads``: one load and three loads per job, from evicted and from resident files, as the
  loader is today and with one thing replaced at a time: SHA-256 by BLAKE3, SHA-256 by nothing
  (the least any checksum can cost), and bf16 payloads by int8 ones that the GPU decodes;
- ``pinned``: the same bytes copied from pinned host memory, as if verified when they entered it;
- ``parts``: hashing at 1 and 8 threads, injection alone, and the cache-state check;
- ``generator``: Cachet's own handoff command on real examples, plain and under ``cProfile``.

The variants exist only in this process. Random bytes are enough because no time depends on
their values. Like Cachet's runners, the script raises ``SystemExit`` only on failure.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

RECORD_TYPE = "cachet.loader_profile.v1"
RECORD_NAME = "loader-profile.json"
MODEL, REVISION = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
CHECKSUMS = ("sha256", "blake3", "none")
DTYPES = ("bfloat16", "int8")
READERS = (8, 16)
CONDITIONS = ((1, "cold"), (3, "cold"), (1, "warm"), (3, "warm"))
CHUNK_BYTES = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(spec: str, local: Path) -> Path:
    """Copy ``PATH=SHA256`` to local disk and check it."""

    source, _, digest = spec.rpartition("=")
    target = local / "inputs" / digest / Path(source).name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if sha256_file(target) != digest:
        raise SystemExit(f"{source} differs from its pinned SHA-256")
    return target


def load_probe(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("cold_load_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Unchecked:
    """Stands in for a hash object that costs nothing."""

    def __init__(self, _data: Any = b"") -> None:
        pass

    def hexdigest(self) -> str:
        return "0" * 64


def hasher(checksum: str) -> Callable[[Any], Any]:
    if checksum == "sha256":
        return hashlib.sha256
    if checksum == "none":
        return _Unchecked
    import blake3

    return blake3.blake3


@contextmanager
def loader_checksum(checksum: str) -> Iterator[None]:
    """The loader verifies its chunks with ``checksum`` inside this block."""

    from vllm_kv_injection import cold_load

    original = cold_load.hashlib
    cold_load.hashlib = SimpleNamespace(sha256=hasher(checksum))  # type: ignore[assignment]
    try:
        yield
    finally:
        cold_load.hashlib = original


def with_checksum(payload: Any, checksum: str) -> Any:
    """The payload with its layer-major file's chunk digests recomputed under another checksum."""

    if checksum == "sha256":
        return payload
    sidecar, digest = payload.sidecar, hasher(checksum)
    per_layer = sidecar.bytes_per_layer_token

    def layer_digests(layer: int) -> tuple[str, ...]:
        digests = []
        with payload.shadow.open("rb") as handle:
            for first in range(0, sidecar.total_tokens, sidecar.layer_chunk_tokens):
                tokens = min(sidecar.layer_chunk_tokens, sidecar.total_tokens - first)
                handle.seek((layer * sidecar.total_tokens + first) * per_layer)
                digests.append(digest(handle.read(tokens * per_layer)).hexdigest())
        return tuple(digests)

    with ThreadPoolExecutor(8) as pool:
        chunks = tuple(pool.map(layer_digests, range(sidecar.num_layers)))
    return dataclasses.replace(payload, sidecar=dataclasses.replace(sidecar, layer_chunk_sha256=chunks))


def make_injections(probe: Any, torch: Any, loader: Any, dtype: str) -> list[Callable[[int, Any], None]]:
    """Per load position, the provider's layer injection; int8 bytes are first scaled back to bf16."""

    layout = probe.Layout()
    plain = [probe.make_inject(torch, loader.cache_layers, slots, loader.cos, loader.sin, layout) for slots in loader.slots]
    if dtype == "bfloat16":
        return plain
    scale = torch.full((2, layout.kv_heads, layout.head_dim), 0.01, dtype=torch.bfloat16, device=loader.device)

    def decoded(inject: Callable[[int, Any], None]) -> Callable[[int, Any], None]:
        def run(layer: int, layer_bytes: Any) -> None:
            values = layer_bytes.view(torch.int8).reshape(layout.total_tokens, 2, layout.kv_heads, layout.head_dim)
            inject(layer, (values.to(torch.bfloat16) * scale).reshape(-1).view(torch.uint8))

        return run

    return [decoded(inject) for inject in plain]


def run_job(torch: Any, loader: Any, io: Any, payloads: Sequence[Any], injections: Sequence[Callable[[int, Any], None]]) -> dict[str, Any]:
    """One layer-wise job, waited on layer by layer as vLLM's forward pass does."""

    from vllm_kv_injection.cold_load import LayerwiseItem, LayerwiseJob

    items = [
        LayerwiseItem(
            request_id=f"profile-{index}", shadow_path=payload.shadow, sidecar=payload.sidecar, token_start=0, token_count=payload.sidecar.total_tokens,
            inject=injections[index], whole_payload=True,
        )
        for index, payload in enumerate(payloads)
    ]
    started = time.perf_counter()
    job = LayerwiseJob(items, num_layers=payloads[0].sidecar.num_layers, io=io)
    for layer in range(payloads[0].sidecar.num_layers):
        job.wait_layer(layer)
    error = job.wait()
    synchronize(torch, loader.device)
    wall_s = time.perf_counter() - started
    if error is not None:
        raise RuntimeError("layer-wise profile job failed") from error
    telemetry = job.telemetry()
    return {
        "wall_s": wall_s, "job_s": telemetry["job_ns"] / 1e9, "first_layer_s": telemetry["first_layer_ready_ns"] / 1e9,
        "read_s": sum(item.stats["read_ns"] for item in items) / 1e9, "hash_s": sum(item.stats["hash_ns"] for item in items) / 1e9,
        "bytes": sum(item.stats["bytes_read"] for item in items),
    }


def synchronize(torch: Any, device: Any) -> None:
    if getattr(device, "type", None) == "cuda":
        torch.cuda.synchronize(device)


def profile_loads(probe: Any, torch: Any, loader: Any, payloads: dict[str, list[Any]], *, repeats: int, slot_bytes: int = 16 << 20) -> list[dict[str, Any]]:
    """Every checksum, dtype, reader count, and condition, its repeats spread over the whole run."""

    from vllm_kv_injection.cold_load import ColdLoadIO

    variants = {(dtype, checksum): [with_checksum(payload, checksum) for payload in payloads[dtype]] for dtype in DTYPES for checksum in CHECKSUMS}
    injections = {dtype: make_injections(probe, torch, loader, dtype) for dtype in DTYPES}
    ios = {readers: ColdLoadIO(device=loader.device, readers=readers, slot_bytes=slot_bytes) for readers in READERS}
    jobs = []
    for repeat in range(repeats):
        for readers, io in ios.items():
            for (dtype, checksum), chosen in variants.items():
                for items, cache in CONDITIONS:
                    files = probe.job_files(items, repeat, len(chosen))
                    selected = [chosen[index] for index in files]
                    (probe.make_cold if cache == "cold" else probe.make_warm)([payload.shadow for payload in selected])
                    with loader_checksum(checksum):
                        result = run_job(torch, loader, io, selected, injections[dtype])
                    jobs.append({"dtype": dtype, "checksum": checksum, "readers": readers, "loads": items, "cache": cache, "repeat": repeat, **result})
    for io in ios.values():
        io.executor.shutdown(wait=True)
    return jobs


def profile_pinned(probe: Any, torch: Any, loader: Any, payloads: dict[str, list[Any]], *, repeats: int) -> list[dict[str, Any]]:
    """Copy whole layers from pinned host memory and inject them, with no file read and no hash."""

    pin = getattr(loader.device, "type", None) == "cuda"
    runs = []
    for dtype in DTYPES:
        injections, held = make_injections(probe, torch, loader, dtype), []
        for payload in payloads[dtype][:3]:
            tensor = torch.empty(payload.sidecar.payload_bytes, dtype=torch.uint8, pin_memory=pin)
            with payload.shadow.open("rb", buffering=0) as handle:
                view, filled = memoryview((ctypes.c_ubyte * len(tensor)).from_address(tensor.data_ptr())).cast("B"), 0
                while filled < len(view):
                    filled += handle.readinto(view[filled:])
            held.append(tensor)
        layer_bytes = payloads[dtype][0].sidecar.payload_bytes // payloads[dtype][0].sidecar.num_layers
        for repeat in range(repeats):
            for loads in (1, 3):
                synchronize(torch, loader.device)
                started = time.perf_counter()
                for layer in range(payloads[dtype][0].sidecar.num_layers):
                    for index in range(loads):
                        injections[index](layer, held[index][layer * layer_bytes : (layer + 1) * layer_bytes].to(loader.device, non_blocking=True))
                synchronize(torch, loader.device)
                runs.append({"dtype": dtype, "loads": loads, "repeat": repeat, "wall_s": time.perf_counter() - started, "bytes": loads * layer_bytes * payloads[dtype][0].sidecar.num_layers})
        del held
        gc.collect()
    return runs


def profile_parts(probe: Any, torch: Any, loader: Any, payloads: dict[str, list[Any]], *, repeats: int, hashed_bytes: int = 4 << 30) -> dict[str, Any]:
    from vllm_kv_injection.vllm_native_provider import _page_cache_residency

    chunk, chunks = os.urandom(CHUNK_BYTES), hashed_bytes // CHUNK_BYTES
    hashing = []
    for checksum in ("sha256", "blake3"):
        digest = hasher(checksum)
        for threads in (1, 8):
            with ThreadPoolExecutor(threads) as pool:
                started = time.perf_counter()
                list(pool.map(lambda _index, digest=digest: digest(chunk).hexdigest(), range(chunks)))
                hashing.append({"checksum": checksum, "threads": threads, "gb_per_s": chunks * CHUNK_BYTES / 1e9 / (time.perf_counter() - started)})
    injection = []
    for dtype in DTYPES:
        sidecar = payloads[dtype][0].sidecar
        layer = torch.zeros(sidecar.payload_bytes // sidecar.num_layers, dtype=torch.uint8, device=loader.device)
        inject = make_injections(probe, torch, loader, dtype)[0]
        for repeat in range(repeats):
            synchronize(torch, loader.device)
            started = time.perf_counter()
            for index in range(sidecar.num_layers):
                inject(index, layer)
            synchronize(torch, loader.device)
            injection.append({"dtype": dtype, "repeat": repeat, "wall_s": time.perf_counter() - started})
    checks = []
    for cache in ("cold", "warm"):
        for repeat in range(repeats):
            path = payloads["bfloat16"][repeat % len(payloads["bfloat16"])].shadow
            (probe.make_cold if cache == "cold" else probe.make_warm)([path])
            with path.open("rb") as handle:
                started = time.perf_counter()
                _page_cache_residency(handle.fileno())
                checks.append({"cache": cache, "repeat": repeat, "wall_s": time.perf_counter() - started})
    return {"hashing": hashing, "injection": injection, "cache_state_check": checks}


def generator_commands(python: str, source: Path, work: Path, stats: Path | None, *, generator_version: str) -> list[list[str]]:
    """The release benchmark's handoff command and sidecar command, the first optionally profiled."""

    manifest = work / "manifest.json"
    return [
        [
            python, *(["-m", "cProfile", "-o", str(stats)] if stats else []), "-m", "document_kv_cache.benchmark_handoff_bundles", "--dataset", "hotpotqa", "--input-jsonl", str(source),
            "--output-dir", str(work), "--shard-uri", str(work / "shard.kvpack"), "--output-manifest-json", str(manifest),
            "--generator-factory", "document_kv_cache.transformers_generator:build_pre_rope_transformers_kv_chunk_generator", "--backend", "vllm", "--model-id", "qwen3:4b-instruct",
            "--artifact-identity-output-json", str(work / "identity.json"), "--model-revision", REVISION, "--tokenizer-id", MODEL, "--tokenizer-revision", REVISION,
            "--generator-version", generator_version, "--cache-method", "vanilla_prefill", "--segment-per-document", "--payload-chunk-checksums", "--dtype", "bfloat16",
        ],
        [python, "-m", "vllm_kv_injection.cold_load", "--manifest", str(manifest), "--summary-json", str(work / "sidecars.json")],
    ]


def functions(stats_path: Path, limit: int = 60) -> list[dict[str, Any]]:
    """The functions that hold the most time of their own, and those under which the most time passes."""

    import pstats

    table = pstats.Stats(str(stats_path)).stats  # type: ignore[attr-defined]
    rows = [
        {"function": f"{Path(name).name}:{line}:{function}", "calls": calls, "own_s": round(own, 4), "cumulative_s": round(cumulative, 4)}
        for (name, line, function), (_primitive, calls, own, cumulative, _callers) in table.items()
    ]
    keep = {id(row) for key in ("own_s", "cumulative_s") for row in sorted(rows, key=lambda row: -row[key])[:limit]}
    return sorted((row for row in rows if id(row) in keep), key=lambda row: -row["cumulative_s"])


def profile_generator(source: Path, examples: int, work: Path) -> dict[str, Any]:
    lines = source.read_text(encoding="utf-8").splitlines()[:examples]
    work.mkdir(parents=True, exist_ok=True)
    (work / "examples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = {
        **os.environ, "CACHET_TRANSFORMERS_MODEL_ID": MODEL, "CACHET_TRANSFORMERS_MODEL_REVISION": REVISION, "CACHET_TRANSFORMERS_TOKENIZER_ID": MODEL,
        "CACHET_TRANSFORMERS_TOKENIZER_REVISION": REVISION, "CACHET_TRANSFORMERS_DEVICE": "cuda", "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
    }
    # The generator refuses to write artifacts under any version but its own, which is Transformers'.
    version = importlib.metadata.version("transformers")
    out: dict[str, Any] = {"examples": len(lines)}
    # The first run also downloads the model, so its time is not reported.
    for name, stats in (("download", None), ("plain", None), ("profiled", work / "generator.prof")):
        directory = work / name
        directory.mkdir()
        elapsed = []
        for command in generator_commands(sys.executable, work / "examples.jsonl", directory, stats, generator_version=version):
            started = time.perf_counter()
            subprocess.run(command, env=env, check=True)
            elapsed.append(round(time.perf_counter() - started, 3))
        if name != "download":
            out[name] = {"handoffs_s": elapsed[0], "sidecars_s": elapsed[1], "payload_bytes": sum(path.stat().st_size for path in directory.rglob("*.kv"))}
        shutil.rmtree(directory)
    out["functions"] = functions(work / "generator.prof")
    return out


def summarize(record: dict[str, Any]) -> dict[str, Any]:
    """Median seconds per condition."""

    def medians(rows: Sequence[dict[str, Any]], keys: Sequence[str], value: str) -> dict[str, float]:
        cells: dict[str, list[float]] = {}
        for entry in rows:
            cells.setdefault(" ".join(str(entry[key]) for key in keys), []).append(entry[value])
        return {name: round(statistics.median(values), 6) for name, values in cells.items()}

    return {
        "load_job_s": medians(record["loads"], ("dtype", "checksum", "readers", "loads", "cache"), "job_s"),
        "pinned_s": medians(record["pinned"], ("dtype", "loads"), "wall_s"),
        "injection_s": medians(record["parts"]["injection"], ("dtype",), "wall_s"),
        "cache_state_check_s": medians(record["parts"]["cache_state_check"], ("cache",), "wall_s"),
    }


def measure(args: argparse.Namespace) -> int:
    import torch

    probe = load_probe(args.probe_path)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    layout, half = probe.Layout(), probe.Layout(head_dim=probe.Layout().head_dim // 2)
    work = args.local_root / "profile"
    record: dict[str, Any] = {"record_type": RECORD_TYPE, "environment": probe.environment(args.local_root, torch), "layout": dataclasses.asdict(layout), "repeats": args.repeats}
    record["generator"] = profile_generator(args.generator_input, args.generator_examples, work / "generator")
    # An int8 payload has the same tokens, layers, and heads in half the bytes.
    payloads = {"bfloat16": probe.write_payloads(work / "bfloat16", layout, 6), "int8": probe.write_payloads(work / "int8", half, 6)}
    loader = probe.Loader(torch, device, layout)
    record["loads"] = profile_loads(probe, torch, loader, payloads, repeats=args.repeats)
    record["pinned"] = profile_pinned(probe, torch, loader, payloads, repeats=args.repeats)
    record["parts"] = profile_parts(probe, torch, loader, payloads, repeats=args.repeats)
    record["summary"] = summarize(record)
    args.record.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1), flush=True)
    return 0


def launch(args: argparse.Namespace) -> int:
    stop = args.output_dir / "STOP"
    if stop.exists():
        raise SystemExit(f"{args.run_label} not started: {stop.read_text(encoding='utf-8').strip()}")
    # Databricks Runtime 18 sets this, and OpenCV's bundled OpenSSL then aborts.
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    local = args.local_root / args.run_label
    local.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = local / "job.log"
    try:
        wheel, script, probe, source = (fetch(spec, local) for spec in (args.wheel, args.script, args.probe, args.generator_input_spec))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(wheel)])
        os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = str(wheel)
        from document_kv_cache import vllm_smoke

        config = vllm_smoke.VLLMSmokeBenchmarkConfig(benchmark_id=args.run_label, output_dir=local / "env", local_root=local)
        vllm_smoke.create_venv(config.venv_dir)
        vllm_smoke.install_vllm(config.venv_python)
        vllm_smoke.install_document_kv_package(config.venv_python, str(wheel))
        record = local / RECORD_NAME
        command = [
            str(config.venv_python), str(script), "--measure", "--local-root", str(local), "--probe-path", str(probe), "--generator-input", str(source),
            "--generator-examples", str(args.generator_examples), "--repeats", str(args.repeats), "--record", str(record),
        ]
        with log.open("a", encoding="utf-8") as handle:
            subprocess.run(command, env=vllm_smoke.server_env(config), stdout=handle, stderr=subprocess.STDOUT, check=True)
        kept = args.output_dir / RECORD_NAME
        shutil.copyfile(record, kept)
        if sha256_file(kept) != sha256_file(record):
            raise SystemExit(f"{kept} does not match {record} after copying")
    except BaseException as error:
        stop.write_text(f"{args.run_label} failed: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    finally:
        if log.exists():
            shutil.copyfile(log, args.output_dir / "job.log")
    shutil.rmtree(local)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measure", action="store_true", help="run the measurements in this interpreter")
    parser.add_argument("--local-root", default="/local_disk0/faster-loading", type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--generator-examples", type=int, default=40)
    parser.add_argument("--generator-input", type=str, required=True, help="PATH=SHA256 of a Quality v2 input; a plain path with --measure")
    parser.add_argument("--run-label")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--wheel", help="PATH=SHA256")
    parser.add_argument("--script", help="PATH=SHA256 of this file")
    parser.add_argument("--probe", help="PATH=SHA256 of the cold-load probe's script")
    parser.add_argument("--probe-path", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args(argv)
    if args.measure:
        args.generator_input = Path(args.generator_input)
        return measure(args)
    args.generator_input_spec = args.generator_input
    return launch(args)


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
