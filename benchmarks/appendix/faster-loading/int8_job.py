"""Databricks job: calibrate the one-byte scale table, or run ``int8_quality.py``, on one GPU node.

    int8_job.py --run-label LABEL --output-dir DIR --wheel WHEEL=SHA256 --calibrate JSON [--calibrate JSON ...]
    int8_job.py --run-label LABEL --output-dir DIR --wheel WHEEL=SHA256 --script int8_quality.py=SHA256 --table TABLE=SHA256 --run JSON [--run JSON ...]

A ``--calibrate`` object names a ``dataset``, its ``input`` (``PATH=SHA256``), and a ``cache_method``.
Cachet's own command writes their bf16 handoffs, and ``cachet.kv_scale_table`` makes one table that
covers them all. A ``--run`` object names a run, its ``dataset``, ``input``, ``methods``, and optionally
``start``, ``end``, ``options`` (further ``int8_quality.py`` arguments), and ``checkpoint``, a merged
Attuner checkpoint directory that is copied to the node.
Either may set ``env`` and ``files``, which maps a variable to a ``PATH=SHA256`` copied to the node.

Outputs are copied to ``--output-dir`` and read back. A finished run is not repeated by a retry. A job
that fails for its own reasons writes ``STOP`` there, which keeps its retries from starting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MODEL, REVISION = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
GENERATORS = {
    "vanilla_prefill": "document_kv_cache.transformers_generator:build_pre_rope_transformers_kv_chunk_generator",
    "kv_packet": "document_kv_cache.kv_packet:build_kv_packet_chunk_generator",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(spec: str, local: Path) -> Path:
    """Copy ``PATH=SHA256`` to local disk, named by its digest, and check it."""

    source, _, digest = spec.rpartition("=")
    target = local / "inputs" / digest / Path(source).name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if sha256_file(target) != digest:
        raise SystemExit(f"{source} differs from its pinned SHA-256")
    return target


def keep(local: Path, kept: Path) -> dict[str, Any]:
    """Copy one finished file to the Volume and prove that the copy is whole."""

    expected = sha256_file(local)
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, kept)
    if sha256_file(kept) != expected:
        raise SystemExit(f"{kept} does not match {local} after copying")
    return {"bytes": local.stat().st_size, "sha256": expected}


def handoff_command(python: str, item: Mapping[str, Any], source: Path, work: Path, *, generator_version: str) -> list[str]:
    return [
        python, "-m", "document_kv_cache.benchmark_handoff_bundles", "--dataset", item["dataset"], "--input-jsonl", str(source), "--output-dir", str(work), "--shard-uri", str(work / "shard.kvpack"),
        "--output-manifest-json", str(work / "manifest.json"), "--generator-factory", GENERATORS[item["cache_method"]], "--backend", "vllm", "--model-id", "qwen3:4b-instruct",
        "--model-revision", REVISION, "--tokenizer-id", MODEL, "--tokenizer-revision", REVISION, "--generator-version", generator_version, "--cache-method", item["cache_method"],
        "--segment-per-document", "--dtype", "bfloat16",
    ]


def quality_command(python: str, script: Path, table: Path, run: Mapping[str, Any], source: Path, served: str, out: Path, work: Path) -> list[str]:
    command = [
        python, str(script), "--dataset", run["dataset"], "--input-jsonl", str(source), "--methods", run["methods"], "--scale-table", str(table), "--served-model", served,
        "--work-dir", str(work), "--output", str(out / "rows.jsonl"), "--telemetry-jsonl", str(out / "telemetry.jsonl"), "--start", str(run.get("start", 0)),
    ]
    if served == MODEL:
        command += ["--served-revision", REVISION]
    command += run.get("options", [])
    return command if run.get("end") is None else [*command, "--end", str(run["end"])]


class Node:
    """Cachet's pinned serving environment on this node, and a log of everything run in it."""

    def __init__(self, wheel: Path, local: Path, label: str) -> None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(wheel)])
        os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = str(wheel)
        from document_kv_cache import vllm_smoke

        config = vllm_smoke.VLLMSmokeBenchmarkConfig(benchmark_id=label, output_dir=local / "env", local_root=local)
        vllm_smoke.create_venv(config.venv_dir)
        vllm_smoke.install_vllm(config.venv_python)
        vllm_smoke.install_document_kv_package(config.venv_python, str(wheel))
        self.python, self.local, self.log = str(config.venv_python), local, local / "job.log"
        self.versions, self.gpu = vllm_smoke.installed_versions(config.venv_python), vllm_smoke.gpu_hardware_fingerprint()
        self.env = {
            **vllm_smoke.server_env(config), "CACHET_TRANSFORMERS_MODEL_ID": MODEL, "CACHET_TRANSFORMERS_MODEL_REVISION": REVISION, "CACHET_TRANSFORMERS_TOKENIZER_ID": MODEL,
            "CACHET_TRANSFORMERS_TOKENIZER_REVISION": REVISION, "CACHET_TRANSFORMERS_DEVICE": "cuda", "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
        }

    def run(self, command: Sequence[str], item: Mapping[str, Any]) -> None:
        files = {name: str(fetch(spec, self.local)) for name, spec in item.get("files", {}).items()}
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            subprocess.run(list(command), env={**self.env, **item.get("env", {}), **files}, stdout=handle, stderr=subprocess.STDOUT, check=True)


def calibrate(node: Node, items: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    if (output_dir / "complete.json").exists():
        return
    version = subprocess.check_output([node.python, "-c", "import transformers; print(transformers.__version__)"], text=True).strip()
    manifests = []
    for index, item in enumerate(items):
        work = node.local / "work" / f"calibrate-{index}"
        work.mkdir(parents=True)
        node.run(handoff_command(node.python, item, fetch(item["input"], node.local), work, generator_version=version), item)
        (work / "shard.kvpack").unlink()
        manifests.append(work / "manifest.json")
    table = node.local / "table.f32"
    node.run([node.python, "-m", "cachet.kv_scale_table", *(value for manifest in manifests for value in ("--manifest", str(manifest))), "--output", str(table)], {})
    complete = {"calibrate": [dict(item) for item in items], "table": keep(table, output_dir / "table.f32"), "versions": node.versions, "gpu": node.gpu}
    (output_dir / "complete.json").write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def quality(node: Node, script: Path, table: Path, run: Mapping[str, Any], output_dir: Path) -> None:
    kept = output_dir / run["name"]
    if (kept / "complete.json").exists():
        return
    out, work = node.local / "out" / run["name"], node.local / "work" / run["name"]
    for directory in (out, work):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
    served = MODEL
    if "checkpoint" in run:
        served = str(node.local / "checkpoint" / Path(run["checkpoint"]).name)
        if not Path(served).exists():
            shutil.copytree(run["checkpoint"], served)
        node.run([node.python, "-m", "cachet.attuner", "verify", "--checkpoint-dir", served, "--expected-sha256", Path(run["checkpoint"]).name], {})
    started = time.time()
    node.run(quality_command(node.python, script, table, run, fetch(run["input"], node.local), served, out, work), run)
    files = {path.name: keep(path, kept / path.name) for path in sorted(out.iterdir())}
    complete = {"run": dict(run), "elapsed_s": round(time.time() - started, 1), "table_sha256": sha256_file(table), "files": files, "versions": node.versions, "gpu": node.gpu}
    (kept / "complete.json").write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--wheel", required=True, help="PATH=SHA256")
    parser.add_argument("--calibrate", action="append", default=[], type=json.loads)
    parser.add_argument("--script", help="PATH=SHA256 of int8_quality.py")
    parser.add_argument("--table", help="PATH=SHA256 of the scale table")
    parser.add_argument("--run", action="append", default=[], type=json.loads)
    parser.add_argument("--local-root", default="/local_disk0/int8", type=Path)
    args = parser.parse_args(argv)
    if bool(args.calibrate) == bool(args.run) or (args.run and not (args.script and args.table)):
        parser.error("give either --calibrate, or --run with --script and --table")
    stop = args.output_dir / "STOP"
    if stop.exists():
        raise SystemExit(f"{args.run_label} not started: {stop.read_text(encoding='utf-8').strip()}")
    # Databricks Runtime 18 sets this, and OpenCV's bundled OpenSSL then aborts.
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    local = args.local_root / args.run_label
    local.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        node = Node(fetch(args.wheel, local), local, args.run_label)
        if args.calibrate:
            calibrate(node, args.calibrate, args.output_dir)
        for run in args.run:
            quality(node, fetch(args.script, local), fetch(args.table, local), run, args.output_dir)
    except BaseException as error:
        stop.write_text(f"{args.run_label} failed: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    finally:
        if (local / "job.log").exists():
            shutil.copyfile(local / "job.log", args.output_dir / "job.log")
    shutil.rmtree(local)
    return 0


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
