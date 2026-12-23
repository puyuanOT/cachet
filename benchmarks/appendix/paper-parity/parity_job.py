"""Databricks job: run ``serve_paper_prompts.py`` over papers' prompts on one GPU node.

Installs Cachet's pinned vLLM environment and the wheel, then serves each ``--run`` in turn.
A run is a JSON object: ``name``, ``input`` (``PATH=SHA256``), ``arms``, ``max_model_len``,
and optionally ``start``, ``end``, ``env``, ``served_model``, ``served_revision``, and
``recompute_tokens``. ``files`` maps an environment variable to a ``PATH=SHA256`` that is
copied to the node, such as a KV Packet adapter.

Every run's answers and telemetry are copied to ``--output-dir`` and read back before the
next run starts. A finished run is not repeated by a retry. A job that fails for its own
reasons writes ``STOP`` there, which keeps its retries from starting.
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

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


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


def serve_command(python: str, script: Path, run: Mapping[str, Any], input_jsonl: Path, out: Path, work: Path) -> list[str]:
    command = [
        python, str(script), "--input-jsonl", str(input_jsonl), "--arms", run["arms"], "--output", str(out / "answers.jsonl"),
        "--telemetry-jsonl", str(out / "telemetry.jsonl"), "--work-dir", str(work), "--max-model-len", str(run["max_model_len"]),
        "--served-model", run.get("served_model", MODEL), "--start", str(run.get("start", 0)),
    ]
    revision = run.get("served_revision", None if "served_model" in run else REVISION)
    for flag, value in (("--served-revision", revision), ("--end", run.get("end")), ("--recompute-tokens", run.get("recompute_tokens"))):
        if value is not None:
            command += [flag, str(value)]
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--wheel", required=True, help="PATH=SHA256")
    parser.add_argument("--script", required=True, help="PATH=SHA256 of serve_paper_prompts.py")
    parser.add_argument("--run", action="append", required=True, help="one run, as a JSON object; repeat per run")
    parser.add_argument("--local-root", default="/local_disk0/paper-parity", type=Path)
    args = parser.parse_args(argv)
    runs = [json.loads(text) for text in args.run]
    if len({run["name"] for run in runs}) != len(runs):
        parser.error("run names must differ")
    stop = args.output_dir / "STOP"
    if stop.exists():
        raise SystemExit(f"{args.run_label} not started: {stop.read_text(encoding='utf-8').strip()}")
    # Databricks Runtime 18 sets this, and OpenCV's bundled OpenSSL then aborts.
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    local = args.local_root / args.run_label
    log = local / "job.log"
    local.mkdir(parents=True, exist_ok=True)
    try:
        wheel, script = fetch(args.wheel, local), fetch(args.script, local)
        python, env, environment = install(wheel, local, args.run_label)
        for run in runs:
            serve(run, python=python, script=script, env=env, environment=environment, local=local, output_dir=args.output_dir, log=log)
    except BaseException as error:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if log.exists():
            shutil.copyfile(log, args.output_dir / "job.log")
        stop.write_text(f"{args.run_label} failed: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    shutil.copyfile(log, args.output_dir / "job.log")
    shutil.rmtree(local)
    return 0


def install(wheel: Path, local: Path, label: str) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Cachet's pinned serving environment, its variables for the generator, and what was installed."""

    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(wheel)])
    os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = str(wheel)
    from document_kv_cache import vllm_smoke

    config = vllm_smoke.VLLMSmokeBenchmarkConfig(benchmark_id=label, output_dir=local / "env", local_root=local)
    vllm_smoke.create_venv(config.venv_dir)
    vllm_smoke.install_vllm(config.venv_python)
    vllm_smoke.install_document_kv_package(config.venv_python, str(wheel))
    env = {
        **vllm_smoke.server_env(config), "CACHET_TRANSFORMERS_MODEL_ID": MODEL, "CACHET_TRANSFORMERS_MODEL_REVISION": REVISION,
        "CACHET_TRANSFORMERS_TOKENIZER_ID": MODEL, "CACHET_TRANSFORMERS_TOKENIZER_REVISION": REVISION,
        "CACHET_TRANSFORMERS_DEVICE": "cuda", "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
    }
    return str(config.venv_python), env, {"versions": vllm_smoke.installed_versions(config.venv_python), "gpu": vllm_smoke.gpu_hardware_fingerprint()}


def serve(run: Mapping[str, Any], *, python: str, script: Path, env: Mapping[str, str], environment: Mapping[str, Any], local: Path, output_dir: Path, log: Path) -> None:
    kept = output_dir / run["name"]
    if (kept / "complete.json").exists():
        return
    out = local / "out" / run["name"]
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    files = {name: str(fetch(spec, local)) for name, spec in run.get("files", {}).items()}
    command = serve_command(python, script, run, fetch(run["input"], local), out, local / "work" / run["name"])
    started = time.time()
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(command)}\n")
        handle.flush()
        code = subprocess.run(command, env={**env, **run.get("env", {}), **files}, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
    if code:
        raise SystemExit(f"{run['name']} failed with {code}")
    kept_files = {path.name: keep(path, kept / path.name) for path in sorted(out.iterdir())}
    complete = {"run": dict(run), "environment": dict(environment), "elapsed_s": round(time.time() - started, 1), "files": kept_files}
    (kept / "complete.json").write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
