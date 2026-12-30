"""Databricks job: training, teacher answers, and development scores for the better-quality phase, on one GPU node.

    development_job.py --run-label LABEL --output-dir DIR --wheel WHEEL=SHA256 --step JSON [--step JSON ...]

Each step has a ``name``, a ``kind``, and ``files`` that map a name to a ``PATH=SHA256``, copied to the
node and checked:

- ``train``: ``script`` (``attuner_training.py``), ``harness``, ``tokens``, ``ids``, and ``teachers…``; with
  ``dataset`` and ``positions``. It runs in a second environment with the versions the first adapters had.
- ``teachers``: ``script``, ``harness``, ``tokens``, and ``ids``; with ``dataset``.
- ``kv_packet``: ``script`` (``kv_packet_training.py``), ``prompts``, ``ids``, ``wrapped``, and ``teachers``; with
  ``passes`` for the timing pilot only. It runs in the same environment as ``train``.
- ``quality``: ``script`` (``development_quality.py``) and ``input``; with ``dataset``, ``arms``, and optionally
  ``end``, ``env``, ``files_env`` (variables that name a copied file), and ``merge``, which builds
  Attuner's merged checkpoint from ``adapter.pt`` and ``adapter_config.json`` and serves it.

A step's outputs are copied to ``--output-dir`` and read back before the next starts. A finished step is
not repeated by a retry. A job that fails for its own reasons writes ``STOP`` there, which keeps its
retries from starting.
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
TRAINER_REQUIREMENTS = ("torch==2.8.0", "transformers==4.57.1", "accelerate", "numpy")
DOWNLOAD = "import sys; from huggingface_hub import snapshot_download as get; get(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], ignore_patterns=['.cache/*'])"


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


class Node:
    """The two pinned environments and the base checkpoint, each made when a step first needs it."""

    def __init__(self, wheel: Path, local: Path, label: str) -> None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(wheel)])
        os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = str(wheel)
        from document_kv_cache import vllm_smoke

        self.smoke, self.local, self.log = vllm_smoke, local, local / "job.log"
        config = vllm_smoke.VLLMSmokeBenchmarkConfig(benchmark_id=label, output_dir=local / "env", local_root=local)
        vllm_smoke.create_venv(config.venv_dir)
        vllm_smoke.install_vllm(config.venv_python)
        vllm_smoke.install_document_kv_package(config.venv_python, str(wheel))
        self.python, self.gpu = str(config.venv_python), vllm_smoke.gpu_hardware_fingerprint()
        self.versions = vllm_smoke.installed_versions(config.venv_python)
        self.env = {
            **vllm_smoke.server_env(config), "CACHET_TRANSFORMERS_MODEL_ID": MODEL, "CACHET_TRANSFORMERS_MODEL_REVISION": REVISION, "CACHET_TRANSFORMERS_TOKENIZER_ID": MODEL,
            "CACHET_TRANSFORMERS_TOKENIZER_REVISION": REVISION, "CACHET_TRANSFORMERS_DEVICE": "cuda", "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
        }

    def trainer(self) -> str:
        directory = self.local / "trainer-venv"
        python = self.smoke.venv_python(directory)
        if not (directory / "ready").exists():
            self.smoke.create_venv(directory)
            self.run([str(python), "-m", "pip", "install", "--quiet", *TRAINER_REQUIREMENTS])
            self.versions |= {f"trainer_{name}": self.smoke.installed_package_version(python, name) for name in ("torch", "transformers", "accelerate", "numpy")}
            (directory / "ready").touch()
        return str(python)

    def base_checkpoint(self) -> Path:
        base = self.local / "base"
        if not (base / "config.json").exists():
            self.run([self.python, "-c", DOWNLOAD, MODEL, REVISION, str(base)])
            # Hugging Face's own bookkeeping is not part of the checkpoint.
            shutil.rmtree(base / ".cache", ignore_errors=True)
        return base

    def run(self, command: Sequence[str], env: Mapping[str, str] | None = None) -> None:
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            subprocess.run(list(command), env={**self.env, **(env or {})}, stdout=handle, stderr=subprocess.STDOUT, check=True)


def laid_out(step: Mapping[str, Any], files: Mapping[str, Path], directory: Path) -> Path:
    """One data directory with the training set's files under the names the harness reads."""

    directory.mkdir(parents=True)
    for name, suffix in (("tokens", ".tokens.npz"), ("ids", ".ids.json")):
        shutil.copyfile(files[name], directory / f"{step['dataset']}{suffix}")
    return directory


def training_command(node: Any, step: Mapping[str, Any], files: Mapping[str, Path], out: Path, work: Path) -> list[str]:
    shared = ["--harness", str(files["harness"]), "--model-dir", str(node.base_checkpoint()), "--data-dir", str(laid_out(step, files, work / "data")), "--dataset", step["dataset"]]
    if step["kind"] == "teachers":
        return [node.python, str(files["script"]), "teachers", *shared, "--output", str(out / "teachers.jsonl")]
    answers = [value for name in sorted(files) if name.startswith("teachers") for value in ("--teachers", str(files[name]))]
    return [node.trainer(), str(files["script"]), "train", *shared, "--positions", step["positions"], *answers, "--output", str(out)]


def kv_packet_command(node: Any, step: Mapping[str, Any], files: Mapping[str, Path], out: Path, work: Path) -> list[str]:
    named = [value for name in ("prompts", "ids", "wrapped", "teachers") for value in (f"--{name}", str(files[name]))]
    command = [node.trainer(), str(files["script"]), "train", "--model-dir", str(node.base_checkpoint()), *named, "--output", str(out)]
    return command if step.get("passes") is None else [*command, "--passes", str(step["passes"])]


def merged_checkpoint(node: Any, merge: Mapping[str, Any], files: Mapping[str, Path], out: Path, work: Path) -> Path:
    """Merge the adapter into the pinned base checkpoint with Cachet's own tool, and keep its sidecar."""

    adapter, checkpoint = work / "adapter", work / "checkpoint"
    adapter.mkdir()
    for name in ("adapter.pt", "adapter_config.json"):
        shutil.copyfile(files[name], adapter / name)
    command = [
        node.python, "-m", "cachet.attuner", "merge", "--base-dir", str(node.base_checkpoint()), "--adapter-dir", str(adapter), "--output-dir", str(checkpoint),
        "--base-model-id", MODEL, "--base-model-revision", REVISION, "--source", merge["source"],
    ]
    node.run([*command, "--document-positions", merge["document_positions"]] if merge.get("document_positions") else command)
    from document_kv_cache.attuner import READER_ADAPTER_SIDECAR

    shutil.copyfile(checkpoint / READER_ADAPTER_SIDECAR, out / READER_ADAPTER_SIDECAR)
    return checkpoint


def quality_command(node: Any, step: Mapping[str, Any], files: Mapping[str, Path], out: Path, work: Path) -> list[str]:
    served = ["--served-model", MODEL, "--served-revision", REVISION]
    if "merge" in step:
        served = ["--served-model", str(merged_checkpoint(node, step["merge"], files, out, work))]
    command = [
        node.python, str(files["script"]), "--dataset", step["dataset"], "--input-jsonl", str(files["input"]), "--arms", step["arms"], *served, "--work-dir", str(work / "payloads"),
        "--output", str(out / "rows.jsonl"), "--telemetry-jsonl", str(out / "telemetry.jsonl"),
    ]
    return command if step.get("end") is None else [*command, "--end", str(step["end"])]


COMMANDS = {"train": training_command, "teachers": training_command, "kv_packet": kv_packet_command, "quality": quality_command}


def perform(node: Any, step: Mapping[str, Any], output_dir: Path) -> None:
    kept = output_dir / step["name"]
    if (kept / "complete.json").exists():
        return
    out, work = node.local / "out" / step["name"], node.local / "work" / step["name"]
    for directory in (out, work):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
    files = {name: fetch(spec, node.local) for name, spec in step["files"].items()}
    started = time.time()
    command = COMMANDS[step["kind"]](node, step, files, out, work)
    node.run(command, {**step.get("env", {}), **{variable: str(files[name]) for variable, name in step.get("files_env", {}).items()}})
    copied = {path.name: keep(path, kept / path.name) for path in sorted(out.iterdir())}
    complete = {"step": dict(step), "elapsed_s": round(time.time() - started, 1), "files": copied, "versions": node.versions, "gpu": node.gpu}
    (kept / "complete.json").write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(work)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--wheel", required=True, help="PATH=SHA256")
    parser.add_argument("--step", action="append", required=True, type=json.loads)
    parser.add_argument("--local-root", default="/local_disk0/better-quality", type=Path)
    args = parser.parse_args(argv)
    if len({step["name"] for step in args.step}) != len(args.step) or any(step["kind"] not in COMMANDS for step in args.step):
        parser.error("steps need different names and a known kind")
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
        for step in args.step:
            perform(node, step, args.output_dir)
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
