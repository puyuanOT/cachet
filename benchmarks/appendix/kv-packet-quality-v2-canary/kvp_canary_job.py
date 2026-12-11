"""Databricks job: the KV Packet Quality v2 canary on one GPU node.

Verifies the upstream archive (adapters and the reference code for the fidelity
check), the Cachet wheel, the harness, and the staged datasets by SHA-256. Builds
an isolated virtualenv from upstream's requirements.txt plus the Cachet wheel,
snapshots the pinned model, and runs kvp_canary.py once per dataset, one dataset
per GPU when the node has several. Raw output goes to --output-dir on a Unity
Catalog Volume and is never committed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_DIRS = {"biography": "biography", "hotpotqa": "hotpot_qa", "musique": "musique", "niah": "niah"}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Job:
    """Writes all output under local disk and mirrors it to the Volume.

    Unity Catalog Volumes reject appends, so logs and records are appended
    locally and whole files are copied to the Volume after each step.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.local = Path(args.local_root)
        self.out = self.local / "out"
        self.volume_out = Path(args.output_dir)
        self.status: dict = {"started_at": _now(), "phase": "start", "argv": sys.argv[1:], "runs": {}}
        self.lock = threading.RLock()
        for sub in ("env", "logs", "records", "fidelity"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)

    def save(self, **updates: object) -> None:
        with self.lock:
            self.status.update(updates)
            self.status["updated_at"] = _now()
            (self.out / "status.json").write_text(json.dumps(self.status, indent=1, sort_keys=True))
            self.sync()

    def set_run(self, key: str, value: dict) -> None:
        with self.lock:
            self.status["runs"][key] = value
            self.save()

    def sync(self) -> None:
        with self.lock:
            try:
                shutil.copytree(self.out, self.volume_out, dirs_exist_ok=True)
            except OSError as error:
                print(f"[{_now()}] sync to {self.volume_out} failed: {error}", flush=True)

    def phase(self, name: str) -> None:
        print(f"[{_now()}] phase {name}", flush=True)
        self.save(phase=name)

    def sh(self, cmd: list[str], *, log: Path, cwd: Path | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n$ {' '.join(cmd)}\n")
            handle.flush()
            return subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)

    def capture(self, cmd: list[str], *, env: dict | None = None) -> str:
        return subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout


def check_gpu(job: Job) -> int:
    job.phase("gpu")
    full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    (job.out / "env" / "nvidia-smi.txt").write_text(full.stdout + full.stderr)
    rows = job.capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).strip().splitlines()
    name, driver, memory = [part.strip() for part in rows[0].split(",")]
    job.save(gpu={"name": name, "driver_version": driver, "memory_total": memory, "count": len(rows)})
    if int(driver.split(".")[0]) < job.args.min_driver_major:
        raise SystemExit(f"NVIDIA driver {driver} is older than {job.args.min_driver_major}, which torch cu130 needs")
    return len(rows)


def copy_verified(job: Job, source: str, expected_sha256: str, target: Path) -> Path:
    shutil.copyfile(source, target)
    actual = _sha256_file(target)
    if actual != expected_sha256:
        raise SystemExit(f"{source}: sha256 {actual} != {expected_sha256}")
    return target


def stage_sources(job: Job) -> tuple[Path, Path, Path]:
    job.phase("sources")
    archive = copy_verified(job, job.args.upstream_archive, job.args.upstream_archive_sha256, job.local / "upstream.tar")
    upstream = job.local / "upstream"
    shutil.rmtree(upstream, ignore_errors=True)
    upstream.mkdir()
    with tarfile.open(archive) as tar:
        commit = tar.pax_headers.get("comment")
        if commit != job.args.upstream_commit:
            raise SystemExit(f"upstream archive commit {commit} != {job.args.upstream_commit}")
        tar.extractall(upstream, filter="data")
    wheel = copy_verified(job, job.args.cachet_wheel, job.args.cachet_wheel_sha256, job.local / Path(job.args.cachet_wheel).name)
    harness = copy_verified(job, job.args.harness, job.args.harness_sha256, job.local / "kvp_canary.py")
    return upstream, wheel, harness


def build_env(job: Job, upstream: Path, wheel: Path) -> Path:
    job.phase("environment")
    log = job.out / "env" / "install.log"
    uv_root = job.local / "uv"
    if job.sh([sys.executable, "-m", "pip", "install", "--target", str(uv_root), f"uv=={job.args.uv_version}"], log=log).returncode:
        raise SystemExit("installing uv failed")
    uv = str(uv_root / "bin" / "uv")
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(job.local / "python"), "UV_CACHE_DIR": str(job.local / "uv-cache")}
    venv = job.local / "venv"
    if job.sh([uv, "python", "install", job.args.python_version], log=log, env=env).returncode:
        raise SystemExit(f"installing Python {job.args.python_version} with uv failed")
    if job.sh([uv, "venv", "--python", job.args.python_version, "--seed", str(venv)], log=log, env=env).returncode:
        raise SystemExit("creating the virtualenv failed")
    python = venv / "bin" / "python"
    if job.sh([str(python), "-m", "pip", "install", "-r", str(upstream / "requirements.txt")], log=log).returncode:
        raise SystemExit("installing upstream requirements failed")
    if job.sh([str(python), "-m", "pip", "install", "--no-deps", str(wheel)], log=log).returncode:
        raise SystemExit("installing the Cachet wheel failed")
    (job.out / "env" / "pip-freeze.txt").write_text(job.capture([str(python), "-m", "pip", "freeze"]))
    probe_script = (
        "import json, sys, torch, transformers, document_kv_cache.kv_packet;"
        "print(json.dumps({'python': sys.version, 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,"
        " 'cuda_available': torch.cuda.is_available(), 'devices': torch.cuda.device_count(),"
        " 'transformers': transformers.__version__}))"
    )
    probe = job.capture([str(python), "-c", probe_script])
    torch_info = json.loads(probe.strip().splitlines()[-1])
    (job.out / "env" / "torch.json").write_text(json.dumps(torch_info, indent=1))
    job.save(torch=torch_info)
    if not torch_info["cuda_available"]:
        raise SystemExit("torch cannot use the GPU")
    return python


def stage_data(job: Job, python: Path, datasets: list[str]) -> tuple[dict, Path, dict[str, Path]]:
    job.phase("data")
    env = {
        **os.environ,
        "HF_HOME": str(job.local / "hf"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    }
    script = "import sys\nfrom huggingface_hub import snapshot_download\nprint(snapshot_download(sys.argv[1], revision=sys.argv[2]))\n"
    model_path = Path(job.capture([str(python), "-c", script, MODEL_ID, job.args.model_revision], env=env).strip().splitlines()[-1])
    expected = json.loads(job.args.dataset_sha256_json)
    staged = {}
    for dataset in datasets:
        staged[dataset] = copy_verified(job, f"{job.args.dataset_root}/{dataset}.jsonl", expected[dataset], job.local / f"{dataset}.jsonl")
    job.save(model_path=str(model_path), datasets={name: expected[name] for name in datasets})
    return env, model_path, staged


def run_dataset(job: Job, *, dataset: str, gpu: int | None, python: Path, harness: Path, upstream: Path, env: dict, model_path: Path, staged: dict[str, Path]) -> None:
    adapter = upstream / "packet_wrapper" / "qwen_3_4b" / ADAPTER_DIRS[dataset] / "8_8.pt"
    adapter_sha256 = json.loads(job.args.adapter_sha256_json)[dataset]
    run_env = {**env, "PYTHONPATH": str(job.local)}
    if gpu is not None:
        run_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    started = time.time()
    job.set_run(dataset, {"state": "running", "started_at": _now(), "gpu": gpu})
    result = job.sh(
        [
            str(python),
            str(harness),
            "--dataset", dataset,
            "--input-jsonl", str(staged[dataset]),
            "--limit", str(job.args.limit),
            "--model-path", str(model_path),
            "--adapter", str(adapter),
            "--adapter-sha256", adapter_sha256,
            "--records", str(job.out / "records" / f"{dataset}.jsonl"),
            "--device", "cuda:0",
            "--fidelity-documents", str(job.args.fidelity_documents),
            "--fidelity-json", str(job.out / "fidelity" / f"{dataset}.json"),
            "--upstream-root", str(upstream),
        ],
        log=job.out / "logs" / f"{dataset}.log",
        cwd=job.local,
        env=run_env,
    )
    job.set_run(
        dataset,
        {
            "state": "succeeded" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
            "gpu": gpu,
            "elapsed_s": round(time.time() - started, 1),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-archive", required=True)
    parser.add_argument("--upstream-archive-sha256", required=True)
    parser.add_argument("--upstream-commit", required=True)
    parser.add_argument("--cachet-wheel", required=True)
    parser.add_argument("--cachet-wheel-sha256", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--harness-sha256", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset-sha256-json", required=True)
    parser.add_argument("--adapter-sha256-json", required=True)
    parser.add_argument("--datasets", default="niah,hotpotqa,musique,biography")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--fidelity-documents", type=int, default=50)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument("--uv-version", default="0.13.14")
    parser.add_argument("--min-driver-major", type=int, default=580)
    parser.add_argument("--local-root", default="/local_disk0/kvp-canary")
    parser.add_argument("--sync-interval-s", type=float, default=300.0)
    args = parser.parse_args()
    datasets = [name for name in args.datasets.split(",") if name]
    if any(name not in ADAPTER_DIRS for name in datasets):
        raise SystemExit(f"--datasets must name datasets from {sorted(ADAPTER_DIRS)}")

    job = Job(args)

    def periodic_sync() -> None:
        while True:
            time.sleep(args.sync_interval_s)
            job.sync()

    threading.Thread(target=periodic_sync, daemon=True).start()
    try:
        gpus = check_gpu(job)
        upstream, wheel, harness = stage_sources(job)
        python = build_env(job, upstream, wheel)
        env, model_path, staged = stage_data(job, python, datasets)
        job.phase("evaluation")
        shared = {"python": python, "harness": harness, "upstream": upstream, "env": env, "model_path": model_path, "staged": staged}
        if gpus > 1:
            free: queue.Queue[int] = queue.Queue()
            for index in range(gpus):
                free.put(index)

            def work(dataset: str) -> None:
                gpu = free.get()
                try:
                    run_dataset(job, dataset=dataset, gpu=gpu, **shared)
                finally:
                    free.put(gpu)

            with concurrent.futures.ThreadPoolExecutor(max_workers=gpus) as pool:
                for future in [pool.submit(work, dataset) for dataset in datasets]:
                    future.result()
        else:
            for dataset in datasets:
                run_dataset(job, dataset=dataset, gpu=None, **shared)
        failed = [name for name, run in job.status["runs"].items() if run["state"] != "succeeded"]
        job.save(phase="complete", failed=failed, finished_at=_now())
        return 1 if failed else 0
    except BaseException as error:
        job.save(phase="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(), finished_at=_now())
        raise
    finally:
        job.sync()


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
