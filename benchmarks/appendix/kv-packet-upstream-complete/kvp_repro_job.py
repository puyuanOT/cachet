"""Databricks job: reproduce KV Packet's Qwen3-4B results with upstream's run_eval.py.

Runs on a single-node GPU cluster. It verifies the upstream source archive and
the recorder by SHA-256, builds an isolated virtualenv from upstream's
requirements.txt, snapshots the pinned model revision, and runs upstream's
run_eval.py through kvp_recorder.py for each requested dataset and sample size.
A sample size written START-END evaluates that shard of upstream's seeded example
order. Raw output goes to --output-dir on a Unity Catalog Volume and is never
committed.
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
from datetime import datetime, timezone
from pathlib import Path

METHODS = ("full_recompute", "kv_packet", "no_recompute")
DATASETS = ("biography", "niah", "musique", "hotpot_qa")
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
HF_DATASETS = ("hotpotqa/hotpot_qa", "dgslibisey/MuSiQue", "alex-karev/biographies", "simonjegou/ruler")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        for sub in ("env", "logs", "records", "results", "configs"):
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


def check_gpu(job: Job) -> None:
    job.phase("gpu")
    full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    (job.out / "env" / "nvidia-smi.txt").write_text(full.stdout + full.stderr)
    query = job.capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    name, driver, memory = [part.strip() for part in query.splitlines()[0].split(",")]
    gpu = {"name": name, "driver_version": driver, "memory_total": memory}
    job.save(gpu=gpu)
    if int(driver.split(".")[0]) < job.args.min_driver_major:
        raise SystemExit(f"NVIDIA driver {driver} is older than {job.args.min_driver_major}, which torch cu130 needs")


def stage_sources(job: Job) -> tuple[Path, Path]:
    job.phase("sources")
    archive = job.local / "upstream.tar"
    shutil.copyfile(job.args.upstream_archive, archive)
    actual = _sha256_file(archive)
    if actual != job.args.upstream_archive_sha256:
        raise SystemExit(f"upstream archive sha256 {actual} != {job.args.upstream_archive_sha256}")
    upstream = job.local / "upstream"
    shutil.rmtree(upstream, ignore_errors=True)
    upstream.mkdir()
    with tarfile.open(archive) as tar:
        commit = tar.pax_headers.get("comment")
        if commit != job.args.upstream_commit:
            raise SystemExit(f"upstream archive commit {commit} != {job.args.upstream_commit}")
        tar.extractall(upstream, filter="data")
    recorder = job.local / "kvp_recorder.py"
    shutil.copyfile(job.args.recorder, recorder)
    actual = _sha256_file(recorder)
    if actual != job.args.recorder_sha256:
        raise SystemExit(f"recorder sha256 {actual} != {job.args.recorder_sha256}")
    job.save(upstream_commit=commit, upstream_archive_sha256=job.args.upstream_archive_sha256)
    return upstream, recorder


def build_env(job: Job, upstream: Path) -> Path:
    job.phase("environment")
    log = job.out / "env" / "install.log"
    uv_root = job.local / "uv"
    result = job.sh([sys.executable, "-m", "pip", "install", "--target", str(uv_root), f"uv=={job.args.uv_version}"], log=log)
    if result.returncode:
        raise SystemExit("installing uv failed")
    uv = str(uv_root / "bin" / "uv")
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(job.local / "python"), "UV_CACHE_DIR": str(job.local / "uv-cache")}
    venv = job.local / "venv"
    interpreter = job.args.python_version
    python_source = f"uv-managed CPython {interpreter}"
    if job.sh([uv, "python", "install", interpreter], log=log, env=env).returncode:
        if sys.version_info < (3, 11):
            raise SystemExit(f"installing Python {interpreter} with uv failed and the cluster Python is too old")
        interpreter = sys.executable
        python_source = f"cluster Python {sys.version.split()[0]}"
    if job.sh([uv, "venv", "--python", interpreter, "--seed", str(venv)], log=log, env=env).returncode:
        raise SystemExit("creating the virtualenv failed")
    job.save(python_source=python_source)
    python = venv / "bin" / "python"
    if job.sh([str(python), "-m", "pip", "install", "-r", str(upstream / "requirements.txt")], log=log).returncode:
        raise SystemExit("installing upstream requirements failed")
    (job.out / "env" / "pip-freeze.txt").write_text(job.capture([str(python), "-m", "pip", "freeze"]))
    probe = job.capture(
        [
            str(python),
            "-c",
            "import json, platform, sys, torch, transformers;"
            "print(json.dumps({'python': sys.version, 'platform': platform.platform(),"
            " 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,"
            " 'cudnn': torch.backends.cudnn.version(), 'cuda_available': torch.cuda.is_available(),"
            " 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
            " 'bf16_supported': torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"
            " 'transformers': transformers.__version__}))",
        ]
    )
    torch_info = json.loads(probe.strip().splitlines()[-1])
    (job.out / "env" / "torch.json").write_text(json.dumps(torch_info, indent=1))
    job.save(torch=torch_info)
    if not torch_info["cuda_available"]:
        raise SystemExit("torch cannot use the GPU")
    return python


def stage_data(job: Job, python: Path) -> tuple[dict, Path]:
    job.phase("data")
    log = job.out / "env" / "data.log"
    nltk_dir = job.local / "nltk_data"
    if job.sh([str(python), "-m", "nltk.downloader", "-d", str(nltk_dir), "punkt_tab"], log=log).returncode:
        raise SystemExit("downloading NLTK punkt_tab failed")
    punkt = nltk_dir / "tokenizers" / "punkt_tab.zip"
    actual = _sha256_file(punkt)
    if actual != job.args.punkt_tab_sha256:
        raise SystemExit(f"punkt_tab.zip sha256 {actual} != {job.args.punkt_tab_sha256}")
    env = {
        **os.environ,
        "HF_HOME": str(job.local / "hf"),
        "NLTK_DATA": str(nltk_dir),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    }
    script = (
        "import json, sys\n"
        "from huggingface_hub import HfApi, snapshot_download\n"
        "path = snapshot_download(sys.argv[1], revision=sys.argv[2])\n"
        "api = HfApi()\n"
        "datasets = {name: api.dataset_info(name).sha for name in sys.argv[3:]}\n"
        "print(json.dumps({'model_path': path, 'datasets': datasets}))\n"
    )
    snapshot = json.loads(
        job.capture([str(python), "-c", script, MODEL_ID, job.args.model_revision, *HF_DATASETS], env=env).strip().splitlines()[-1]
    )
    revisions = {"model": {MODEL_ID: job.args.model_revision}, "datasets_before": snapshot["datasets"], "punkt_tab_sha256": actual}
    (job.out / "env" / "revisions.json").write_text(json.dumps(revisions, indent=1))
    job.save(revisions=revisions)
    return env, Path(snapshot["model_path"])


def write_configs(job: Job, upstream: Path, label: str, num_samples: str, dataset: str, model_path: Path, tag: str) -> list[Path]:
    source = upstream / "eval_config" / "qwen_3_4b" / dataset
    target = upstream / "repro_configs" / label / tag / "qwen_3_4b" / dataset
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    default = json.loads((source / "_default.json").read_text())
    changes = {"model.model_path": [default["model"]["model_path"], str(model_path)]}
    default["model"]["model_path"] = str(model_path)
    if num_samples != "upstream":
        changes["dataset.num_samples"] = [default["dataset"]["num_samples"], int(num_samples)]
        default["dataset"]["num_samples"] = int(num_samples)
    (target / "_default.json").write_text(json.dumps(default, indent=4))
    configs = []
    for method in METHODS:
        shutil.copyfile(source / f"{method}.json", target / f"{method}.json")
        configs.append(target / f"{method}.json")
    saved = job.out / "configs" / label / dataset / tag
    saved.mkdir(parents=True, exist_ok=True)
    for path in target.glob("*.json"):
        shutil.copyfile(path, saved / path.name)
    (saved / "changes.json").write_text(json.dumps(changes, indent=1))
    return configs


def run_dataset(
    job: Job,
    *,
    upstream: Path,
    recorder: Path,
    python: Path,
    env: dict,
    model_path: Path,
    label: str,
    num_samples: str,
    dataset: str,
    methods: tuple[str, ...],
    gpu: int | None = None,
) -> None:
    first, separator, last = num_samples.partition("-")
    example_start = int(first) if separator else 0
    shard = f"{first}-{last}" if separator else ""
    method_tag = "" if methods == METHODS else "-".join(methods)
    tag = ".".join(part for part in (shard, method_tag) if part) or "all"
    key = "/".join(part for part in (label, dataset, shard, method_tag) if part)
    suffix = "".join(f".{part}" for part in (shard, method_tag) if part)
    config_samples = last if separator else num_samples
    configs = [path for path in write_configs(job, upstream, label, config_samples, dataset, model_path, tag) if path.stem in methods]
    records = job.out / "records" / label / f"{dataset}{suffix}.jsonl"
    records.parent.mkdir(parents=True, exist_ok=True)
    records.unlink(missing_ok=True)
    if gpu is not None:
        env = {**env, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 4) // job.args.parallel_gpus))}
    started = time.time()
    job.set_run(key, {"state": "running", "started_at": _now(), "methods": list(methods), "gpu": gpu})
    result = job.sh(
        [
            str(python),
            str(recorder),
            "--records",
            str(records),
            "--dataset",
            dataset,
            "--upstream-root",
            str(upstream),
            "--example-start",
            str(example_start),
            "--",
            *[str(path) for path in configs],
            "--overwrite",
            "--debug",
        ],
        log=job.out / "logs" / f"{label}-{dataset}{suffix}.log",
        cwd=upstream,
        env=env,
    )
    results_dir = job.out / "results" / label / dataset / tag
    results_dir.mkdir(parents=True, exist_ok=True)
    f1 = {}
    for path in sorted((configs[0].parent / "eval_results").glob("*_result.json")):
        shutil.copyfile(path, results_dir / path.name)
        f1[path.name.removesuffix("_result.json")] = json.loads(path.read_text())["result"]["f1"]
    job.set_run(
        key,
        {
            "state": "succeeded" if result.returncode == 0 and sorted(f1) == sorted(methods) else "failed",
            "methods": list(methods),
            "gpu": gpu,
            "returncode": result.returncode,
            "elapsed_s": round(time.time() - started, 1),
            "f1": f1,
        },
    )


def prewarm_datasets(job: Job, python: Path, upstream: Path, env: dict, datasets: list[str]) -> None:
    """Download each dataset once so parallel workers only read the Hugging Face cache."""
    script = (
        "import json, sys\n"
        "sys.path.insert(0, '.')\n"
        "from kv_packet.dataset import get_ret_eval_generator\n"
        "from kv_packet.utils.config import load_config_file\n"
        "for name in sys.argv[1:]:\n"
        "    d = load_config_file(f'eval_config/qwen_3_4b/{name}/kv_packet.json', default_config_file='_default.json')['dataset']\n"
        "    next(iter(get_ret_eval_generator(name=d['dataset_name'], num_samples=1, num_data_strs=d['num_data_strs'],"
        " num_shots=d['num_shots'], subset=d['subset'], split=d['split'], seed=d['seed'], data_kwargs=d['data_kwargs'])))\n"
        "    print('prewarmed', name, flush=True)\n"
    )
    if job.sh([str(python), "-c", script, *datasets], log=job.out / "env" / "data.log", cwd=upstream, env=env).returncode:
        raise SystemExit("prewarming the datasets failed")


def run_parallel(job: Job, items: list[tuple[str, str, str, tuple[str, ...]]], gpus: int, **kwargs: object) -> None:
    free: queue.Queue[int] = queue.Queue()
    for index in range(gpus):
        free.put(index)

    def work(item: tuple[str, str, str, tuple[str, ...]]) -> None:
        label, num_samples, dataset, methods = item
        gpu = free.get()
        try:
            run_dataset(job, label=label, num_samples=num_samples, dataset=dataset, methods=methods, gpu=gpu, **kwargs)
        finally:
            free.put(gpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=gpus) as pool:
        for future in [pool.submit(work, item) for item in items]:
            future.result()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-archive", required=True)
    parser.add_argument("--upstream-archive-sha256", required=True)
    parser.add_argument("--upstream-commit", required=True)
    parser.add_argument("--recorder", required=True)
    parser.add_argument("--recorder-sha256", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="LABEL:NUM_SAMPLES|START-END|upstream:DATASET[,DATASET...]",
    )
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated subset of the three methods")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--punkt-tab-sha256", required=True)
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument("--uv-version", default="0.13.14")
    parser.add_argument("--min-driver-major", type=int, default=580)
    parser.add_argument("--local-root", default="/local_disk0/kvp")
    parser.add_argument("--sync-interval-s", type=float, default=300.0)
    parser.add_argument("--parallel-gpus", type=int, default=1, help="run work items concurrently, one per GPU")
    parser.add_argument("--split-methods", action="store_true", help="make each method its own work item")
    parser.add_argument("--skip-gpu-check", action="store_true", help="local plumbing tests only")
    parser.add_argument("--existing-python", help="local plumbing tests only: reuse this interpreter's environment")
    args = parser.parse_args()

    methods = tuple(method for method in METHODS if method in args.methods.split(","))
    if not methods or len(methods) != len(args.methods.split(",")):
        raise SystemExit(f"--methods must name methods from {METHODS}")
    runs = []
    for spec in args.run:
        label, num_samples, datasets = spec.split(":")
        first, separator, last = num_samples.partition("-")
        if separator and not (first.isdigit() and last.isdigit() and int(first) < int(last)):
            raise SystemExit(f"example range {num_samples} must be START-END with START < END")
        for dataset in datasets.split(","):
            if dataset not in DATASETS:
                raise SystemExit(f"unknown dataset {dataset}")
            runs.append((label, num_samples, dataset))
    items = [
        (label, num_samples, dataset, group)
        for label, num_samples, dataset in runs
        for group in ([(method,) for method in methods] if args.split_methods else [methods])
    ]

    job = Job(args)

    def periodic_sync() -> None:
        while True:
            time.sleep(args.sync_interval_s)
            job.sync()

    threading.Thread(target=periodic_sync, daemon=True).start()
    try:
        if not args.skip_gpu_check:
            check_gpu(job)
        upstream, recorder = stage_sources(job)
        python = Path(args.existing_python) if args.existing_python else build_env(job, upstream)
        env, model_path = stage_data(job, python)
        shared = {"upstream": upstream, "recorder": recorder, "python": python, "env": env, "model_path": model_path}
        if args.parallel_gpus > 1:
            if not args.skip_gpu_check:
                visible = len(job.capture(["nvidia-smi", "-L"]).strip().splitlines())
                if visible < args.parallel_gpus:
                    raise SystemExit(f"--parallel-gpus {args.parallel_gpus} but only {visible} GPUs are visible")
            prewarm_datasets(job, python, upstream, env, sorted({dataset for _, _, dataset in runs}))
            job.phase("evaluation")
            run_parallel(job, items, args.parallel_gpus, **shared)
        else:
            job.phase("evaluation")
            for label, num_samples, dataset, group in items:
                run_dataset(job, label=label, num_samples=num_samples, dataset=dataset, methods=group, **shared)
        after = json.loads(
            job.capture(
                [str(python), "-c", "import json, sys\nfrom huggingface_hub import HfApi\nprint(json.dumps({n: HfApi().dataset_info(n).sha for n in sys.argv[1:]}))", *HF_DATASETS],
                env=env,
            ).strip().splitlines()[-1]
        )
        job.status.setdefault("revisions", {})["datasets_after"] = after
        failed = [key for key, run in job.status["runs"].items() if run["state"] != "succeeded"]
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
